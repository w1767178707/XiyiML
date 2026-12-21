//! Workgroup schedule shared by cable training and inference.
use super::*;

// One bit per child in the small-tree kernel.
pub(super) const SMALL: usize = u32::BITS as usize;

#[derive(Clone, Debug)]
pub(super) struct Plan {
    pub(super) levels: u32,
    pub(super) shared_nodes: usize,
    batch_limit: usize,
}

impl Plan {
    pub(super) fn new(
        gpu: &Gpu,
        cell: &HhCable,
        wide: bool,
        topology: &mut Vec<u32>,
    ) -> Result<Option<Self>> {
        let nodes = cell.morphology().nodes();
        let edges = cell.synapses();
        let n = nodes.len();
        // Independent cells already have a register-only kernel.
        if n < 5 || (edges.is_empty() && nodes.iter().all(|node| node.parent.is_none())) {
            return Ok(None);
        }
        // Three reals per Hines row including the voltage. The implicit
        // solver also needs a four-component reduction per invocation.
        let bytes = gpu.0.device.limits().max_compute_workgroup_storage_size as usize;
        let width = if wide { 2 } else { 1 };
        let slots = bytes / (4 * width);
        let capacity = (slots - 4 * 128) / 3 / 256 * 256;
        let (mut indices, mut levels) = schedule(nodes.iter().map(|node| node.parent));
        let shared_nodes = if n <= SMALL {
            // Each invocation owns a node across the entire solve. Chains
            // therefore need one synchronization per node, not per segment.
            let mut depth = [1u32; SMALL];
            for (i, node) in nodes.iter().enumerate() {
                if let Some(j) = node.parent {
                    depth[i] = depth[j] + 1;
                }
            }
            levels = depth.into_iter().max().unwrap();
            SMALL
        } else if n <= capacity {
            capacity
        } else {
            0
        };
        let extra = if edges.is_empty() {
            0
        } else {
            2 * (nodes.len() + 1 + edges.len())
        };
        let words = topology.len() + (indices.len() + extra) * width;
        // Stay on the serial path when adding the schedule would exceed
        // the adapter's maximum binding size.
        if gpu.bytes(&[words]).is_err() {
            return Ok(None);
        }
        topology
            .try_reserve(words - topology.len())
            .map_err(|_| invalid("HH schedule exceeds available storage"))?;
        // Append directly for f32. Wide topologies encode both coefficients
        // and indices as f64, so finish the lists in integer space first.
        let (storage, base) = if wide {
            (&mut indices, 0)
        } else {
            let base = topology.len();
            topology.append(&mut indices);
            (&mut *topology, base)
        };
        if !edges.is_empty() {
            // Stable gathers: the post owns the gate in the forward scan,
            // and the pre owns its gradient during reverse accumulation.
            adjacency(storage, base, n, edges.iter().map(|e| e.post));
            adjacency(storage, base, n, edges.iter().map(|e| e.pre));
        }
        if wide {
            for index in indices {
                let pair: [u32; 2] = bytemuck::cast(f64::from(index));
                topology.extend(pair);
            }
        }
        let batch_limit = if n < 64 || levels as usize > n / 8 {
            256
        } else {
            512
        };
        Ok(Some(Self {
            levels,
            shared_nodes,
            batch_limit,
        }))
    }

    pub(super) fn use_for(&self, batch: usize) -> bool {
        // At high batch counts the lane-per-sample kernel can hide its
        // serial dependency chain and uses much more coalesced tape reads.
        (1..=self.batch_limit).contains(&batch)
    }
}

// CSR lists use the same schedule-relative offsets as the Hines walk.
fn adjacency(
    storage: &mut Vec<u32>,
    base: usize,
    n: usize,
    endpoints: impl Iterator<Item = usize> + Clone,
) {
    let mut cursor = vec![0usize; n];
    for i in endpoints.clone() {
        cursor[i] += 1;
    }
    let mut end = storage.len() + n + 1;
    for count in &mut cursor {
        storage.push((end - base) as u32);
        let start = end;
        end += *count;
        *count = start;
    }
    storage.push((end - base) as u32);
    storage.resize(end, 0);
    for (j, i) in endpoints.enumerate() {
        storage[cursor[i]] = j as u32;
        cursor[i] += 1;
    }
}

// At each fork start a new segment for every child. Single-child paths
// stay within one thread, so long dendrites incur no per-node barriers.
fn schedule(parents: impl ExactSizeIterator<Item = Option<usize>>) -> (Vec<u32>, u32) {
    let n = parents.len();
    let mut children = vec![Vec::new(); n];
    let mut heads = Vec::new();
    for (i, parent) in parents.enumerate() {
        match parent {
            Some(j) => children[j].push(i),
            None => heads.push(i),
        }
    }
    let mut levels = vec![0];
    let mut segments = vec![0];
    let mut walk = Vec::with_capacity(n);
    let mut start = 0;
    while start < heads.len() {
        let end = heads.len();
        for j in start..end {
            let mut i = heads[j];
            loop {
                walk.push(i);
                if let [only] = children[i][..] {
                    i = only;
                } else {
                    heads.extend_from_slice(&children[i]);
                    break;
                }
            }
            segments.push(walk.len());
        }
        levels.push(end);
        start = end;
    }
    // Offsets relative to the end of the effective topology in binding 1.
    // [child offsets | level offsets | segment offsets | walk | children]
    let segment_base = n + 1 + levels.len();
    let walk_base = segment_base + segments.len();
    let mut child_base = walk_base + n;
    let mut packed = Vec::with_capacity(child_base + n);
    for list in &children {
        packed.push(child_base);
        child_base += list.len();
    }
    packed.push(child_base);
    packed.extend(levels.iter().map(|j| segment_base + j));
    packed.extend(segments.iter().map(|j| walk_base + j));
    packed.extend(walk);
    // Match the descending elimination order of the single-thread solver.
    for list in children {
        packed.extend(list.into_iter().rev());
    }
    (
        packed.into_iter().map(|i| i as u32).collect(),
        (levels.len() - 1) as u32,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use xiyiml::{
        DType, Tensor,
        snn::{HhConfig, HhMorphology},
    };

    #[test]
    #[ignore = "requires hardware Vulkan compute"]
    fn storage_tree_history_supports_hessian_replay() -> Result<()> {
        let gpu = Gpu::new()?;
        let n = 35;
        let mut tree = HhMorphology::new();
        tree.add_compartment(None, 1e-5, 0.)?;
        for i in 1..n {
            tree.add_compartment(Some((i - 1) / 2), 1e-5, 1e-5)?;
        }
        let config = HhConfig {
            dt: 1.,
            g_na: 0.,
            g_k: 0.,
            g_leak: 0.,
            ..Default::default()
        };
        let cell = HhCable::new(tree, config, DType::F32)?
            .with_solver(HhSolver::Implicit, 1)?
            .with_trainable_geometry()?;
        let mut model = GpuHhCable::from_cpu(&gpu, &cell)?;
        // Exercise the large-tree layout on a tractable mixed-partial problem.
        model.parallel.as_mut().unwrap().shared_nodes = 0;
        let ones = gpu.upload(&Tensor::full(&[1, 1, n], 1., DType::F32)?)?;
        let pass = model.training(&ones, None)?;
        pass.backward(&ones, None)?.check_convergence()?;
        let direction = GpuCableDirection {
            input: Some(&ones),
            ..Default::default()
        };
        let hv = pass.mse_hessian_vector_product(&direction, pass.output())?;
        hv.check_convergence()?;
        // Equal areas make the map symmetric. For uniform forcing all
        // axial currents vanish, so the unit mode of dV/dI has gain one.
        for v in hv.grad_input.to_cpu()?.data() {
            assert!((v - 2. / n as f64).abs() < 1e-5, "Hessian component {v}");
        }
        Ok(())
    }
}
