//! Compact weak components for exceptional directed Jacobian checks. Only
//! small coupled blocks need a dense temporary. Trees use Hines elimination.
use super::*;

fn root(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

/// Limit the dense fallback to 32 KiB of doubles per sample, reused across
/// components and substeps. This does not limit network size or batch size.
const MAX_BLOCK: usize = 64;

pub(super) fn append(gpu: &Gpu, cell: &HhCable, wide: bool, topology: &mut Vec<u32>) -> usize {
    let edges = cell.synapses();
    if cell.solver() != HhSolver::Implicit || edges.iter().all(|e| e.pre == e.post) {
        return 0;
    }
    let nodes = cell.morphology().nodes();
    let n = nodes.len();
    let mut parent: Vec<_> = nodes
        .iter()
        .enumerate()
        .map(|(i, t)| t.parent.unwrap_or(i))
        .collect();
    for edge in edges {
        let a = root(&mut parent, edge.pre);
        let b = root(&mut parent, edge.post);
        if a != b {
            parent[a] = b;
        }
    }
    let mut sizes = vec![0; n];
    for i in 0..n {
        let k = root(&mut parent, i);
        parent[i] = k;
        sizes[k] += 1;
    }
    // Each record holds a node count, a directed edge count, pairs
    // (node,local parent), then triples (edge,local pre,local post).
    let mut address = vec![0; n];
    let mut width = 0;
    let mut length = 0;
    for (i, &count) in sizes.iter().enumerate() {
        if (1..=MAX_BLOCK).contains(&count) {
            width = width.max(count);
            address[i] = length;
            length += 2 + 2 * count;
        }
    }
    if width == 0 {
        return 0;
    }
    let mut counts = vec![0; n];
    for e in edges {
        let k = parent[e.pre];
        if e.pre != e.post && sizes[k] <= MAX_BLOCK {
            counts[k] += 1;
        }
    }
    let mut extra = 0;
    for i in 0..n {
        address[i] += extra;
        extra += 3 * counts[i];
    }
    length += extra;
    let words = if wide { 2 } else { 1 };
    if gpu.bytes(&[topology.len() + words * (length + 1)]).is_err() {
        return 0;
    }
    let mut records = vec![0u32; length + 1];
    let mut local = vec![0; n];
    for (i, node) in nodes.iter().enumerate() {
        let k = parent[i];
        if sizes[k] > MAX_BLOCK {
            continue;
        }
        let start = address[k];
        local[i] = records[start];
        records[start] += 1;
        let j = start + 2 + 2 * local[i] as usize;
        records[j] = i as u32;
        records[j + 1] = node.parent.map_or(u32::MAX, |q| local[q]);
    }
    for (i, e) in edges.iter().enumerate() {
        let k = parent[e.pre];
        if e.pre == e.post || sizes[k] > MAX_BLOCK {
            continue;
        }
        let start = address[k];
        let j = start + 2 + 2 * sizes[k] + 3 * records[start + 1] as usize;
        records[j..j + 3].copy_from_slice(&[i as u32, local[e.pre], local[e.post]]);
        records[start + 1] += 1;
    }
    records[length] = length as u32;
    if wide {
        for i in records {
            let pair: [u32; 2] = bytemuck::cast(f64::from(i));
            topology.extend(pair);
        }
    } else {
        topology.extend(records);
    }
    width * width
}
