//! Fit a branched HH neuron and a second cell coupled by a graded synapse.
//! Run with --release --example fit_cable -- cpu (or gpu).
//! Add --geometry or --implicit to change the model. Use --f64 for end-to-end
//! double precision, or --gpu-f64 for F32 tensors and F64 solver arithmetic.
use std::time::Instant;
use xiyiml::{
    DType, Error, Result, Tensor, loss,
    nn::Module,
    no_grad,
    optim::AdamConfig,
    snn::{HhCable, HhConfig, HhMorphology, HhSolver, HhSynapse, SpikingLayer},
};
use xiyiml_gpu::{Device, Gpu};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let device = args.next().unwrap_or_else(|| "gpu".into());
    let mut geometry = false;
    let mut implicit = false;
    let mut wide = false;
    let mut dtype = DType::F32;
    for arg in args {
        match arg.as_str() {
            "--geometry" => geometry = true,
            "--implicit" => implicit = true,
            "--gpu-f64" if device == "gpu" && dtype == DType::F32 => wide = true,
            "--f64" if !wide => dtype = DType::F64,
            _ => {
                return Err(Error::InvalidArgument(format!(
                    "unexpected option {arg} for {device}"
                )));
            }
        }
    }
    let gpu = match device.as_str() {
        "cpu" => None,
        "gpu" => Some(Gpu::new()?),
        _ => return Err(Error::InvalidArgument("choose cpu or gpu".into())),
    };

    // Geometry in µm, axial resistivity in Ω·cm. Each root starts a new cell.
    let mut tree = HhMorphology::new();
    let pre = tree.soma(18.)?;
    let trunk = tree.dendrite(pre, 40., 2., 120.)?;
    let left = tree.dendrite(trunk, 50., 1.5, 120.)?;
    let right = tree.dendrite(trunk, 60., 1.2, 120.)?;
    let post = tree.soma(16.)?;

    // Two staggered current pulses (µA/cm²) on the tips, no direct soma drive.
    let (batch, frames, n) = (128, 64, tree.len());
    let mut drive = vec![0_f64; batch * frames * n];
    for (trial, sequence) in drive.chunks_exact_mut(frames * n).enumerate() {
        for (t, frame) in sequence.chunks_exact_mut(n).enumerate() {
            if (4..42).contains(&t) {
                frame[left] = 8. + (trial % 16) as f64;
            }
            if (20..56).contains(&t) {
                frame[right] = 4. + (trial / 16) as f64 * 2.;
            }
        }
    }
    let currents = Tensor::new_with_dtype(drive, vec![batch, frames, n], dtype)?;
    let circuit = |conductance| {
        // Graded transmitter release even at subthreshold soma voltages.
        let edge = HhSynapse {
            v_half: -61.,
            slope: 2.5,
            tau: 0.6,
            ..HhSynapse::excitatory(pre, post, conductance)
        };
        let solver = if implicit {
            HhSolver::Implicit
        } else {
            HhSolver::RushLarsen
        };
        let cell = HhCable::new(tree.clone(), HhConfig::default(), dtype)?
            .with_solver(solver, 1)?
            .with_iterations(32, 1e-5)?
            .with_gpu_f64(wide)
            .with_synapses(vec![edge])?;
        if geometry {
            cell.with_trainable_geometry()
        } else {
            Ok(cell)
        }
    };
    // Both devices train on this same CPU-generated voltage recording (mV).
    let teacher = circuit(0.17)?;
    if geometry {
        teacher.set_compartment_scale(left, 1.08, 0.94, 1.03)?;
        teacher.set_synapse_tau(0, 0.52)?;
    }
    teacher.edit_membranes(|i, membrane| {
        if i == pre {
            membrane.g_na *= 1.04;
        }
        if i == left {
            membrane.capacitance *= 1.06;
        }
        if i == post {
            membrane.rate_m *= 0.97;
        }
    })?;
    let target = no_grad(|| SpikingLayer::sequence(teacher).forward(&currents))?;

    let model = SpikingLayer::sequence(circuit(0.15)?);
    let mse = || no_grad(|| loss::mse(&model.forward(&currents)?, &target)?.item());
    let initial = mse()?;
    let mut runner = gpu.as_ref().map_or(Device::Cpu, Device::Gpu).bind(&model)?;
    let data = runner.prepare_mse(&currents, &target)?;
    let updates = 60;
    let elapsed = {
        let mut adam = runner.adam(AdamConfig {
            learning_rate: 0.002,
            ..Default::default()
        })?;
        adam.train_prepared(&data, 1)?; // warm up the solver and optimizer
        let start = Instant::now();
        // GPU parameters, inputs and targets stay resident. The F64 path
        // checks each candidate update before replacing the parameter snapshot.
        adam.train_prepared(&data, updates - 1)?;
        start.elapsed()
    };
    runner.sync_to_cpu()?;
    if geometry {
        let (area, axial) = model.cell().effective_geometry()?[left];
        let tau = model.cell().synapse_time_constants()?[0];
        println!("left_area_cm2={area:.6e} left_axial_mS={axial:.6e} synapse_tau_ms={tau:.6}");
    }
    let final_loss = mse()?;
    println!(
        "weights={dtype:?} solver_f64={}",
        wide || dtype == DType::F64 || device == "cpu"
    );
    println!(
        "device={device} compartments={n} updates={updates} voltage_mse={initial:.8} -> {final_loss:.8}"
    );
    println!(
        "ms_per_update={:.4}",
        elapsed.as_secs_f64() * 1000. / (updates - 1) as f64
    );
    if !initial.is_finite() || !final_loss.is_finite() || final_loss >= initial {
        return Err(Error::Autograd(
            "HH cable voltage fit did not improve".into(),
        ));
    }
    Ok(())
}
