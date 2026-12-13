"""SpikingJelly 2.1.0 CPU inference energy and memory reference."""
from pathlib import Path

import torch
from spikingjelly.activation_based.op_counter.spikesim import (
    SpikeSimEnergyConfig, estimate_spikesim_energy,
)
from spikingjelly.activation_based.op_counter.neuromc.core import (
    NeuroMCEnergyProfiler, _MAC_COST_PJ, _EXTRA_OP_COST_PJ,
)
from spikingjelly.activation_based.op_counter.neuromc.mapping import _Fragment, _map_base_memory

torch.set_num_threads(1)
rows = []
for mode, device, kind in [
    ("dense", "rram", "spikes"), ("dense", "sram", "analog"),
    ("event", "rram", "spikes"), ("event", "sram", "spikes"),
    ("event", "rram", "silent"), ("event", "sram", "analog"),
]:
    net = torch.nn.Conv2d(7, 9, (3, 2), stride=(2, 1), padding=(1, 2), dilation=(1, 2)).eval()
    x = torch.arange(2 * 7 * 7 * 6).reshape(2, 7, 7, 6)
    x = ((x * 29 + 17) % 89 < 4).float()
    if kind == "analog":
        x[0, 0, 0, 0] = 0.1
    if kind == "silent":
        x.zero_()
    config = SpikeSimEnergyConfig(xbar_size=3, device=device, activity_mode=mode)
    r = estimate_spikesim_energy(net, x, config=config)
    s, = r.event_stats_by_stage.values()
    b = r.breakdown_pj
    row = [mode, device, kind, s["dense_pe_cycle_count"],
           s["active_patch_tile_count"], s["active_row_count"], *s["active_row_count_by_tile"],
           s["active_output_tile_site_count"], s["dense_patch_tile_count"], s["dense_row_count"],
           *s["dense_row_count_by_tile"], s["dense_output_tile_site_count"],
           *[b.get(name + "_pj", 0.) for name in ("pe_cycle", "patch_control", "xbar", "neuron")],
           r.energy_total_pj]
    rows.append("\t".join(map(str, row)))

profiler = NeuroMCEnergyProfiler()
dims = dict(B=2, T=3, C=19, K=23, OY=4, OX=7, FY=3, FX=2)


def record(name, f):
    ops = profiler._extra_counts(f)
    bits, energy = _map_base_memory(f, profiler.memory_config)
    extra_bits, extra_energy = profiler._extra_memory_for_fragment(f)
    row = [name, f.mac_count, *[ops[k] for k in ('mux', 'add', 'mul', 'comp', 'sqrt')],
           f.mac_count * _MAC_COST_PJ.get(f.core_type, 0.),
           sum(ops[k] * _EXTRA_OP_COST_PJ[k] for k in ops)]
    for level in ('reg', 'sram'):
        for field in ('rh2l', 'wh2l', 'rl2h', 'wl2h'):
            row.extend([bits[level][field] + extra_bits[level][field],
                        energy[level][field] + extra_energy[level][field]])
    rows.append("\t".join(map(str, row)))


for core in ('fp_soma', 'ann_fe', 'bp_grad', 'ann_be', 'wg', 'ann_we'):
    for reuse in (False, True):
        forward = core in ('fp_soma', 'ann_fe')
        phase = 'forward' if forward else 'backward'
        bits = 1 if core in ('fp_soma', 'wg') else 16
        weights = 19 * 23 * 6
        out = 2 * 3 * 23 * 4 * 7 if forward else 2 * 3 * 19 * 6 * 8
        if core in ('wg', 'ann_we'):
            out = weights
        record(core + str(int(reuse)), _Fragment(
            'step', phase, 'conv', core, 'with_nothing', dims, bits, 16, 16, 0, weights,
            out, profiler._mac_count(dims), t_type=int(reuse and forward)))
for process in ('with_sg', 'with_bn'):
    for phase in ('forward', 'backward'):
        record(process + phase, _Fragment('step', phase, process, '', process,
                                         dims, 16, 16, 16, 0, 0, 0, 0))
for op in ('adam', 'adamw', 'sgd'):
    for momentum, decay, buf in ([(True, True, False), (True, False, True), (False, False, False)]
                                 if op == 'sgd' else [(False, False, False)]):
        f = profiler._make_optimizer_fragment(
            stage='opt', op_name=op, kt=17, fyfxkc=71, optimizer_has_momentum=momentum,
            optimizer_has_weight_decay=decay, optimizer_has_momentum_buffer=buf)
        record(op + str(int(momentum)) + str(int(decay)) + str(int(buf)), f)
path = Path(__file__).resolve().parents[1] / 'tests/fixtures/snn_energy.tsv'
path.write_text('\n'.join(rows) + '\n', encoding='utf8')
