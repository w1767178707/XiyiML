"""Run with python -m unittest discover -s tools -p test_snn_hardware.py."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import snn_hardware as bridge
else:
    import snn_hardware as bridge

try:
    import h5py
    import numpy as np
except ImportError:
    h5py = None


def has_backend():
    return all(importlib.util.find_spec(pkg) is not None for pkg in ("torch", "spikingjelly"))


@unittest.skipIf(h5py is None, "requires h5py and NumPy")
class TestHardware(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = Path(root.name) / "spikes.nir"
        with h5py.File(self.path, "w") as f:
            f["version"] = b"1.0.8"
            g = f.create_group("node")
            g["type"] = b"NIRGraph"
            # Deliberately use unsorted names and storage order.
            g["edges"] = np.asarray([(b"z", b"a"), (b"a", b"out"), (b"in", b"z")])
            nodes = g.create_group("nodes")
            for name, kind in [("in", b"Input"), ("z", b"Linear"), ("a", b"IF"), ("out", b"Output")]:
                nodes.create_group(name)["type"] = kind
            nodes["in/shape"] = [3]
            nodes["out/shape"] = [2]
            nodes["z/weight"] = np.array([[1., 0., -0.5], [0., 1., 0.25]], dtype=np.float32)
            nodes["a/r"] = [1000., 1000.]
            nodes["a/v_reset"] = [0., 0.]
            nodes["a/v_threshold"] = [1., 1.]

    def test_native_and_rejections(self):
        net = bridge.load_nir(self.path, 0.001)
        self.assertEqual([x.name for x in net.layers], ["z", "a"])
        bridge.validate_target(net, "lava")
        with self.assertRaisesRegex(ValueError, "resistance"):
            bridge.load_nir(self.path, 1.)
        with h5py.File(self.path, "a") as f:
            f["node/nodes/a/v_threshold"][0] = 0.25
        with self.assertRaisesRegex(ValueError, "uniform"):
            bridge.load_nir(self.path, 0.001)
        with h5py.File(self.path, "a") as f:
            f["node/edges"][2, 0] = b"z"
        with self.assertRaisesRegex(ValueError, "edge"):
            bridge.load_nir(self.path, 0.001)

    def test_lif_options_and_lava_compatibility(self):
        with h5py.File(self.path, "a") as f:
            cell = f["node/nodes/a"]
            cell["type"][()] = b"LIF"
            cell["r"][...] = 1.
            cell["tau"] = [0.002, 0.002]
            cell["v_leak"] = [0., 0.]
        net = bridge.load_nir(self.path, 0.001)
        self.assertEqual(net.layers[1].options["tau"], 2.)
        self.assertTrue(net.layers[1].options["decay_input"])
        with self.assertRaisesRegex(ValueError, "input decay"):
            bridge.validate_target(net, "lava")
        with h5py.File(self.path, "a") as f:
            f["node/nodes/a/r"][...] = 2.
        net = bridge.load_nir(self.path, 0.001)
        bridge.validate_target(net, "lava")
        with h5py.File(self.path, "a") as f:
            f["node/nodes/z/type"][()] = b"Affine"
            f["node/nodes/z/bias"] = [0.1, 0.]
        with self.assertRaisesRegex(ValueError, "bias"):
            bridge.validate_target(bridge.load_nir(self.path, 0.001), "lava")

    @unittest.skipUnless(has_backend(), "requires SpikingJelly and torch")
    def test_lynxi_host_numerics_multiple_batches(self):
        import torch
        net = bridge.load_nir(self.path, 0.001)
        model = bridge.to_lynxi(net, 3)
        # Input is a flattened time-major [T,B,C]. Check accumulation,
        # threshold equality and hard reset in two independent streams.
        x = torch.tensor([[0.5, 0., 0.], [0., 0.5, 0.], [0.5, 0., 0.],
                          [0., 0.5, 0.], [0.75, 0.75, 1.], [1., 0.5, 0.]])
        with torch.no_grad():
            actual = model(x)
        self.assertEqual(actual.tolist(), [[0., 0.], [0., 0.], [1., 0.],
                                           [0., 1.], [0., 1.], [1., 0.]])

    @unittest.skipUnless(has_backend(), "requires torch and SpikingJelly")
    def test_capture_checks_firing_time_and_layout(self):
        net = bridge.load_nir(self.path, 0.001)
        trace = self.path.with_suffix(".npz")
        x = np.array([[0.5, 0., 0.], [0.5, 0., 0.], [0., 0., 0.]])
        y = np.array([[0, 0], [1, 0], [0, 0]], dtype=np.uint8)

        def check(drive, result):
            np.savez(trace, inputs=drive, outputs=result)
            return bridge.simulate(net, "lynxi", 3, 1, capture=trace)

        self.assertEqual(check(x, y), (3, 2))
        with self.assertRaisesRegex(ValueError, "2 mismatches"):
            check(x, np.roll(y, 1, axis=0))
        with self.assertRaisesRegex(ValueError, "outputs shape"):
            check(x, y.T)
        with self.assertRaisesRegex(ValueError, "nonzero"):
            check(x * 0, y * 0)
        with self.assertRaisesRegex(ValueError, "silent"):
            check(x / 4, y * 0)
        with self.assertRaisesRegex(ValueError, "finite"):
            check(x, np.full_like(y, np.nan, dtype=float))
        with self.assertRaisesRegex(ValueError, "outputs array"):
            np.savez(trace, inputs=x)
            bridge.simulate(net, "lynxi", 3, 1, capture=trace)

    def test_target_shape_and_finiteness(self):
        with h5py.File(self.path, "a") as f:
            f["node/nodes/out/shape"][0] = 3
        with self.assertRaisesRegex(ValueError, "output shape"):
            bridge.load_nir(self.path, 0.001)
        with h5py.File(self.path, "a") as f:
            f["node/nodes/z/weight"][0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            bridge.load_nir(self.path, 0.001)

    def test_lava_threshold_must_survive_quantization(self):
        net = bridge.load_nir(self.path, 0.001)
        net.layers[1].options["v_threshold"] = 1 / 128
        with self.assertRaisesRegex(ValueError, "threshold"):
            bridge.validate_target(net, "lava", scale=64)
        bridge.validate_target(net, "lava", scale=128)

    @unittest.skipUnless(has_backend() and importlib.util.find_spec("lava"), "requires Lava-DL")
    def test_real_lava_export_and_nonzero_drive(self):
        import torch
        net = bridge.load_nir(self.path, 0.001)
        output = self.path.with_suffix(".net")
        bridge.export(net, "lava", output, steps=4, batch=1, scale=64)
        with h5py.File(output) as f:
            dense = f["layer/0"]
            self.assertEqual(dense["inFeatures"][()], 3)
            self.assertEqual(dense["outFeatures"][()], 2)
            self.assertEqual(dense["neuron/vThMant"][()], 64)
            self.assertEqual(dense["neuron/type"][()], b"CUBA")
            self.assertEqual(dense["neuron/iDecay"][()], 4096)
            self.assertEqual(dense["neuron/vDecay"][()], 0)
            np.testing.assert_allclose(dense["weight"][:], [[64, 0, -32], [0, 64, 16]])
        with torch.no_grad():
            model = torch.nn.Sequential(*bridge.to_lava(net, 64)).eval()
            drive = torch.tensor([
                [[0.75, 0.625, 0., 1.25], [0., 0., 1.25, 0.], [0., 0., 0., 0.]],
                [[0.5, 0.5, 0., 1.], [0., 0., 1., 0.], [0., 0., 0., 0.]],
            ])
            # The second stream hits the threshold exactly. Slayer adds
            # threshold_eps to model strict crossing, so it must not fire yet.
            expected = [[[0., 1., 0., 1.], [0., 0., 1., 0.]],
                        [[0., 0., 0., 1.], [0., 0., 0., 0.]]]
            self.assertEqual(model(drive).tolist(), expected)
            trace = self.path.with_suffix(".npz")
            np.savez(trace, inputs=drive.numpy(), outputs=expected)
            self.assertEqual(bridge.simulate(net, "lava", 4, 2, capture=trace), (2, 2, 4))
            with self.assertRaisesRegex(ValueError, "mismatches"):
                bridge.simulate(net, "lava", 4, 2, threshold_mode="inclusive", capture=trace)
            restored = bridge.reload_lava(output)
            spikes = torch.cat([restored(drive[..., :1]), restored(drive[..., 1:])], dim=-1)
            self.assertEqual(spikes.tolist(), expected)
            inclusive = [expected[0], [[0., 1., 0., 1.], [0., 0., 1., 0.]]]
            model = torch.nn.Sequential(*bridge.to_lava(net, threshold_mode="inclusive")).eval()
            self.assertEqual(model(drive).tolist(), inclusive)
            restored = bridge.reload_lava(output, threshold_mode="inclusive")
            spikes = torch.cat([restored(drive[..., :2]), restored(drive[..., 2:])], dim=-1)
            self.assertEqual(spikes.tolist(), inclusive)
            # Preserve one state tick on either side of equality. Lowering
            # vThMant by one weight tick would fire all three of these streams.
            near = torch.zeros(3, 3, 1)
            near[:, 0, 0] = 1. + torch.tensor([-1., 0., 1.]) / 4096.
            for mode, at in [("slayer", 0.), ("inclusive", 1.)]:
                restored = bridge.reload_lava(output, threshold_mode=mode)
                self.assertEqual(restored(near)[:, 0, 0].tolist(), [0., at, 1.])

    @unittest.skipUnless(has_backend() and importlib.util.find_spec("lava"), "requires Lava-DL")
    def test_lava_conv_flatten_lif_roundtrip(self):
        import torch
        cell = bridge.load_nir(self.path, 0.001).layers[1]
        conv = dict(weight=np.ones((1, 1, 1, 1), dtype=np.float32), bias=None, kernel_size=(1, 1))
        dense = dict(weight=np.full((1, 4), 0.25, dtype=np.float32), bias=None)
        net = bridge.Network((1, 2, 2), (1,), [
            bridge.Layer("conv", "Conv2d", conv), cell,
            bridge.Layer("flatten", "Flatten", {}),
            bridge.Layer("dense", "Linear", dense),
            bridge.Layer("lif", "LIF", dict(cell.options, tau=2., decay_input=False)),
        ])
        output = self.path.with_suffix(".net")
        bridge.export(net, "lava", output, steps=4, batch=1, scale=64)
        drive = torch.tensor([0.75, 0.75, 0., 1.25]).repeat(1, 1, 2, 2, 1)
        with torch.no_grad():
            model = torch.nn.Sequential(*bridge.to_lava(net)).eval()
            spikes = model(drive)
            self.assertEqual(spikes.tolist(), [[[0., 0., 0., 1.]]])
            self.assertTrue(torch.equal(bridge.reload_lava(output)(drive), spikes))
            aligned = bridge.reload_lava(output, threshold_mode="inclusive")
            self.assertEqual(aligned(drive).tolist(), [[[0., 1., 0., 1.]]])

    def test_missing_lava_sdk_is_actionable(self):
        net = bridge.load_nir(self.path, 0.001)
        with patch.object(bridge.importlib, "import_module", side_effect=ModuleNotFoundError("not installed")):
            with self.assertRaisesRegex(RuntimeError, "lava.lib.dl.slayer"):
                bridge.to_lava(net)

    @unittest.skipUnless(has_backend(), "requires SpikingJelly and torch")
    def test_conv_pool_flatten_and_lif(self):
        import torch
        with h5py.File(self.path, "w") as f:
            f["version"] = b"1.0.8"
            graph = f.create_group("node")
            graph["type"] = b"NIRGraph"
            nodes = graph.create_group("nodes")
            kinds = ["Input", "Conv2d", "IF", "AvgPool2d", "Flatten", "Linear", "LIF", "Output"]
            graph["edges"] = np.asarray(list(zip(kinds, kinds[1:])), dtype="S")
            for key in kinds:
                nodes.create_group(key)["type"] = key.encode()
            nodes["Input/shape"] = [1, 2, 2]
            nodes["Conv2d/weight"] = np.ones((1, 1, 1, 1))
            nodes["Conv2d/bias"] = [0.]
            nodes["Conv2d/dilation"] = [1, 1]
            nodes["Conv2d/groups"] = 1
            nodes["Conv2d/input_shape"] = [2, 2]
            nodes["Conv2d/stride"] = [1, 1]
            nodes["Conv2d/padding"] = [0, 0]
            nodes["AvgPool2d/kernel_size"] = [2, 2]
            nodes["AvgPool2d/stride"] = [2, 2]
            nodes["AvgPool2d/padding"] = [0, 0]
            nodes["Flatten/input_type"] = [1, 1, 1]
            nodes["Flatten/start_dim"] = 0
            nodes["Flatten/end_dim"] = -1
            nodes["Linear/weight"] = [[1.]]
            for name, shape, r in (("IF", (1, 2, 2), 1000.), ("LIF", (1,), 2.)):
                nodes[name]["r"] = np.full(shape, r)
                nodes[name]["v_reset"] = np.zeros(shape)
                nodes[name]["v_threshold"] = np.ones(shape)
            nodes["LIF/v_leak"] = [0.]
            nodes["LIF/tau"] = [0.002]
            nodes["Output/shape"] = [1]
        net = bridge.load_nir(self.path, 0.001)
        with self.assertRaisesRegex(ValueError, "bias-free"):
            bridge.validate_target(net, "lava")
        with torch.no_grad():
            y = bridge.to_lynxi(net, 3)(torch.full((3, 1, 2, 2), 0.5))
        self.assertEqual(y.tolist(), [[0.], [1.], [0.]])


if __name__ == "__main__":
    unittest.main()
