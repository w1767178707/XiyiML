"""Format, split and safety checks for the optional Bullying10K importer."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None
else:
    if __package__:
        from . import prepare_bullying10k as importer
    else:
        import prepare_bullying10k as importer


@unittest.skipIf(np is None, "requires NumPy")
class TestBullying10k(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "source"
        self.output = Path(tmp.name) / "split"
        self.folder = self.source / "kicking" / "take"
        self.folder.mkdir(parents=True)

    def test_unsorted_split_across_categories_and_manifest_replay(self):
        other = self.source / "handshake"
        other.mkdir()
        for folder, count in [(self.folder, 2), (other, 5)]:
            for i in range(count):
                np.save(folder / f"{i}.npy", np.array([[[i, 345, 259, 1, 9]]]))
        with patch.object(importer.os, "listdir", return_value=["kicking", "meta.json", "handshake"]):
            self.assertEqual(importer.prepare(self.source, self.output), 7)
        order = self.output / "order.json"
        names = json.loads(order.read_text())
        self.assertTrue(names[0].startswith("kicking/"))
        self.assertTrue(names[5].startswith("handshake/"))
        self.assertEqual(len(list((self.output / "train").glob("*/*.npz"))), 5)
        for root in [self.output, self.output.with_name("copy")]:
            if root != self.output:
                with patch.object(importer.os, "listdir", return_value=["handshake", "kicking"]):
                    importer.prepare(self.source, root, order=order)
            for label, idx in [(9, 0), (0, 5)]:
                with np.load(root / f"test/{label}/{Path(names[idx]).stem}.npz") as data:
                    self.assertEqual([data[key].item() for key in "txyp"],
                                     [int(Path(names[idx]).stem), 345, 259, 1])
        order.write_text(json.dumps([names[0]] * len(names)))
        with self.assertRaisesRegex(ValueError, "manifest"):
            importer.prepare(self.source, self.output.with_name("bad"), order=order)

    def test_ragged_packet_object_arrays_require_opt_in(self):
        data = np.empty(3, dtype=object)
        data[:] = [[(1, 3, 5, 1, 77), (1, 7, 4, 0)], [], [(2, 3, 4, 1)]]
        np.save(self.folder / "packets.npy", data)
        with self.assertRaisesRegex(ValueError, "trusted-pickle"):
            importer.prepare(self.source, self.output)
        self.assertFalse(self.output.exists())
        importer.prepare(self.source, self.output, trusted_pickle=True)
        with np.load(self.output / "test/9/packets.npz", allow_pickle=False) as result:
            self.assertEqual([result[k].tolist() for k in "txyp"],
                             [[1, 1, 2], [3, 7, 3], [5, 4, 4], [1, 0, 1]])
        self.assertTrue((self.folder / "packets.npy").is_file())

    def test_bad_coordinates_timestamps_and_duplicate_stems_do_not_publish(self):
        for values in [[[1., 346., 0., 1.]], [[3, 0, 0, 0], [2, 0, 0, 0]], [[1, 0, 0, 0.5]]]:
            np.save(self.folder / "a.npy", np.array(values))
            with self.assertRaises(ValueError):
                importer.prepare(self.source, self.output)
            self.assertFalse(self.output.exists())
        for folder in [self.folder, self.folder.parent, self.folder / "nested"]:
            folder.mkdir(exist_ok=True)
            np.save(folder / "a.npy", np.array([[1, 0, 0, 1]]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            importer.prepare(self.source, self.output)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
