import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from trisense.dataset_io import group_id, load_yolo_labels
from trisense.prepare import prepare_dataset
from trisense.smoke import _make_tiny_dataset


class PrepareTests(unittest.TestCase):
    def test_group_id_ignores_official_rename_prefixes(self):
        self.assertEqual(group_id("000003_023_00000089"), "000003")
        self.assertEqual(group_id("hehe_100_000001_049_00000001"), "000001")
        self.assertEqual(group_id("shuming_1001_00000447"), "000004")

    def test_small_normalized_border_overflow_is_clipped(self):
        with tempfile.TemporaryDirectory() as temp:
            label = Path(temp) / "border.txt"
            label.write_text("0 1.006 0.5 0.06 0.2\n", encoding="utf-8")
            boxes = load_yolo_labels(label, width=100, height=50)
            self.assertEqual(len(boxes), 1)
            self.assertEqual(boxes[0]["x2"], 100.0)
            self.assertGreater(boxes[0]["x1"], 0.0)

    def test_large_normalized_border_overflow_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            label = Path(temp) / "invalid.txt"
            label.write_text("0 1.02 0.5 0.06 0.2\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "超出允许范围"):
                load_yolo_labels(label, width=100, height=50)

    def test_group_split_has_no_leakage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "data"
            _make_tiny_dataset(data)
            summary = prepare_dataset(data, root / "splits", val_ratio=0.34, seed=42)
            self.assertEqual(summary["sampleCount"], 6)
            self.assertFalse(set(summary["split"]["trainGroups"]) & set(summary["split"]["valGroups"]))
            self.assertEqual(summary["split"]["trainCount"] + summary["split"]["valCount"], 6)

    def test_torch_dataset_has_six_channels(self):
        try:
            from trisense.torch_dataset import TriModalDetectionDataset
        except ImportError as error:
            self.skipTest(str(error))
        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp) / "data"
            _make_tiny_dataset(data)
            dataset = TriModalDetectionDataset(data)
            image, target, sample_id = dataset[0]
            self.assertEqual(tuple(image.shape), (6, 32, 48))
            self.assertEqual(target["boxes"].shape, (1, 4))
            self.assertEqual(int(target["labels"][0]), 1)
            self.assertTrue(sample_id)

    def test_input_modes_zero_disabled_modalities(self):
        try:
            import torch

            from trisense.torch_dataset import TriModalDetectionDataset
        except ImportError as error:
            self.skipTest(str(error))
        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp) / "data"
            _make_tiny_dataset(data)
            rgb, _, _ = TriModalDetectionDataset(data, input_mode="rgb")[0]
            rgb_ir, _, _ = TriModalDetectionDataset(data, input_mode="rgb_ir")[0]
            rgb_depth, _, _ = TriModalDetectionDataset(data, input_mode="rgb_depth")[0]
            all_modalities, _, _ = TriModalDetectionDataset(data, input_mode="all")[0]
            self.assertEqual(torch.count_nonzero(rgb[3:]).item(), 0)
            self.assertGreater(torch.count_nonzero(rgb_ir[3]).item(), 0)
            self.assertEqual(torch.count_nonzero(rgb_ir[4:]).item(), 0)
            self.assertEqual(torch.count_nonzero(rgb_depth[3]).item(), 0)
            self.assertGreater(torch.count_nonzero(rgb_depth[4:]).item(), 0)
            self.assertGreater(torch.count_nonzero(all_modalities[3:]).item(), 0)

    def test_random_crop_is_shared_by_all_channels_and_boxes(self):
        try:
            from trisense.torch_dataset import TriModalDetectionDataset
        except ImportError as error:
            self.skipTest(str(error))
        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp) / "data"
            _make_tiny_dataset(data)
            dataset = TriModalDetectionDataset(data, random_crop_probability=1.0, min_crop_scale=0.5)
            with (
                patch("trisense.torch_dataset.random.random", return_value=0.0),
                patch("trisense.torch_dataset.random.uniform", return_value=0.5),
                patch("trisense.torch_dataset.random.randint", return_value=0),
            ):
                image, target, _ = dataset[0]
            self.assertEqual(tuple(image.shape), (6, 16, 24))
            self.assertEqual(tuple(target["orig_size"].tolist()), (16, 24))
            self.assertTrue((target["boxes"][:, 0::2] <= 24).all())
            self.assertTrue((target["boxes"][:, 1::2] <= 16).all())

    def test_modality_dropout_removes_one_auxiliary_sensor(self):
        try:
            import torch

            from trisense.torch_dataset import TriModalDetectionDataset
        except ImportError as error:
            self.skipTest(str(error))
        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp) / "data"
            _make_tiny_dataset(data)
            dataset = TriModalDetectionDataset(data, modality_dropout_probability=1.0)
            with (
                patch("trisense.torch_dataset.random.random", return_value=0.0),
                patch("trisense.torch_dataset.random.choice", return_value="infrared"),
            ):
                image, _, _ = dataset[0]
            self.assertEqual(torch.count_nonzero(image[3]).item(), 0)
            self.assertGreater(torch.count_nonzero(image[4:]).item(), 0)

    def test_infrared_standardization_is_finite_and_deterministic(self):
        try:
            import torch

            from trisense.torch_dataset import TriModalDetectionDataset
        except ImportError as error:
            self.skipTest(str(error))
        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp) / "data"
            _make_tiny_dataset(data)
            image, _, _ = TriModalDetectionDataset(
                data, infrared_standardization_strength=1.0
            )[0]
            self.assertTrue(torch.isfinite(image).all())
            self.assertAlmostEqual(float(image[3].mean()), 0.5, places=5)


if __name__ == "__main__":
    unittest.main()
