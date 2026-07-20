import tempfile
import unittest
from pathlib import Path

from trisense.train import (
    class_aware_sample_weights,
    ensure_output_available,
    load_json_config,
    parse_class_sample_boosts,
)


class ConfigTests(unittest.TestCase):
    def test_class_aware_weights_are_bounded_and_favor_rare_classes(self):
        weights = class_aware_sample_weights(
            [{0}, {0}, {0, 1}, {2}], power=0.5, max_weight=1.5
        )
        self.assertEqual(weights[0], 1.0)
        self.assertGreater(weights[2], weights[0])
        self.assertEqual(weights[3], 1.5)

    def test_targeted_class_boost_increases_weak_class_sampling(self):
        sample_classes = [{0}, {0}, {8}, {11}]
        baseline = class_aware_sample_weights(sample_classes, power=0.0, max_weight=3.0)
        boosted = class_aware_sample_weights(
            sample_classes,
            power=0.0,
            max_weight=3.0,
            class_boosts=parse_class_sample_boosts("8:1.35,11:1.1"),
        )
        self.assertEqual(baseline, [1.0, 1.0, 1.0, 1.0])
        self.assertEqual(boosted, [1.0, 1.0, 1.35, 1.1])

    def test_ablation_config_inherits_baseline(self):
        config_root = Path(__file__).resolve().parents[1] / "configs"
        values = load_json_config(config_root / "ablation_rgb.json")
        self.assertEqual(values["input_mode"], "rgb")
        self.assertEqual(values["pretrained"], "coco")
        self.assertEqual(values["epochs"], 60)
        self.assertEqual(values["modality_dropout_probability"], 0.0)

    def test_config_cycle_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "a.json").write_text('{"extends":"b.json"}', encoding="utf-8")
            (root / "b.json").write_text('{"extends":"a.json"}', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_json_config(root / "a.json")

    def test_existing_training_output_requires_explicit_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            (output / "metrics.jsonl").write_text("{}\n", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                ensure_output_available(output, resume=None)
            ensure_output_available(output, resume="last.pt")


if __name__ == "__main__":
    unittest.main()
