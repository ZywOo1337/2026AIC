import csv
import json
import tempfile
import unittest
from pathlib import Path

from trisense.analyze import analyze_dataset, write_report
from trisense.experiments import aggregate_experiments, collect_experiments
from trisense.smoke import _make_tiny_dataset


class DataAnalysisTests(unittest.TestCase):
    def test_tiny_dataset_report_contains_depth_and_box_statistics(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "data"
            _make_tiny_dataset(data)
            report = analyze_dataset(data)
            self.assertEqual(report["sampleCount"], 6)
            self.assertEqual(report["objectCount"], 6)
            self.assertEqual(report["depth"]["metricSampleCount"], 6)
            self.assertEqual(report["annotations"]["boxStatistics"]["scaleCounts"]["small"], 6)
            json_path, markdown_path = write_report(report, root / "report")
            self.assertTrue(json_path.is_file())
            self.assertIn("类别分布", markdown_path.read_text(encoding="utf-8"))


class ExperimentSummaryTests(unittest.TestCase):
    def _make_run(self, root: Path, name: str, mode: str, score: float) -> None:
        run = root / name
        run.mkdir(parents=True)
        config = {
            "input_mode": mode,
            "seed": 42,
            "pretrained": "coco",
            "epochs": 2,
            "learning_rate": 0.0001,
            "weight_decay": 0.0001,
            "min_size": 800,
            "max_size": 1333,
            "trainable_backbone_layers": 3,
        }
        (run / "train_config.json").write_text(json.dumps(config), encoding="utf-8")
        rows = [
            {"epoch": 1, "trainLoss": 2.0, "map50_95": score / 2, "seconds": 10},
            {"epoch": 2, "trainLoss": 1.0, "map50_95": score, "seconds": 11},
        ]
        (run / "metrics.jsonl").write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
        )
        per_class = {str(index): {"ap50_95": score} for index in range(12)}
        (run / "best_metrics.json").write_text(
            json.dumps({"map50_95": score, "perClass": per_class}), encoding="utf-8"
        )
        (run / "runtime.json").write_text(json.dumps({"device": "cuda", "gpu": "test"}), encoding="utf-8")
        (run / "artifacts.json").write_text(
            json.dumps({"bestMap50_95": score, "sha256": "abc"}), encoding="utf-8"
        )

    def test_collect_and_export_experiments(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            runs = root / "runs"
            self._make_run(runs, "rgb", "rgb", 0.2)
            self._make_run(runs, "all", "all", 0.4)
            experiments = collect_experiments(runs)
            self.assertEqual(len(experiments), 2)
            self.assertEqual(max(item["bestMap50_95"] for item in experiments), 0.4)
            json_path, csv_path, markdown_path = aggregate_experiments(runs, root / "summary")
            summary = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["completeCount"], 2)
            self.assertEqual(summary["comparisonWarnings"], [])
            with csv_path.open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 2)
            self.assertIn("ap_person", rows[0])
            self.assertIn("可比性检查", markdown_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
