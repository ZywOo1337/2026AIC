import tempfile
import unittest
import zipfile
from pathlib import Path

from trisense.submission import create_submission_zip, validate_prediction_dir


class SubmissionTests(unittest.TestCase):
    def test_valid_submission_and_zip(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            predictions = root / "predictions"
            predictions.mkdir()
            (predictions / "a.txt").write_text("0 0.5 0.5 0.2 0.3 0.9\n", encoding="utf-8")
            (predictions / "b.txt").write_text("", encoding="utf-8")
            self.assertEqual(validate_prediction_dir(predictions, ["a", "b"]), [])
            archive = create_submission_zip(predictions, root / "submission.zip", ["a", "b"])
            with zipfile.ZipFile(archive) as stream:
                self.assertEqual(stream.namelist(), ["a.txt", "b.txt"])

    def test_rejects_missing_and_invalid_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            predictions = Path(temp)
            (predictions / "a.txt").write_text("12 0.5 0.5 0.2 0.3 1.2\n", encoding="utf-8")
            errors = validate_prediction_dir(predictions, ["a", "b"])
            self.assertTrue(any("缺少预测文件" in error for error in errors))
            self.assertTrue(any("非法类别" in error for error in errors))
            self.assertTrue(any("不在 [0,1]" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
