import unittest

import numpy as np

from trisense.metrics import box_iou, evaluate_map


class MetricsTests(unittest.TestCase):
    def test_box_iou(self):
        result = box_iou(np.array([0.0, 0.0, 10.0, 10.0]), np.array([[0.0, 0.0, 10.0, 10.0], [10.0, 10.0, 20.0, 20.0]]))
        np.testing.assert_allclose(result, [1.0, 0.0])

    def test_perfect_prediction_has_map_one(self):
        target = {
            "image_id": "a",
            "boxes": np.array([[1.0, 1.0, 10.0, 10.0]]),
            "labels": np.array([0]),
            "scores": np.array([1.0]),
        }
        prediction = {**target, "scores": np.array([0.9])}
        result = evaluate_map([prediction], [target])
        self.assertAlmostEqual(result["map50_95"], 1.0)
        self.assertEqual(result["evaluatedClasses"], 1)

    def test_wrong_location_has_map_zero(self):
        target = {
            "image_id": "a",
            "boxes": np.array([[1.0, 1.0, 10.0, 10.0]]),
            "labels": np.array([0]),
            "scores": np.array([1.0]),
        }
        prediction = {
            "image_id": "a",
            "boxes": np.array([[20.0, 20.0, 30.0, 30.0]]),
            "labels": np.array([0]),
            "scores": np.array([0.9]),
        }
        self.assertAlmostEqual(evaluate_map([prediction], [target])["map50_95"], 0.0)

    def test_high_confidence_false_positive_reduces_ap(self):
        target = {
            "image_id": "a",
            "boxes": np.array([[1.0, 1.0, 10.0, 10.0]]),
            "labels": np.array([0]),
            "scores": np.array([1.0]),
        }
        prediction = {
            "image_id": "a",
            "boxes": np.array([[20.0, 20.0, 30.0, 30.0], [1.0, 1.0, 10.0, 10.0]]),
            "labels": np.array([0, 0]),
            "scores": np.array([0.99, 0.90]),
        }
        result = evaluate_map([prediction], [target])
        self.assertAlmostEqual(result["map50_95"], 0.5)

    def test_classes_without_ground_truth_are_reported_but_excluded(self):
        target = {
            "image_id": "a",
            "boxes": np.array([[1.0, 1.0, 10.0, 10.0]]),
            "labels": np.array([2]),
            "scores": np.array([1.0]),
        }
        result = evaluate_map([target], [target])
        self.assertEqual(result["evaluatedClasses"], 1)
        self.assertIsNone(result["perClass"]["0"]["ap50_95"])
        self.assertAlmostEqual(result["perClass"]["2"]["ap50_95"], 1.0)


if __name__ == "__main__":
    unittest.main()
