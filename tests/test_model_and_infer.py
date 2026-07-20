import unittest


class ModelTests(unittest.TestCase):
    def test_model_uses_six_input_channels_and_thirteen_outputs(self):
        try:
            from trisense.constants import NUM_CLASSES
            from trisense.model import INPUT_CHANNELS, build_model
        except ImportError as error:
            self.skipTest(str(error))
        model = build_model(pretrained=False, min_size=64, max_size=64)
        self.assertEqual(model.backbone.body.conv1.in_channels, INPUT_CHANNELS)
        self.assertEqual(model.roi_heads.box_predictor.cls_score.out_features, NUM_CLASSES + 1)

    def test_small_anchor_configuration_starts_at_sixteen_pixels(self):
        try:
            from trisense.model import build_model
        except ImportError as error:
            self.skipTest(str(error))
        model = build_model(pretrained=False, min_size=64, max_size=64, small_anchors=True)
        self.assertEqual(model.rpn.anchor_generator.sizes[0], (16,))
        self.assertEqual(model.rpn.anchor_generator.sizes[-1], (256,))

    def test_checkpoint_warm_start_freezes_early_backbone_stages(self):
        try:
            from trisense.model import build_model
        except ImportError as error:
            self.skipTest(str(error))
        model = build_model(pretrained=False, min_size=64, max_size=64, trainable_backbone_layers=3)
        self.assertFalse(next(model.backbone.body.layer1.parameters()).requires_grad)
        self.assertTrue(next(model.backbone.body.layer2.parameters()).requires_grad)
        self.assertTrue(next(model.backbone.body.conv1.parameters()).requires_grad)

    def test_modality_attention_is_identity_initialized_and_v2_compatible(self):
        try:
            import torch

            from trisense.model import build_model
            from trisense.train import load_init_model_state
        except ImportError as error:
            self.skipTest(str(error))
        baseline = build_model(pretrained=False, min_size=64, max_size=64)
        gated = build_model(pretrained=False, min_size=64, max_size=64, modality_attention=True)
        missing = load_init_model_state(gated, baseline.state_dict(), allow_modality_attention=True)
        self.assertTrue(missing)
        image = torch.randn(1, 6, 32, 32)
        gates = gated.backbone.body.conv1.modality_gates(image)
        self.assertTrue(torch.allclose(gates, torch.ones_like(gates)))
        with torch.inference_mode():
            expected = baseline.backbone.body.conv1(image)
            actual = gated.backbone.body.conv1(image)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6, rtol=1e-5))

    def test_submission_row_conversion(self):
        try:
            import torch

            from trisense.infer import to_submission_rows
        except ImportError as error:
            self.skipTest(str(error))
        output = {
            "boxes": torch.tensor([[10.0, 20.0, 30.0, 60.0]]),
            "labels": torch.tensor([7]),
            "scores": torch.tensor([0.75]),
        }
        rows = to_submission_rows(output, width=100, height=100, threshold=0.05)
        self.assertEqual(rows, ["6 0.200000 0.400000 0.200000 0.400000 0.750000"])

    def test_submission_row_conversion_supports_class_thresholds(self):
        try:
            import torch

            from trisense.infer import to_submission_rows
        except ImportError as error:
            self.skipTest(str(error))
        output = {
            "boxes": torch.tensor([[0.0, 0.0, 20.0, 20.0], [20.0, 20.0, 40.0, 40.0]]),
            "labels": torch.tensor([1, 7]),
            "scores": torch.tensor([0.02, 0.02]),
        }
        thresholds = [0.01] * 12
        thresholds[6] = 0.05
        rows = to_submission_rows(
            output, width=100, height=100, threshold=0.001, class_thresholds=thresholds
        )
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0].startswith("0 "))

    def test_inference_threshold_is_applied_inside_roi_heads(self):
        try:
            from trisense.infer import configure_score_threshold
            from trisense.model import build_model
        except ImportError as error:
            self.skipTest(str(error))
        model = build_model(pretrained=False, min_size=64, max_size=64)
        configure_score_threshold(model, 0.001)
        self.assertEqual(model.roi_heads.score_thresh, 0.001)
        with self.assertRaises(ValueError):
            configure_score_threshold(model, -0.1)


if __name__ == "__main__":
    unittest.main()
