from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from .analyze import analyze_dataset
from .constants import NUM_CLASSES
from .metrics import evaluate_map
from .prepare import prepare_dataset
from .submission import create_submission_zip, validate_prediction_dir


def _make_tiny_dataset(root: Path) -> None:
    for name in ("visible", "infrared", "depth", "labels"):
        (root / name).mkdir(parents=True, exist_ok=True)
    for group_index in range(3):
        for frame_index in range(2):
            sample_id = f"{group_index + 1:06d}_{frame_index:03d}"
            rgb = np.zeros((32, 48, 3), dtype=np.uint8)
            rgb[8:24, 12:36] = [80 + group_index * 20, 120, 160]
            infrared = np.full((32, 48, 3), 70 + frame_index * 20, dtype=np.uint8)
            depth = np.full((32, 48), 2_000 + group_index * 500, dtype=np.uint16)
            Image.fromarray(rgb).save(root / "visible" / f"{sample_id}.png")
            Image.fromarray(infrared).save(root / "infrared" / f"{sample_id}.png")
            Image.fromarray(depth).save(root / "depth" / f"{sample_id}.png")
            (root / "labels" / f"{sample_id}.txt").write_text(
                f"{group_index % NUM_CLASSES} 0.500000 0.500000 0.500000 0.500000\n", encoding="utf-8"
            )


def run_smoke(
    include_model: bool = False,
    include_forward: bool = False,
    include_train_forward: bool = False,
) -> None:
    with tempfile.TemporaryDirectory(prefix="trisense-smoke-") as temp:
        root = Path(temp)
        data_root = root / "data"
        split_root = root / "splits"
        prediction_root = root / "predictions"
        _make_tiny_dataset(data_root)
        data_report = analyze_dataset(data_root)
        assert data_report["sampleCount"] == 6
        assert data_report["depth"]["metricSampleCount"] == 6
        summary = prepare_dataset(data_root, split_root, val_ratio=0.34, seed=42)
        assert summary["sampleCount"] == 6
        train_groups = set(summary["split"]["trainGroups"])
        val_groups = set(summary["split"]["valGroups"])
        assert not train_groups & val_groups

        target = {
            "image_id": "sample",
            "boxes": np.array([[1.0, 1.0, 10.0, 10.0]]),
            "labels": np.array([0]),
            "scores": np.array([1.0]),
        }
        prediction = {**target, "scores": np.array([0.9])}
        metric = evaluate_map([prediction], [target])
        assert abs(metric["map50_95"] - 1.0) < 1e-9

        prediction_root.mkdir()
        expected_ids = []
        for label in sorted((data_root / "labels").glob("*.txt")):
            expected_ids.append(label.stem)
            (prediction_root / label.name).write_text("", encoding="utf-8")
        assert validate_prediction_dir(prediction_root, expected_ids) == []
        archive = create_submission_zip(prediction_root, root / "submission.zip", expected_ids)
        assert archive.is_file()

        if include_model:
            import torch

            from .model import INPUT_CHANNELS, build_model

            model = build_model(pretrained=False, min_size=64, max_size=64)
            assert model.backbone.body.conv1.in_channels == INPUT_CHANNELS
            assert model.roi_heads.box_predictor.cls_score.out_features == NUM_CLASSES + 1
            if include_forward:
                model.eval()
                with torch.inference_mode():
                    output = model([torch.rand((INPUT_CHANNELS, 64, 64))])[0]
                assert {"boxes", "labels", "scores"}.issubset(output)
            if include_train_forward:
                model.train()
                losses = model(
                    [torch.rand((INPUT_CHANNELS, 64, 64))],
                    [
                        {
                            "boxes": torch.tensor([[10.0, 10.0, 40.0, 45.0]], dtype=torch.float32),
                            "labels": torch.tensor([1], dtype=torch.int64),
                        }
                    ],
                )
                assert losses and all(torch.isfinite(loss).item() for loss in losses.values())
        suffix = ""
        if include_model:
            suffix += "、模型构建"
        if include_forward:
            suffix += "、模型前向"
        if include_train_forward:
            suffix += "、训练损失前向"
        print("SMOKE PASS: 数据报告、数据划分、mAP、提交门禁、ZIP" + suffix)


def main() -> None:
    parser = argparse.ArgumentParser(description="在临时数据上验证关键参赛管线")
    parser.add_argument("--model", action="store_true", help="额外构建 TorchVision 模型")
    parser.add_argument("--forward", action="store_true", help="额外执行一次 6 通道模型前向")
    parser.add_argument("--train-forward", action="store_true", help="额外执行一次训练损失前向")
    args = parser.parse_args()
    run_smoke(
        include_model=args.model or args.forward or args.train_forward,
        include_forward=args.forward,
        include_train_forward=args.train_forward,
    )


if __name__ == "__main__":
    main()
