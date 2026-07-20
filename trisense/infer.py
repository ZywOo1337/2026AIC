from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from .constants import MAX_PREDICTIONS_PER_IMAGE, NUM_CLASSES
from .model import load_checkpoint_model
from .submission import create_submission_zip, validate_prediction_dir
from .torch_dataset import TriModalDetectionDataset, detection_collate
from .train import resolve_device


def configure_score_threshold(model, threshold: float) -> None:
    """Apply the CLI threshold before TorchVision discards ROI detections."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("confidence must be in [0, 1]")
    model.roi_heads.score_thresh = float(threshold)


def load_class_thresholds(value: str | None) -> list[float] | None:
    if not value:
        return None
    source = Path(value)
    if source.is_file():
        payload = json.loads(source.read_text(encoding="utf-8"))
        raw = payload.get("selectedClassThresholds", payload)
        if isinstance(raw, dict):
            thresholds = [float(raw[str(index)]) for index in range(NUM_CLASSES)]
        else:
            thresholds = [float(item) for item in raw]
    else:
        thresholds = [float(item.strip()) for item in value.split(",") if item.strip()]
    if len(thresholds) != NUM_CLASSES or any(not 0.0 <= item <= 1.0 for item in thresholds):
        raise ValueError(f"class thresholds must contain {NUM_CLASSES} values in [0, 1]")
    return thresholds


def to_submission_rows(
    output: dict,
    width: int,
    height: int,
    threshold: float,
    class_thresholds: list[float] | None = None,
) -> list[str]:
    boxes = output["boxes"].detach().cpu()
    labels = output["labels"].detach().cpu()
    scores = output["scores"].detach().cpu()
    if class_thresholds is None:
        keep_mask = scores >= threshold
    else:
        threshold_tensor = torch.tensor(class_thresholds, dtype=scores.dtype)
        keep_mask = scores >= threshold_tensor[labels - 1]
    keep = torch.nonzero(keep_mask, as_tuple=False).flatten()
    if keep.numel():
        keep = keep[torch.argsort(scores[keep], descending=True)[:MAX_PREDICTIONS_PER_IMAGE]]
    rows: list[str] = []
    for index in keep.tolist():
        x1, y1, x2, y2 = boxes[index].tolist()
        x1, x2 = sorted((max(0.0, min(x1, width)), max(0.0, min(x2, width))))
        y1, y2 = sorted((max(0.0, min(y1, height)), max(0.0, min(y2, height))))
        box_width = x2 - x1
        box_height = y2 - y1
        if box_width <= 0 or box_height <= 0:
            continue
        class_id = int(labels[index]) - 1
        cx = ((x1 + x2) / 2) / width
        cy = ((y1 + y2) / 2) / height
        norm_width = box_width / width
        norm_height = box_height / height
        confidence = float(scores[index])
        rows.append(
            f"{class_id} {cx:.6f} {cy:.6f} {norm_width:.6f} {norm_height:.6f} {confidence:.6f}"
        )
    return rows


@torch.inference_mode()
def infer(args: argparse.Namespace) -> None:
    device = resolve_device(args.device)
    model, checkpoint = load_checkpoint_model(args.checkpoint, device)
    class_thresholds = load_class_thresholds(args.class_thresholds)
    model_threshold = min(class_thresholds) if class_thresholds else args.confidence
    configure_score_threshold(model, model_threshold)
    model_config = checkpoint.get("config", {})
    input_mode = model_config.get("input_mode", "all")
    dataset = TriModalDetectionDataset(
        args.data,
        require_labels=False,
        input_mode=input_mode,
        infrared_standardization_strength=float(model_config.get("infrared_standardization_strength", 0.0)),
    )
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    expected_ids = [sample.sample_id for sample in dataset.samples]
    inference_dataset = dataset
    skipped_count = 0
    if args.resume:
        pending_indices = [
            index
            for index, sample_id in enumerate(expected_ids)
            if not (output_dir / f"{sample_id}.txt").is_file()
        ]
        skipped_count = len(dataset) - len(pending_indices)
        inference_dataset = Subset(dataset, pending_indices)
        print(f"Resuming inference: keeping {skipped_count} existing predictions, {len(pending_indices)} remaining")
    loader = DataLoader(
        inference_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=detection_collate,
        pin_memory=device.type == "cuda",
    )
    completed_count = skipped_count
    for images, targets, sample_ids in loader:
        predictions = model([image.to(device, non_blocking=True) for image in images])
        for prediction, target, sample_id in zip(predictions, targets, sample_ids, strict=True):
            height, width = map(int, target["orig_size"].tolist())
            rows = to_submission_rows(
                prediction, width, height, args.confidence, class_thresholds=class_thresholds
            )
            (output_dir / f"{sample_id}.txt").write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
            completed_count += 1
        if completed_count % 50 < len(sample_ids) or completed_count == len(expected_ids):
            print(f"Inference progress: {completed_count}/{len(expected_ids)}", flush=True)

    errors = validate_prediction_dir(output_dir, expected_ids)
    if errors:
        raise RuntimeError("推理结果未通过格式门禁：\n" + "\n".join(errors))
    manifest = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpointEpoch": checkpoint.get("epoch"),
        "confidence": args.confidence,
        "classThresholds": class_thresholds,
        "imageCount": len(expected_ids),
        "device": str(device),
        "inputMode": input_mode,
        "resumed": bool(args.resume),
        "reusedPredictionCount": skipped_count,
    }
    (output_dir.parent / "inference_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"已生成 {len(expected_ids)} 个预测 TXT：{output_dir}")
    if args.zip:
        target = create_submission_zip(output_dir, args.zip, expected_ids)
        print(f"提交包：{target.resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="三模态检测批量推理并生成合规提交包")
    parser.add_argument("--data", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="runs/predictions")
    parser.add_argument("--zip", default="runs/submission.zip")
    parser.add_argument("--confidence", type=float, default=0.05)
    parser.add_argument(
        "--class-thresholds",
        help="12 comma-separated thresholds or a threshold-tuning JSON report",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true", help="Reuse prediction TXT files already present in --output")
    return parser.parse_args()


def main() -> None:
    infer(parse_args())


if __name__ == "__main__":
    main()
