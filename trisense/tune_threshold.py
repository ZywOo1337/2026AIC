from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .constants import NUM_CLASSES
from .infer import configure_score_threshold
from .metrics import evaluate_map, tensors_to_metric_record
from .model import load_checkpoint_model
from .torch_dataset import TriModalDetectionDataset, detection_collate
from .train import resolve_device


def parse_thresholds(value: str) -> list[float]:
    thresholds = sorted({float(item.strip()) for item in value.split(",") if item.strip()})
    if not thresholds or any(not 0.0 <= threshold <= 1.0 for threshold in thresholds):
        raise ValueError("thresholds must be comma-separated values in [0, 1]")
    return thresholds


@torch.inference_mode()
def tune(args: argparse.Namespace) -> dict:
    thresholds = parse_thresholds(args.thresholds)
    device = resolve_device(args.device)
    model, checkpoint = load_checkpoint_model(args.checkpoint, device)
    configure_score_threshold(model, min(thresholds))
    config = checkpoint.get("config", {})
    dataset = TriModalDetectionDataset(
        args.data,
        Path(args.splits) / "val.txt",
        require_labels=True,
        input_mode=config.get("input_mode", "all"),
        infrared_standardization_strength=float(config.get("infrared_standardization_strength", 0.0)),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=detection_collate,
        pin_memory=device.type == "cuda",
    )
    predictions: list[dict] = []
    targets: list[dict] = []
    for index, (images, batch_targets, sample_ids) in enumerate(loader, 1):
        outputs = model([image.to(device, non_blocking=True) for image in images])
        for sample_id, output, target in zip(sample_ids, outputs, batch_targets, strict=True):
            predictions.append(
                tensors_to_metric_record(sample_id, output["boxes"], output["labels"], output["scores"])
            )
            targets.append(tensors_to_metric_record(sample_id, target["boxes"], target["labels"]))
        if index % 50 == 0 or index == len(loader):
            print(f"threshold tuning: {index}/{len(loader)} batches", flush=True)

    results: list[dict] = []
    for threshold in thresholds:
        filtered: list[dict] = []
        prediction_count = 0
        for prediction in predictions:
            keep = prediction["scores"] >= threshold
            prediction_count += int(np.count_nonzero(keep))
            filtered.append(
                {
                    "image_id": prediction["image_id"],
                    "boxes": prediction["boxes"][keep],
                    "labels": prediction["labels"][keep],
                    "scores": prediction["scores"][keep],
                }
            )
        metric = evaluate_map(filtered, targets, num_classes=NUM_CLASSES)
        results.append(
            {
                "threshold": threshold,
                "predictionCount": prediction_count,
                "map50_95": metric["map50_95"],
                "perClass": metric["perClass"],
            }
        )
        print(f"threshold={threshold:g} predictions={prediction_count} mAP={metric['map50_95']:.6f}")

    selected = max(results, key=lambda item: item["map50_95"])
    selected_class_thresholds: dict[str, float] | None = None
    class_tuned_metric: dict | None = None
    if args.per_class:
        selected_class_thresholds = {}
        for class_id in range(NUM_CLASSES):
            candidates = []
            for result in results:
                class_metric = result["perClass"].get(str(class_id), result["perClass"].get(class_id))
                candidates.append((float(class_metric["ap50_95"]), float(result["threshold"])))
            # Prefer the stricter threshold when AP is exactly tied, reducing low-value boxes.
            _, best_threshold = max(candidates, key=lambda item: (item[0], item[1]))
            selected_class_thresholds[str(class_id)] = best_threshold

        class_filtered: list[dict] = []
        for prediction in predictions:
            thresholds_for_labels = np.asarray(
                [selected_class_thresholds[str(int(label))] for label in prediction["labels"]]
            )
            keep = prediction["scores"] >= thresholds_for_labels
            class_filtered.append(
                {
                    "image_id": prediction["image_id"],
                    "boxes": prediction["boxes"][keep],
                    "labels": prediction["labels"][keep],
                    "scores": prediction["scores"][keep],
                }
            )
        class_tuned_metric = evaluate_map(class_filtered, targets, num_classes=NUM_CLASSES)
        print(
            "per-class thresholds="
            + ",".join(f"{selected_class_thresholds[str(i)]:g}" for i in range(NUM_CLASSES))
            + f" mAP={class_tuned_metric['map50_95']:.6f}"
        )
    report = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "validationImageCount": len(dataset),
        "selectedThreshold": selected["threshold"],
        "selectedMap50_95": selected["map50_95"],
        "selectedClassThresholds": selected_class_thresholds,
        "classTunedMap50_95": class_tuned_metric["map50_95"] if class_tuned_metric else None,
        "classTunedPerClass": class_tuned_metric["perClass"] if class_tuned_metric else None,
        "results": results,
    }
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"selected threshold={selected['threshold']:g}; report={target.resolve()}")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune the single-model detection confidence threshold")
    parser.add_argument("--data", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--splits", default="runs/splits")
    parser.add_argument("--thresholds", default="0.001,0.003,0.005,0.01,0.02,0.05")
    parser.add_argument("--output", default="runs/threshold_sweep.json")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--per-class", action="store_true", help="Tune an independent threshold per class")
    return parser.parse_args()


def main() -> None:
    tune(parse_args())


if __name__ == "__main__":
    main()
