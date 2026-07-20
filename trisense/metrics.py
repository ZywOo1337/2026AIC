from __future__ import annotations

from typing import Iterable

import numpy as np

from .constants import CLASS_NAMES, NUM_CLASSES

IOU_THRESHOLDS = np.arange(0.50, 0.96, 0.05)
RECALL_POINTS = np.linspace(0.0, 1.0, 101)


def box_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    if boxes.size == 0:
        return np.zeros((0,), dtype=np.float64)
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    intersection = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    box_area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    boxes_area = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    union = box_area + boxes_area - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def _class_ap(
    predictions: list[dict], targets: list[dict], class_id: int, iou_threshold: float
) -> float | None:
    ground_truth: dict[str, np.ndarray] = {}
    total_gt = 0
    for target in targets:
        mask = target["labels"] == class_id
        boxes = target["boxes"][mask]
        ground_truth[target["image_id"]] = boxes
        total_gt += len(boxes)
    if total_gt == 0:
        return None

    class_predictions: list[tuple[float, str, np.ndarray]] = []
    for prediction in predictions:
        mask = prediction["labels"] == class_id
        for score, box in zip(prediction["scores"][mask], prediction["boxes"][mask], strict=True):
            class_predictions.append((float(score), prediction["image_id"], box))
    class_predictions.sort(key=lambda item: item[0], reverse=True)

    matched = {image_id: np.zeros(len(boxes), dtype=bool) for image_id, boxes in ground_truth.items()}
    true_positive = np.zeros(len(class_predictions), dtype=np.float64)
    false_positive = np.zeros(len(class_predictions), dtype=np.float64)
    for index, (_, image_id, box) in enumerate(class_predictions):
        gt_boxes = ground_truth.get(image_id, np.empty((0, 4), dtype=np.float64))
        ious = box_iou(box, gt_boxes)
        if ious.size:
            best = int(np.argmax(ious))
            if ious[best] >= iou_threshold and not matched[image_id][best]:
                true_positive[index] = 1.0
                matched[image_id][best] = True
                continue
        false_positive[index] = 1.0

    cumulative_tp = np.cumsum(true_positive)
    cumulative_fp = np.cumsum(false_positive)
    recall = cumulative_tp / total_gt
    precision = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1e-12)
    interpolated = [precision[recall >= point].max() if np.any(recall >= point) else 0.0 for point in RECALL_POINTS]
    return float(np.mean(interpolated))


def evaluate_map(
    predictions: Iterable[dict], targets: Iterable[dict], num_classes: int = NUM_CLASSES
) -> dict:
    predictions = list(predictions)
    targets = list(targets)
    per_class: dict[str, dict] = {}
    valid_values: list[float] = []
    for class_id in range(num_classes):
        aps: list[float] = []
        for threshold in IOU_THRESHOLDS:
            ap = _class_ap(predictions, targets, class_id, float(threshold))
            if ap is not None:
                aps.append(ap)
        if aps:
            value = float(np.mean(aps))
            valid_values.append(value)
            per_class[str(class_id)] = {
                "name": CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else str(class_id),
                "ap50_95": value,
                "ap50": aps[0],
            }
        else:
            per_class[str(class_id)] = {
                "name": CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else str(class_id),
                "ap50_95": None,
                "ap50": None,
            }
    return {
        "map50_95": float(np.mean(valid_values)) if valid_values else 0.0,
        "evaluatedClasses": len(valid_values),
        "iouThresholds": [round(float(value), 2) for value in IOU_THRESHOLDS],
        "perClass": per_class,
    }


def tensors_to_metric_record(image_id: str, boxes, labels, scores=None) -> dict:
    record = {
        "image_id": image_id,
        "boxes": boxes.detach().cpu().numpy().astype(np.float64),
        "labels": labels.detach().cpu().numpy().astype(np.int64) - 1,
    }
    if scores is not None:
        record["scores"] = scores.detach().cpu().numpy().astype(np.float64)
    else:
        record["scores"] = np.ones(len(record["labels"]), dtype=np.float64)
    return record
