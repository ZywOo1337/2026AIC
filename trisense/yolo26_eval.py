from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import batched_nms
from ultralytics import YOLO
from ultralytics.utils.patches import imread

from .metrics import evaluate_map


def target_record(image_id: str, label_path: Path, width: int, height: int) -> dict:
    boxes: list[list[float]] = []
    labels: list[int] = []
    for line in label_path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        class_id, center_x, center_y, box_w, box_h = map(float, line.split()[:5])
        center_x *= width
        center_y *= height
        box_w *= width
        box_h *= height
        boxes.append(
            [
                center_x - box_w / 2,
                center_y - box_h / 2,
                center_x + box_w / 2,
                center_y + box_h / 2,
            ]
        )
        labels.append(int(class_id))
    return {
        "image_id": image_id,
        "boxes": np.asarray(boxes, dtype=np.float64).reshape(-1, 4),
        "labels": np.asarray(labels, dtype=np.int64),
        "scores": np.ones(len(labels), dtype=np.float64),
    }


def prediction_record(image_id: str, boxes: torch.Tensor, labels: torch.Tensor, scores: torch.Tensor) -> dict:
    return {
        "image_id": image_id,
        "boxes": boxes.detach().cpu().numpy().astype(np.float64),
        "labels": labels.detach().cpu().numpy().astype(np.int64),
        "scores": scores.detach().cpu().numpy().astype(np.float64),
    }


def result_tensors(result) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if result.boxes is None:
        return (
            torch.empty((0, 4)),
            torch.empty((0,), dtype=torch.long),
            torch.empty((0,)),
        )
    return result.boxes.xyxy, result.boxes.cls.long(), result.boxes.conf


def horizontal_tiles(image: np.ndarray, overlap: float) -> list[tuple[np.ndarray, int, int, float, float]]:
    height, width = image.shape[:2]
    tile_width = min(width, round(width * (0.5 + overlap / 2)))
    split = width / 2
    return [
        (image[:, :tile_width], 0, 0, 0.0, split),
        (image[:, width - tile_width :], width - tile_width, 0, split, float(width)),
    ]


def merge_candidates(
    candidates: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    iou: float,
    max_det: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    boxes = torch.cat([item[0] for item in candidates])
    labels = torch.cat([item[1] for item in candidates])
    scores = torch.cat([item[2] for item in candidates])
    if len(boxes) == 0:
        return boxes, labels, scores
    keep = batched_nms(boxes.float(), scores.float(), labels, iou)[:max_det]
    return boxes[keep], labels[keep], scores[keep]


@torch.inference_mode()
def evaluate(args: argparse.Namespace) -> dict:
    model = YOLO(str(Path(args.model).resolve()))
    images = sorted(Path(args.images).resolve().glob("*.tif*"))
    if not images:
        raise FileNotFoundError(f"no TIFF images under {args.images}")
    labels_dir = Path(args.labels).resolve()
    full_predictions: list[dict] = []
    tiled_predictions: list[dict] = []
    targets: list[dict] = []
    tiled_image_count = 0
    started = time.perf_counter()

    for index, image_path in enumerate(images, 1):
        image = imread(str(image_path))
        if image is None or image.ndim != 3 or image.shape[2] != 6:
            raise ValueError(f"invalid six-channel TIFF: {image_path}")
        height, width = image.shape[:2]
        tiles = horizontal_tiles(image, args.tile_overlap) if width >= args.tile_min_width else []
        sources = [image, *(tile[0] for tile in tiles)]
        results = model.predict(
            source=sources,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.crop_nms_iou,
            max_det=args.max_det,
            device=args.device,
            verbose=False,
        )

        full_boxes, full_labels, full_scores = result_tensors(results[0])
        full_predictions.append(
            prediction_record(image_path.stem, full_boxes, full_labels, full_scores)
        )
        candidates = [(full_boxes, full_labels, full_scores)]
        for result, (_, offset_x, offset_y, core_left, core_right) in zip(results[1:], tiles, strict=True):
            boxes, class_ids, scores = result_tensors(result)
            if len(boxes):
                boxes = boxes.clone()
                boxes[:, [0, 2]] += offset_x
                boxes[:, [1, 3]] += offset_y
                centers_x = (boxes[:, 0] + boxes[:, 2]) / 2
                owned = (centers_x >= core_left) & (centers_x <= core_right)
                candidates.append((boxes[owned], class_ids[owned], scores[owned]))
        if tiles:
            tiled_image_count += 1
        merged = merge_candidates(candidates, args.merge_nms_iou, args.max_det)
        tiled_predictions.append(prediction_record(image_path.stem, *merged))
        targets.append(target_record(image_path.stem, labels_dir / f"{image_path.stem}.txt", width, height))
        if index % 25 == 0 or index == len(images):
            print(f"evaluated {index}/{len(images)}", flush=True)

    report = {
        "model": str(Path(args.model).resolve()),
        "images": len(images),
        "tiledImages": tiled_image_count,
        "imgsz": args.imgsz,
        "confidenceFloor": args.conf,
        "cropNmsIou": args.crop_nms_iou,
        "mergeNmsIou": args.merge_nms_iou,
        "tileOverlap": args.tile_overlap,
        "maxDet": args.max_det,
        "seconds": round(time.perf_counter() - started, 3),
        "full": evaluate_map(full_predictions, targets),
        "fullPlusTiles": evaluate_map(tiled_predictions, targets),
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate full-frame and single-model tiled YOLO26 inference")
    parser.add_argument("--model", required=True)
    parser.add_argument("--images", default="runs/yolo26_multispectral/images/val")
    parser.add_argument("--labels", default="runs/yolo26_multispectral/labels/val")
    parser.add_argument("--output", default="runs/yolo26/eval_tiled.json")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--device", default="0")
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--crop-nms-iou", type=float, default=0.70)
    parser.add_argument("--merge-nms-iou", type=float, default=0.65)
    parser.add_argument("--tile-overlap", type=float, default=0.20)
    parser.add_argument("--tile-min-width", type=int, default=1280)
    parser.add_argument("--max-det", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    evaluate(parse_args())


if __name__ == "__main__":
    main()
