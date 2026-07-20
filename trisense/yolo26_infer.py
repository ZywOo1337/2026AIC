from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.patches import imread

from .constants import NUM_CLASSES
from .infer import load_class_thresholds
from .submission import create_submission_zip, expected_ids_from_data, validate_prediction_dir
from .yolo26_eval import horizontal_tiles, merge_candidates, result_tensors


def to_rows(
    boxes: torch.Tensor,
    labels: torch.Tensor,
    scores: torch.Tensor,
    width: int,
    height: int,
    threshold: float,
    class_thresholds: list[float] | None,
    max_det: int,
) -> list[str]:
    if len(scores) == 0:
        return []
    if class_thresholds is None:
        keep = scores >= threshold
    else:
        threshold_tensor = torch.tensor(class_thresholds, dtype=scores.dtype, device=scores.device)
        keep = scores >= threshold_tensor[labels]
    indices = torch.nonzero(keep, as_tuple=False).flatten()
    indices = indices[torch.argsort(scores[indices], descending=True)[:max_det]]
    boxes = boxes.detach().cpu()
    labels = labels.detach().cpu()
    scores = scores.detach().cpu()
    rows: list[str] = []
    for index in indices.tolist():
        x1, y1, x2, y2 = boxes[index].tolist()
        x1, x2 = sorted((max(0.0, min(x1, width)), max(0.0, min(x2, width))))
        y1, y2 = sorted((max(0.0, min(y1, height)), max(0.0, min(y2, height))))
        box_width = x2 - x1
        box_height = y2 - y1
        if box_width <= 0 or box_height <= 0:
            continue
        center_x = ((x1 + x2) / 2) / width
        center_y = ((y1 + y2) / 2) / height
        rows.append(
            f"{int(labels[index])} {center_x:.6f} {center_y:.6f} "
            f"{box_width / width:.6f} {box_height / height:.6f} {float(scores[index]):.6f}"
        )
    return rows


@torch.inference_mode()
def infer(args: argparse.Namespace) -> dict:
    model_path = Path(args.model).resolve()
    model = YOLO(str(model_path))
    images = sorted(Path(args.images).resolve().glob("*.tif*"))
    expected_ids = expected_ids_from_data(args.data)
    if {path.stem for path in images} != set(expected_ids):
        raise ValueError("prepared test TIFF IDs do not exactly match the official test set")
    class_thresholds = load_class_thresholds(args.class_thresholds)
    if class_thresholds is not None and len(class_thresholds) != NUM_CLASSES:
        raise ValueError(f"expected {NUM_CLASSES} class thresholds")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    tiled_count = prediction_count = 0

    for index, image_path in enumerate(images, 1):
        image = imread(str(image_path))
        if image is None or image.ndim != 3 or image.shape[2] != 6:
            raise ValueError(f"invalid six-channel TIFF: {image_path}")
        height, width = image.shape[:2]
        use_tiles = args.mode == "tiled" and width >= args.tile_min_width
        tiles = horizontal_tiles(image, args.tile_overlap) if use_tiles else []
        sources: list[np.ndarray] = [image, *(tile[0] for tile in tiles)]
        results = model.predict(
            source=sources,
            imgsz=args.imgsz,
            conf=args.conf_floor,
            iou=args.crop_nms_iou,
            max_det=args.max_det,
            device=args.device,
            verbose=False,
        )
        full = result_tensors(results[0])
        candidates = [full]
        for result, (_, offset_x, offset_y, core_left, core_right) in zip(results[1:], tiles, strict=True):
            boxes, labels, scores = result_tensors(result)
            if len(boxes):
                boxes = boxes.clone()
                boxes[:, [0, 2]] += offset_x
                boxes[:, [1, 3]] += offset_y
                centers_x = (boxes[:, 0] + boxes[:, 2]) / 2
                owned = (centers_x >= core_left) & (centers_x <= core_right)
                candidates.append((boxes[owned], labels[owned], scores[owned]))
        prediction = merge_candidates(candidates, args.merge_nms_iou, args.max_det) if tiles else full
        rows = to_rows(
            *prediction,
            width,
            height,
            args.output_threshold,
            class_thresholds,
            args.max_det,
        )
        (output / f"{image_path.stem}.txt").write_text(
            "\n".join(rows) + ("\n" if rows else ""), encoding="utf-8"
        )
        tiled_count += int(bool(tiles))
        prediction_count += len(rows)
        if index % 25 == 0 or index == len(images):
            print(f"inference {index}/{len(images)}", flush=True)

    errors = validate_prediction_dir(output, expected_ids)
    if errors:
        raise RuntimeError("submission validation failed:\n" + "\n".join(errors[:50]))
    target_zip = create_submission_zip(output, args.zip, expected_ids)
    manifest = {
        "model": str(model_path),
        "officialTestData": str(Path(args.data).resolve()),
        "preparedImages": str(Path(args.images).resolve()),
        "mode": args.mode,
        "images": len(images),
        "tiledImages": tiled_count,
        "predictions": prediction_count,
        "imgsz": args.imgsz,
        "confidenceFloor": args.conf_floor,
        "outputThreshold": args.output_threshold,
        "classThresholds": class_thresholds,
        "cropNmsIou": args.crop_nms_iou,
        "mergeNmsIou": args.merge_nms_iou,
        "tileOverlap": args.tile_overlap,
        "maxDet": args.max_det,
        "zip": str(target_zip.resolve()),
    }
    (output.parent / "inference_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a six-channel YOLO26 model and create a valid submission ZIP")
    parser.add_argument("--data", required=True, help="official test dataset root")
    parser.add_argument("--images", default="runs/yolo26_multispectral_test/images/test")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", default="runs/yolo26_final/predictions")
    parser.add_argument("--zip", default="runs/yolo26_final/submission.zip")
    parser.add_argument("--mode", choices=("full", "tiled"), default="tiled")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--device", default="0")
    parser.add_argument("--conf-floor", type=float, default=0.001)
    parser.add_argument("--output-threshold", type=float, default=0.001)
    parser.add_argument("--class-thresholds")
    parser.add_argument("--crop-nms-iou", type=float, default=0.70)
    parser.add_argument("--merge-nms-iou", type=float, default=0.65)
    parser.add_argument("--tile-overlap", type=float, default=0.20)
    parser.add_argument("--tile-min-width", type=int, default=1280)
    parser.add_argument("--max-det", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    infer(parse_args())


if __name__ == "__main__":
    main()
