from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from .dataset_io import scan_samples
from .torch_dataset import _load_modalities


# COCO-compatible aliases intentionally preserve official class IDs while
# allowing Ultralytics to reuse matching pretrained classification-head rows.
YOLO_CLASS_NAMES = (
    "person",
    "boat",
    "animal",
    "bench",
    "stop sign",
    "bicycle",
    "car",
    "sports ball",
    "traffic light",
    "garbage can",
    "uav",
    "tricycle",
)


def read_ids(path: str | Path) -> list[str]:
    return [line.strip() for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def write_multiframe_tiff(target: Path, channels: np.ndarray) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.stem + ".partial.tiff")
    if not cv2.imwritemulti(str(temporary), channels):
        raise RuntimeError(f"failed to write multispectral TIFF: {temporary}")
    temporary.replace(target)


def prepare(args: argparse.Namespace) -> dict:
    samples = scan_samples(args.data, require_labels=True)
    by_id = {sample.sample_id: sample for sample in samples}
    split_ids = {"train": read_ids(args.train_ids), "val": read_ids(args.val_ids)}
    selected = set(split_ids["train"]) | set(split_ids["val"])
    missing = selected - set(by_id)
    if missing:
        raise ValueError(f"split contains unknown sample IDs: {sorted(missing)[:10]}")
    if set(split_ids["train"]) & set(split_ids["val"]):
        raise ValueError("train and validation splits overlap")

    output = Path(args.output).resolve()
    written = reused = 0
    metric_depth_count = 0
    for split_name, ids in split_ids.items():
        image_dir = output / "images" / split_name
        label_dir = output / "labels" / split_name
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        for index, sample_id in enumerate(ids, 1):
            sample = by_id[sample_id]
            target_image = image_dir / f"{sample_id}.tiff"
            target_label = label_dir / f"{sample_id}.txt"
            if not target_image.is_file() or target_image.stat().st_size == 0:
                tensor, metric_depth = _load_modalities(sample)
                channels = np.rint(tensor.numpy() * 255.0).clip(0, 255).astype(np.uint8)
                write_multiframe_tiff(target_image, channels)
                written += 1
            else:
                metric_depth = True
                reused += 1
            metric_depth_count += int(metric_depth)
            shutil.copy2(sample.label, target_label)
            if index % 100 == 0 or index == len(ids):
                print(f"{split_name}: {index}/{len(ids)}", flush=True)

    yaml_path = output / "dataset.yaml"
    yaml_lines = [
        f"path: {output.as_posix()}",
        "train: images/train",
        "val: images/val",
        "channels: 6",
        "names:",
    ]
    yaml_lines.extend(f"  {index}: {name}" for index, name in enumerate(YOLO_CLASS_NAMES))
    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    report = {
        "source": str(Path(args.data).resolve()),
        "output": str(output),
        "train": len(split_ids["train"]),
        "val": len(split_ids["val"]),
        "written": written,
        "reused": reused,
        "metricDepthCount": metric_depth_count,
        "channels": 6,
        "channelOrder": ["red", "green", "blue", "infrared", "log_depth", "depth_valid"],
        "yaml": str(yaml_path),
    }
    (output / "prepare_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create six-channel TIFF data for Ultralytics YOLO")
    parser.add_argument("--data", required=True)
    parser.add_argument("--train-ids", default="runs/splits/train.txt")
    parser.add_argument("--val-ids", default="runs/splits/val.txt")
    parser.add_argument("--output", default="runs/yolo26_multispectral")
    return parser.parse_args()


def main() -> None:
    prepare(parse_args())


if __name__ == "__main__":
    main()
