from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from .prepare_yolo_multispectral import YOLO_CLASS_NAMES, read_ids


def build(args: argparse.Namespace) -> dict:
    dataset = Path(args.dataset).resolve()
    ids = read_ids(args.train_ids)
    sample_classes: dict[str, set[int]] = {}
    image_counts: Counter[int] = Counter()
    for sample_id in ids:
        label = dataset / "labels" / "train" / f"{sample_id}.txt"
        classes = {
            int(line.split()[0])
            for line in label.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        }
        sample_classes[sample_id] = classes
        image_counts.update(classes)

    commonest = max(image_counts.values())
    weights = []
    for sample_id in ids:
        classes = sample_classes[sample_id]
        weight = max(
            ((commonest / image_counts[class_id]) ** args.power for class_id in classes),
            default=1.0,
        )
        weights.append(min(args.max_weight, weight))

    rng = random.Random(args.seed)
    extra_count = round(len(ids) * args.extra_fraction)
    extra_ids = rng.choices(ids, weights=weights, k=extra_count)
    listed_ids = ids + extra_ids
    list_path = dataset / args.list_name
    list_path.write_text(
        "".join(f"./images/train/{sample_id}.tiff\n" for sample_id in listed_ids),
        encoding="utf-8",
    )

    yaml_path = dataset / args.yaml_name
    yaml_lines = [
        f"path: {dataset.as_posix()}",
        f"train: {list_path.name}",
        "val: images/val",
        "channels: 6",
        "names:",
    ]
    yaml_lines.extend(f"  {index}: {name}" for index, name in enumerate(YOLO_CLASS_NAMES))
    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    extra_class_images: Counter[int] = Counter()
    for sample_id in extra_ids:
        extra_class_images.update(sample_classes[sample_id])
    report = {
        "dataset": str(dataset),
        "originalImages": len(ids),
        "extraSamples": extra_count,
        "trainingSamplesPerEpoch": len(listed_ids),
        "power": args.power,
        "maxWeight": args.max_weight,
        "seed": args.seed,
        "classImageCounts": dict(sorted(image_counts.items())),
        "extraClassImageCounts": dict(sorted(extra_class_images.items())),
        "list": str(list_path),
        "yaml": str(yaml_path),
    }
    report_path = dataset / "balanced_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a mildly class-balanced YOLO training list")
    parser.add_argument("--dataset", default="runs/yolo26_multispectral")
    parser.add_argument("--train-ids", default="runs/splits/train.txt")
    parser.add_argument("--extra-fraction", type=float, default=0.35)
    parser.add_argument("--power", type=float, default=0.25)
    parser.add_argument("--max-weight", type=float, default=2.5)
    parser.add_argument("--seed", type=int, default=53)
    parser.add_argument("--list-name", default="train_balanced.txt")
    parser.add_argument("--yaml-name", default="dataset_balanced.yaml")
    return parser.parse_args()


def main() -> None:
    build(parse_args())


if __name__ == "__main__":
    main()
