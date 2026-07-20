from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .dataset_io import scan_samples
from .prepare_yolo_multispectral import write_multiframe_tiff
from .torch_dataset import _load_modalities


def prepare(args: argparse.Namespace) -> dict:
    samples = scan_samples(args.data, require_labels=False)
    output = Path(args.output).resolve()
    image_dir = output / "images" / "test"
    image_dir.mkdir(parents=True, exist_ok=True)
    written = reused = metric_depth_count = 0
    for index, sample in enumerate(samples, 1):
        target = image_dir / f"{sample.sample_id}.tiff"
        if target.is_file() and target.stat().st_size > 0:
            reused += 1
        else:
            tensor, metric_depth = _load_modalities(sample)
            channels = np.rint(tensor.numpy() * 255.0).clip(0, 255).astype(np.uint8)
            write_multiframe_tiff(target, channels)
            written += 1
            metric_depth_count += int(metric_depth)
        if index % 50 == 0 or index == len(samples):
            print(f"test: {index}/{len(samples)}", flush=True)
    report = {
        "source": str(Path(args.data).resolve()),
        "output": str(output),
        "images": len(samples),
        "written": written,
        "reused": reused,
        "newMetricDepthCount": metric_depth_count,
        "channels": 6,
        "channelOrder": ["red", "green", "blue", "infrared", "log_depth", "depth_valid"],
    }
    (output / "prepare_test_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create six-channel test TIFFs for YOLO26")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", default="runs/yolo26_multispectral_test")
    return parser.parse_args()


def main() -> None:
    prepare(parse_args())


if __name__ == "__main__":
    main()
