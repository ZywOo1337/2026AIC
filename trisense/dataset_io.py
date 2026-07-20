from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image

from .constants import CLASS_NAMES, IMAGE_SUFFIXES, NUM_CLASSES

NORMALIZED_COORDINATE_TOLERANCE = 0.01


@dataclass(frozen=True)
class SampleFiles:
    sample_id: str
    visible: Path
    infrared: Path
    depth: Path
    label: Path | None


def _index_images(directory: Path) -> dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"缺少数据目录：{directory}")
    result: dict[str, Path] = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            if path.stem in result:
                raise ValueError(f"同一 ID 存在多个图像文件：{path.stem}")
            result[path.stem] = path
    return result


def scan_samples(data_root: str | Path, require_labels: bool = True) -> list[SampleFiles]:
    root = Path(data_root).resolve()
    modalities = {name: _index_images(root / name) for name in ("visible", "infrared", "depth")}
    label_dir = root / "labels"
    labels = {path.stem: path for path in label_dir.glob("*.txt")} if label_dir.is_dir() else {}
    all_ids = set().union(*(set(index) for index in modalities.values()))
    if require_labels:
        all_ids |= set(labels)

    errors: list[str] = []
    samples: list[SampleFiles] = []
    for sample_id in sorted(all_ids):
        missing = [name for name, index in modalities.items() if sample_id not in index]
        if require_labels and sample_id not in labels:
            missing.append("labels")
        if missing:
            errors.append(f"{sample_id}: 缺少 {', '.join(missing)}")
            continue
        samples.append(
            SampleFiles(
                sample_id=sample_id,
                visible=modalities["visible"][sample_id],
                infrared=modalities["infrared"][sample_id],
                depth=modalities["depth"][sample_id],
                label=labels.get(sample_id),
            )
        )
    if errors:
        raise ValueError("三模态配对检查失败：\n" + "\n".join(errors[:30]))
    if not samples:
        raise ValueError(f"未在 {root} 找到可用样本")
    return samples


def image_size(sample: SampleFiles) -> tuple[int, int]:
    sizes: dict[str, tuple[int, int]] = {}
    for name, path in (("visible", sample.visible), ("infrared", sample.infrared), ("depth", sample.depth)):
        with Image.open(path) as image:
            sizes[name] = image.size
    if len(set(sizes.values())) != 1:
        raise ValueError(f"{sample.sample_id}: 三模态尺寸不一致 {sizes}")
    return sizes["visible"]


def load_yolo_labels(label_path: Path | None, width: int, height: int) -> list[dict[str, float | int]]:
    if label_path is None:
        return []
    boxes: list[dict[str, float | int]] = []
    for line_no, raw in enumerate(label_path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"{label_path.name}:{line_no} 应为 5 列，实际为 {len(fields)} 列")
        class_id = int(fields[0])
        cx, cy, bw, bh = map(float, fields[1:])
        if class_id not in range(NUM_CLASSES):
            raise ValueError(f"{label_path.name}:{line_no} 非法类别 {class_id}")
        if not all(math.isfinite(value) for value in (cx, cy, bw, bh)):
            raise ValueError(f"{label_path.name}:{line_no} 坐标必须为有限数")
        if bw <= 0 or bh <= 0:
            raise ValueError(f"{label_path.name}:{line_no} 框宽高必须大于 0")
        lower = -NORMALIZED_COORDINATE_TOLERANCE
        upper = 1 + NORMALIZED_COORDINATE_TOLERANCE
        if not all(lower <= value <= upper for value in (cx, cy, bw, bh)):
            raise ValueError(
                f"{label_path.name}:{line_no} 坐标超出允许范围 "
                f"[{lower:.2f},{upper:.2f}]"
            )
        x1 = max(0.0, (cx - bw / 2) * width)
        y1 = max(0.0, (cy - bh / 2) * height)
        x2 = min(float(width), (cx + bw / 2) * width)
        y2 = min(float(height), (cy + bh / 2) * height)
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"{label_path.name}:{line_no} 裁剪后得到空框")
        boxes.append({"class_id": class_id, "x1": x1, "y1": y1, "x2": x2, "y2": y2})
    return boxes


def group_id(sample_id: str) -> str:
    # 部分官方文件在原始 ID 前添加了 ``hehe_<index>_`` 或
    # ``shuming_<index>_`` 重命名前缀；采集组仍由原始 ID 的前六位决定。
    match = re.match(r"^(?:(?:hehe|shuming)_\d+_)?(\d{6})", sample_id)
    return match.group(1) if match else sample_id


def summarize_samples(samples: Iterable[SampleFiles]) -> dict:
    class_counts: Counter[int] = Counter()
    group_counts: Counter[str] = Counter()
    resolutions: Counter[str] = Counter()
    object_count = 0
    sample_count = 0
    for sample in samples:
        width, height = image_size(sample)
        labels = load_yolo_labels(sample.label, width, height)
        class_counts.update(int(box["class_id"]) for box in labels)
        group_counts[group_id(sample.sample_id)] += 1
        resolutions[f"{width}x{height}"] += 1
        object_count += len(labels)
        sample_count += 1
    return {
        "sampleCount": sample_count,
        "objectCount": object_count,
        "groupCount": len(group_counts),
        "resolutions": dict(sorted(resolutions.items())),
        "classCounts": {str(index): class_counts[index] for index in range(NUM_CLASSES)},
        "classNames": list(CLASS_NAMES),
    }


def write_summary(path: str | Path, summary: dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
