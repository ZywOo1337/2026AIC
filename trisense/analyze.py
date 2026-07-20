from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from .constants import CLASS_NAMES, CLASS_NAMES_ZH, DEPTH_MAX_MM, DEPTH_MIN_MM, NUM_CLASSES
from .dataset_io import group_id, image_size, load_yolo_labels, scan_samples


def _numeric_summary(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {key: None for key in ("min", "p10", "median", "mean", "p90", "max")}
    array = np.asarray(values, dtype=np.float64)
    return {
        "min": float(array.min()),
        "p10": float(np.percentile(array, 10)),
        "median": float(np.median(array)),
        "mean": float(array.mean()),
        "p90": float(np.percentile(array, 90)),
        "max": float(array.max()),
    }


def analyze_dataset(data_root: str | Path, require_labels: bool = True) -> dict:
    root = Path(data_root).resolve()
    samples = scan_samples(root, require_labels=require_labels)
    class_boxes: Counter[int] = Counter()
    class_images: Counter[int] = Counter()
    resolutions: Counter[str] = Counter()
    visible_modes: Counter[str] = Counter()
    infrared_modes: Counter[str] = Counter()
    depth_modes: Counter[str] = Counter()
    objects_per_image: list[float] = []
    box_widths: list[float] = []
    box_heights: list[float] = []
    box_areas: list[float] = []
    box_area_ratios: list[float] = []
    box_aspects: list[float] = []
    depth_valid_ratios: list[float] = []
    metric_depth_count = 0
    scale_counts: Counter[str] = Counter()
    empty_label_ids: list[str] = []
    non_metric_depth_ids: list[str] = []
    low_valid_depth_ids: list[str] = []

    for sample in samples:
        width, height = image_size(sample)
        resolutions[f"{width}x{height}"] += 1
        with Image.open(sample.visible) as image:
            visible_modes[image.mode] += 1
        with Image.open(sample.infrared) as image:
            infrared_modes[image.mode] += 1
        with Image.open(sample.depth) as image:
            depth_modes[image.mode] += 1
            depth = np.asarray(image)

        metric_depth = depth.dtype == np.uint16 and depth.ndim == 2
        if metric_depth:
            metric_depth_count += 1
            valid = (depth >= DEPTH_MIN_MM) & (depth <= DEPTH_MAX_MM)
        else:
            non_metric_depth_ids.append(sample.sample_id)
            depth_gray = depth[..., :3].mean(axis=2) if depth.ndim == 3 else depth
            valid = depth_gray > 0
        valid_ratio = float(valid.mean())
        depth_valid_ratios.append(valid_ratio)
        if valid_ratio < 0.5:
            low_valid_depth_ids.append(sample.sample_id)

        labels = load_yolo_labels(sample.label, width, height) if require_labels else []
        objects_per_image.append(float(len(labels)))
        if require_labels and not labels:
            empty_label_ids.append(sample.sample_id)
        present_classes: set[int] = set()
        for box in labels:
            class_id = int(box["class_id"])
            present_classes.add(class_id)
            class_boxes[class_id] += 1
            box_width = float(box["x2"] - box["x1"])
            box_height = float(box["y2"] - box["y1"])
            area = box_width * box_height
            box_widths.append(box_width)
            box_heights.append(box_height)
            box_areas.append(area)
            box_area_ratios.append(area / (width * height))
            box_aspects.append(box_width / box_height)
            if area < 32**2:
                scale_counts["small"] += 1
            elif area < 96**2:
                scale_counts["medium"] += 1
            else:
                scale_counts["large"] += 1
        class_images.update(present_classes)

    class_distribution = [
        {
            "id": class_id,
            "name": CLASS_NAMES[class_id],
            "nameZh": CLASS_NAMES_ZH[class_id],
            "boxes": class_boxes[class_id],
            "images": class_images[class_id],
        }
        for class_id in range(NUM_CLASSES)
    ]
    warnings: list[str] = []
    missing_classes = [item["id"] for item in class_distribution if item["boxes"] == 0]
    positive_counts = [item["boxes"] for item in class_distribution if item["boxes"] > 0]
    if missing_classes and require_labels:
        warnings.append(f"以下类别没有标注框：{missing_classes}")
    if positive_counts and max(positive_counts) / min(positive_counts) >= 20:
        warnings.append("类别框数量最大/最小比达到 20 倍，请评估类别均衡采样")
    if non_metric_depth_ids:
        warnings.append(f"{len(non_metric_depth_ids)} 张深度图不是 16 位单通道毫米格式")
    if low_valid_depth_ids:
        warnings.append(f"{len(low_valid_depth_ids)} 张深度图的有效像素比例低于 50%")
    if empty_label_ids:
        warnings.append(f"{len(empty_label_ids)} 张训练图像为空标注")

    return {
        "schemaVersion": 1,
        "dataRoot": str(root),
        "sampleCount": len(samples),
        "groupCount": len({group_id(sample.sample_id) for sample in samples}),
        "objectCount": sum(class_boxes.values()),
        "resolutions": dict(sorted(resolutions.items())),
        "imageModes": {
            "visible": dict(sorted(visible_modes.items())),
            "infrared": dict(sorted(infrared_modes.items())),
            "depth": dict(sorted(depth_modes.items())),
        },
        "depth": {
            "metricSampleCount": metric_depth_count,
            "nonMetricSampleCount": len(non_metric_depth_ids),
            "validPixelRatio": _numeric_summary(depth_valid_ratios),
        },
        "annotations": {
            "emptyImageCount": len(empty_label_ids),
            "objectsPerImage": _numeric_summary(objects_per_image),
            "classDistribution": class_distribution,
            "boxStatistics": {
                "widthPixels": _numeric_summary(box_widths),
                "heightPixels": _numeric_summary(box_heights),
                "areaPixels": _numeric_summary(box_areas),
                "areaRatio": _numeric_summary(box_area_ratios),
                "aspectRatio": _numeric_summary(box_aspects),
                "scaleCounts": {name: scale_counts[name] for name in ("small", "medium", "large")},
            },
        },
        "qualitySignals": {
            "warnings": warnings,
            "emptyLabelExamples": empty_label_ids[:20],
            "nonMetricDepthExamples": non_metric_depth_ids[:20],
            "lowValidDepthExamples": low_valid_depth_ids[:20],
        },
    }


def _format_number(value: float | None, digits: int = 3) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def render_markdown(report: dict) -> str:
    depth = report["depth"]
    annotations = report["annotations"]
    valid = depth["validPixelRatio"]
    object_stats = annotations["objectsPerImage"]
    lines = [
        "# TriSense 数据质量报告",
        "",
        f"- 样本数：{report['sampleCount']}",
        f"- 采集组数：{report['groupCount']}",
        f"- 标注框数：{report['objectCount']}",
        f"- 空标注图像：{annotations['emptyImageCount']}",
        f"- 16 位毫米深度：{depth['metricSampleCount']}/{report['sampleCount']}",
        f"- 每图目标中位数：{_format_number(object_stats['median'], 1)}",
        f"- 深度有效像素比例中位数：{_format_number(valid['median'])}",
        "",
        "## 类别分布",
        "",
        "| ID | 类别 | 中文 | 框数 | 图像数 |",
        "|---:|---|---|---:|---:|",
    ]
    for item in annotations["classDistribution"]:
        lines.append(f"| {item['id']} | {item['name']} | {item['nameZh']} | {item['boxes']} | {item['images']} |")
    lines.extend(["", "## 质量提示", ""])
    warnings = report["qualitySignals"]["warnings"]
    lines.extend(f"- {warning}" for warning in warnings)
    if not warnings:
        lines.append("- 未发现规则层面的明显异常。")
    lines.extend(
        [
            "",
            "> 本报告检查文件配对、尺寸、格式和统计分布；它不能证明三种传感器在内容层面已经完成像素级配准。",
            "",
        ]
    )
    return "\n".join(lines)


def write_report(report: dict, output_dir: str | Path) -> tuple[Path, Path]:
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "data_report.json"
    markdown_path = output / "data_report.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, markdown_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="统计三模态数据质量、类别和检测框分布")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", default="runs/data-report")
    parser.add_argument("--no-labels", action="store_true", help="按无标签测试集分析")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = analyze_dataset(args.data, require_labels=not args.no_labels)
    json_path, markdown_path = write_report(report, args.output)
    print(f"数据报告：{json_path}")
    print(f"可读报告：{markdown_path}")
    for warning in report["qualitySignals"]["warnings"]:
        print(f"WARNING: {warning}")


if __name__ == "__main__":
    main()
