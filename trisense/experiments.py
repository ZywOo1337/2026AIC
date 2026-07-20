from __future__ import annotations

import argparse
import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from .constants import CLASS_NAMES

COMPARABILITY_FIELDS = (
    "epochs",
    "learning_rate",
    "weight_decay",
    "min_size",
    "max_size",
    "pretrained",
    "trainable_backbone_layers",
)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _read_metrics(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows: list[dict] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_no} 不是合法 JSONL") from error
    return rows


def collect_experiment(run_dir: str | Path, root: str | Path | None = None) -> dict:
    run = Path(run_dir).resolve()
    config = _read_json(run / "train_config.json")
    if not config:
        raise ValueError(f"缺少训练配置：{run / 'train_config.json'}")
    metrics = _read_metrics(run / "metrics.jsonl")
    best_metrics = _read_json(run / "best_metrics.json")
    artifacts = _read_json(run / "artifacts.json")
    runtime = _read_json(run / "runtime.json")
    best_row = max(metrics, key=lambda row: float(row.get("map50_95", float("-inf")))) if metrics else {}
    best_map = artifacts.get("bestMap50_95", best_metrics.get("map50_95", best_row.get("map50_95")))
    per_class = best_metrics.get("perClass", {})
    class_ap = {
        CLASS_NAMES[class_id]: per_class.get(str(class_id), {}).get("ap50_95")
        for class_id in range(len(CLASS_NAMES))
    }
    relative_root = Path(root).resolve() if root else run.parent
    try:
        name = run.relative_to(relative_root).as_posix()
    except ValueError:
        name = run.name
    return {
        "name": name or run.name,
        "path": str(run),
        "status": "complete" if best_map is not None and bool(metrics) else "incomplete",
        "inputMode": config.get("input_mode", "all"),
        "seed": config.get("seed"),
        "pretrained": config.get("pretrained"),
        "epochsConfigured": config.get("epochs"),
        "epochsCompleted": len(metrics),
        "bestEpoch": best_row.get("epoch"),
        "bestMap50_95": best_map,
        "lastTrainLoss": metrics[-1].get("trainLoss") if metrics else None,
        "durationSeconds": sum(float(row.get("seconds", 0.0)) for row in metrics),
        "device": runtime.get("device"),
        "gpu": runtime.get("gpu"),
        "checkpointSha256": artifacts.get("sha256"),
        "classAp50_95": class_ap,
        "comparisonConfig": {field: config.get(field) for field in COMPARABILITY_FIELDS},
    }


def collect_experiments(root: str | Path) -> list[dict]:
    source = Path(root).resolve()
    config_paths = sorted(source.rglob("train_config.json"))
    if not config_paths:
        raise ValueError(f"未在 {source} 找到 train_config.json")
    return [collect_experiment(path.parent, source) for path in config_paths]


def _comparison_warnings(experiments: list[dict]) -> list[str]:
    warnings: list[str] = []
    for field in COMPARABILITY_FIELDS:
        values = {json.dumps(item["comparisonConfig"].get(field), sort_keys=True) for item in experiments}
        if len(values) > 1:
            warnings.append(f"实验字段 {field} 不一致，不能视为严格控制变量消融")
    return warnings


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _format_metric(value) -> str:
    return "-" if value is None else f"{float(value):.4f}"


def render_markdown(summary: dict) -> str:
    lines = [
        "# TriSense 实验汇总",
        "",
        "| 实验 | 模态 | Seed | 完成轮数 | 最佳轮次 | mAP@50–95 | 最后损失 | 状态 |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for item in summary["experiments"]:
        lines.append(
            f"| {item['name']} | {item['inputMode']} | {item['seed']} | {item['epochsCompleted']} | "
            f"{item['bestEpoch'] or '-'} | {_format_metric(item['bestMap50_95'])} | "
            f"{_format_metric(item['lastTrainLoss'])} | {item['status']} |"
        )
    lines.extend(["", "## 可比性检查", ""])
    warnings = summary["comparisonWarnings"]
    lines.extend(f"- {warning}" for warning in warnings)
    if not warnings:
        lines.append("- 关键训练字段一致，可用于控制变量对比。")
    lines.append("")
    return "\n".join(lines)


def write_experiment_summary(experiments: list[dict], output_dir: str | Path) -> tuple[Path, Path, Path]:
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "schemaVersion": 1,
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "experimentCount": len(experiments),
        "completeCount": sum(item["status"] == "complete" for item in experiments),
        "comparisonWarnings": _comparison_warnings(experiments),
        "experiments": experiments,
    }
    json_path = output / "experiments.json"
    csv_path = output / "experiments.csv"
    markdown_path = output / "experiments.md"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    columns = [
        "name",
        "status",
        "inputMode",
        "seed",
        "pretrained",
        "epochsConfigured",
        "epochsCompleted",
        "bestEpoch",
        "bestMap50_95",
        "lastTrainLoss",
        "durationSeconds",
        "device",
        "gpu",
        "checkpointSha256",
        *[f"ap_{_slug(name)}" for name in CLASS_NAMES],
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for item in experiments:
            row = {column: item.get(column) for column in columns}
            for class_name, value in item["classAp50_95"].items():
                row[f"ap_{_slug(class_name)}"] = value
            writer.writerow(row)
    markdown_path.write_text(render_markdown(summary), encoding="utf-8")
    return json_path, csv_path, markdown_path


def aggregate_experiments(root: str | Path, output_dir: str | Path) -> tuple[Path, Path, Path]:
    return write_experiment_summary(collect_experiments(root), output_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="汇总多个训练目录并生成消融对比表")
    parser.add_argument("--runs", required=True, help="递归查找 train_config.json 的实验根目录")
    parser.add_argument("--output", default="runs/summary")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = aggregate_experiments(args.runs, args.output)
    print("实验汇总：" + ", ".join(str(path) for path in paths))


if __name__ == "__main__":
    main()
