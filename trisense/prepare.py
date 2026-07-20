from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from .dataset_io import group_id, scan_samples, summarize_samples, write_summary


def create_group_split(sample_ids: list[str], val_ratio: float, seed: int) -> tuple[list[str], list[str]]:
    if not 0 < val_ratio < 1:
        raise ValueError("val_ratio 必须位于 (0,1)")
    groups: dict[str, list[str]] = defaultdict(list)
    for sample_id in sample_ids:
        groups[group_id(sample_id)].append(sample_id)
    if len(groups) < 2:
        raise ValueError("至少需要两个采集组才能进行无泄漏划分")

    rng = random.Random(seed)
    group_items = list(groups.items())
    rng.shuffle(group_items)
    target_val = max(1, round(len(sample_ids) * val_ratio))
    val_ids: list[str] = []
    train_ids: list[str] = []
    for _, ids in group_items:
        if len(val_ids) < target_val:
            val_ids.extend(ids)
        else:
            train_ids.extend(ids)
    if not train_ids:
        moved_group = group_id(val_ids[-1])
        moving = [item for item in val_ids if group_id(item) == moved_group]
        val_ids = [item for item in val_ids if group_id(item) != moved_group]
        train_ids.extend(moving)

    train_groups = {group_id(item) for item in train_ids}
    val_groups = {group_id(item) for item in val_ids}
    overlap = train_groups & val_groups
    if overlap:
        raise AssertionError(f"训练/验证采集组泄漏：{sorted(overlap)}")
    return sorted(train_ids), sorted(val_ids)


def prepare_dataset(data_root: str | Path, output_dir: str | Path, val_ratio: float, seed: int) -> dict:
    samples = scan_samples(data_root, require_labels=True)
    summary = summarize_samples(samples)
    train_ids, val_ids = create_group_split([sample.sample_id for sample in samples], val_ratio, seed)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "train.txt").write_text("\n".join(train_ids) + "\n", encoding="utf-8")
    (output / "val.txt").write_text("\n".join(val_ids) + "\n", encoding="utf-8")
    summary["split"] = {
        "seed": seed,
        "valRatioRequested": val_ratio,
        "trainCount": len(train_ids),
        "valCount": len(val_ids),
        "trainGroups": sorted({group_id(item) for item in train_ids}),
        "valGroups": sorted({group_id(item) for item in val_ids}),
    }
    write_summary(output / "dataset_summary.json", summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="核验三模态数据并按采集组生成无泄漏训练/验证划分")
    parser.add_argument("--data", required=True, help="包含 visible/infrared/depth/labels 的目录")
    parser.add_argument("--output", default="runs/splits", help="划分文件输出目录")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = prepare_dataset(args.data, args.output, args.val_ratio, args.seed)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
