from __future__ import annotations

import argparse
import math
import zipfile
from pathlib import Path

from .constants import MAX_PREDICTIONS_PER_IMAGE, NUM_CLASSES
from .dataset_io import scan_samples


def expected_ids_from_data(data_root: str | Path) -> list[str]:
    return [sample.sample_id for sample in scan_samples(data_root, require_labels=False)]


def validate_prediction_dir(prediction_dir: str | Path, expected_ids: list[str]) -> list[str]:
    directory = Path(prediction_dir)
    errors: list[str] = []
    if not directory.is_dir():
        return [f"预测目录不存在：{directory}"]
    actual = {path.stem for path in directory.glob("*.txt")}
    expected = set(expected_ids)
    for sample_id in sorted(expected - actual):
        errors.append(f"缺少预测文件：{sample_id}.txt")
    for sample_id in sorted(actual - expected):
        errors.append(f"存在多余预测文件：{sample_id}.txt")

    for sample_id in sorted(expected & actual):
        path = directory / f"{sample_id}.txt"
        rows = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        if len(rows) > MAX_PREDICTIONS_PER_IMAGE:
            errors.append(f"{path.name}: {len(rows)} 框，超过 {MAX_PREDICTIONS_PER_IMAGE}")
        for line_no, row in enumerate(rows, 1):
            fields = row.split()
            if len(fields) != 6:
                errors.append(f"{path.name}:{line_no} 应为 6 列，实际 {len(fields)} 列")
                continue
            try:
                class_id = int(fields[0])
                values = list(map(float, fields[1:]))
            except ValueError:
                errors.append(f"{path.name}:{line_no} 存在非数值字段")
                continue
            if class_id not in range(NUM_CLASSES):
                errors.append(f"{path.name}:{line_no} 非法类别 {class_id}")
            if not all(math.isfinite(value) and 0 <= value <= 1 for value in values):
                errors.append(f"{path.name}:{line_no} 坐标或置信度不在 [0,1]")
            if values[2] <= 0 or values[3] <= 0:
                errors.append(f"{path.name}:{line_no} 框宽高必须大于 0")
    return errors


def create_submission_zip(prediction_dir: str | Path, output_zip: str | Path, expected_ids: list[str]) -> Path:
    errors = validate_prediction_dir(prediction_dir, expected_ids)
    if errors:
        raise ValueError("提交格式检查失败：\n" + "\n".join(errors[:50]))
    target = Path(output_zip)
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for sample_id in sorted(expected_ids):
            path = Path(prediction_dir) / f"{sample_id}.txt"
            archive.write(path, arcname=path.name)
    return target


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="校验预测 TXT，并生成不含外层目录的提交 ZIP")
    parser.add_argument("--data", required=True, help="测试数据目录")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--zip", dest="output_zip")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    expected_ids = expected_ids_from_data(args.data)
    errors = validate_prediction_dir(args.predictions, expected_ids)
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"格式检查通过：{len(expected_ids)} 个预测文件")
    if args.output_zip:
        target = create_submission_zip(args.predictions, args.output_zip, expected_ids)
        print(f"已生成：{target.resolve()}")


if __name__ == "__main__":
    main()
