from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys
from pathlib import Path

from .dataset_io import scan_samples, summarize_samples


def inspect_environment(data: str | None = None, checkpoint: str | None = None) -> tuple[dict, list[str]]:
    report: dict = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {},
    }
    errors: list[str] = []
    if not ((3, 10) <= sys.version_info[:2] <= (3, 12)):
        errors.append("PyTorch Windows 训练环境建议使用 Python 3.10–3.12")

    for package in ("numpy", "PIL", "torch", "torchvision"):
        available = importlib.util.find_spec(package) is not None
        report["packages"][package] = {"available": available}
        if not available:
            errors.append(f"缺少依赖：{package}")

    if report["packages"]["torch"]["available"]:
        import torch

        report["torch"] = {
            "version": torch.__version__,
            "cudaAvailable": torch.cuda.is_available(),
            "cudaVersion": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
        if not torch.cuda.is_available():
            report["torch"]["note"] = "可做 CPU 冒烟测试；正式训练建议使用 CUDA GPU"

    if data:
        try:
            samples = scan_samples(data, require_labels=True)
            report["data"] = summarize_samples(samples)
        except Exception as error:  # noqa: BLE001 - 环境检查需要聚合错误
            errors.append(f"数据检查失败：{error}")
    if checkpoint:
        exists = Path(checkpoint).is_file()
        report["checkpoint"] = {"path": str(Path(checkpoint).resolve()), "exists": exists}
        if not exists:
            errors.append(f"模型权重不存在：{checkpoint}")
    return report, errors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="检查 TriSense 训练、数据与权重环境")
    parser.add_argument("--data")
    parser.add_argument("--checkpoint")
    parser.add_argument("--json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report, errors = inspect_environment(args.data, args.checkpoint)
    output = {"ready": not errors, "errors": errors, "report": report}
    text = json.dumps(output, ensure_ascii=False, indent=2)
    print(text)
    if args.json:
        target = Path(args.json)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
