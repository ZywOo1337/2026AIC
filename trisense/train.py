from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from .constants import CLASS_NAMES, INPUT_MODES, NUM_CLASSES
from .metrics import evaluate_map, tensors_to_metric_record
from .model import build_model
from .prepare import prepare_dataset
from .torch_dataset import TriModalDetectionDataset, detection_collate

TRAIN_ARTIFACT_NAMES = (
    "metrics.jsonl",
    "best.pt",
    "last.pt",
    "best_metrics.json",
    "artifacts.json",
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求使用 CUDA，但当前 PyTorch 无法访问 GPU")
    return device


def parse_class_sample_boosts(specification: str | None) -> dict[int, float]:
    """Parse ``class_id:factor`` pairs used to protect known weak classes."""
    if not specification:
        return {}
    boosts: dict[int, float] = {}
    for item in specification.split(","):
        fields = item.strip().split(":")
        if len(fields) != 2:
            raise ValueError(f"invalid class sample boost: {item!r}")
        class_id, factor = int(fields[0]), float(fields[1])
        if class_id not in range(NUM_CLASSES):
            raise ValueError(f"class sample boost id must be in [0, {NUM_CLASSES - 1}]: {class_id}")
        if factor < 1.0:
            raise ValueError(f"class sample boost must be >= 1: {factor}")
        boosts[class_id] = factor
    return boosts


def class_aware_sample_weights(
    sample_classes: list[set[int]],
    power: float = 0.25,
    max_weight: float = 2.5,
    class_boosts: dict[int, float] | None = None,
) -> list[float]:
    """Return mild inverse-image-frequency weights without changing epoch length."""
    image_counts: Counter[int] = Counter()
    for classes in sample_classes:
        image_counts.update(classes)
    if not image_counts:
        return [1.0] * len(sample_classes)
    commonest = max(image_counts.values())
    class_boosts = class_boosts or {}
    weights: list[float] = []
    for classes in sample_classes:
        if not classes:
            weights.append(1.0)
            continue
        weight = max((commonest / image_counts[class_id]) ** power for class_id in classes)
        weight *= max((class_boosts.get(class_id, 1.0) for class_id in classes), default=1.0)
        weights.append(min(float(max_weight), float(weight)))
    return weights


def dataset_class_aware_weights(
    dataset: TriModalDetectionDataset,
    power: float,
    max_weight: float,
    class_boosts: dict[int, float] | None = None,
) -> list[float]:
    sample_classes: list[set[int]] = []
    for sample in dataset.samples:
        classes: set[int] = set()
        if sample.label is not None:
            for row in sample.label.read_text(encoding="utf-8-sig").splitlines():
                if row.strip():
                    classes.add(int(row.split()[0]))
        sample_classes.append(classes)
    return class_aware_sample_weights(
        sample_classes,
        power=power,
        max_weight=max_weight,
        class_boosts=class_boosts,
    )


def load_init_model_state(model, model_state: dict, allow_modality_attention: bool) -> list[str]:
    """Warm-start a V3 gated stem while rejecting unrelated state mismatches."""
    incompatible = model.load_state_dict(model_state, strict=False)
    missing = list(incompatible.missing_keys)
    unexpected = list(incompatible.unexpected_keys)
    new_attention_prefixes = (
        "backbone.body.conv1.modality_logits",
        "backbone.body.conv1.spatial_attention.",
    )
    allowed_missing = allow_modality_attention and all(
        key == new_attention_prefixes[0] or key.startswith(new_attention_prefixes[1]) for key in missing
    )
    if unexpected or (missing and not allowed_missing):
        raise RuntimeError(f"checkpoint mismatch; missing={missing}, unexpected={unexpected}")
    return missing


@torch.inference_mode()
def validate(model, loader, device: torch.device) -> dict:
    model.eval()
    predictions: list[dict] = []
    targets_for_metric: list[dict] = []
    for images, targets, sample_ids in loader:
        images = [image.to(device, non_blocking=True) for image in images]
        outputs = model(images)
        for sample_id, output, target in zip(sample_ids, outputs, targets, strict=True):
            predictions.append(
                tensors_to_metric_record(sample_id, output["boxes"], output["labels"], output["scores"])
            )
            targets_for_metric.append(tensors_to_metric_record(sample_id, target["boxes"], target["labels"]))
    return evaluate_map(predictions, targets_for_metric, num_classes=NUM_CLASSES)


def save_checkpoint(
    path: Path,
    model,
    optimizer,
    scheduler,
    epoch: int,
    metric: dict,
    config: dict,
    best_map: float,
    epochs_without_improvement: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "epoch": epoch,
            "metric": metric,
            "config": config,
            "class_names": list(CLASS_NAMES),
            "training_state": {
                "best_map": best_map,
                "epochs_without_improvement": epochs_without_improvement,
            },
        },
        path,
    )


def build_scheduler(optimizer, epochs: int, warmup_epochs: int):
    if not 0 <= warmup_epochs < epochs:
        raise ValueError("warmup_epochs 必须满足 0 <= warmup_epochs < epochs")
    if warmup_epochs == 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=0.1,
        end_factor=1.0,
        total_iters=warmup_epochs,
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(epochs - warmup_epochs, 1),
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup, cosine],
        milestones=[warmup_epochs],
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json_config(path: str | Path, seen: set[Path] | None = None) -> dict:
    config_path = Path(path).resolve()
    seen = set() if seen is None else seen
    if config_path in seen:
        raise ValueError(f"配置继承出现循环：{config_path}")
    seen.add(config_path)
    values = json.loads(config_path.read_text(encoding="utf-8"))
    parent = values.pop("extends", None)
    if parent:
        parent_path = (config_path.parent / parent).resolve()
        merged = load_json_config(parent_path, seen)
        merged.update(values)
        return merged
    return values


def ensure_output_available(output: str | Path, resume: str | None) -> None:
    directory = Path(output)
    existing = [name for name in TRAIN_ARTIFACT_NAMES if (directory / name).exists()]
    if existing and not resume:
        raise FileExistsError(
            f"输出目录已包含训练产物 {existing}；请使用新的 --output，或通过 --resume 显式恢复训练"
        )


def train(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    output = Path(args.output).resolve()
    ensure_output_available(output, args.resume)
    split_dir = Path(args.splits).resolve()
    if not (split_dir / "train.txt").is_file() or not (split_dir / "val.txt").is_file():
        print("未找到划分文件，正在按采集组生成……")
        prepare_dataset(args.data, split_dir, args.val_ratio, args.seed)

    device = resolve_device(args.device)
    use_amp = device.type == "cuda" and not args.no_amp
    print(f"设备：{device}；AMP：{use_amp}")
    if device.type == "cuda":
        print(f"GPU：{torch.cuda.get_device_name(device)}")

    train_dataset = TriModalDetectionDataset(
        args.data,
        split_dir / "train.txt",
        require_labels=True,
        horizontal_flip_probability=args.flip_probability,
        input_mode=args.input_mode,
        random_crop_probability=args.random_crop_probability,
        min_crop_scale=args.min_crop_scale,
        rgb_brightness=args.rgb_brightness,
        infrared_contrast=args.infrared_contrast,
        depth_noise_std=args.depth_noise_std,
        modality_dropout_probability=args.modality_dropout_probability,
        infrared_standardization_strength=args.infrared_standardization_strength,
    )
    val_dataset = TriModalDetectionDataset(
        args.data,
        split_dir / "val.txt",
        require_labels=True,
        input_mode=args.input_mode,
        infrared_standardization_strength=args.infrared_standardization_strength,
    )
    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "collate_fn": detection_collate,
        "pin_memory": device.type == "cuda",
    }
    if args.workers > 0:
        loader_options["persistent_workers"] = True
        loader_options["prefetch_factor"] = 2
    train_sampler = None
    if args.class_aware_sampling:
        class_boosts = parse_class_sample_boosts(args.class_sample_boosts)
        sample_weights = dataset_class_aware_weights(
            train_dataset,
            power=args.class_aware_power,
            max_weight=args.max_sample_weight,
            class_boosts=class_boosts,
        )
        sampler_generator = torch.Generator().manual_seed(args.seed)
        train_sampler = WeightedRandomSampler(
            sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
            generator=sampler_generator,
        )
        print(
            "类别感知采样："
            f"weight min={min(sample_weights):.3f}, mean={np.mean(sample_weights):.3f}, "
            f"max={max(sample_weights):.3f}, boosts={class_boosts}"
        )
    train_loader = DataLoader(
        train_dataset,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        **loader_options,
    )
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_options)

    model = build_model(
        num_classes=NUM_CLASSES,
        pretrained=args.pretrained == "coco",
        min_size=args.min_size,
        max_size=args.max_size,
        trainable_backbone_layers=args.trainable_backbone_layers,
        small_anchors=args.small_anchors,
        modality_attention=args.modality_attention,
        attention_hidden_channels=args.attention_hidden_channels,
    ).to(device)
    if args.init_checkpoint:
        initial = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        model_state = initial.get("model_state", initial)
        missing = load_init_model_state(model, model_state, allow_modality_attention=args.modality_attention)
        if missing:
            print(f"Initialized new modality-attention parameters: {missing}")
        print(f"从权重初始化：{Path(args.init_checkpoint).resolve()}")
    named_trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    attention_parameters = [
        parameter
        for name, parameter in named_trainable
        if "backbone.body.conv1.modality_logits" in name or "backbone.body.conv1.spatial_attention." in name
    ]
    attention_ids = {id(parameter) for parameter in attention_parameters}
    base_parameters = [parameter for _, parameter in named_trainable if id(parameter) not in attention_ids]
    parameter_groups: list[dict] = [{"params": base_parameters, "lr": args.learning_rate}]
    if attention_parameters:
        parameter_groups.append(
            {"params": attention_parameters, "lr": args.learning_rate * args.attention_lr_multiplier}
        )
    optimizer = torch.optim.AdamW(parameter_groups, lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = build_scheduler(optimizer, args.epochs, args.warmup_epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    start_epoch = 0
    best_map = -1.0
    epochs_without_improvement = 0

    config = {**vars(args), "num_classes": NUM_CLASSES, "input_channels": 6}
    config["data"] = str(Path(args.data).resolve())
    config["splits"] = str(split_dir)
    config["output"] = str(output)
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        start_epoch = int(checkpoint["epoch"]) + 1
        training_state = checkpoint.get("training_state", {})
        best_map = float(training_state.get("best_map", checkpoint.get("metric", {}).get("map50_95", -1.0)))
        epochs_without_improvement = int(training_state.get("epochs_without_improvement", 0))
        print(f"从 epoch {start_epoch} 恢复训练")

    output.mkdir(parents=True, exist_ok=True)
    (output / "train_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    runtime = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }
    (output / "runtime.json").write_text(json.dumps(runtime, ensure_ascii=False, indent=2), encoding="utf-8")
    log_path = output / "metrics.jsonl"
    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_loss = 0.0
        started = time.time()
        optimizer.zero_grad(set_to_none=True)
        for step, (images, targets, _) in enumerate(train_loader, 1):
            images = [image.to(device, non_blocking=True) for image in images]
            targets = [
                {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value for key, value in target.items()}
                for target in targets
            ]
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss_dict = model(images, targets)
                loss = sum(loss_dict.values())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"epoch={epoch + 1}, step={step} 出现非有限损失：{loss.item()}")
            scaler.scale(loss / args.accumulation_steps).backward()
            should_update = step % args.accumulation_steps == 0 or step == len(train_loader)
            if should_update:
                if args.gradient_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            epoch_loss += float(loss.detach().cpu())
        scheduler.step()

        metric = validate(model, val_loader, device)
        row = {
            "epoch": epoch + 1,
            "trainLoss": epoch_loss / max(len(train_loader), 1),
            "map50_95": metric["map50_95"],
            "evaluatedClasses": metric["evaluatedClasses"],
            "learningRate": optimizer.param_groups[0]["lr"],
            "attentionLearningRate": optimizer.param_groups[1]["lr"] if len(optimizer.param_groups) > 1 else None,
            "inputMode": args.input_mode,
            "seconds": round(time.time() - started, 2),
        }
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        improved = metric["map50_95"] > best_map
        if improved:
            best_map = metric["map50_95"]
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        save_checkpoint(
            output / "last.pt",
            model,
            optimizer,
            scheduler,
            epoch,
            metric,
            config,
            best_map,
            epochs_without_improvement,
        )
        if improved:
            save_checkpoint(
                output / "best.pt",
                model,
                optimizer,
                scheduler,
                epoch,
                metric,
                config,
                best_map,
                epochs_without_improvement,
            )
            (output / "best_metrics.json").write_text(
                json.dumps(metric, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        print(
            f"epoch {epoch + 1}/{args.epochs} | loss={row['trainLoss']:.4f} | "
            f"mAP50-95={metric['map50_95']:.4f} | {row['seconds']:.1f}s"
        )
        if args.early_stopping_patience > 0 and epochs_without_improvement >= args.early_stopping_patience:
            print(f"连续 {epochs_without_improvement} 个 epoch 未提升，触发早停")
            break

    best_path = output / "best.pt"
    if best_path.is_file():
        artifacts = {
            "bestCheckpoint": str(best_path),
            "sha256": sha256_file(best_path),
            "bestMap50_95": best_map,
        }
        (output / "artifacts.json").write_text(
            json.dumps(artifacts, ensure_ascii=False, indent=2), encoding="utf-8"
        )


def parse_args() -> argparse.Namespace:
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", help="JSON 训练配置；命令行参数优先")
    known, _ = config_parser.parse_known_args()
    parser = argparse.ArgumentParser(
        description="训练 6 通道单模型三模态 Faster R-CNN 基线",
        parents=[config_parser],
    )
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", default="runs/train")
    parser.add_argument("--splits", default="runs/splits")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0, help="Windows 默认 0 最稳妥")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--min-size", type=int, default=800)
    parser.add_argument("--max-size", type=int, default=1333)
    parser.add_argument("--trainable-backbone-layers", type=int, default=3, choices=range(0, 6))
    parser.add_argument("--small-anchors", action="store_true", help="使用 16-256 的小目标 RPN 锚框")
    parser.add_argument("--modality-attention", action="store_true", help="启用恒等初始化的三模态空间/通道门控")
    parser.add_argument("--attention-hidden-channels", type=int, default=8)
    parser.add_argument("--attention-lr-multiplier", type=float, default=1.0)
    parser.add_argument("--flip-probability", type=float, default=0.5)
    parser.add_argument("--input-mode", choices=INPUT_MODES, default="all")
    parser.add_argument("--random-crop-probability", type=float, default=0.3)
    parser.add_argument("--min-crop-scale", type=float, default=0.7)
    parser.add_argument("--rgb-brightness", type=float, default=0.2)
    parser.add_argument("--infrared-contrast", type=float, default=0.15)
    parser.add_argument("--depth-noise-std", type=float, default=0.01)
    parser.add_argument("--modality-dropout-probability", type=float, default=0.1)
    parser.add_argument("--infrared-standardization-strength", type=float, default=0.0)
    parser.add_argument("--class-aware-sampling", action="store_true", help="温和过采样含稀有类别的图像")
    parser.add_argument("--class-aware-power", type=float, default=0.25)
    parser.add_argument("--max-sample-weight", type=float, default=2.5)
    parser.add_argument("--class-sample-boosts", default="", help="类别定向采样增益，例如 8:1.35,11:1.1")
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--accumulation-steps", type=int, default=1)
    parser.add_argument("--gradient-clip", type=float, default=10.0)
    parser.add_argument("--early-stopping-patience", type=int, default=12)
    parser.add_argument("--pretrained", choices=("none", "coco"), default="none")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--resume")
    parser.add_argument("--init-checkpoint", help="仅加载模型权重并使用全新的优化器与调度器")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    if known.config:
        values = load_json_config(known.config)
        valid_keys = {action.dest for action in parser._actions}
        unknown_keys = set(values) - valid_keys
        if unknown_keys:
            parser.error(f"配置文件包含未知字段：{sorted(unknown_keys)}")
        parser.set_defaults(**values)
    args = parser.parse_args()
    if args.accumulation_steps < 1:
        parser.error("accumulation_steps 必须 >= 1")
    if args.epochs < 1:
        parser.error("epochs 必须 >= 1")
    if args.resume and args.init_checkpoint:
        # A resume checkpoint already contains the full model and optimizer;
        # explicit --resume overrides an inherited warm-start default.
        args.init_checkpoint = None
    if args.class_aware_power < 0:
        parser.error("class_aware_power 必须 >= 0")
    if args.max_sample_weight < 1:
        parser.error("max_sample_weight 必须 >= 1")
    if args.attention_hidden_channels < 1:
        parser.error("attention_hidden_channels must be >= 1")
    if args.attention_lr_multiplier <= 0:
        parser.error("attention_lr_multiplier must be > 0")
    if not 0 <= args.infrared_standardization_strength <= 1:
        parser.error("infrared_standardization_strength must be in [0, 1]")
    try:
        parse_class_sample_boosts(args.class_sample_boosts)
    except ValueError as error:
        parser.error(str(error))
    if not 0 <= args.warmup_epochs < args.epochs:
        parser.error("warmup_epochs 必须满足 0 <= warmup_epochs < epochs")
    return args


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()
