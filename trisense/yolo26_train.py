from __future__ import annotations

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


def initialize_auxiliary_channels(trainer) -> None:
    """Give IR/depth channels a conservative RGB-derived initialization."""
    conv = trainer.model.model[0].conv
    if conv.weight.shape[1] != 6:
        raise RuntimeError(f"expected six input channels, got {conv.weight.shape[1]}")
    with torch.no_grad():
        rgb_mean = conv.weight[:, :3].mean(dim=1)
        conv.weight[:, 3].copy_(rgb_mean * 0.10)  # infrared
        conv.weight[:, 4].copy_(rgb_mean * 0.10)  # normalized depth
        conv.weight[:, 5].zero_()  # validity mask starts neutral
    print("Initialized auxiliary stem channels from pretrained RGB filters", flush=True)


def initialize_model(trainer, transfer_from: str | None) -> None:
    """Initialize auxiliary inputs or transfer every compatible tensor from a checkpoint."""
    if not transfer_from:
        initialize_auxiliary_channels(trainer)
        return

    source_path = Path(transfer_from).resolve()
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    source = YOLO(str(source_path)).model
    trainer.model.load(source)

    target_layers = trainer.model.model
    source_layers = source.model
    manual_count = 0
    if len(target_layers) == 30 and len(source_layers) == 24:
        # P4/P5 bottom-up neck layers keep the same tensor layouts but move
        # when the three P2 layers are inserted.
        for source_index, target_index in ((19, 25), (22, 28)):
            source_state = source_layers[source_index].state_dict()
            target_state = target_layers[target_index].state_dict()
            for key, value in source_state.items():
                if key in target_state and target_state[key].shape == value.shape:
                    target_state[key].copy_(value)
                    manual_count += 1

        # P2 adds level 0. Shift the trained P3/P4/P5 towers to levels 1/2/3.
        source_detect_state = source_layers[-1].state_dict()
        target_detect_state = target_layers[-1].state_dict()
        for tower in ("cv2", "cv3", "one2one_cv2", "one2one_cv3"):
            for source_level in range(3):
                source_prefix = f"{tower}.{source_level}."
                target_prefix = f"{tower}.{source_level + 1}."
                for key, value in source_detect_state.items():
                    if not key.startswith(source_prefix):
                        continue
                    target_key = target_prefix + key[len(source_prefix) :]
                    if target_key in target_detect_state and target_detect_state[target_key].shape == value.shape:
                        target_detect_state[target_key].copy_(value)
                        manual_count += 1
        target_layers[-1].load_state_dict(target_detect_state)

    del source
    print(
        f"Transferred compatible tensors from {source_path}; "
        f"manually remapped {manual_count} P2-neck/detect tensors",
        flush=True,
    )


def train(args: argparse.Namespace):
    model = YOLO(args.model)
    model.add_callback(
        "on_pretrain_routine_end",
        lambda trainer: initialize_model(trainer, args.transfer_from),
    )
    return model.train(
        data=str(Path(args.data).resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(Path(args.project).resolve()),
        name=args.name,
        exist_ok=True,
        pretrained=True,
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=args.lrf,
        momentum=args.momentum,
        warmup_epochs=args.warmup_epochs,
        weight_decay=args.weight_decay,
        box=args.box,
        cls=args.cls,
        dfl=args.dfl,
        patience=args.patience,
        amp=True,
        cache=args.cache,
        plots=args.plots,
        seed=args.seed,
        deterministic=True,
        max_det=100,
        cos_lr=True,
        close_mosaic=min(args.close_mosaic, args.epochs),
        mosaic=args.mosaic,
        mixup=args.mixup,
        multi_scale=args.multi_scale,
        degrees=0.0,
        translate=args.translate,
        scale=args.scale,
        shear=0.0,
        perspective=0.0002,
        flipud=0.0,
        fliplr=args.fliplr,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
        end2end=False,
        verbose=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a six-channel YOLO26 detector")
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", default="yolo26m.pt")
    parser.add_argument(
        "--transfer-from",
        default=None,
        help="checkpoint whose compatible tensors are loaded after the 6-channel model is built",
    )
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="0")
    parser.add_argument("--project", default="runs/yolo26")
    parser.add_argument("--name", default="multispectral_m_960")
    parser.add_argument("--patience", type=int, default=18)
    parser.add_argument("--close-mosaic", type=int, default=10)
    parser.add_argument("--mosaic", type=float, default=1.0)
    parser.add_argument("--mixup", type=float, default=0.10)
    parser.add_argument("--multi-scale", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--optimizer", default="auto")
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--lrf", type=float, default=0.01)
    parser.add_argument("--momentum", type=float, default=0.937)
    parser.add_argument("--warmup-epochs", type=float, default=3.0)
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument("--box", type=float, default=7.5)
    parser.add_argument("--cls", type=float, default=0.5)
    parser.add_argument("--dfl", type=float, default=1.5)
    parser.add_argument("--translate", type=float, default=0.10)
    parser.add_argument("--scale", type=float, default=0.50)
    parser.add_argument("--fliplr", type=float, default=0.5)
    parser.add_argument("--cache", default=False)
    parser.add_argument("--plots", action="store_true")
    return parser.parse_args()


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()
