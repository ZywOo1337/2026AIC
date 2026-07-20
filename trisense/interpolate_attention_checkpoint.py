from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import torch


def interpolate(base_path: str, attention_path: str, output_path: str, alpha: float) -> Path:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    base = torch.load(base_path, map_location="cpu", weights_only=False)
    attention = torch.load(attention_path, map_location="cpu", weights_only=False)
    base_state = base["model_state"]
    attention_state = attention["model_state"]
    combined = deepcopy(attention)
    combined_state = combined["model_state"]

    for key, target in attention_state.items():
        if key in base_state:
            source = base_state[key]
            if source.shape != target.shape or source.dtype != target.dtype:
                raise ValueError(f"incompatible shared tensor: {key}")
            combined_state[key] = torch.lerp(source, target, alpha) if target.is_floating_point() else target.clone()
        elif key.endswith(("modality_logits", "spatial_attention.2.weight", "spatial_attention.2.bias")):
            # These tensors are exactly zero in the identity adapter, so scaling
            # them interpolates the learned gate towards the V2 identity model.
            combined_state[key] = target.mul(alpha)
        else:
            # The first spatial layer is invisible while the final layer is zero;
            # keep its learned feature basis and scale only the gate-producing layer.
            combined_state[key] = target.clone()

    combined.pop("optimizer_state", None)
    combined.pop("scheduler_state", None)
    combined["epoch"] = -1
    combined["metric"] = {}
    combined["training_state"] = {"interpolated": True, "alpha": alpha}
    combined["interpolation"] = {
        "base": str(Path(base_path).resolve()),
        "attention": str(Path(attention_path).resolve()),
        "alpha": alpha,
    }
    target_path = Path(output_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(combined, target_path)
    return target_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interpolate a V2 checkpoint with its attention fine-tune")
    parser.add_argument("--base", required=True)
    parser.add_argument("--attention", required=True)
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    target = interpolate(args.base, args.attention, args.output, args.alpha)
    print(f"interpolated checkpoint: {target.resolve()}")


if __name__ == "__main__":
    main()
