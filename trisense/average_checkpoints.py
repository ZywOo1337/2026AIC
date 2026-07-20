from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import torch


ARCHITECTURE_FIELDS = (
    "num_classes",
    "input_channels",
    "min_size",
    "max_size",
    "small_anchors",
    "modality_attention",
    "attention_hidden_channels",
)


def average_state_dicts(states: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    if len(states) < 2:
        raise ValueError("at least two checkpoints are required")
    keys = set(states[0])
    if any(set(state) != keys for state in states[1:]):
        raise ValueError("checkpoint state dictionaries do not have identical keys")
    averaged: dict[str, torch.Tensor] = {}
    for key in states[0]:
        tensors = [state[key] for state in states]
        if any(tensor.shape != tensors[0].shape or tensor.dtype != tensors[0].dtype for tensor in tensors[1:]):
            raise ValueError(f"incompatible tensor for {key}")
        if tensors[0].is_floating_point():
            accumulator = torch.zeros_like(tensors[0], dtype=torch.float64)
            for tensor in tensors:
                accumulator.add_(tensor.to(dtype=torch.float64), alpha=1.0 / len(tensors))
            averaged[key] = accumulator.to(dtype=tensors[0].dtype)
        else:
            # Integer bookkeeping buffers (for example num_batches_tracked)
            # are not model weights and are unused during detector inference.
            averaged[key] = tensors[0].clone()
    return averaged


def average_checkpoints(checkpoint_paths: list[str], output_path: str) -> Path:
    if len(checkpoint_paths) < 2:
        raise ValueError("at least two checkpoints are required")
    checkpoints = [torch.load(path, map_location="cpu", weights_only=False) for path in checkpoint_paths]
    reference_config = checkpoints[0].get("config", {})
    for checkpoint in checkpoints[1:]:
        config = checkpoint.get("config", {})
        mismatches = {
            field: (reference_config.get(field), config.get(field))
            for field in ARCHITECTURE_FIELDS
            if reference_config.get(field) != config.get(field)
        }
        if mismatches:
            raise ValueError(f"checkpoint architectures differ: {mismatches}")

    combined = deepcopy(checkpoints[0])
    combined["model_state"] = average_state_dicts([checkpoint["model_state"] for checkpoint in checkpoints])
    combined.pop("optimizer_state", None)
    combined.pop("scheduler_state", None)
    combined["epoch"] = -1
    combined["metric"] = {}
    combined["training_state"] = {"averaged": True}
    combined["averaged_checkpoints"] = [str(Path(path).resolve()) for path in checkpoint_paths]
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(combined, target)
    return target


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Average compatible fine-tuned weights into one inference model (not prediction ensembling)"
    )
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    target = average_checkpoints(args.checkpoints, args.output)
    print(f"averaged checkpoint: {target.resolve()}")


if __name__ == "__main__":
    main()
