from __future__ import annotations

import math
import random
import warnings
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .constants import DEPTH_MAX_MM, DEPTH_MIN_MM, INPUT_MODES
from .dataset_io import SampleFiles, image_size, load_yolo_labels, scan_samples


def _read_id_list(path: str | Path | None) -> set[str] | None:
    if path is None:
        return None
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"样本列表不存在：{source}")
    return {line.strip() for line in source.read_text(encoding="utf-8-sig").splitlines() if line.strip()}


def _load_modalities(sample: SampleFiles) -> tuple[torch.Tensor, bool]:
    with Image.open(sample.visible) as image:
        visible = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    with Image.open(sample.infrared) as image:
        infrared = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    with Image.open(sample.depth) as image:
        depth_raw = np.asarray(image)

    metric_depth = depth_raw.dtype == np.uint16 and depth_raw.ndim == 2
    if metric_depth:
        depth = depth_raw.astype(np.float32)
        valid = (depth >= DEPTH_MIN_MM) & (depth <= DEPTH_MAX_MM)
        clipped = np.clip(depth, DEPTH_MIN_MM, DEPTH_MAX_MM)
        low = math.log1p(DEPTH_MIN_MM)
        high = math.log1p(DEPTH_MAX_MM)
        normalized_depth = (np.log1p(clipped) - low) / (high - low)
        normalized_depth[~valid] = 0.0
    else:
        if depth_raw.ndim == 3:
            depth_gray = depth_raw[..., :3].astype(np.float32).mean(axis=2)
        else:
            depth_gray = depth_raw.astype(np.float32)
        normalized_depth = np.clip(depth_gray / max(float(depth_gray.max()), 1.0), 0.0, 1.0)
        valid = depth_gray > 0

    height, width = visible.shape[:2]
    if infrared.shape != (height, width) or normalized_depth.shape != (height, width):
        raise ValueError(f"{sample.sample_id}: 三模态数组尺寸不一致")

    channels = np.concatenate(
        [
            visible.transpose(2, 0, 1),
            infrared[None, ...],
            normalized_depth.astype(np.float32)[None, ...],
            valid.astype(np.float32)[None, ...],
        ],
        axis=0,
    )
    return torch.from_numpy(np.ascontiguousarray(channels)), metric_depth


class TriModalDetectionDataset(Dataset):
    """返回 6 通道图像：RGB(3) + IR(1) + Depth(1) + ValidMask(1)。"""

    def __init__(
        self,
        data_root: str | Path,
        ids_file: str | Path | None = None,
        require_labels: bool = True,
        horizontal_flip_probability: float = 0.0,
        input_mode: str = "all",
        random_crop_probability: float = 0.0,
        min_crop_scale: float = 0.7,
        rgb_brightness: float = 0.0,
        infrared_contrast: float = 0.0,
        depth_noise_std: float = 0.0,
        modality_dropout_probability: float = 0.0,
        infrared_standardization_strength: float = 0.0,
    ) -> None:
        samples = scan_samples(data_root, require_labels=require_labels)
        selected_ids = _read_id_list(ids_file)
        if selected_ids is not None:
            by_id = {sample.sample_id: sample for sample in samples}
            missing = selected_ids - set(by_id)
            if missing:
                raise ValueError(f"列表中存在数据集未找到的 ID：{sorted(missing)[:10]}")
            samples = [by_id[sample_id] for sample_id in sorted(selected_ids)]
        if not samples:
            raise ValueError("筛选后数据集为空")
        self.samples = samples
        self.require_labels = require_labels
        self.horizontal_flip_probability = horizontal_flip_probability
        if input_mode not in INPUT_MODES:
            raise ValueError(f"input_mode 必须为 {INPUT_MODES} 之一")
        probability_fields = {
            "horizontal_flip_probability": horizontal_flip_probability,
            "random_crop_probability": random_crop_probability,
            "modality_dropout_probability": modality_dropout_probability,
            "infrared_standardization_strength": infrared_standardization_strength,
        }
        if any(not 0 <= value <= 1 for value in probability_fields.values()):
            raise ValueError(f"概率参数必须位于 [0,1]：{probability_fields}")
        if not 0 < min_crop_scale <= 1:
            raise ValueError("min_crop_scale 必须位于 (0,1]")
        if min(rgb_brightness, infrared_contrast, depth_noise_std) < 0:
            raise ValueError("光度与噪声强度不能为负数")
        self.input_mode = input_mode
        self.random_crop_probability = random_crop_probability
        self.min_crop_scale = min_crop_scale
        self.rgb_brightness = rgb_brightness
        self.infrared_contrast = infrared_contrast
        self.depth_noise_std = depth_noise_std
        self.modality_dropout_probability = modality_dropout_probability
        self.infrared_standardization_strength = infrared_standardization_strength
        self._warned_non_metric: set[str] = set()

    def __len__(self) -> int:
        return len(self.samples)

    def _apply_modalities_and_photometric(self, image: torch.Tensor) -> torch.Tensor:
        image = image.clone()
        if self.input_mode == "rgb":
            image[3:] = 0
        elif self.input_mode == "rgb_ir":
            image[4:] = 0
        elif self.input_mode == "rgb_depth":
            image[3] = 0

        if self.infrared_standardization_strength and self.input_mode in {"rgb_ir", "all"}:
            infrared = image[3]
            mean = infrared.mean()
            std = infrared.std(unbiased=False)
            if float(std) < 1e-4:
                standardized = torch.full_like(infrared, 0.50)
            else:
                standardized = torch.clamp((infrared - mean) * (0.20 / std) + 0.50, 0.0, 1.0)
            strength = self.infrared_standardization_strength
            image[3] = infrared * (1.0 - strength) + standardized * strength

        if self.rgb_brightness:
            factor = random.uniform(1 - self.rgb_brightness, 1 + self.rgb_brightness)
            image[:3] = torch.clamp(image[:3] * factor, 0.0, 1.0)
        if self.infrared_contrast and self.input_mode in {"rgb_ir", "all"}:
            factor = random.uniform(1 - self.infrared_contrast, 1 + self.infrared_contrast)
            mean = image[3].mean()
            image[3] = torch.clamp((image[3] - mean) * factor + mean, 0.0, 1.0)
        if self.depth_noise_std and self.input_mode in {"rgb_depth", "all"}:
            noise = torch.randn_like(image[4]) * self.depth_noise_std
            image[4] = torch.clamp(image[4] + noise * image[5], 0.0, 1.0)

        if self.modality_dropout_probability and random.random() < self.modality_dropout_probability:
            auxiliary = []
            if self.input_mode in {"rgb_ir", "all"}:
                auxiliary.append("infrared")
            if self.input_mode in {"rgb_depth", "all"}:
                auxiliary.append("depth")
            if auxiliary:
                selected = random.choice(auxiliary)
                if selected == "infrared":
                    image[3] = 0
                else:
                    image[4:6] = 0
        return image

    def _random_crop(self, image: torch.Tensor, boxes: torch.Tensor):
        if self.random_crop_probability == 0 or random.random() >= self.random_crop_probability:
            return image, boxes, torch.arange(len(boxes), dtype=torch.int64)
        height, width = image.shape[-2:]
        crop_height = max(2, round(height * random.uniform(self.min_crop_scale, 1.0)))
        crop_width = max(2, round(width * random.uniform(self.min_crop_scale, 1.0)))
        top = random.randint(0, height - crop_height)
        left = random.randint(0, width - crop_width)
        if not boxes.numel():
            return image[:, top : top + crop_height, left : left + crop_width], boxes, torch.zeros(0, dtype=torch.int64)

        center_x = (boxes[:, 0] + boxes[:, 2]) / 2
        center_y = (boxes[:, 1] + boxes[:, 3]) / 2
        keep = (center_x >= left) & (center_x <= left + crop_width) & (center_y >= top) & (center_y <= top + crop_height)
        keep_indices = torch.nonzero(keep, as_tuple=False).flatten()
        # 有标注图不允许随机裁成纯背景，避免对稀有类别造成额外丢失。
        if not keep_indices.numel():
            return image, boxes, torch.arange(len(boxes), dtype=torch.int64)
        cropped_boxes = boxes[keep_indices].clone()
        cropped_boxes[:, [0, 2]] = torch.clamp(cropped_boxes[:, [0, 2]] - left, 0, crop_width)
        cropped_boxes[:, [1, 3]] = torch.clamp(cropped_boxes[:, [1, 3]] - top, 0, crop_height)
        valid = (cropped_boxes[:, 2] - cropped_boxes[:, 0] >= 1) & (
            cropped_boxes[:, 3] - cropped_boxes[:, 1] >= 1
        )
        keep_indices = keep_indices[valid]
        cropped_boxes = cropped_boxes[valid]
        if not keep_indices.numel():
            return image, boxes, torch.arange(len(boxes), dtype=torch.int64)
        return image[:, top : top + crop_height, left : left + crop_width], cropped_boxes, keep_indices

    def __getitem__(self, index: int):
        sample = self.samples[index]
        width, height = image_size(sample)
        image, metric_depth = _load_modalities(sample)
        if not metric_depth and sample.sample_id not in self._warned_non_metric:
            warnings.warn(f"{sample.sample_id}: 深度图不是 16 位单通道毫米数据，已使用兼容归一化", stacklevel=2)
            self._warned_non_metric.add(sample.sample_id)

        labels = load_yolo_labels(sample.label, width, height) if self.require_labels else []
        boxes = torch.tensor(
            [[box["x1"], box["y1"], box["x2"], box["y2"]] for box in labels], dtype=torch.float32
        ).reshape(-1, 4)
        # TorchVision 检测器将 0 保留给背景，因此官方类别整体 +1。
        class_labels = torch.tensor([int(box["class_id"]) + 1 for box in labels], dtype=torch.int64)

        image = self._apply_modalities_and_photometric(image)
        image, boxes, keep_indices = self._random_crop(image, boxes)
        class_labels = class_labels[keep_indices]
        height, width = image.shape[-2:]

        if self.horizontal_flip_probability > 0 and random.random() < self.horizontal_flip_probability:
            image = torch.flip(image, dims=[2])
            if boxes.numel():
                old_x1 = boxes[:, 0].clone()
                old_x2 = boxes[:, 2].clone()
                boxes[:, 0] = width - old_x2
                boxes[:, 2] = width - old_x1

        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) if boxes.numel() else torch.zeros(0)
        target = {
            "boxes": boxes,
            "labels": class_labels,
            "image_id": torch.tensor([index], dtype=torch.int64),
            "area": area,
            "iscrowd": torch.zeros((len(class_labels),), dtype=torch.int64),
            "orig_size": torch.tensor([height, width], dtype=torch.int64),
        }
        return image, target, sample.sample_id


def detection_collate(batch):
    images, targets, sample_ids = zip(*batch, strict=True)
    return list(images), list(targets), list(sample_ids)
