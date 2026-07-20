from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from .constants import NUM_CLASSES

INPUT_CHANNELS = 6


def configure_backbone_trainability(model, trainable_layers: int, train_stem: bool = True) -> None:
    """Freeze ResNet stages consistently, including checkpoint-only warm starts."""
    if trainable_layers not in range(0, 6):
        raise ValueError("trainable_layers must be in [0, 5]")
    stage_names = ["layer4", "layer3", "layer2", "layer1"][: min(trainable_layers, 4)]
    if trainable_layers == 5:
        stage_names.extend(["conv1", "bn1"])
    for name, parameter in model.backbone.body.named_parameters():
        parameter.requires_grad = any(name.startswith(stage) for stage in stage_names)
    if train_stem:
        for parameter in model.backbone.body.conv1.parameters():
            parameter.requires_grad = True


class ModalityGatedConv2d(nn.Conv2d):
    """Six-channel stem with identity-initialized tri-modal spatial gating.

    The inherited ``weight`` keeps the same state-dict key as a normal Conv2d,
    so V1/V2 checkpoints can warm-start this module without remapping conv1.
    """

    def __init__(self, *args, attention_hidden_channels: int = 8, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if attention_hidden_channels < 1:
            raise ValueError("attention_hidden_channels must be >= 1")
        self.modality_logits = nn.Parameter(torch.zeros(3))
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(4, attention_hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(attention_hidden_channels, 3, kernel_size=1),
        )
        # 2 * sigmoid(0) == 1: enabling the adapter initially changes nothing.
        nn.init.zeros_(self.spatial_attention[-1].weight)
        nn.init.zeros_(self.spatial_attention[-1].bias)

    def modality_gates(self, image: torch.Tensor) -> torch.Tensor:
        if image.shape[1] != INPUT_CHANNELS:
            raise ValueError(f"expected {INPUT_CHANNELS} input channels, got {image.shape[1]}")
        summaries = torch.cat(
            [image[:, :3].mean(dim=1, keepdim=True), image[:, 3:4], image[:, 4:5], image[:, 5:6]],
            dim=1,
        )
        spatial = 2.0 * torch.sigmoid(self.spatial_attention(summaries))
        global_gate = 3.0 * torch.softmax(self.modality_logits, dim=0).view(1, 3, 1, 1)
        return spatial * global_gate

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        gates = self.modality_gates(image)
        fused = torch.cat(
            [
                image[:, :3] * gates[:, 0:1],
                image[:, 3:4] * gates[:, 1:2],
                image[:, 4:6] * gates[:, 2:3],
            ],
            dim=1,
        )
        return F.conv2d(fused, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)


def build_model(
    num_classes: int = NUM_CLASSES,
    pretrained: bool = False,
    min_size: int = 800,
    max_size: int = 1333,
    trainable_backbone_layers: int = 3,
    small_anchors: bool = False,
    modality_attention: bool = False,
    attention_hidden_channels: int = 8,
):
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
    # TorchVision 只有在使用预训练权重时才支持冻结部分随机主干；随机初始化时训练全部层。
    effective_trainable_layers = trainable_backbone_layers if pretrained else None
    model = fasterrcnn_resnet50_fpn_v2(
        weights=weights,
        weights_backbone=None,
        min_size=min_size,
        max_size=max_size,
        box_detections_per_img=100,
        trainable_backbone_layers=effective_trainable_layers,
    )
    if small_anchors:
        # The v2 TorchVision factory creates its RPN head internally. Keeping
        # three anchors per location lets us replace only the generator while
        # retaining pretrained, checkpoint-compatible RPN head parameters.
        model.rpn.anchor_generator = AnchorGenerator(
            sizes=((16,), (32,), (64,), (128,), (256,)),
            aspect_ratios=((0.5, 1.0, 2.0),) * 5,
        )

    old_conv = model.backbone.body.conv1
    conv_type = ModalityGatedConv2d if modality_attention else nn.Conv2d
    conv_options = {"attention_hidden_channels": attention_hidden_channels} if modality_attention else {}
    new_conv = conv_type(
        INPUT_CHANNELS,
        old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=False,
        **conv_options,
    )
    with torch.no_grad():
        new_conv.weight[:, :3] = old_conv.weight
        mean_weight = old_conv.weight.mean(dim=1, keepdim=True)
        new_conv.weight[:, 3:] = mean_weight.repeat(1, INPUT_CHANNELS - 3, 1, 1)
    model.backbone.body.conv1 = new_conv

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes + 1)
    model.transform.image_mean = [0.485, 0.456, 0.406, 0.50, 0.50, 0.50]
    model.transform.image_std = [0.229, 0.224, 0.225, 0.25, 0.25, 0.50]
    configure_backbone_trainability(model, trainable_backbone_layers, train_stem=True)
    return model


def load_checkpoint_model(checkpoint_path: str, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint.get("config", {})
    model = build_model(
        num_classes=int(config.get("num_classes", NUM_CLASSES)),
        pretrained=False,
        min_size=int(config.get("min_size", 800)),
        max_size=int(config.get("max_size", 1333)),
        trainable_backbone_layers=int(config.get("trainable_backbone_layers", 3)),
        small_anchors=bool(config.get("small_anchors", False)),
        modality_attention=bool(config.get("modality_attention", False)),
        attention_hidden_channels=int(config.get("attention_hidden_channels", 8)),
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    return model, checkpoint
