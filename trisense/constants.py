from __future__ import annotations

CLASS_NAMES = (
    "person",
    "boat",
    "animal",
    "seat",
    "sign",
    "bicycle",
    "car",
    "ball",
    "light",
    "garbage can",
    "uav",
    "tricycle",
)

CLASS_NAMES_ZH = (
    "行人",
    "船",
    "动物",
    "座椅",
    "标识",
    "双轮车",
    "四轮汽车",
    "球",
    "灯",
    "垃圾箱",
    "无人机",
    "三轮车",
)

NUM_CLASSES = len(CLASS_NAMES)
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
DEPTH_MIN_MM = 300.0
DEPTH_MAX_MM = 20_000.0
MAX_PREDICTIONS_PER_IMAGE = 100
INPUT_MODES = ("rgb", "rgb_ir", "rgb_depth", "all")
