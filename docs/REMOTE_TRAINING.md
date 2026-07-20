# 远程 GPU 训练

本仓库不要求在代码提交者的电脑上训练。云主机只需能够访问官方数据目录，并安装与设备兼容的 PyTorch 2.11.0、TorchVision 0.26.0。

## 1. 准备环境

```bash
git clone https://github.com/junanxx9527-rgb/AiC-UrbanMultiDet.git
cd AiC-UrbanMultiDet
python3.12 -m venv .venv
source .venv/bin/activate

# 先按云平台 CUDA 版本安装匹配的 torch/torchvision，再安装本项目。
python -m pip install -e . --no-deps
python -m pip install "numpy>=2.1,<3" "Pillow>=11,<13"
python -m trisense.smoke --forward --train-forward
```

不要把官方数据复制进 Git 仓库。推荐挂载到 `/workspace/datasets/official_train` 或云磁盘目录。

## 2. 一键基线训练

```bash
export TRISENSE_DATA=/workspace/datasets/official_train
export TRISENSE_RUN_ROOT=/workspace/outputs/trisense
bash scripts/run_cloud_suite.sh
```

脚本依次执行环境检查、数据质量分析、无泄漏划分、全模态基线训练和实验汇总。

每次独立实验应使用新的 `TRISENSE_RUN_ROOT`。若目录已有训练日志或权重，训练器会拒绝覆盖；需要续训时应直接执行 `trisense-train ... --resume /path/to/last.pt`。

## 3. 四组模态消融

```bash
export TRISENSE_DATA=/workspace/datasets/official_train
export TRISENSE_RUN_ROOT=/workspace/outputs/trisense-ablation
export TRISENSE_SUITE=ablation
export TRISENSE_SEED=42
bash scripts/run_cloud_suite.sh
```

支持的环境变量：

| 变量 | 默认值 | 用途 |
|---|---|---|
| `TRISENSE_DATA` | 必填 | 官方训练集目录 |
| `TRISENSE_RUN_ROOT` | `runs/cloud` | 权重、日志和报告输出目录 |
| `TRISENSE_SUITE` | `baseline` | `baseline` 或 `ablation` |
| `TRISENSE_SEED` | `42` | 划分和训练随机种子 |
| `TRISENSE_VAL_RATIO` | `0.2` | 验证集比例 |
| `TRISENSE_PYTHON_BIN` | `python` | 指定虚拟环境 Python |

## 4. 取回成果

训练完成后重点下载：

```text
data-report/data_report.md
experiments/*/best.pt
experiments/*/best_metrics.json
experiments/*/train_config.json
experiments/*/runtime.json
experiments/*/artifacts.json
summary/experiments.csv
summary/experiments.md
```

`runs/`、权重和数据均已被 `.gitignore` 排除。模型权重如需公开，应通过独立的 GitHub Release 或比赛允许的模型存储发布，不应直接提交进 Git 历史。
