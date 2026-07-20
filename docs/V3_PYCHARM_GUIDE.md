# 第三版：PyCharm 训练与提交流程

第三版不会做预测投票或多模型框融合。主线仍是一个 Faster R-CNN 模型，只在 6 通道输入端加入轻量三模态门控，并继续从第二版最佳权重训练。

## 1. 第三版改动

- `ModalityGatedConv2d`：根据当前图像学习 RGB、红外、深度的全局权重与空间权重。
- 恒等初始化：加载第二版时门控值为 1，原 `conv1.weight` 能直接复用。
- 红外标准化：以 0.25 强度温和统一不同场景的红外亮度/对比度，训练、验证和推理自动保持一致。
- 定向采样：降低过采样强度，同时给当前弱项 `light`（类别 8）额外 1.35 倍采样增益。
- 新门控参数使用基础学习率的 5 倍，主干仍用低学习率微调。
- 新增验证集阈值扫描命令，不要直接假设第三版仍以 0.001 为最优阈值。

配置文件：`configs/third_submission.json`

## 2. 推荐环境

### 方案 A：直接使用当前已验证的解释器（推荐）

在 PyCharm 中打开：

`E:\2026_suanfa_master\AiC-UrbanMultiDet-main`

依次进入 `File -> Settings -> Project -> Python Interpreter -> Add Interpreter -> Existing`，选择：

`D:\anaconda\python.exe`

这个解释器已经成功完成第二版训练，主要版本是：

- Python 3.12.7
- PyTorch 2.5.1
- TorchVision 0.20.1
- CUDA 12.1

在 PyCharm Terminal 中执行一次：

```powershell
D:\anaconda\python.exe -m pip install -e . --no-deps
```

### 方案 B：创建独立 Conda 环境

```powershell
conda create -n aic2026-v3 python=3.12.7 -y
conda activate aic2026-v3
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install numpy==2.1.3 Pillow==11.0.0 pytest==8.3.5
python -m pip install -e . --no-deps
```

然后把 PyCharm 项目解释器切换到 `aic2026-v3`。不要同时混用系统 Python、Conda Python 和用户目录中的另一套 Torch。

验证 CUDA：

```powershell
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

最后应显示 `True` 和 `NVIDIA GeForce RTX 4060 Laptop GPU`。

## 3. 在 PyCharm 建立训练配置

打开 `Run -> Edit Configurations -> + -> Python`：

- Name：`Train V3`
- Run kind：`Module name`
- Module name：`trisense.train`
- Working directory：`E:\2026_suanfa_master\AiC-UrbanMultiDet-main`
- Python interpreter：选择上一步的解释器
- Environment variables：`KMP_DUPLICATE_LIB_OK=TRUE;PYTHONNOUSERSITE=1`
- Parameters：

```text
--config configs/third_submission.json --data "E:\2026_suanfa_master\初赛数据集-面向城市场景的多模态目标检测\训练集\AIC2026_Train_2000" --splits runs/splits --output runs/third_submission
```

运行后主要产物：

- `runs/third_submission/best.pt`
- `runs/third_submission/last.pt`
- `runs/third_submission/best_metrics.json`
- `runs/third_submission/metrics.jsonl`

不要把输出目录设为 `runs/second_submission`，否则会覆盖第二版。程序也会主动拒绝覆盖已有训练产物。

如果 PyCharm 被关闭，可用以下参数从最后一轮恢复：

```text
--config configs/third_submission.json --data "E:\2026_suanfa_master\初赛数据集-面向城市场景的多模态目标检测\训练集\AIC2026_Train_2000" --splits runs/splits --output runs/third_submission --resume runs/third_submission/last.pt
```

显式传入 `--resume` 时，程序会自动忽略配置中继承的 `init_checkpoint`，无需手工修改 JSON。

## 4. 训练完成后扫描置信度阈值

建立第二个 PyCharm Python 配置：

- Name：`Tune V3 Threshold`
- Module name：`trisense.tune_threshold`
- Parameters：

```text
--data "E:\2026_suanfa_master\初赛数据集-面向城市场景的多模态目标检测\训练集\AIC2026_Train_2000" --checkpoint runs/third_submission/best.pt --splits runs/splits --thresholds 0.0005,0.001,0.002,0.003,0.005,0.01,0.02 --output runs/third_submission/threshold_sweep.json --workers 2
```

打开生成的 `threshold_sweep.json`，读取 `selectedThreshold`。不要只看预测框数量，要以 `selectedMap50_95` 为准。

## 5. 测试集推理并生成 ZIP

假设扫描得到的最佳阈值仍为 `0.001`，建立配置：

- Name：`Infer V3`
- Module name：`trisense.infer`
- Parameters：

```text
--data "E:\2026_suanfa_master\初赛数据集-面向城市场景的多模态目标检测\测试集\AIC2026_PHASE_1_1000" --checkpoint runs/third_submission/best.pt --output runs/third_submission/predictions --zip runs/third_submission/submission_phase1_v3.zip --confidence 0.001 --workers 2 --device auto
```

把 `--confidence` 替换为阈值扫描实际选中的值。推理完成后再独立复检：

```powershell
python -m trisense.submission `
  --data "E:\2026_suanfa_master\初赛数据集-面向城市场景的多模态目标检测\测试集\AIC2026_PHASE_1_1000" `
  --predictions runs/third_submission/predictions
```

## 6. 可选：单权重平均，不做预测集成

文献中的 model soup 是在参数空间平均兼容模型，最后仍输出一个检查点，推理时间不增加。若你愿意再训练一个相同结构、不同随机种子的第三版：

```powershell
python -m trisense.train --config configs/third_submission.json `
  --data "E:\2026_suanfa_master\初赛数据集-面向城市场景的多模态目标检测\训练集\AIC2026_Train_2000" `
  --splits runs/splits --output runs/third_seed46 --seed 46

python -m trisense.average_checkpoints `
  --checkpoints runs/third_submission/best.pt runs/third_seed46/best.pt `
  --output runs/third_soup/best.pt
```

平均后的权重必须重新运行阈值扫描，再与两个单模型的验证 mAP 比较。只有平均权重更高才使用。

重要：赛事明确禁止多模型投票/预测框平均。参数平均是否被组委会归入“平均法”存在解释空间，因此默认不要提交 soup 版本；应先向组委会确认。绝对不要做两个 ZIP 预测结果的 WBF、NMS 合并或分数平均。

## 7. 建议的实验顺序

1. 先只运行 `third_submission.json`，与第二版 0.3461206 的本地调优指标比较。
2. 若第三版低于第二版，不要提交；第二版 40.2100 仍是可靠回退版本。
3. 若第三版更高，做阈值扫描后生成 V3 ZIP，先提交单模型版本。
4. 有额外时间再训练 seed 46；权重平均仅作为需要赛方确认的可选实验。

## 8. 设计依据

- [CSSA：Channel Switching and Spatial Attention（CVPRW 2023）](https://openaccess.thecvf.com/content/CVPR2023W/PBVS/html/Cao_Multimodal_Object_Detection_by_Channel_Switching_and_Spatial_Attention_CVPRW_2023_paper.html)：轻量空间注意力能以较低计算开销融合可见光与红外。
- [RGB-X Scene-Specific Fusion（WACV 2024）](https://openaccess.thecvf.com/content/WACV2024/html/Deevi_RGB-X_Object_Detection_via_Scene-Specific_Fusion_Modules_WACV_2024_paper.html)：场景自适应融合适合不同模态可靠性随环境变化的问题。
- [Model Soups（ICML 2022）](https://proceedings.mlr.press/v162/wortsman22a.html)：兼容微调模型的权重平均可以得到一个推理成本不增加的模型。
- [Focal Loss（ICCV 2017）](https://openaccess.thecvf.com/content_iccv_2017/html/Lin_Focal_Loss_for_ICCV_2017_paper.html)：困难样本与类别失衡需要专门处理。第三版暂不侵入 TorchVision ROI 损失，而采用风险更低的定向采样。
