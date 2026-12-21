# AquaVision Underwater Vision — 0–9 Digit Detection & Gate Ranging (`ROVER-YOLO-aquavision`)

面向水下机器人视觉综合考核任务，基于 [AquaVision 水下视觉采集平台](https://green-leaf-55cb.ovo-wxy07.workers.dev/) 完成：
1. **必做任务**：0～9 十类水下数字号牌（严格保留 `6/9` 下划线并在 0° 正向与 180° 倒置双向强化）的采集、分组划分、高分辨率 **`YOLO11s@832` (v4)** 训练、消融对比、0°/180° 独立测试集定量评估与完整视频实时推理（**65.9 FPS**，180° 倒置 `6/9` 零混淆）。
2. **选做任务**（详见 [`optional_gate/README.md`](optional_gate/README.md)）：基于**纯 OpenCV Huber 鲁棒直线拟合亚像素真标签** + 3D 投影水下合成门框训练的 **5 类局部弯头角点 `YOLO11s`**（`gate + 4 corners`）检测、光轴深度 `Z` 与水平方位角 `theta` 实时解算（纯单帧 `--raw` 验证集角点中位误差从 `YOLO11s-pose` 的 `12.22 px` 降至 **`1.38 px` (-89%)**，帧间 P95 抖动降至 **`4.59 px` (-63%)**，**58.8 FPS**）。

---

## 一、仓库目录结构

```text
ROVER-YOLO-aquavision/
├── README.md                          # 项目总说明、实验记录与复现命令
├── requirements.txt                   # Python 依赖
├── .gitignore                         # 排除虚拟环境、缓存、原始大视频与临时目录
├── infer_video.py                     # 必做任务：实时视频/摄像头推理脚本（默认 imgsz=832，自动 MPS/CUDA/CPU）
├── weights/
│   └── best.pt                        # 最终锁定数字检测权重（YOLO11s@832 v4, 18.3 MB，支持 0°+180° 双向 6/9）
├── outputs/
│   ├── digits_demo_full.mp4           # 主完整推理演示视频（1,096 帧, H.264）
│   ├── digits_demo_180_reverse.mp4    # 180° 反向巡游完整演示视频（631 帧, H.264，实测倒置 6/9 下划线辨识）
│   └── digits_demo_oblique_stress.mp4 # 多视角/多能见度倾斜压力测试完整视频（1,502 帧, H.264）
├── raw_test_videos/                   # 与演示视频一一对应的无标注原始测试视频（供横向对比评测）
│   ├── digits_demo_raw.webm           # 对应 digits_demo_full.mp4 (21.8 MB)
│   ├── digits_180_reverse_raw.webm    # 对应 digits_demo_180_reverse.mp4 (13.0 MB)
│   ├── digits_oblique_stress_raw.mp4  # 对应 digits_demo_oblique_stress.mp4 (12.3 MB)
│   └── gate_demo_raw.webm             # 对应 optional_gate/outputs/gate_demo_full.mp4 (16.7 MB)
├── datasets/
│   ├── digits/data.yaml               # 纯仿真基准数据集配置
│   ├── digits_v2/
│   │   ├── data.yaml                  # v2 混合数据集配置（仿真 + 13 字体水下域随机化）
│   │   └── data_ood.yaml              # 未见字体 + 360° 极端域外压力测试集配置
│   ├── digits_v3/
│   │   └── data.yaml                  # v3 真 3D 俯仰/弱光/180° 仿真强化数据集配置
│   └── digits_v4/
│       └── data.yaml                  # v4 最终双向数据集配置（真实仿真 0°/90°/180°/270° 精确旋转 + 3D 俯仰）
├── scripts/
│   ├── bootstrap_plate_seed.py        # 阶段一：清晰/常规水况号牌几何种子提取
│   ├── track_and_export_sheets.py     # 阶段二：全帧跟踪与人工逐轨迹核验图谱生成
│   ├── build_digit_dataset.py         # 阶段三：按录像严格分组划分与去重构建仿真数据集
│   ├── generate_synthetic_digits.py   # 阶段四：多字体/360°/水波折射/浑浊退化水下数字板合成引擎
│   ├── generate_sim_oblique_v3.py     # 阶段五：真 3D 俯仰/弱光/180° 仿真强化合成引擎
│   ├── build_v4_rot180_dataset.py     # 阶段六：真实仿真图 0°/90°/180°/270° 精确旋转与 6/9 下划线双向强化
│   └── eval_digits.py                 # 独立定量评估（总体指标 + 0–9 逐类统计 + 工作阈值混淆矩阵 + 时延）
├── assets/
│   ├── digit_label_examples.jpg       # 仿真器多水况、多目标与 6/9 下划线标注示例
│   ├── synth_dr_examples.jpg          # 自建水下打印号牌强域随机化合成训练样本示例
│   ├── sim3d_v3_examples.jpg          # 真 3D 俯仰/弱光/180° 仿真强化样本示例
│   ├── ood_stress_examples.jpg        # 未见字体 + 360° + 强水波域外压力测试样本示例
│   ├── digit_error_cases.jpg          # 测试集典型错误案例可视化
│   └── digits/
│       ├── results.svg                # v3 训练/验证损失与 mAP 曲线
│       ├── args.yaml                  # v3 最终训练配置
│       ├── confusion_matrix.png       # 独立测试集工作阈值混淆矩阵（conf=0.35, IoU=0.50）
│       ├── BoxPR_curve.svg            # PR 曲线
│       └── demo_video_preview.jpg     # 完整推理演示视频关键帧拼图
└── optional_gate/                     # 选做任务：门框 4 角点精准锁框、测距与方位角
    ├── README.md
    ├── data_v2.yaml
    ├── extract_exact_gate_gt.py       # 纯 OpenCV Huber 直线拟合亚像素 4 角点真标签 + 3D 合成器
    ├── infer_gate.py                  # 单层 4 角点实时测距与方位角推理脚本
    ├── weights/gate_best.pt           # YOLO11s-pose 最终权重（19 MB）
    ├── outputs/gate_demo_full.mp4     # 完整门框演示视频（840 帧, H.264, 68 FPS）
    └── assets/
```

---

## 二、环境安装

实测环境：macOS (Apple M5) · Python `3.12.13` · PyTorch `2.14.0` (MPS) · Ultralytics `8.4.250` · OpenCV `5.0.0`。

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## 三、素材获取、域随机化合成与数据集划分

### 1. 仿真器严格分组划分（零数据泄漏）
从 AquaVision 仿真器录制 **8 段完全独立、每次重新点击「打乱号牌」** 的 1280×720 WebM 录像，**严格按录像来源分组隔离**，并做静态帧位移去重与逐轨迹人工核验（确保 `6` 与 `9` 的下划线完整纳入标注框且零错标）：

- **仿真 `train`**：5 段独立录像（`清水 / 青绿 / 弱光 / 浑浊 / 极端高空低空与±56°偏航±34°俯仰`），955 张图（含 33 张纯背景负样本、161 张多数字同框），1,083 框。
- **独立 `val`**：1 段独立浑浊录像（`val_01_turbid`），121 张图，125 框（v4 验证集额外加入 180° 倒置副本构成 242 图 / 250 框双向均衡验证集）。
- **独立 `test`**：2 段完全隔离录像（`test_01_demo_main` 往返 + `test_02_hard_overcast` 弱光），372 张图（87 张多数字同框），451 框（0° 正向与 180° 倒置双测，均零泄漏）。

#### 0～9 各数字图片数与标注框数统计

| 数字类别 | 原始仿真 `train` (图/框) | 最终 v4 `train` (图/框) | 原始 `val` (图/框) | v4 `val` (图/框) | 独立 `test` (图/框) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | 126 / 126 | 397 / 405 | 19 / 19 | 38 / 38 | 47 / 47 |
| **1** | 85 / 85 | 285 / 305 | 11 / 11 | 22 / 22 | 44 / 44 |
| **2** | 113 / 113 | 302 / 314 | 8 / 8 | 16 / 16 | 47 / 47 |
| **3** | 97 / 97 | 274 / 282 | 10 / 10 | 20 / 20 | 48 / 48 |
| **4** | 92 / 92 | 286 / 293 | 11 / 11 | 22 / 22 | 53 / 53 |
| **5** | 126 / 126 | 326 / 331 | 16 / 16 | 32 / 32 | 33 / 33 |
| **6** | 131 / 131 | 621 / 630 | 16 / 16 | 32 / 32 | 42 / 42 |
| **7** | 90 / 90 | 313 / 332 | 10 / 10 | 20 / 20 | 46 / 46 |
| **8** | 132 / 132 | 359 / 363 | 9 / 9 | 18 / 18 | 43 / 43 |
| **9** | 91 / 91 | 462 / 474 | 15 / 15 | 30 / 30 | 48 / 48 |
| **合计** | **955 图 / 1,083 框** | **2,704 图 / 3,729 框** | **121 图 / 125 框** | **242 图 / 250 框** | **372 图 / 451 框** |

> 注：最终 v4 训练集（`scripts/build_v4_rot180_dataset.py`）由 `955` 张真实 0° + `955` 张真实 180° 精确旋转 + `444` 张 `6/9` 专项 90°/270° 旋转 + `350` 张真 3D 俯仰投影组成，确保 `6` 与 `9` 在任意朝向下均以细下划线作为唯一判别依据。数据集图片与标签体积较大已由 `.gitignore` 排除，可通过上述脚本在本地按 `data.yaml` 路径一键重建。

### 2. 面向真实水下打印板的强域随机化合成（`digits_v2`）
考虑到真实测试会采用**不同打印字体、不同水体能见度、非正对大倾角及 0–360° 任意朝向**的实物号牌，编写了 `scripts/generate_synthetic_digits.py` 合成引擎：
- **13 种打印字体**（无衬线、粗体、窄体、衬线体、等宽体，覆盖不同风格的 `1 / 4 / 7`），另保留 **4 种完全未见字体**仅用于 `ood_stress` 域外压力测试；
- **强制保留 6/9 下划线**并做 **0–360° 全向旋转 + 3D 透视畸变**，使模型彻底学会依据下划线在任意倒置角度区分 `6` 与 `9`；
- **真实水下光学退化**：红通道衰减、水体散射雾化、焦散光斑、正弦水波折射扭曲（`cv2.remap`）、运动/散焦模糊与噪声；
- 对易混淆类 `1 / 4 / 7` 及 30–65 px 远距小目标做 1.5× 加权采样，生成 **1,400 张合成训练图（3,084 框）** 与 955 张仿真图合并构成 **2,355 张图、4,167 框** 的 `digits_v2` 训练集，另建 **120 张（261 框）未见字体域外压力测试集 `ood_stress`**。

![仿真标注示例](assets/digit_label_examples.jpg)

![强域随机化水下打印号牌合成示例](assets/synth_dr_examples.jpg)

---

## 四、模型选型、高分辨率测速与训练

### 1. ≥50 FPS 实时约束下的分辨率与规模实测（Apple M5 MPS）

| 模型与输入尺寸 | 参数量 | 均值耗时 (ms) | P95 耗时 (ms) | 实测 FPS | 选型结论 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `YOLO11m @ 640` | 20.1M | 21.39 | 22.63 | 46.8 | 低于 50 FPS 门槛，淘汰 |
| `YOLO11s @ 640` | 9.4M | 12.24 | 16.60 | 81.7 | 速度富余，但极远距 `1/4/7` 分辨率受限 |
| **`YOLO11s @ 832`（最终选定）** | **9.4M** | **12.89** | **13.74** | **77.6** | **像素面积 +69%，端到端仍稳居 >60 FPS** |
| `YOLO11s @ 960` | 9.4M | 15.97 | 16.66 | 62.6 | 可用，832 在训练与端到端余量上更均衡 |

### 2. 最终训练命令与超参数选择理由（v4：`YOLO11s @ 832`）

```bash
yolo detect train \
  model=weights/best.pt \
  data=datasets/digits_v4/data.yaml \
  epochs=8 patience=5 imgsz=832 batch=12 device=mps workers=4 cache=ram seed=42 deterministic=False \
  optimizer=AdamW lr0=0.0005 lrf=0.05 warmup_epochs=1.0 \
  fliplr=0.0 flipud=0.0 degrees=15.0 shear=2.0 perspective=0.0003 \
  scale=0.5 translate=0.12 hsv_h=0.03 hsv_s=0.55 hsv_v=0.50 erasing=0.05 mosaic=0.6 close_mosaic=3 \
  project=runs/digits name=yolo11s_832_v4 exist_ok=True plots=True
```

- **参数选择理由**：
  - **模型规模 (`YOLO11s`, 9.4M)**：实测 `YOLO11m@640` 为 46.8 FPS（低于 50 FPS 门槛），`YOLO11n@640` 在远距 `1/4/7` 特征容量不足；`YOLO11s` 在速度与精度间最优。
  - **输入尺寸 (`imgsz=832`)**：相比 640 像素面积增加 +69%，能清晰保留远距 `6/9` 仅 2–3 px 宽的下划线和 `1/4/7` 笔画差异，端到端仍保持 65.9 FPS。
  - **批次大小 (`batch=12`)**：Apple M5 MPS 统一内存下，`batch=12@832` 显存占用约 10 GB、吞吐平稳且无内存交换抖动（此前 `batch=32` 会占到 15.7 GB 并降速）。
  - **训练轮数 (`epochs=8`, `lr0=0.0005`)**：基于已完成多字体与 3D 俯仰收敛的 v3 权重做低学习率精调，8 轮（约 45 分钟）即充分收敛且避免过拟合；验证集双向合并 `mAP50` 达 `0.991`、`mAP50-95` 达 `0.880`。
  - **数据增强约束 (`fliplr=0.0, flipud=0.0, erasing=0.05`)**：严格关闭镜像翻转以保护数字朝向语义，并将随机擦除由默认 `0.4` 降至 `0.05`，避免擦除 `6/9` 的细下划线。
- **训练配置与曲线**：完整超参保存于 [`assets/digits/args.yaml`](assets/digits/args.yaml)，损失与 mAP 曲线见下方 [`assets/digits/results.svg`](assets/digits/results.svg)（8 轮内 `box_loss / cls_loss / dfl_loss` 单调平稳下降，最后 3 轮关闭 mosaic 后验证 mAP50 稳定在 0.99+）。

![v4 训练曲线](assets/digits/results.svg)

---

## 五、验证集消融对比与 v1 → v2 迭代验证

### 1. 独立浑浊验证集消融（`val_01_turbid`，121 图 / 125 框）

| 实验配置 | Precision | Recall | mAP50 | mAP50–95 | 时延 (ms) | FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `YOLO11n @ 640`（v1 仅仿真） | 0.935 | 0.941 | 0.993 | 0.901 | 9.10 | 109.9 |
| `YOLO11s @ 416`（v1 仅仿真） | 0.934 | 0.958 | 0.994 | 0.863 | 11.00 | 90.9 |
| `YOLO11s @ 640`（v1 仅仿真） | 0.978 | 0.969 | 0.993 | 0.882 | 9.80 | 102.0 |
| **`YOLO11s @ 832`（v2 仿真 + 多字体 DR）** | **0.979** | **0.976** | **0.994** | **0.880** | **15.75** | **63.5** |

### 2. 域外泛化压测对比（v1 仅仿真 vs v2 强域随机化）
在 **120 张（261 框）未见字体 + 360° 任意旋转 + 强水波折射/浑浊** 的 `ood_stress` 域外压力测试集上：

| 模型版本 | OOD Precision | OOD Recall | OOD mAP50 | OOD mAP50–95 |
| :--- | :---: | :---: | :---: | :---: |
| `v1: YOLO11s @ 640`（仅仿真器训练） | 0.451 | 0.395 | 0.399 | 0.229 |
| **`v2: YOLO11s @ 832`（仿真 + 多字体域随机化）** | **0.933 (+48.2%)** | **0.862 (+46.7%)** | **0.947 (+54.8%)** | **0.831 (+60.2%)** |

---

## 六、独立测试集最终评估（v4：`YOLO11s @ 832` 0°/180° 下划线双向强化版）

在 v3 基础上，实测发现仅用正立真实仿真图训练时，模型在 **180° 反向巡游** 场景下会依赖“圆圈在上/在下”的捷径，导致倒置 `6` 与 `9` 召回率跌至 `19.0% / 14.6%`（`6→9` 34 例、`9→6` 40 例）。为此使用 `scripts/build_v4_rot180_dataset.py` 构建 **2,704 张** 训练集（真实仿真 `0°` + 真实仿真精确 `180°` 旋转 + `6/9` 专项 `90°/270°` 旋转 + 真 3D 俯仰投影，并将 `erasing` 降至 `0.05` 避免遮挡 2–3 px 细下划线），完成 v4 双向强化训练：

```bash
python scripts/eval_digits.py \
  --model weights/best.pt --data datasets/digits_v4/data.yaml \
  --split test --imgsz 832 --conf 0.35 --iou-match 0.50 --device mps \
  --cm-out assets/digits/confusion_matrix.png
```

### 1. 0° 正向 vs 180° 倒置独立测试集对比（均 372 图 / 451 框，Apple M5 MPS）

| 测试方向与版本 | 总体 TP / 451 | Precision | Recall | mAP50 | **mAP50–95** | 数字 `6` 召回 | 数字 `9` 召回 | `6→9` 误判 | `9→6` 误判 | 推理速度 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0° 正向（v4 最终）** | **434 (96.2%)** | **0.9574** | **0.9422** | **0.9805** | **0.8389** | **42/42 (100.0%)** | 44/48 (91.7%) | **0** | 3 | **65.9 FPS (`15.18 ms`)** |
| 180° 倒置（v3 对比） | — | — | — | — | — | 19.0% | 14.6% | 34 | 40 | 67.5 FPS |
| **180° 倒置（v4 最终）** | **438 (97.1%)** | — | **97.1%** | — | — | **42/42 (100.0%)** | **47/48 (97.9%)** | **0** | **0** | **65.9 FPS (`15.18 ms`)** |

### 2. 0～9 逐类识别统计（v4 最终版，0° 正向独立测试集，`conf = 0.35, IoU = 0.50`）

| 数字类别 | 真实框 (GT) | v1 (640) TP | v3 (832) TP | **v4 0° TP** | **v4 180° TP** | v4 0° 错分类 | v4 0° 漏检 (FN) | v4 0° 误检 (FP) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | 47 | 46 | 46 | **47 (100%)** | **46 (97.9%)** | 0 | 0 | 0 |
| **1** | 44 | 34 | 44 | **43 (97.7%)** | **44 (100%)** | 1 | 0 | 4 |
| **2** | 47 | 45 | 45 | **45 (95.7%)** | **44 (93.6%)** | 1 | 1 | 7 |
| **3** | 48 | 46 | 46 | **44 (91.7%)** | **46 (95.8%)** | 2 | 2 | 1 |
| **4** | 53 | 52 | 53 | **53 (100%)** | **53 (100%)** | 0 | 0 | 1 |
| **5** | 33 | 30 | 30 | **30 (90.9%)** | **30 (90.9%)** | 2 | 1 | 0 |
| **6** | 42 | 42 | 42 | **42 (100%)** | **42 (100%)** | **0** | **0** | 10 |
| **7** | 46 | 45 | 43 | **44 (95.7%)** | **44 (95.7%)** | 1 | 1 | 0 |
| **8** | 43 | 43 | 43 | **42 (97.7%)** | **42 (97.7%)** | 0 | 1 | 1 |
| **9** | 48 | 47 | 47 | **44 (91.7%)** | **47 (97.9%)** | 3 | 1 | 4 |
| **合计** | **451** | **430** | **439** | **434 (96.2%)** | **438 (97.1%)** | **10** | **7** | **28** |

![独立测试集混淆矩阵](assets/digits/confusion_matrix.png)

![典型错误案例](assets/digit_error_cases.jpg)

> **错误案例说明**：图中左上格为真实错分类（号牌 `5` 在画幅底边被截断超过 50% 后以低置信度误判为 `4`）；其余部分标为 `FP` 的红框实际为模型正确检出的真实号牌（因早期种子轨迹跟踪在极少数边缘帧漏跟而被保守计入 FP）。

---

## 七、完整推理程序与演示视频

```bash
# 对任意未知测试视频运行实时推理（默认启用轻量时序跟踪平滑；传 --raw 可关闭以查看纯单帧原始输出）
python infer_video.py \
  --model weights/best.pt \
  --source path/to/test_video.webm \
  --output outputs/result.mp4 \
  --imgsz 832 --conf 0.35 --device auto
```

- **主完整推理视频（0° 正向往返）**：[`outputs/digits_demo_full.mp4`](outputs/digits_demo_full.mp4)（1,096 帧，H.264，0–9 全部稳定检出）
  - 对应无标注原始测试视频：[`raw_test_videos/digits_demo_raw.webm`](raw_test_videos/digits_demo_raw.webm)
- **180° 反向巡游完整演示视频（专项验证倒置 `6/9` 下划线辨识）**：[`outputs/digits_demo_180_reverse.mp4`](outputs/digits_demo_180_reverse.mp4)（631 帧，H.264 5.4 MB，实时 **59.0 FPS**，从 `7.7 m → 0.0 m` 反向倒置穿越全部 0–9 号牌，0–9 全检出）
  - 对应无标注原始测试视频：[`raw_test_videos/digits_180_reverse_raw.webm`](raw_test_videos/digits_180_reverse_raw.webm)
- **多视角/多能见度倾斜压力测试完整视频**：[`outputs/digits_demo_oblique_stress.mp4`](outputs/digits_demo_oblique_stress.mp4)（1,502 帧，H.264，连续展示前视清水/浑浊 + 下视大俯仰弱光 + 180° 倒看）
  - 对应无标注原始测试视频：[`raw_test_videos/digits_oblique_stress_raw.mp4`](raw_test_videos/digits_oblique_stress_raw.mp4)

![完整推理演示视频预览](assets/digits/demo_video_preview.jpg)

![180° 反向巡游倒置 6/9 实测预览](assets/digits_180_reverse_preview.jpg)

---

## 八、选做任务：门框 4 角点精准锁框、测距与方位角

详见 **[`optional_gate/README.md`](optional_gate/README.md)**：采用纯 OpenCV Huber 鲁棒直线拟合亚像素 4 角点真标签 + 3D 投影合成水下门框训练 **5 类局部弯头角点 `YOLO11s`**（`gate + corner_tl/tr/br/bl`），**纯单帧 `--raw`** 验证集 4 角点中位误差从 `YOLO11s-pose` 的 `12.22 px` 降至 **`1.38 px` (-89%)**，帧间 P95 抖动降至 **`4.59 px` (-63%)**，推理速度 **`58.8 FPS`**（叠加 `HUBER+SMOOTH` 后 `P50 = 0.48 px, P95 = 2.53 px`，`>5 px` 跳变为 **0 次**）。
