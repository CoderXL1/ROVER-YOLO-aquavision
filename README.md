# AquaVision Underwater Vision — 0–9 Digit Detection & Gate Ranging (`ROVER-YOLO-aquavision`)

面向水下机器人视觉综合考核任务，基于 [AquaVision 水下视觉采集平台](https://green-leaf-55cb.ovo-wxy07.workers.dev/) 并结合**自建多字体水下打印号牌强域随机化合成引擎**（应对真实水下打印数字板的 Sim-to-Real 测试场景），完成：
1. **必做任务**：0～9 十类水下数字号牌（保留 6/9 下划线特征）的采集、合成增强、分组划分、高分辨率 `YOLO11s@832` 训练、验证集消融对比、独立测试集 & 域外未见字体压力测试与实时推理演示（**>60 FPS**）。
2. **选做任务**（详见 [`optional_gate/README.md`](optional_gate/README.md)）：基于**纯 OpenCV Huber 鲁棒直线拟合亚像素真标签** + 3D 投影水下合成门框训练的 **`YOLO11s-pose`** 4 角点检测、光轴深度 `Z` 与水平方位角 `theta` 实时解算（**4 角点 Pose mAP50–95 = 0.984，68 FPS**）。

---

## 一、仓库目录结构

```text
ROVER-YOLO-aquavision/
├── README.md                          # 项目总说明、实验记录与复现命令
├── requirements.txt                   # Python 依赖
├── .gitignore                         # 排除虚拟环境、缓存、原始大视频与临时目录
├── infer_video.py                     # 必做任务：实时视频/摄像头推理脚本（默认 imgsz=832，自动 MPS/CUDA/CPU）
├── weights/
│   └── best.pt                        # 最终锁定数字检测权重（YOLO11s@832 v3, 18.3 MB）
├── outputs/
│   ├── digits_demo_full.mp4           # 主完整推理演示视频（1,096 帧, H.264 10.5 MB）
│   └── digits_demo_oblique_stress.mp4 # 多视角/多能见度倾斜压力测试完整视频（1,502 帧, H.264 12.4 MB）
├── raw_test_videos/                   # 与演示视频一一对应的无标注原始测试视频（供横向对比评测）
│   ├── digits_demo_raw.webm           # 对应 digits_demo_full.mp4 (21.8 MB)
│   ├── digits_oblique_stress_raw.mp4  # 对应 digits_demo_oblique_stress.mp4 (12.3 MB)
│   └── gate_demo_raw.webm             # 对应 optional_gate/outputs/gate_demo_full.mp4 (16.7 MB)
├── datasets/
│   ├── digits/data.yaml               # 纯仿真基准数据集配置
│   ├── digits_v2/
│   │   ├── data.yaml                  # v2 混合数据集配置（仿真 + 13 字体水下域随机化）
│   │   └── data_ood.yaml              # 未见字体 + 360° 极端域外压力测试集配置
│   └── digits_v3/
│       └── data.yaml                  # v3 最终强化数据集配置（仿真 + 真 3D 俯仰/弱光/180° 投影）
├── scripts/
│   ├── bootstrap_plate_seed.py        # 阶段一：清晰/常规水况号牌几何种子提取
│   ├── track_and_export_sheets.py     # 阶段二：全帧跟踪与人工逐轨迹核验图谱生成
│   ├── build_digit_dataset.py         # 阶段三：按录像严格分组划分与去重构建仿真数据集
│   ├── generate_synthetic_digits.py   # 阶段四：多字体/360°/水波折射/浑浊退化水下数字板合成引擎
│   ├── generate_sim_oblique_v3.py     # 阶段五：真 3D 俯仰/弱光/180° 仿真强化合成引擎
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
- **独立 `val`**：1 段独立浑浊录像（`val_01_turbid`），121 张图，125 框。
- **独立 `test`**：2 段完全隔离录像（`test_01_demo_main` 往返 + `test_02_hard_overcast` 弱光），372 张图（87 张多数字同框），451 框。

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

### 2. 最终训练命令（v2：`YOLO11s @ 832`）

```bash
yolo detect train \
  model=weights/best.pt \
  data=datasets/digits_v2/data.yaml \
  epochs=15 patience=6 imgsz=832 batch=12 device=mps workers=4 cache=ram seed=42 deterministic=False \
  optimizer=AdamW lr0=0.0012 lrf=0.05 warmup_epochs=2.0 \
  fliplr=0.0 flipud=0.0 degrees=25.0 shear=4.0 perspective=0.0005 \
  scale=0.6 translate=0.15 hsv_h=0.04 hsv_s=0.65 hsv_v=0.55 erasing=0.15 mosaic=1.0 close_mosaic=4 \
  project=runs/digits name=yolo11s_832_v2 exist_ok=True plots=True
```

> 关键设计：严格关闭 `fliplr=0.0` 与 `flipud=0.0` 保护数字朝向语义；依靠 `digits_v2` 的 0–360° 合成旋转与下划线特征学会任意角度稳定辨认 `6` 与 `9`。

![v2 训练曲线](assets/digits/results.svg)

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

## 六、独立测试集最终评估（v3：`YOLO11s @ 832` 真 3D 倾斜/弱光/全向强化版）

在 v2 基础上，针对仿真器内**弱光暗池底 + 大俯仰菱形透视 + 180° 倒置**短板，使用 `scripts/generate_sim_oblique_v3.py` 按仿真器精确内参 `K` 合成 850 张真 3D 透视投影（俯仰 `0°–68°`、全向 `0°–360°` 偏航、弱光/浑浊重点加权）样本进行 v3 定向微调，结果如下：

```bash
python scripts/eval_digits.py \
  --model weights/best.pt --data datasets/digits_v3/data.yaml \
  --split test --imgsz 832 --conf 0.35 --iou-match 0.50 --device mps
```

- **总体指标（372 图 / 451 框）**：**Precision = `0.9602`**（历史最高）· **Recall = `0.9613`** · **TP = `439 / 451 (97.3%)`**（漏检降至仅 5 例）· **mAP50 = `0.9731`**
- **推理速度（Apple M5 MPS）**：均值 **`14.81 ms`（67.5 FPS）**，P95 `16.60 ms`
- **极端未见多视角压力测试（100 张：前视清水/浑浊 + 下视大俯仰弱光 + 180° 倒看）**：
  - `下视大俯仰 + 弱光` 有效检出帧从 v2 的 `8/25`（9 框）跃升至 **`23/25`（37 框，+4.1×）**；
  - `下视倾斜 + 180° 倒看` 达到 **`25/25`（100% 检出，61 框）**。

### 0～9 逐类识别统计（v3 最终版，`conf = 0.35, IoU = 0.50`）

| 数字类别 | 真实框 (GT) | v1 (640) TP | v2 (832) TP | **v3 最终 TP** | v3 错分类 | v3 漏检 (FN) | v3 误检 (FP) | v3 召回率 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | 47 | 46 | 47 | **46** | 0 | 1 | 1 | 97.9% |
| **1** | 44 | 34 (6 错分) | 43 | **44** | **0** | **0** | 3 | **100.0%** |
| **2** | 47 | 45 | 44 | **45** | 1 | 1 | 7 | 95.7% |
| **3** | 48 | 46 | 46 | **46** | 1 | 1 | 1 | 95.8% |
| **4** | 53 | 52 (1 错分) | 53 | **53** | **0** | **0** | 2 | **100.0%** |
| **5** | 33 | 30 | 30 | **30** | 3 | 0 | 0 | 90.9% |
| **6** | 42 | 42 | 41 | **42** | **0** | **0** | 1 | **100.0%** |
| **7** | 46 | 45 | 42 | **43** | 2 | 1 | 0 | 93.5% |
| **8** | 43 | 43 | 43 | **43** | **0** | **0** | 1 | **100.0%** |
| **9** | 48 | 47 | 47 | **47** | **0** | 1 | 3 | **97.9%** |
| **合计** | **451** | **430 (12 错分)** | **436 (5 错分)** | **439** | **7** | **5** | **19** | **97.3%** |

- **`1 / 4 / 6 / 8` 四类全部达 `100.0%` 召回（零漏检、零错分）**；**`6 ↔ 9` 保持 0 混淆**。

![独立测试集混淆矩阵](assets/digits/confusion_matrix.png)

![典型错误案例](assets/digit_error_cases.jpg)

> **错误案例说明**：图中左上格为真实错分类（号牌 `5` 在画幅底边被截断超过 50% 后以低置信度 `0.42` 误判为 `4`）；其余 5 格标为 `FP` 的红框（`3 (0.86)`、`8 (0.69)`、`1 (0.81/0.86)`、`9 (0.88)`）实际均为模型正确检出的真实号牌（因早期种子轨迹跟踪在极少数单帧存在漏跟而被保守计入 FP），说明模型实际精确率高于表格保守统计值。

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

- **主完整推理视频**：[`outputs/digits_demo_full.mp4`](outputs/digits_demo_full.mp4)（1,096 帧，H.264 10 MB，实时 **64.5 FPS**，0–9 全部稳定检出，含 **268 帧多数字同框**）
  - 对应无标注原始测试视频：[`raw_test_videos/digits_demo_raw.webm`](raw_test_videos/digits_demo_raw.webm)（可直接用于横向对比评测或一键复现）
- **多视角/多能见度倾斜压力测试完整视频**：[`outputs/digits_demo_oblique_stress.mp4`](outputs/digits_demo_oblique_stress.mp4)（1,502 帧，H.264 12 MB，连续展示未参与训练的 **前视清水斜看 → 前视浑浊斜看 → 下视大俯仰弱光 → 下视倾斜 + 180° 倒看** 全过程实时推理）
  - 对应无标注原始测试视频：[`raw_test_videos/digits_oblique_stress_raw.mp4`](raw_test_videos/digits_oblique_stress_raw.mp4)（逐帧对齐、无任何画框叠加）

![完整推理演示视频预览](assets/digits/demo_video_preview.jpg)

---

## 八、选做任务：门框 4 角点精准锁框、测距与方位角

详见 **[`optional_gate/README.md`](optional_gate/README.md)**：采用纯 OpenCV Huber 鲁棒直线拟合亚像素 4 角点真标签 + 3D 投影合成水下门框训练 **`YOLO11s-pose`**，实测 **Box mAP50–95 = `0.912`、4 角点 Pose mAP50–95 = `0.984`**，推理速度 **`68.0 FPS`**。
