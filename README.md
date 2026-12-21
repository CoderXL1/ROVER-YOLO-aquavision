# AquaVision Underwater Vision

本项目面向水下机器人视觉综合考核任务，基于 [AquaVision 水下视觉采集平台](https://green-leaf-55cb.ovo-wxy07.workers.dev/) 完成两项任务：

1. **必做任务**：0～9 十类水下数字号牌的数据采集、分组划分、模型训练、消融对比、独立测试集评估与完整视频推理。模型采用 `YOLO11s`，输入尺寸 `832`，保留 `6` 与 `9` 下方的下划线特征，兼顾正向与 180° 倒置视角，本地 MPS 实测速度 `65.9 FPS`。
2. **选做任务**：水下门框 4 角点定位、光轴深度 `Z` 与水平方位角 `theta` 解算，详见 [`optional_gate/README.md`](optional_gate/README.md)。模型采用 5 类局部弯头角点检测方案，纯单帧验证集 4 角点中位误差 `1.38 px`，推理速度 `58.8 FPS`。

---

## 一、仓库目录结构

```text
ROVER-YOLO-aquavision/
├── README.md                          # 项目说明、实验记录与复现命令
├── requirements.txt                   # Python 依赖
├── .gitignore                         # 排除虚拟环境、缓存、原始大视频与临时目录
├── infer_video.py                     # 必做任务推理脚本，默认 imgsz=832，自动选择 MPS/CUDA/CPU
├── weights/
│   └── best.pt                        # 最终数字检测权重，YOLO11s@832 v4，18.3 MB
├── outputs/
│   ├── digits_demo_full.mp4           # 正向往返完整推理视频，1,096 帧
│   ├── digits_demo_180_reverse.mp4    # 180° 反向巡游完整推理视频，631 帧
│   └── digits_demo_oblique_stress.mp4 # 多视角倾斜压力测试视频，1,502 帧
├── raw_test_videos/                   # 与演示视频对应的无标注原始测试视频
│   ├── digits_demo_raw.webm           # 对应 digits_demo_full.mp4，21.8 MB
│   ├── digits_180_reverse_raw.webm    # 对应 digits_demo_180_reverse.mp4，13.0 MB
│   ├── digits_oblique_stress_raw.mp4  # 对应 digits_demo_oblique_stress.mp4，12.3 MB
│   └── gate_demo_raw.webm             # 对应 optional_gate/outputs/gate_demo_full.mp4，16.7 MB
├── datasets/
│   ├── digits/data.yaml               # 纯仿真基准数据集配置
│   ├── digits_v2/
│   │   ├── data.yaml                  # v2 混合数据集配置
│   │   └── data_ood.yaml              # 未见字体域外测试集配置
│   ├── digits_v3/
│   │   └── data.yaml                  # v3 3D 俯仰强化数据集配置
│   └── digits_v4/
│       └── data.yaml                  # v4 双向旋转数据集配置
├── scripts/
│   ├── bootstrap_plate_seed.py        # 阶段一：号牌几何种子提取
│   ├── track_and_export_sheets.py     # 阶段二：全帧跟踪与人工逐轨迹核验图谱生成
│   ├── build_digit_dataset.py         # 阶段三：按录像分组划分与去重构建仿真数据集
│   ├── generate_synthetic_digits.py   # 阶段四：多字体与水下退化合成脚本
│   ├── generate_sim_oblique_v3.py     # 阶段五：3D 俯仰与弱光仿真投影合成脚本
│   ├── build_v4_rot180_dataset.py     # 阶段六：真实仿真图 0°/90°/180°/270° 旋转数据集构建
│   └── eval_digits.py                 # 独立定量评估脚本
├── assets/
│   ├── digit_label_examples.jpg       # 仿真标注示例
│   ├── synth_dr_examples.jpg          # 多字体水下合成样本示例
│   ├── sim3d_v3_examples.jpg          # 3D 俯仰投影样本示例
│   ├── ood_stress_examples.jpg        # 域外压力测试样本示例
│   ├── digit_error_cases.jpg          # 测试集典型错误案例
│   ├── digits_180_reverse_preview.jpg # 180° 反向巡游预览拼图
│   └── digits/
│       ├── results.svg                # v4 训练曲线
│       ├── args.yaml                  # v4 训练配置
│       ├── confusion_matrix.png       # v4 独立测试集混淆矩阵
│       ├── BoxPR_curve.svg            # v4 验证集 PR 曲线
│       ├── labels_dist.jpg            # v4 训练集类别与尺度分布
│       └── demo_video_preview.jpg     # 主演示视频关键帧拼图
└── optional_gate/                     # 选做任务：门框 4 角点检测、测距与方位角
    ├── README.md
    ├── data_corners.yaml              # 5 类局部弯头角点数据集配置
    ├── data_v2.yaml                   # 历史 YOLO-pose 对比配置
    ├── extract_exact_gate_gt.py       # OpenCV Huber 直线拟合 4 角点真标签提取与 3D 合成脚本
    ├── build_corner_dataset.py        # 5 类局部弯头角点数据集构建脚本
    ├── infer_gate.py                  # 门框实时测距与方位角推理脚本
    ├── weights/gate_best.pt           # 5 类局部弯头 YOLO11s 权重，18.3 MB
    ├── outputs/gate_demo_full.mp4     # 完整门框推理视频，840 帧
    └── assets/
```

---

## 二、环境安装

实测环境为 macOS Apple M5、Python `3.12.13`、PyTorch `2.14.0` MPS、Ultralytics `8.4.250` 与 OpenCV `5.0.0`。

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## 三、素材获取与数据集划分

### 1. 仿真器分组划分

从 AquaVision 仿真器录制 8 段独立录像，每次录制前重新打乱号牌排布。按录像来源隔离划分 `train`、`val`、`test`，避免相似画面跨集合。对抽帧后的图像做位移去重与逐轨迹人工核验，标注框完整包含 `6` 与 `9` 的下划线：

- **原始仿真 `train`**：5 段录像，涵盖清水、青绿、弱光、浑浊以及大偏航、大俯仰视角，共 955 张图、1,083 个标注框，其中包含 33 张纯背景负样本与 161 张多数字同框图。
- **独立 `val`**：1 段浑浊水况录像 `val_01_turbid`，共 121 张图、125 个标注框。v4 验证集在此基础上加入 180° 倒置副本，构成 242 张图、250 个标注框的双向验证集。
- **独立 `test`**：2 段隔离录像 `test_01_demo_main` 与 `test_02_hard_overcast`，共 372 张图、451 个标注框，其中包含 87 张多数字同框图，评估时同时覆盖 0° 正向与 180° 倒置两种视角。

#### 0～9 各数字图片数与标注框数统计

| 数字类别 | 原始仿真 `train` 图/框 | 最终 v4 `train` 图/框 | 原始 `val` 图/框 | v4 `val` 图/框 | 独立 `test` 图/框 |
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

最终 v4 训练集由 `scripts/build_v4_rot180_dataset.py` 构建，包含 955 张真实 0° 图像、955 张真实 180° 旋转图像、444 张针对 `6` 与 `9` 的 90°/270° 旋转图像以及 350 张 3D 俯仰投影图像。数据集图片与标签体积较大，已由 `.gitignore` 排除，可通过仓库内脚本在本地按 `data.yaml` 路径重建。

### 2. 多字体与水下光学退化合成

在迭代中期，为验证不同字体、大倾角及任意朝向下的泛化能力，编写了 `scripts/generate_synthetic_digits.py`：

- 使用 13 种常见打印字体生成训练样本，另保留 4 种未见字体仅用于 `ood_stress` 域外测试集。
- 保留 `6` 与 `9` 下划线并施加 0–360° 旋转和 3D 透视变换。
- 加入红通道衰减、水体散射、焦散光斑、正弦水波折射扭曲与运动模糊等水下退化，对 `1 / 4 / 7` 与小目标做 1.5× 采样加权，构成 `digits_v2` 训练集与 120 张、261 框的 `ood_stress` 测试集。

![仿真标注示例](assets/digit_label_examples.jpg)

![水下打印号牌合成示例](assets/synth_dr_examples.jpg)

---

## 四、模型选型、测速与训练

### 1. ≥50 FPS 约束下的规模与分辨率测速

在 Apple M5 MPS 上实测不同规模与输入尺寸的推理耗时：

| 模型与输入尺寸 | 参数量 | 均值耗时 (ms) | P95 耗时 (ms) | 实测 FPS | 选型结论 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `YOLO11m @ 640` | 20.1M | 21.39 | 22.63 | 46.8 | 低于 50 FPS 要求，淘汰 |
| `YOLO11s @ 640` | 9.4M | 12.24 | 16.60 | 81.7 | 速度充足，但远距 `1/4/7` 细节偏弱 |
| **`YOLO11s @ 832`** | **9.4M** | **12.89** | **13.74** | **77.6** | **像素面积增加 69%，端到端仍高于 58 FPS，最终选用** |
| `YOLO11s @ 960` | 9.4M | 15.97 | 16.66 | 62.6 | 可用，但训练与端到端余量不如 832 |

### 2. 最终训练命令与参数选择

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

参数选择说明如下：

- **模型规模**：`YOLO11s` 参数量 9.4M，`YOLO11m` 在 640 分辨率下已低于 50 FPS，`YOLO11n` 在远距数字区分上容量偏小，因此选用 `YOLO11s`。
- **输入尺寸**：`imgsz=832` 相比 640 提高 69% 像素面积，有助于分辨远距 `6/9` 仅 2–3 px 宽的下划线以及 `1/4/7` 笔画差异。
- **批次大小**：`batch=12` 在 Apple M5 MPS 统一内存下显存占用约 10 GB，吞吐稳定；测试过 `batch=32`，会占用 15.7 GB 并导致训练变慢。
- **训练轮数与学习率**：在已完成多字体与 3D 俯仰训练的 v3 权重基础上使用 `lr0=0.0005` 精调 8 轮，耗时约 45 分钟，验证集双向合并 `mAP50` 达到 `0.991`，`mAP50-95` 达到 `0.880`。
- **数据增强**：关闭 `fliplr` 与 `flipud` 以避免破坏数字朝向语义；将随机擦除 `erasing` 从默认 `0.4` 降至 `0.05`，减少对 `6/9` 细下划线的遮挡。

完整训练配置保存在 [`assets/digits/args.yaml`](assets/digits/args.yaml)，训练曲线见 [`assets/digits/results.svg`](assets/digits/results.svg)。8 轮训练中 `box_loss`、`cls_loss`、`dfl_loss` 平稳下降，最后 3 轮关闭 mosaic 后验证 `mAP50` 保持在 0.99 以上。

![v4 训练曲线](assets/digits/results.svg)

---

## 五、验证集消融对比与版本迭代

### 1. 独立浑浊验证集对比

在 `val_01_turbid` 验证集 121 张图、125 个标注框上的消融结果如下：

| 实验配置 | Precision | Recall | mAP50 | mAP50–95 | 时延 (ms) | FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `YOLO11n @ 640`，v1 仅仿真 | 0.935 | 0.941 | 0.993 | 0.901 | 9.10 | 109.9 |
| `YOLO11s @ 416`，v1 仅仿真 | 0.934 | 0.958 | 0.994 | 0.863 | 11.00 | 90.9 |
| `YOLO11s @ 640`，v1 仅仿真 | 0.978 | 0.969 | 0.993 | 0.882 | 9.80 | 102.0 |
| `YOLO11s @ 832`，v2 仿真 + 多字体 | 0.979 | 0.976 | 0.994 | 0.880 | 15.75 | 63.5 |
| **`YOLO11s @ 832`，v4 最终版** | **0.975** | **0.969** | **0.993** | **0.880** | **14.60** | **68.5** |

### 2. 未见字体域外测试对比

在 120 张图、261 个标注框的 `ood_stress` 未见字体与 360° 旋转测试集上，加入多字体合成增强后泛化表现变化如下：

| 模型版本 | OOD Precision | OOD Recall | OOD mAP50 | OOD mAP50–95 |
| :--- | :---: | :---: | :---: | :---: |
| `v1: YOLO11s @ 640`，仅仿真训练 | 0.451 | 0.395 | 0.399 | 0.229 |
| **`v2: YOLO11s @ 832`，仿真 + 多字体** | **0.933** | **0.862** | **0.947** | **0.831** |

---

## 六、独立测试集最终评估

实测 v3 权重时发现，在 180° 反向倒置测试集上，倒置 `6` 与 `9` 的召回率仅 `19.0%` 与 `14.6%`，`6→9` 与 `9→6` 错分分别达 34 例与 40 例，原因是训练集中的真实仿真图均为正立视角，模型倾向于按字形朝向而非下划线判断。v4 在真实仿真图上加入 180° 及 90°/270° 旋转样本后重新评估。

```bash
python scripts/eval_digits.py \
  --model weights/best.pt --data datasets/digits_v4/data.yaml \
  --split test --imgsz 832 --conf 0.35 --iou-match 0.50 --device mps \
  --cm-out assets/digits/confusion_matrix.png
```

### 1. 0° 正向与 180° 倒置独立测试集汇总

两项测试均在 372 张图、451 个标注框上进行，匹配阈值为 `conf = 0.35`、`IoU = 0.50`：

| 测试方向与版本 | 总体 TP / 451 | Precision | Recall | mAP50 | mAP50–95 | 数字 `6` 召回 | 数字 `9` 召回 | `6→9` 错分 | `9→6` 错分 | 推理速度 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0° 正向，v4 最终** | **434 (96.2%)** | **0.9574** | **0.9422** | **0.9805** | **0.8389** | **42/42 (100.0%)** | 44/48 (91.7%) | **0** | 3 | **65.9 FPS** |
| 180° 倒置，v3 对比 | — | — | — | — | — | 19.0% | 14.6% | 34 | 40 | 67.5 FPS |
| **180° 倒置，v4 最终** | **438 (97.1%)** | — | **97.1%** | — | — | **42/42 (100.0%)** | **47/48 (97.9%)** | **0** | **0** | **65.9 FPS** |

0° 正向独立测试集单帧均值耗时 `15.18 ms`，P95 耗时 `17.91 ms`。

### 2. 0～9 逐类统计

统计条件为 `conf = 0.35`、`IoU = 0.50`：

| 数字类别 | 真实框 GT | v1 (640) TP | v3 (832) TP | v4 0° TP | v4 180° TP | v4 0° 错分类 | v4 0° 漏检 FN | v4 0° 误检 FP |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | 47 | 46 | 46 | 47 (100%) | 46 (97.9%) | 0 | 0 | 0 |
| **1** | 44 | 34 | 44 | 43 (97.7%) | 44 (100%) | 1 | 0 | 4 |
| **2** | 47 | 45 | 45 | 45 (95.7%) | 44 (93.6%) | 1 | 1 | 7 |
| **3** | 48 | 46 | 46 | 44 (91.7%) | 46 (95.8%) | 2 | 2 | 1 |
| **4** | 53 | 52 | 53 | 53 (100%) | 53 (100%) | 0 | 0 | 1 |
| **5** | 33 | 30 | 30 | 30 (90.9%) | 30 (90.9%) | 2 | 1 | 0 |
| **6** | 42 | 42 | 42 | 42 (100%) | 42 (100%) | 0 | 0 | 10 |
| **7** | 46 | 45 | 43 | 44 (95.7%) | 44 (95.7%) | 1 | 1 | 0 |
| **8** | 43 | 43 | 43 | 42 (97.7%) | 42 (97.7%) | 0 | 1 | 1 |
| **9** | 48 | 47 | 47 | 44 (91.7%) | 47 (97.9%) | 3 | 1 | 4 |
| **合计** | **451** | **430** | **439** | **434 (96.2%)** | **438 (97.1%)** | **10** | **7** | **28** |

![独立测试集混淆矩阵](assets/digits/confusion_matrix.png)

![典型错误案例](assets/digit_error_cases.jpg)

v4 典型错误案例说明如下：

- **漏检，图中绿框 `Missed`**：左上 `f0060` 为画幅底边截断超过 60% 的号牌 `5`；左下 `f0117` 为底边截断的 `3`；右上 `f0111` 为远距小尺度 `3`，置信度略低于 `0.35`。
- **误检，图中红框 `FP`**：右下 `f0168` 为池底边缘反光残片，以 `0.49` 置信度误判为 `1`；中上 `f0099` 的 `3` 与中下 `f0156` 的 `8` 均为真实号牌，因早期轨迹标注在个别边缘帧漏标而被计入 FP。

---

## 七、推理程序与完整演示视频

```bash
# 对测试视频运行实时推理；传 --raw 可关闭时序跟踪平滑，查看纯单帧原始输出
python infer_video.py \
  --model weights/best.pt \
  --source path/to/test_video.webm \
  --output outputs/result.mp4 \
  --imgsz 832 --conf 0.35 --device auto
```

所有演示视频均使用最终 v4 权重生成，并与无标注原始测试视频一一对应：

- **正向往返主演示视频**：[`outputs/digits_demo_full.mp4`](outputs/digits_demo_full.mp4)，1,096 帧，H.264 编码，10 MB，实测 `58.4 FPS`，0–9 全部检出，含 320 帧多数字同框。对应原始视频为 [`raw_test_videos/digits_demo_raw.webm`](raw_test_videos/digits_demo_raw.webm)。
- **180° 反向巡游演示视频**：[`outputs/digits_demo_180_reverse.mp4`](outputs/digits_demo_180_reverse.mp4)，631 帧，H.264 编码，5.4 MB，实测 `59.0 FPS`，沿航道从 `7.7 m` 反向倒置穿越至 `0.0 m`，0–9 全部检出，含 45 帧多数字同框，重点验证倒置 `6/9` 下划线辨识。对应原始视频为 [`raw_test_videos/digits_180_reverse_raw.webm`](raw_test_videos/digits_180_reverse_raw.webm)。
- **多视角与多能见度倾斜压力视频**：[`outputs/digits_demo_oblique_stress.mp4`](outputs/digits_demo_oblique_stress.mp4)，1,502 帧，H.264 编码，14 MB，实测 `58.5 FPS`，0–9 全部检出，含 840 帧多数字同框，依次包含前视清水、前视浑浊、下视大俯仰弱光与下视 180° 倒看片段。对应原始视频为 [`raw_test_videos/digits_oblique_stress_raw.mp4`](raw_test_videos/digits_oblique_stress_raw.mp4)。

![主演示视频预览](assets/digits/demo_video_preview.jpg)

![180° 反向巡游预览](assets/digits_180_reverse_preview.jpg)

---

## 八、选做任务：门框 4 角点定位、测距与方位角

详见 [`optional_gate/README.md`](optional_gate/README.md)。该部分使用 OpenCV Huber 直线拟合提取亚像素 4 角点真标签，结合 3D 透视投影合成样本，训练 5 类局部弯头角点检测模型 `YOLO11s`。在纯单帧 `--raw` 模式下，验证集 4 角点中位误差由 `YOLO11s-pose` 的 `12.22 px` 降至 `1.38 px`，视频帧间 P95 抖动由 `12.40 px` 降至 `4.59 px`，推理速度 `58.8 FPS`。叠加 ROI 直线吸附与时序平滑后，帧间抖动 `P50 = 0.48 px`、`P95 = 2.53 px`，无超过 `5 px` 的跳变。
