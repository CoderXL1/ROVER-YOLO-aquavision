# 选做任务：水下门框 4 角点精准锁框、测距与水平方位角（v3：5 类局部弯头角点检测）

本目录包含选做任务的全部代码、纯 OpenCV 亚像素真标签提取器、5 类局部弯头角点数据集构建脚本、模型权重、训练曲线与完整推理演示视频。

## 一、从 `YOLO-Pose` 到 5 类局部弯头角点检测的架构升级（根治单帧角点漂移）

1. **纯 OpenCV 亚像素精确真标签（`extract_exact_gate_gt.py`）**：
   - 利用水下橙红 PVC 管在局部红通道上的显著峰值（局部均值差分自适应阈值）+ 形态学开运算剔除实心红浮球；
   - 对每扇门框上下左右四条管带分别调用 **`cv2.fitLine(..., cv2.DIST_HUBER)`** 做 Huber 鲁棒直线拟合，并求四条管子中心线的精确交点，得到死死钉在 4 个白色弯头中心的亚像素 4 角点真值（`TL, TR, BR, BL`）；
   - 与按精确相机内参 `K` 3D 透视投影合成的 313 帧水下样本合并为 **498 帧训练集 + 50 帧纯 OpenCV 独立验证集**。
2. **为什么重训为 5 类局部弯头角点模型（`build_corner_dataset.py`）**：
   - `YOLO11s-pose` 依赖空心门框中心（仅水体像素）的 P4/P5 网格（stride 16/32）远距离回归约 250 px 外的 4 个角点，一旦中心跨网格或切尺度，**单帧原始角点即出现 10–31 px 跳变**（验证集单帧中位误差高达 `12.22 px`）；
   - 将每个门框的 4 个白色 PVC 弯头拆分为独立小目标局部框（`0: gate, 1: corner_tl, 2: corner_tr, 3: corner_br, 4: corner_bl`，框尺寸为门框尺度的 16%），让 P3 高分辨率特征图（stride 8）**在弯头本地直接定位**，推理时取 4 个弯头框中心组装 4 角点（3 角点时用平行四边形几何精确补全第 4 点）。
3. **训练命令（严格关闭左右/上下翻转 `fliplr=0.0 flipud=0.0`，保护 TL/TR/BR/BL 语义）**：

```bash
yolo detect train \
  model=yolo11s.pt data=optional_gate/data_corners.yaml \
  epochs=35 patience=12 imgsz=640 batch=16 device=mps workers=4 cache=ram seed=42 deterministic=False \
  fliplr=0.0 flipud=0.0 degrees=10 scale=0.5 translate=0.15 hsv_h=0.05 hsv_s=0.7 hsv_v=0.6 \
  project=runs/gate name=yolo11s_corners_640 exist_ok=True plots=True
```

### 纯单帧 (`--raw`，零 CV 吸附 / 零时序平滑) 架构对比实测

| 模型架构（均为纯单帧 `--raw` 原始输出） | 验证集 4 角点均值误差 | **验证集 4 角点中位误差 (P50)** | 视频帧间抖动 P50 | **视频帧间抖动 P95** | `>5 px` 跳变次数 | 单帧 FPS (MPS) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| v2: `YOLO11s-pose`（中心远距回归） | 13.05 px | 12.22 px | 1.50 px | 12.40 px | 178 | 90.3 FPS |
| **v3: 5 类局部弯头 `YOLO11s`（当前最终）** | **5.36 px (-59%)** | **1.38 px (-89%, 9× 精度提升)** | **0.86 px (-43%)** | **4.59 px (-63%)** | **38 (-79%)** | **58.8 FPS** |

- **5 类验证集检测指标（50 图 / 250 实例）**：`gate` Box mAP50 = **`0.997`** / mAP50–95 = **`0.929`**；`corner_br` mAP50 = `0.993`、`corner_bl` mAP50 = `0.979`、`corner_tr` mAP50 = `0.821`、`corner_tl` mAP50 = `0.722`（顶部弯头偶受悬吊红浮球遮挡，推理端由 3 角点平行四边形几何补全）。

![纯 OpenCV 亚像素真标签核验](assets/gate_exact_opencv_gt.jpg)

![5 类局部弯头角点标签核验](assets/gate_corner_labels_check.jpg)

![门框训练曲线](assets/results.svg)

---

## 二、相机内参来源与测距/方位角假设

### 1. 相机内参来源
由 AquaVision 仿真器前端 `THREE.PerspectiveCamera` 渲染配置（`world.js` / `rov.js`）精确获取：
- 分辨率：`W = 1280 px`，`H = 720 px`（16:9，方形像素）
- 水平视场角：`HFOV = 80°`（半视场角 `40°`），垂直视场角 `VFOV ≈ 50.534°`
- 像素焦距与主点：
  - $f_x = f_y = \frac{640}{\tan(40^\circ)} \approx 762.722\text{ px}$
  - $c_x = 640.0\text{ px},\quad c_y = 360.0\text{ px}$

### 2. 深度 $Z$ 与水平方位角 $\theta$ 计算
已知门框物理宽 $1.5\text{ m}$、高 $1.2\text{ m}$，在理想针孔模型与近似正对假设下，利用 4 角点精确求得门框像素宽 $w$、高 $h$ 与中心横坐标 $u$：
- $Z_w = \frac{f_x \times 1.5}{w}$，$Z_h = \frac{f_y \times 1.2}{h}$（近似正对 $1.0 \le w/h \le 1.5$ 时取均值，偏航较大时以受透视缩短影响更小的 $Z_h$ 为主）
- $\theta = \arctan\!\left(\frac{u - c_x}{f_x}\right) \times \frac{180^\circ}{\pi}$（向右为正，向左为负）

---

## 三、推理命令与完整演示视频

```bash
# 默认启用 ROI 内 Huber 管线亚像素吸附 + 速度自适应时序跟踪平滑（传 --raw 可关闭，查看纯单帧 5 类局部角点输出）
python optional_gate/infer_gate.py \
  --model optional_gate/weights/gate_best.pt \
  --source path/to/gate_video.webm \
  --output optional_gate/outputs/gate_result.mp4 \
  --imgsz 640 --conf 0.25 --device auto
```

- **全流程稳定性实测（`gate_demo_raw.webm` 全程 840 帧，1280×720 原图角点帧间抖动）**：
  - 旧 `YOLO11s-pose` (`--raw`)：`P50 = 1.50 px`，`P95 = 12.40 px`，`Max = 31.47 px`，`>10 px` 跳变 **67 次**，`>5 px` 跳变 **178 次**；
  - **新 5 类局部弯头 `YOLO11s` (`--raw` 纯单帧)**：`P50 = 0.86 px`，**`P95 = 4.59 px (-63%)`**，`>5 px` 跳变降至 **38 次 (-79%)**（**58.8 FPS**）；
  - **新 5 类局部弯头 `YOLO11s` + 默认 `HUBER+SMOOTH`**：**`P50 = 0.48 px`**，**`P95 = 2.53 px`**，**`Max = 4.15 px`**，**`>10 px` 与 `>5 px` 跳变均为 0 次**。

- **可视化说明**（画面中全部为模型实时预测，无冗余重框）：
  - **亮绿色 4 角点四边形（`PRIMARY`）**：距离相机最近的主目标门框；
  - **浅蓝色 4 角点四边形（`Gate#2` 等）**：视野内其余较远门框；
  - **橙色圆点**：预测的 4 个门框角点；**中心红点**：门框中心 `(u, v)`；**画面中央白色十字**：光轴中心 `(cx, cy)`。
- **完整演示视频**：[`outputs/gate_demo_full.mp4`](outputs/gate_demo_full.mp4)（840 帧，H.264 编码，6.9 MB，默认 `HUBER+SMOOTH` **51.2 FPS / 19.52 ms**，纯单帧 `--raw` **58.8 FPS**，最近门框 $Z \in [2.08\text{ m}, 5.60\text{ m}]$，$\theta \in [-32.9^\circ, +15.1^\circ]$）
- **对应无标注原始测试视频**：[`../raw_test_videos/gate_demo_raw.webm`](../raw_test_videos/gate_demo_raw.webm)（可用于其他模型横向对比或复现）
- **模型权重**：[`weights/gate_best.pt`](weights/gate_best.pt)（18.3 MB）

![新版门框锁框与测距演示预览](assets/gate_demo_preview.jpg)
