# 选做任务：水下门框 4 角点定位、测距与水平方位角

本目录包含选做任务的真标签提取脚本、5 类局部弯头角点数据集构建脚本、推理代码、模型权重、训练曲线与完整演示视频。

## 一、标签获取与模型方案

### 1. OpenCV 亚像素真标签与 3D 合成

在 v1 伪标签方案中，4 角点存在明显漂移。后续改用两类精确真值构建训练集：

- **真实录像 OpenCV 亚像素真值**：`extract_exact_gate_gt.py` 提取橙红 PVC 管在局部红通道上的响应，用形态学开运算去除实心红浮球，再对每扇门框的四条管带分别调用 `cv2.fitLine` 配合 `cv2.DIST_HUBER` 做鲁棒直线拟合，求四条中心线的交点作为 `TL / TR / BR / BL` 四个角点真值。经几何一致性筛选后，得到 185 帧、258 个门框的训练真值与 50 帧独立验证真值。
- **3D 透视投影合成样本**：按仿真器相机内参 `K` 与门框物理尺寸 `1.5 m × 1.2 m` 做 3D 投影，合成 313 帧覆盖浑浊、弱光、偏航与浮球遮挡的样本，与真实样本合并为 498 帧训练集。

### 2. 从 `YOLO-Pose` 到 5 类局部弯头角点检测

测试 `YOLO11s-pose` 时发现，关键点头依赖空心门框中心处的 P4/P5 网格远距离回归约 250 px 外的 4 个角点。当门框中心跨网格或切换特征尺度时，单帧原始输出会出现 10–31 px 跳变，验证集 4 角点中位误差为 `12.22 px`。

为此，`build_corner_dataset.py` 将每个门框的 4 个白色 PVC 弯头拆分为独立小目标局部框，类别定义为 `0: gate`、`1: corner_tl`、`2: corner_tr`、`3: corner_br`、`4: corner_bl`，角点框边长取门框尺度的 16%，由 P3 高分辨率特征图在弯头位置直接定位。推理时取四个弯头框中心组成四边形；若其中一个顶部弯头被浮球遮挡，仅检测到 3 个角点时，按平行四边形几何补全第 4 点。

### 3. 训练命令

训练时关闭左右与上下翻转，避免破坏 `TL / TR / BR / BL` 空间语义：

```bash
yolo detect train \
  model=yolo11s.pt data=optional_gate/data_corners.yaml \
  epochs=35 patience=12 imgsz=640 batch=16 device=mps workers=4 cache=ram seed=42 deterministic=False \
  fliplr=0.0 flipud=0.0 degrees=10 scale=0.5 translate=0.15 hsv_h=0.05 hsv_s=0.7 hsv_v=0.6 \
  project=runs/gate name=yolo11s_corners_640 exist_ok=True plots=True
```

### 4. 纯单帧 `--raw` 架构对比

以下对比均关闭 CV 直线吸附与时序平滑，直接评估单帧神经网络输出：

| 模型架构 | 验证集均值误差 | 验证集 P50 误差 | 视频帧间抖动 P50 | 视频帧间抖动 P95 | 大于 5 px 跳变 | 单帧 FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| v2 `YOLO11s-pose` | 13.05 px | 12.22 px | 1.50 px | 12.40 px | 178 | 90.3 FPS |
| **v3 5 类局部弯头 `YOLO11s`** | **5.36 px** | **1.38 px** | **0.86 px** | **4.59 px** | **38** | **58.8 FPS** |

5 类模型在 50 张验证集、250 个实例上的检测指标：`gate` 的 Box `mAP50` 为 `0.997`、`mAP50-95` 为 `0.929`；四个角点类的 `mAP50` 分别为 `corner_br = 0.993`、`corner_bl = 0.979`、`corner_tr = 0.821`、`corner_tl = 0.722`。顶部两角偶受红浮球遮挡，置信度略低于底部两角。

![OpenCV 亚像素真标签核验](assets/gate_exact_opencv_gt.jpg)

![5 类局部弯头角点标签核验](assets/gate_corner_labels_check.jpg)

![门框训练曲线](assets/results.svg)

---

## 二、相机内参来源与测距、方位角公式

### 1. 相机内参来源

由 AquaVision 仿真器前端 `THREE.PerspectiveCamera` 配置源码 `world.js` 与 `rov.js` 读取：

- 图像分辨率：`W = 1280 px`，`H = 720 px`，16:9 方形像素。
- 水平视场角：`HFOV = 80°`，对应垂直视场角 `VFOV ≈ 50.534°`。
- 焦距与主点：
  - $f_x = f_y = \frac{640}{\tan(40^\circ)} \approx 762.722\text{ px}$
  - $c_x = 640.0\text{ px},\quad c_y = 360.0\text{ px}$

### 2. 深度与水平方位角计算

门框物理尺寸为宽 `1.5 m`、高 `1.2 m`。在针孔相机模型与近似正对假设下，由 4 个角点计算门框像素宽 `w`、像素高 `h` 以及中心横坐标 `u`：

- $Z_w = \frac{f_x \times 1.5}{w}$，$Z_h = \frac{f_y \times 1.2}{h}$。当宽高比满足 $1.0 \le w/h \le 1.5$ 时取两者均值，偏航角较大时以受透视缩短影响较小的 $Z_h$ 为主。
- $\theta = \arctan\!\left(\frac{u - c_x}{f_x}\right) \times \frac{180^\circ}{\pi}$，向右为正，向左为负。

---

## 三、推理命令与完整演示视频

```bash
# 默认启用 ROI 内 Huber 直线吸附与速度自适应时序平滑；传 --raw 可查看纯单帧 5 类局部角点输出
python optional_gate/infer_gate.py \
  --model optional_gate/weights/gate_best.pt \
  --source path/to/gate_video.webm \
  --output optional_gate/outputs/gate_result.mp4 \
  --imgsz 640 --conf 0.25 --device auto
```

在 `gate_demo_raw.webm` 全程 840 帧、1280×720 分辨率上的帧间抖动实测如下：

- 旧 `YOLO11s-pose` `--raw`：`P50 = 1.50 px`，`P95 = 12.40 px`，`Max = 31.47 px`，超过 `10 px` 跳变 67 次，超过 `5 px` 跳变 178 次。
- 新 5 类局部弯头 `YOLO11s` `--raw`：`P50 = 0.86 px`，`P95 = 4.59 px`，超过 `5 px` 跳变 38 次，速度 `58.8 FPS`。
- 新 5 类局部弯头 `YOLO11s` 叠加默认 `HUBER+SMOOTH`：`P50 = 0.48 px`，`P95 = 2.53 px`，`Max = 4.15 px`，超过 `5 px` 与 `10 px` 的跳变均为 0 次，速度 `51.2 FPS`。

可视化图例说明：

- 亮绿色四边形 `PRIMARY` 表示距离相机最近的主门框，浅蓝色四边形表示其余较远门框。
- 橙色圆点为预测的 4 个门框角点，中心红点为门框中心 `(u, v)`，画面中央白色十字为光轴主点 `(cx, cy)`。

交付文件：

- **完整演示视频**：[`outputs/gate_demo_full.mp4`](outputs/gate_demo_full.mp4)，840 帧，H.264 编码，6.9 MB，默认模式 `51.2 FPS`、均值耗时 `19.52 ms`，纯单帧 `--raw` 模式 `58.8 FPS`，最近门框深度 $Z \in [2.08\text{ m}, 5.60\text{ m}]$，水平方位角 $\theta \in [-32.9^\circ, +15.1^\circ]$。
- **无标注原始测试视频**：[`../raw_test_videos/gate_demo_raw.webm`](../raw_test_videos/gate_demo_raw.webm)。
- **模型权重**：[`weights/gate_best.pt`](weights/gate_best.pt)，18.3 MB。

![门框锁框与测距演示预览](assets/gate_demo_preview.jpg)
