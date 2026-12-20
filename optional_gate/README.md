# 选做任务：水下门框 4 角点识别、测距与水平方位角

本目录包含选做任务的全部代码、数据集配置、模型权重、训练曲线与完整推理演示视频。

## 一、方案设计

- **模型选型**：采用 **`YOLO11n-pose`** 同时预测门框边界框与 **4 个门框角点**（`TL, TR, BR, BL`，`kpt_shape: [4, 3]`，`flip_idx: [1, 0, 3, 2]`），仅 2.65M 参数（5.3 MB），单帧纯推理仅 `3.1 ms`。
- **数据集**：从仿真器「识别门」前视场景采集 5 段独立视频（覆盖 `清水 / 青绿 / 弱光 / 浑浊` 4 种水况及纯水体负样本），严格按视频隔离划分：
  - `train`：322 张图（含 15 张纯浑浊背景负样本），544 个 4 角点门框标注；
  - `val`（独立演示测试视频）：140 张图，171 个门框标注。

### 训练与评估结果

```bash
yolo pose train \
  model=yolo11n-pose.pt data=optional_gate/data.yaml \
  epochs=30 patience=12 imgsz=640 batch=16 device=mps workers=4 cache=ram seed=42 \
  hsv_h=0.05 hsv_s=0.7 hsv_v=0.6 degrees=12 scale=0.6 translate=0.15 fliplr=0.5 flipud=0.0 \
  project=runs/gate name=yolo11n_pose_640 exist_ok=True plots=True
```

- **Box 指标**：Precision = `0.981` | Recall = `0.924` | mAP50 = `0.960` | mAP50–95 = `0.819`
- **4 角点 Pose 指标**：Precision = `0.981` | Recall = `0.924` | mAP50 = `0.960` | **mAP50–95 = `0.939`**
- **推理速度（Apple M5 MPS）**：均值 `9.93 ms`（**100.7 FPS**），P95 `16.53 ms`

![门框训练曲线](assets/results.svg)

---

## 二、相机内参来源与测距/方位角假设

### 1. 相机内参来源
根据 AquaVision 仿真器前端 `THREE.PerspectiveCamera` 渲染参数（`world.js` / `rov.js`）：
- 图像分辨率：`W = 1280 px`，`H = 720 px`（16:9，方形像素）
- 水平视场角：`HFOV = 80°`（半视场角 `40°`），垂直视场角 `VFOV ≈ 50.534°`
- 像素焦距与主点：
  - $f_x = f_y = \frac{W / 2}{\tan(40^\circ)} = \frac{640}{\tan(40^\circ)} \approx 762.722\text{ px}$
  - $c_x = 640.0\text{ px},\quad c_y = 360.0\text{ px}$

### 2. 深度 $Z$ 与水平方位角 $\theta$ 计算及近似假设
已知门框物理尺寸为宽 $W_{\text{gate}} = 1.5\text{ m}$、高 $H_{\text{gate}} = 1.2\text{ m}$。在理想针孔相机模型（无径向/切向畸变）及门框近似正对相机的假设下：
- **光轴深度**：
  $$Z_w = \frac{f_x \times 1.5}{w}, \qquad Z_h = \frac{f_y \times 1.2}{h}$$
  其中 $w, h$ 由模型预测的 4 个门框角点求得（$w = \frac{1}{2}(\|\text{TR}-\text{TL}\| + \|\text{BR}-\text{BL}\|)$，$h = \frac{1}{2}(\|\text{BL}-\text{TL}\| + \|\text{BR}-\text{TR}\|)$）。当门框近似正对（$1.0 \le w/h \le 1.5$）时取 $Z = \frac{1}{2}(Z_w + Z_h)$；当存在较大水平偏航角导致横向透视缩短时，优先采用受偏航影响更小的垂直高度估计 $Z_h$。
- **水平方位角**（向右为正）：
  $$\theta = \arctan\!\left(\frac{u - c_x}{f_x}\right) \times \frac{180^\circ}{\pi}$$
  其中 $u$ 为门框 4 角点平均横坐标（门框中心水平像素位置）。

---

## 三、推理命令与完整演示视频

```bash
python optional_gate/infer_gate.py \
  --model optional_gate/weights/gate_best.pt \
  --source path/to/gate_video.webm \
  --output optional_gate/outputs/gate_result.mp4 \
  --imgsz 640 --conf 0.35 --device auto
```

- **完整推理视频**：[`outputs/gate_demo_full.mp4`](outputs/gate_demo_full.mp4)（840 帧，H.264 编码，7.5 MB，实时 **100.7 FPS**）
  - 实测最近门框深度 $Z$ 平滑变化范围：`1.27 m ～ 4.32 m`
  - 实测水平方位角 $\theta$ 平滑变化范围：`-38.7° ～ +14.6°`（门在画面右侧为正、左侧为负）
- **模型权重**：[`weights/gate_best.pt`](weights/gate_best.pt)（5.3 MB）

![门框测距与方位角演示预览](assets/gate_demo_preview.jpg)
