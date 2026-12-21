# 选做任务：水下门框 4 角点精准锁框、测距与水平方位角（v2）

本目录包含选做任务的全部代码、纯 OpenCV 亚像素真标签提取器、模型权重、训练曲线与完整推理演示视频。

## 一、方案升级：彻底弃用伪标签，回归亚像素级真标签

v1 版本因采用轻量模型伪标签自举，导致 4 角点在部分帧存在漂移。v2 版本彻底重构：
1. **纯 OpenCV 亚像素精确真标签（`extract_exact_gate_gt.py`）**：
   - 利用水下橙红 PVC 管在局部红通道上的显著峰值（局部均值差分自适应阈值）+ 形态学开运算剔除实心红浮球；
   - 对每扇门框上下左右四条管带分别调用 **`cv2.fitLine(..., cv2.DIST_HUBER)`** 做 Huber 鲁棒直线拟合，并求四条管子中心线的精确交点，得到死死钉在 4 个白色弯头中心的亚像素 4 角点真值（`TL, TR, BR, BL`）；
   - 经严格凸性、坡度与轮廓一致性检验，从真实录像提取 **185 帧（258 门框）训练真值** + **50 帧独立测试视频验证真值**。
2. **数学精确 3D 投影水下合成门框**：
   - 按精确相机内参 `K` 与真实物理尺寸 `1.5 m × 1.2 m` 做 3D 透视投影，合成 **313 帧** 覆盖强浑浊、暗光、大偏航角与浮球遮挡的数学零误差 4 角点训练图，与真实 OpenCV 真值合并为 **498 帧** 训练集。
3. **升级 `YOLO11s-pose` + 高关键点权重 (`pose=18.0`)**：

```bash
yolo pose train \
  model=yolo11s-pose.pt data=optional_gate/data_v2.yaml \
  epochs=50 patience=15 imgsz=640 batch=16 device=mps workers=4 cache=ram seed=42 \
  pose=18.0 hsv_h=0.05 hsv_s=0.7 hsv_v=0.6 degrees=10 scale=0.5 translate=0.15 fliplr=0.5 flipud=0.0 \
  project=runs/gate name=yolo11s_pose_v2 exist_ok=True plots=True
```

### v1 vs v2 评估对比（纯 OpenCV 亚像素验证集）

| 版本 | 模型与真值来源 | Box Precision | Box Recall | Box mAP50–95 | **4 角点 Pose mAP50–95** | 推理速度 (MPS) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| v1 | `YOLO11n-pose`（含伪标签） | 0.981 | 0.924 | 0.819 | 0.939 | 100.7 FPS |
| **v2（最终）** | **`YOLO11s-pose`（纯 OpenCV Huber 直线交点 + 3D 合成精确 GT）** | **0.980** | **0.973** | **0.912 (+9.3%)** | **0.984 (+4.5%)** | **68.0 FPS** |

![纯 OpenCV 亚像素真标签核验](assets/gate_exact_opencv_gt.jpg)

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
# 默认启用 ROI 内 Huber 管线亚像素吸附 + 速度自适应时序跟踪平滑（传 --raw 可关闭以对比纯 YOLO 原始输出）
python optional_gate/infer_gate.py \
  --model optional_gate/weights/gate_best.pt \
  --source path/to/gate_video.webm \
  --output optional_gate/outputs/gate_result.mp4 \
  --imgsz 640 --conf 0.35 --device auto
```

- **部署后处理稳定性对比（`gate_demo_raw.webm` 全程 840 帧，1280×720 原图角点抖动实测）**：
  - 纯 `YOLO11s-pose` (`--raw`)：`P50 = 2.39 px`，`P95 = 19.17 px`，`Max = 31.47 px`，`>10 px` 跳变 **74 次**，闪断 16 次；
  - **默认 `HUBER+SMOOTH`**：`P50 = 1.50 px`，**`P95 = 3.03 px (-84%)`**，**`Max = 3.81 px (-88%)`**，**`>10 px` 跳变 0 次**，闪断降至 5 次（实时 42.1 FPS，离线定量指标仍严格基于纯模型原始输出）。

- **可视化说明**（画面中全部为模型实时预测，无冗余重框）：
  - **亮绿色 4 角点四边形（`PRIMARY`）**：距离相机最近的主目标门框；
  - **浅蓝色 4 角点四边形（`Gate#2` 等）**：视野内其余较远门框；
  - **橙色圆点**：预测的 4 个门框角点；**中心红点**：门框中心 `(u, v)`；**画面中央白色十字**：光轴中心 `(cx, cy)`。
- **完整演示视频**：[`outputs/gate_demo_full.mp4`](outputs/gate_demo_full.mp4)（840 帧，H.264 编码，7.0 MB，**68.0 FPS / 14.71 ms**，最近门框 $Z \in [1.55\text{ m}, 4.91\text{ m}]$，$\theta \in [-37.8^\circ, +33.2^\circ]$）
- **对应无标注原始测试视频**：[`../raw_test_videos/gate_demo_raw.webm`](../raw_test_videos/gate_demo_raw.webm)（可用于其他模型横向对比或复现）
- **模型权重**：[`weights/gate_best.pt`](weights/gate_best.pt)（19 MB）

![新版门框锁框与测距演示预览](assets/gate_demo_preview.jpg)
