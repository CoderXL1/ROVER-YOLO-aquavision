"""Build the full 4-water-condition grouped 4-corner YOLO-pose gate dataset
using the geometrically validated seed model + convexity filtering.
"""
import shutil
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path("/Users/leoxia/.gemini/antigravity/scratch/aquavision-yolo")
VIDEO_DIR = ROOT / "raw_videos" / "gates"
SEED_MODEL = ROOT / "runs" / "pose" / "work" / "gate_localizer" / "v1" / "weights" / "best.pt"
DS_DIR = ROOT / "optional_gate" / "dataset"
ASSETS_DIR = ROOT / "optional_gate" / "assets"

VIDEO_SPLITS = {
    "gate_train_01_clear.webm": "train",
    "gate_train_02_training.webm": "train",
    "gate_train_03_overcast.webm": "train",
    "gate_train_04_turbid.webm": "train",
    "gate_test_demo.webm": "val",
}


def valid_gate_quad(pts):
    if pts is None or pts.shape != (4, 2):
        return False
    tl, tr, br, bl = pts
    if not (tl[0] < tr[0] - 25 and bl[0] < br[0] - 25 and tl[1] < bl[1] - 25 and tr[1] < br[1] - 25):
        return False
    area = cv2.contourArea(pts.astype(np.float32))
    bw = max(pts[:, 0]) - min(pts[:, 0])
    bh = max(pts[:, 1]) - min(pts[:, 1])
    if bw < 50 or bh < 45:
        return False
    if area < 0.65 * bw * bh:
        return False
    return True


def main():
    if DS_DIR.exists():
        shutil.rmtree(DS_DIR)
    for split in ["train", "val"]:
        (DS_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (DS_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(SEED_MODEL))
    counts = {"train": {"imgs": 0, "neg": 0, "gates": 0}, "val": {"imgs": 0, "neg": 0, "gates": 0}}
    vis_tiles = []

    for vname, split in VIDEO_SPLITS.items():
        vpath = VIDEO_DIR / vname
        cap = cv2.VideoCapture(str(vpath))
        frames = []
        while True:
            ret, f = cap.read()
            if not ret:
                break
            frames.append(f)
        cap.release()

        stride = 5 if split == "train" else 6
        sampled = [(i, frames[i]) for i in range(0, len(frames), stride)]
        # Batched inference
        neg_kept = 0
        for b0 in range(0, len(sampled), 16):
            chunk = sampled[b0:b0+16]
            results = model.predict([c[1] for c in chunk], imgsz=640, conf=0.45, iou=0.45, device="mps", verbose=False)
            for (fidx, frame), res in zip(chunk, results):
                H, W = frame.shape[:2]
                lines = []
                drawn = []
                if res.boxes is not None and len(res.boxes) > 0 and res.keypoints is not None:
                    for bi, b in enumerate(res.boxes):
                        pts = res.keypoints.xy[bi].cpu().numpy()
                        if not valid_gate_quad(pts):
                            continue
                        x1, y1, x2, y2 = b.xyxy[0].tolist()
                        x1, y1 = max(0.0, min(x1, float(pts[:, 0].min()))), max(0.0, min(y1, float(pts[:, 1].min())))
                        x2, y2 = min(float(W - 1), max(x2, float(pts[:, 0].max()))), min(float(H - 1), max(y2, float(pts[:, 1].max())))
                        cx, cy = ((x1 + x2) * 0.5) / W, ((y1 + y2) * 0.5) / H
                        bw, bh = (x2 - x1) / W, (y2 - y1) / H
                        kp_str = " ".join(f"{max(0.0, min(1.0, p[0]/W)):.6f} {max(0.0, min(1.0, p[1]/H)):.6f} 2" for p in pts)
                        lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} {kp_str}")
                        drawn.append(((x1, y1, x2, y2), pts))

                stem = f"{Path(vname).stem}_f{fidx:04d}"
                if not lines:
                    # Keep pure-water negatives from turbid video
                    if "turbid" in vname and neg_kept < 15:
                        cv2.imwrite(str(DS_DIR / "images" / split / f"{stem}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                        (DS_DIR / "labels" / split / f"{stem}.txt").write_text("")
                        counts[split]["imgs"] += 1
                        counts[split]["neg"] += 1
                        neg_kept += 1
                    continue

                cv2.imwrite(str(DS_DIR / "images" / split / f"{stem}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                (DS_DIR / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n")
                counts[split]["imgs"] += 1
                counts[split]["gates"] += len(lines)

                if len(vis_tiles) < 6 and fidx in (45, 120, 210) and split == "train":
                    vis = frame.copy()
                    for (x1, y1, x2, y2), pts in drawn:
                        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 3)
                        cv2.polylines(vis, [pts.astype(np.int32)], True, (0, 255, 255), 2)
                        for px, py in pts:
                            cv2.circle(vis, (int(px), int(py)), 6, (0, 128, 255), -1)
                    cv2.putText(vis, Path(vname).stem, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 200), 2)
                    vis_tiles.append(cv2.resize(vis, (426, 240)))

    yaml_text = """# AquaVision Underwater Gate 4-Corner Pose Dataset (Optional Task)
path: optional_gate/dataset
train: images/train
val: images/val

kpt_shape: [4, 3]
flip_idx: [1, 0, 3, 2]

names:
  0: gate
"""
    (ROOT / "optional_gate" / "data.yaml").write_text(yaml_text)
    if len(vis_tiles) >= 6:
        grid = np.vstack([np.hstack(vis_tiles[:3]), np.hstack(vis_tiles[3:6])])
        cv2.imwrite(str(ASSETS_DIR / "gate_label_examples.jpg"), grid)
    print("Gate Dataset Summary:", counts)


if __name__ == "__main__":
    main()
