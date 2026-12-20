"""Step 1 of semi-auto labeling: extract high-precision 1-class plate seed boxes
from clear/training videos to bootstrap a water-condition-invariant plate localizer.
"""
import os
import cv2
import numpy as np
from pathlib import Path

ROOT = Path("/Users/leoxia/.gemini/antigravity/scratch/aquavision-yolo")
SEED_DIR = ROOT / "work" / "plate_seed"
SCRATCH = Path("/Users/leoxia/.gemini/antigravity/brain/3a3341eb-5b1a-403f-ace8-2860639bb936/scratch")


def detect_plates_strict(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32)
    val = hsv[:, :, 2].astype(np.float32)
    r = frame[:, :, 2].astype(np.float32)

    sat_med = float(np.median(sat))
    r_med = float(np.median(r))
    v_med = float(np.median(val))

    mask = ((sat < sat_med - 24) & (r > r_med + 12) & (val > v_med + 8)).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    h, w = frame.shape[:2]
    boxes = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 350 or area > 320000:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < 20 or bh < 20:
            continue
        aspect = bw / max(bh, 1)
        if not (0.55 <= aspect <= 1.85):
            continue
        extent = area / (bw * bh)
        if extent < 0.52:
            continue
        # Must have crisp dark digit inside bright white plate
        roi_v = val[y:y+bh, x:x+bw]
        p90 = np.percentile(roi_v, 90)
        p10 = np.percentile(roi_v, 10)
        if (p90 - p10) < 30:
            continue
        # Inner dark pixel ratio check (eliminates pure bright caustics or white pipes)
        iy1, iy2 = y + int(bh * 0.12), y + int(bh * 0.88)
        ix1, ix2 = x + int(bw * 0.12), x + int(bw * 0.88)
        inner = val[iy1:iy2, ix1:ix2]
        if inner.size == 0:
            continue
        dark_ratio = float(np.mean(inner < (p90 - 28)))
        if not (0.04 <= dark_ratio <= 0.55):
            continue
        # Slight 2px margin so underline / edges are never clipped
        x1 = max(0, x - 2)
        y1 = max(0, y - 2)
        x2 = min(w - 1, x + bw + 2)
        y2 = min(h - 1, y + bh + 2)
        boxes.append((x1, y1, x2, y2))
    return boxes


def main():
    for sub in ["images/train", "images/val", "labels/train", "labels/val"]:
        (SEED_DIR / sub).mkdir(parents=True, exist_ok=True)

    videos = [
        ("clear", ROOT / "raw_videos/digits/train_01_clear.webm"),
        ("training", ROOT / "raw_videos/digits/train_02_training.webm"),
    ]

    samples = []
    for tag, vpath in videos:
        cap = cv2.VideoCapture(str(vpath))
        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if idx % 4 == 0:
                boxes = detect_plates_strict(frame)
                if boxes:
                    samples.append((f"{tag}_{idx:04d}", frame.copy(), boxes))
            idx += 1
        cap.release()

    print(f"Total strict seed frames: {len(samples)}")
    # 90/10 split for seed plate localizer
    vis_tiles = []
    for i, (name, frame, boxes) in enumerate(samples):
        split = "val" if i % 10 == 0 else "train"
        img_path = SEED_DIR / "images" / split / f"{name}.jpg"
        lbl_path = SEED_DIR / "labels" / split / f"{name}.txt"
        cv2.imwrite(str(img_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        h, w = frame.shape[:2]
        with open(lbl_path, "w") as f:
            for (x1, y1, x2, y2) in boxes:
                cx = ((x1 + x2) / 2.0) / w
                cy = ((y1 + y2) / 2.0) / h
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h
                f.write(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
        if len(vis_tiles) < 9 and i % max(1, len(samples) // 9) == 0:
            vis = frame.copy()
            for (x1, y1, x2, y2) in boxes:
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 3)
            vis_tiles.append(cv2.resize(vis, (426, 240)))

    yaml_text = f"""path: {SEED_DIR}
train: images/train
val: images/val
names:
  0: plate
"""
    (SEED_DIR / "data.yaml").write_text(yaml_text)

    if len(vis_tiles) >= 9:
        grid = np.vstack([
            np.hstack(vis_tiles[0:3]),
            np.hstack(vis_tiles[3:6]),
            np.hstack(vis_tiles[6:9]),
        ])
        out_vis = SCRATCH / "seed_plate_check.jpg"
        cv2.imwrite(str(out_vis), grid)
        print(f"Saved visual check to {out_vis}")


if __name__ == "__main__":
    main()
