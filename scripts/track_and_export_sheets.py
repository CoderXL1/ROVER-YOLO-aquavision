"""Run the 1-class plate localizer across all digit videos, track each physical plate
across frames, save track JSONs, and render one contact sheet per video for 100%
human-verified digit (0-9) assignment.
"""
import json
import math
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path("/Users/leoxia/.gemini/antigravity/scratch/aquavision-yolo")
VIDEO_DIR = ROOT / "raw_videos" / "digits"
MODEL_PATH = ROOT / "work" / "plate_localizer" / "v1" / "weights" / "best.pt"
TRACK_DIR = ROOT / "work" / "tracks"
SHEET_DIR = ROOT / "work" / "track_sheets"


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-6)


def center(b):
    return ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5)


def process_video(model, vpath: Path):
    cap = cv2.VideoCapture(str(vpath))
    frames = []
    while True:
        ret, f = cap.read()
        if not ret:
            break
        frames.append(f)
    cap.release()

    H, W = frames[0].shape[:2]
    # Run batched inference on MPS
    all_dets = []
    bs = 16
    for i in range(0, len(frames), bs):
        batch = frames[i:i+bs]
        results = model.predict(batch, imgsz=640, conf=0.40, iou=0.45, device="mps", verbose=False)
        for r in results:
            boxes = []
            if r.boxes is not None and len(r.boxes) > 0:
                for b in r.boxes:
                    x1, y1, x2, y2 = b.xyxy[0].tolist()
                    c = float(b.conf.item())
                    # Skip extremely clipped tiny slivers at image border
                    bw, bh = x2 - x1, y2 - y1
                    if bw < 16 or bh < 16:
                        continue
                    boxes.append([x1, y1, x2, y2, c])
            all_dets.append(boxes)

    # Simple multi-object tracker across frames
    tracks = []  # each: {id, last_frame, last_box, obs: [{frame, box, conf}]}
    next_id = 0
    for fidx, dets in enumerate(all_dets):
        active = [t for t in tracks if fidx - t["last_frame"] <= 8]
        used_tracks = set()
        # Greedy match by IoU + center distance
        pairs = []
        for di, d in enumerate(dets):
            dcx, dcy = center(d)
            dsize = max(d[2] - d[0], d[3] - d[1])
            for ti, t in enumerate(active):
                ov = iou(d, t["last_box"])
                tcx, tcy = center(t["last_box"])
                dist = math.hypot(dcx - tcx, dcy - tcy)
                dt = max(1, fidx - t["last_frame"])
                max_dist = max(85.0, dsize * 1.4) * min(dt, 3)
                if ov > 0.15 or dist < max_dist:
                    score = ov * 2.0 - dist / (max_dist + 1e-6)
                    pairs.append((score, di, ti))
        pairs.sort(reverse=True)
        matched_d = set()
        for _, di, ti in pairs:
            if di in matched_d or ti in used_tracks:
                continue
            matched_d.add(di)
            used_tracks.add(ti)
            t = active[ti]
            t["last_frame"] = fidx
            t["last_box"] = dets[di][:4]
            t["obs"].append({"frame": fidx, "box": dets[di][:4], "conf": dets[di][4]})

        for di, d in enumerate(dets):
            if di not in matched_d:
                tracks.append({
                    "id": next_id,
                    "last_frame": fidx,
                    "last_box": d[:4],
                    "obs": [{"frame": fidx, "box": d[:4], "conf": d[4]}],
                })
                next_id += 1

    # Filter out spurious short tracks (< 5 frames)
    valid_tracks = [t for t in tracks if len(t["obs"]) >= 5]
    # Re-index sequentially by first appearance frame
    valid_tracks.sort(key=lambda t: t["obs"][0]["frame"])
    for new_id, t in enumerate(valid_tracks):
        t["id"] = new_id

    # Save track JSON
    out_json = TRACK_DIR / f"{vpath.stem}.json"
    with open(out_json, "w") as f:
        json.dump({
            "video": str(vpath),
            "width": W,
            "height": H,
            "num_frames": len(frames),
            "tracks": [{"id": t["id"], "obs": t["obs"]} for t in valid_tracks],
        }, f)

    # Render contact sheet with best crop per track
    tiles = []
    for t in valid_tracks:
        # Pick observation with largest area that isn't clipped at frame border
        def score_obs(o):
            x1, y1, x2, y2 = o["box"]
            area = (x2 - x1) * (y2 - y1)
            margin = min(x1, y1, W - x2, H - y2)
            border_ok = 1.0 if margin > 12 else 0.3
            return area * border_ok * o["conf"]

        best_o = max(t["obs"], key=score_obs)
        f = frames[best_o["frame"]]
        x1, y1, x2, y2 = best_o["box"]
        bw, bh = x2 - x1, y2 - y1
        pad = int(max(bw, bh) * 0.25)
        cx1, cy1 = max(0, int(x1) - pad), max(0, int(y1) - pad)
        cx2, cy2 = min(W, int(x2) + pad), min(H, int(y2) + pad)
        crop = f[cy1:cy2, cx1:cx2]
        # Resize to 160x160 with aspect preservation + contrast stretch for crystal clarity
        ch, cw = crop.shape[:2]
        scale = 160.0 / max(ch, cw, 1)
        resized = cv2.resize(crop, (max(1, int(cw * scale)), max(1, int(ch * scale))), interpolation=cv2.INTER_CUBIC)
        canvas = np.full((190, 168, 3), 30, dtype=np.uint8)
        y_off = 26 + (160 - resized.shape[0]) // 2
        x_off = 4 + (160 - resized.shape[1]) // 2
        canvas[y_off:y_off + resized.shape[0], x_off:x_off + resized.shape[1]] = resized
        cv2.putText(canvas, f"T{t['id']:02d} (n={len(t['obs'])})", (6, 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 255, 180), 2)
        tiles.append(canvas)

    if tiles:
        cols = 6
        rows = math.ceil(len(tiles) / cols)
        blank = np.full((190, 168, 3), 30, dtype=np.uint8)
        while len(tiles) < rows * cols:
            tiles.append(blank)
        grid = np.vstack([np.hstack(tiles[r*cols:(r+1)*cols]) for r in range(rows)])
        sheet_path = SHEET_DIR / f"{vpath.stem}_tracks.jpg"
        cv2.imwrite(str(sheet_path), grid)
        print(f"{vpath.stem}: {len(valid_tracks)} tracks -> {sheet_path.name}")
    else:
        print(f"{vpath.stem}: 0 tracks!")


def main():
    TRACK_DIR.mkdir(parents=True, exist_ok=True)
    SHEET_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(MODEL_PATH))
    for vpath in sorted(VIDEO_DIR.glob("*.webm")):
        process_video(model, vpath)


if __name__ == "__main__":
    main()
