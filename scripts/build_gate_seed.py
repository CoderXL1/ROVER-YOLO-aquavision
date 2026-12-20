"""Extract high-precision 4-corner + bbox gate seed annotations from clear/training
gate videos (orange PVC pipe frames), then visually verify before bootstrapping
a YOLO11-pose gate detector across all 4 water conditions.
"""
from pathlib import Path
import cv2
import numpy as np

ROOT = Path("/Users/leoxia/.gemini/antigravity/scratch/aquavision-yolo")
SEED_DIR = ROOT / "work" / "gate_seed"
SCRATCH = Path("/Users/leoxia/.gemini/antigravity/brain/3a3341eb-5b1a-403f-ace8-2860639bb936/scratch")


def detect_gates_strict(frame):
    H, W = frame.shape[:2]
    b, g, r = cv2.split(frame)
    rf, gf, bf = r.astype(np.float32), g.astype(np.float32), b.astype(np.float32)
    rg = rf - gf
    rb = rf - bf
    rg_med, rb_med = float(np.median(rg)), float(np.median(rb))

    # Orange/red PVC pipe mask (excludes cyan water and yellow buoy where G > R + 15)
    mask = ((rg > rg_med + 32) & (rb > rb_med + 32) & (rf > gf - 18)).astype(np.uint8) * 255

    # Suppress solid round red buoy via morphological opening
    k_buoy = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    buoy = cv2.dilate(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_buoy),
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (27, 27)))
    pipes = cv2.bitwise_and(mask, cv2.bitwise_not(buoy))

    # Bridge white elbow joints (~20-35px) into closed rectangular frames
    pad_d = 19
    conn = cv2.dilate(pipes, cv2.getStructuringElement(cv2.MORPH_RECT, (pad_d, pad_d)))
    conn = cv2.morphologyEx(conn, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (41, 41)))

    contours, _ = cv2.findContours(conn, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    gates = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        # Shrink back the dilation margin
        shrink = pad_d // 2
        x1 = max(0, x + shrink)
        y1 = max(0, y + shrink)
        x2 = min(W - 1, x + bw - shrink)
        y2 = min(H - 1, y + bh - shrink)
        gw, gh = x2 - x1, y2 - y1
        if gw < 70 or gh < 55:
            continue
        aspect = gw / max(gh, 1)
        # Gate physical aspect ratio is 1.5 / 1.2 = 1.25; allow perspective foreshortening [0.65, 1.9]
        if not (0.65 <= aspect <= 1.9):
            continue
        roi = pipes[y1:y2, x1:x2]
        if roi.size == 0:
            continue
        # Must be hollow inside
        inner = roi[int(gh * 0.25):int(gh * 0.75), int(gw * 0.25):int(gw * 0.75)]
        if inner.size == 0 or float(np.mean(inner > 0)) > 0.04:
            continue
        # Require orange pipes on ALL 4 sides (top, bottom, left, right) for strict seed purity!
        top_cov = float(np.mean(roi[:max(3, int(gh * 0.16)), :] > 0))
        bot_cov = float(np.mean(roi[int(gh * 0.84):, :] > 0))
        lft_cov = float(np.mean(roi[:, :max(3, int(gw * 0.16))] > 0))
        rgt_cov = float(np.mean(roi[:, int(gw * 0.84):] > 0))
        if min(top_cov, bot_cov, lft_cov, rgt_cov) < 0.03:
            continue

        # Fit 4 exact corners (TL, TR, BR, BL) from the 4 border pipe strips
        # Top strip -> y_top(x), Bottom strip -> y_bot(x), Left strip -> x_lft(y), Right strip -> x_rgt(y)
        ty, tx = np.where(roi[:max(4, int(gh * 0.20)), :] > 0)
        by, bx = np.where(roi[int(gh * 0.80):, :] > 0)
        ly, lx = np.where(roi[:, :max(4, int(gw * 0.20))] > 0)
        ry, rx = np.where(roi[:, int(gw * 0.80):] > 0)
        if min(len(tx), len(bx), len(lx), len(rx)) < 10:
            continue

        by = by + int(gh * 0.80)
        rx = rx + int(gw * 0.80)

        # Robust linear fit for top/bottom y = a*x + b, left/right x = c*y + d
        at, bt = np.polyfit(tx + x1, ty + y1, 1)
        ab, bb = np.polyfit(bx + x1, by + y1, 1)
        cl, dl = np.polyfit(ly + y1, lx + x1, 1)
        cr, dr = np.polyfit(ry + y1, rx + x1, 1)
        # Upright rectangular gate frames have gentle perspective slopes
        if abs(at) > 0.35 or abs(ab) > 0.35 or abs(cl) > 0.25 or abs(cr) > 0.25:
            continue

        def intersect(a, b_coef, c, d_coef):
            # y = a*x + b, x = c*y + d  =>  y = a*(c*y + d) + b => y*(1 - a*c) = a*d + b
            denom = 1.0 - a * c
            if abs(denom) < 1e-4:
                return None
            yy = (a * d_coef + b_coef) / denom
            xx = c * yy + d_coef
            return (float(xx), float(yy))

        tl = intersect(at, bt, cl, dl)
        tr = intersect(at, bt, cr, dr)
        br = intersect(ab, bb, cr, dr)
        bl = intersect(ab, bb, cl, dl)
        if any(p is None for p in (tl, tr, br, bl)):
            continue
        # Strict convexity & upright ordering check
        if not (tl[0] < tr[0] - 30 and bl[0] < br[0] - 30 and tl[1] < bl[1] - 30 and tr[1] < br[1] - 30):
            continue
        quad_area = cv2.contourArea(np.array([tl, tr, br, bl], dtype=np.float32))
        kps = [tl, tr, br, bl]
        # Sanity check corners lie near the bbox
        xs = [p[0] for p in kps]
        ys = [p[1] for p in kps]
        nx1, ny1, nx2, ny2 = min(xs), min(ys), max(xs), max(ys)
        if quad_area < 0.72 * max(1.0, (nx2 - nx1) * (ny2 - ny1)):
            continue
        if nx1 < -20 or ny1 < -20 or nx2 > W + 20 or ny2 > H + 20:
            continue
        nx1, ny1 = max(0.0, nx1), max(0.0, ny1)
        nx2, ny2 = min(float(W - 1), nx2), min(float(H - 1), ny2)
        kps = [(max(0.0, min(W - 1.0, px)), max(0.0, min(H - 1.0, py))) for (px, py) in kps]
        gates.append(((nx1, ny1, nx2, ny2), kps))
    return gates


def main():
    import shutil
    if SEED_DIR.exists():
        shutil.rmtree(SEED_DIR)
    for sub in ["images/train", "images/val", "labels/train", "labels/val"]:
        (SEED_DIR / sub).mkdir(parents=True, exist_ok=True)

    videos = [
        ("clear", ROOT / "raw_videos/gates/gate_train_01_clear.webm"),
        ("training", ROOT / "raw_videos/gates/gate_train_02_training.webm"),
    ]

    samples = []
    for tag, vpath in videos:
        cap = cv2.VideoCapture(str(vpath))
        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if idx % 3 == 0:
                gs = detect_gates_strict(frame)
                if gs:
                    samples.append((f"{tag}_{idx:04d}", frame.copy(), gs))
            idx += 1
        cap.release()

    print(f"Total strict gate seed frames: {len(samples)}")
    vis_tiles = []
    for i, (name, frame, gs) in enumerate(samples):
        split = "val" if i % 10 == 0 else "train"
        H, W = frame.shape[:2]
        cv2.imwrite(str(SEED_DIR / "images" / split / f"{name}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        lines = []
        for (x1, y1, x2, y2), kps in gs:
            cx, cy = ((x1 + x2) * 0.5) / W, ((y1 + y2) * 0.5) / H
            bw, bh = (x2 - x1) / W, (y2 - y1) / H
            kp_str = " ".join(f"{px/W:.6f} {py/H:.6f} 2" for (px, py) in kps)
            lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} {kp_str}")
        (SEED_DIR / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + "\n")

        if len(vis_tiles) < 9 and i % max(1, len(samples) // 9) == 0:
            vis = frame.copy()
            for (x1, y1, x2, y2), kps in gs:
                cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 3)
                pts = np.array(kps, dtype=np.int32)
                cv2.polylines(vis, [pts], True, (0, 255, 255), 2)
                for j, (px, py) in enumerate(kps):
                    cv2.circle(vis, (int(px), int(py)), 7, (0, 128, 255), -1)
            vis_tiles.append(cv2.resize(vis, (426, 240)))

    yaml_text = f"""path: {SEED_DIR}
train: images/train
val: images/val
kpt_shape: [4, 3]
flip_idx: [1, 0, 3, 2]
names:
  0: gate
"""
    (SEED_DIR / "data.yaml").write_text(yaml_text)
    if len(vis_tiles) >= 9:
        grid = np.vstack([np.hstack(vis_tiles[0:3]), np.hstack(vis_tiles[3:6]), np.hstack(vis_tiles[6:9])])
        cv2.imwrite(str(SCRATCH / "gate_seed_check.jpg"), grid)
        print("Saved gate_seed_check.jpg")


if __name__ == "__main__":
    main()
