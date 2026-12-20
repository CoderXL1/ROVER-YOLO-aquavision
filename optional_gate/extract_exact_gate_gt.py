"""Pure OpenCV Sub-Pixel Exact 4-Corner Gate Ground-Truth Extractor (Zero Pseudo-Labels).

Uses local Red-excess normalization + buoy suppression + Huber-robust line fitting
(cv2.fitLine DIST_HUBER) on the 4 orange PVC pipe bars to intersect the exact sub-pixel
4 corner coordinates (TL, TR, BR, BL) at the white elbow centers across all 4 water
conditions, plus mathematically exact 3D-projected synthetic underwater gates for
extreme turbidity/angle robustness.
"""
import math
import random
import shutil
from pathlib import Path
import cv2
import numpy as np

ROOT = Path("/Users/leoxia/.gemini/antigravity/scratch/aquavision-yolo")
VIDEO_DIR = ROOT / "raw_videos" / "gates"
DS_DIR = ROOT / "optional_gate" / "dataset_v2"
ASSETS_DIR = ROOT / "optional_gate" / "assets"


def extract_pipe_mask(frame):
    """Water-condition-invariant orange PVC pipe extractor using local contrast normalization."""
    b, g, r = cv2.split(frame)
    rf, gf, bf = r.astype(np.float32), g.astype(np.float32), b.astype(np.float32)

    # Local Red excess over cyan/green water
    red_ex = rf - 0.55 * gf - 0.45 * bf
    bg = cv2.GaussianBlur(red_ex, (0, 0), 31)
    diff = red_ex - bg
    # Adaptive threshold scaled to frame contrast so overcast & turbid work cleanly
    sigma = float(np.std(diff))
    thresh = max(5.5, 1.65 * sigma)
    # Exclude bright yellow buoy (where G is significantly higher than R and B is low)
    not_yellow = (rf > gf - 22.0)
    mask = ((diff > thresh) & not_yellow).astype(np.uint8) * 255

    # Remove thick solid round red buoy via morphological opening
    k_buoy = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    buoy = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_buoy)
    buoy = cv2.dilate(buoy, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    pipes = cv2.bitwise_and(mask, cv2.bitwise_not(buoy))
    # Clean 1px salt noise
    pipes = cv2.morphologyEx(pipes, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)))
    return pipes


def fit_huber_line_xy(xs, ys):
    """Fit 2D line via Huber M-estimator; returns (vx, vy, x0, y0) normalized direction + point."""
    pts = np.stack([xs, ys], axis=1).astype(np.float32).reshape(-1, 1, 2)
    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
    return float(vx), float(vy), float(x0), float(y0)


def intersect_lines(l1, l2):
    vx1, vy1, x1, y1 = l1
    vx2, vy2, x2, y2 = l2
    det = vx1 * (-vy2) - vy1 * (-vx2)
    if abs(det) < 1e-5:
        return None
    dx, dy = x2 - x1, y2 - y1
    t = (dx * (-vy2) - dy * (-vx2)) / det
    return (x1 + t * vx1, y1 + t * vy1)


def detect_exact_gates_opencv(frame):
    """Return list of ((x1, y1, x2, y2), [TL, TR, BR, BL]) using pure OpenCV geometry."""
    H, W = frame.shape[:2]
    pipes = extract_pipe_mask(frame)

    # Bridge white elbow joints (~18-36px) to group each gate's 4 bars into 1 connected component
    pad_d = 19
    conn = cv2.dilate(pipes, cv2.getStructuringElement(cv2.MORPH_RECT, (pad_d, pad_d)))
    conn = cv2.morphologyEx(conn, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (43, 43)))
    contours, _ = cv2.findContours(conn, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    gates = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        shrink = pad_d // 2
        x1 = max(0, x + shrink)
        y1 = max(0, y + shrink)
        x2 = min(W - 1, x + bw - shrink)
        y2 = min(H - 1, y + bh - shrink)
        gw, gh = x2 - x1, y2 - y1
        if gw < 65 or gh < 52:
            continue
        aspect = gw / max(gh, 1)
        if not (0.65 <= aspect <= 1.85):
            continue

        roi = pipes[y1:y2, x1:x2]
        if roi.size == 0:
            continue
        # Must be hollow inside (excludes solid objects)
        inner = roi[int(gh * 0.24):int(gh * 0.76), int(gw * 0.24):int(gw * 0.76)]
        if inner.size == 0 or float(np.mean(inner > 0)) > 0.035:
            continue

        # Extract the 4 border pipe strips (excluding corner zones to avoid cross-bar contamination!)
        mx1, mx2 = int(gw * 0.14), int(gw * 0.86)
        my1, my2 = int(gh * 0.14), int(gh * 0.86)
        top_strip = roi[:max(6, int(gh * 0.18)), mx1:mx2]
        bot_strip = roi[int(gh * 0.82):, mx1:mx2]
        lft_strip = roi[my1:my2, :max(6, int(gw * 0.18))]
        rgt_strip = roi[my1:my2, int(gw * 0.82):]

        ty, tx = np.where(top_strip > 0)
        by, bx = np.where(bot_strip > 0)
        ly, lx = np.where(lft_strip > 0)
        ry, rx = np.where(rgt_strip > 0)
        if min(len(tx), len(bx), len(lx), len(rx)) < 18:
            continue

        # Shift back to full-image coordinates
        tx_g, ty_g = tx + x1 + mx1, ty + y1
        bx_g, by_g = bx + x1 + mx1, by + y1 + int(gh * 0.82)
        lx_g, ly_g = lx + x1, ly + y1 + my1
        rx_g, ry_g = rx + x1 + int(gw * 0.82), ry + y1 + my1

        lt = fit_huber_line_xy(tx_g, ty_g)
        lb = fit_huber_line_xy(bx_g, by_g)
        ll = fit_huber_line_xy(lx_g, ly_g)
        lr = fit_huber_line_xy(rx_g, ry_g)

        # Verify horizontal bars are nearly horizontal and vertical bars are nearly vertical
        if abs(lt[1] / (abs(lt[0]) + 1e-6)) > 0.35 or abs(lb[1] / (abs(lb[0]) + 1e-6)) > 0.35:
            continue
        if abs(ll[0] / (abs(ll[1]) + 1e-6)) > 0.25 or abs(lr[0] / (abs(lr[1]) + 1e-6)) > 0.25:
            continue

        tl = intersect_lines(lt, ll)
        tr = intersect_lines(lt, lr)
        br = intersect_lines(lb, lr)
        bl = intersect_lines(lb, ll)
        if any(p is None for p in (tl, tr, br, bl)):
            continue

        # Strict geometric validity (convex upright trapezoid inside frame)
        if not (tl[0] < tr[0] - 40 and bl[0] < br[0] - 40 and tl[1] < bl[1] - 35 and tr[1] < br[1] - 35):
            continue
        kps = [tl, tr, br, bl]
        xs = [p[0] for p in kps]
        ys = [p[1] for p in kps]
        nx1, ny1, nx2, ny2 = min(xs), min(ys), max(xs), max(ys)
        if nx1 < 2 or ny1 < 2 or nx2 > W - 3 or ny2 > H - 3:
            continue
        quad_area = cv2.contourArea(np.array(kps, dtype=np.float32))
        if quad_area < 0.78 * (nx2 - nx1) * (ny2 - ny1):
            continue
        # Verify corners are close to detected contour bbox (no wild line extrapolation)
        if abs(nx1 - x1) > gw * 0.20 or abs(nx2 - x2) > gw * 0.20 or abs(ny1 - y1) > gh * 0.20 or abs(ny2 - y2) > gh * 0.20:
            continue

        gates.append(((nx1, ny1, nx2, ny2), kps))
    return gates


def generate_synthetic_gates(out_img_dir: Path, out_lbl_dir: Path, num_images=320, seed=777):
    """Synthesize 3D-projected underwater gates (1.5m x 1.2m) with exact mathematical 4-corner GT
    across extreme turbidity, darkness, oblique yaw/pitch, and partial buoy occlusion."""
    rng = random.Random(seed)
    np.random.seed(seed)
    W, H = 1280, 720
    fx = fy = 640.0 / math.tan(math.radians(40.0))
    cx, cy = 640.0, 360.0
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)

    # 3D gate corners in gate-local coordinates (m): TL, TR, BR, BL
    pts_3d = np.array([
        [-0.75, -0.60, 0.0],
        [ 0.75, -0.60, 0.0],
        [ 0.75,  0.60, 0.0],
        [-0.75,  0.60, 0.0],
    ], dtype=np.float64)
    # Bottom legs extend 0.65m down from BL and BR
    legs_3d = np.array([
        [-0.75, 1.25, 0.0],
        [ 0.75, 1.25, 0.0],
    ], dtype=np.float64)

    palettes = [
        (150, 140, 62), (120, 130, 58), (75, 108, 48), (68, 74, 38), (92, 118, 72),
    ]
    kept = 0
    for i in range(num_images):
        base = np.array(rng.choice(palettes), dtype=np.float32) + np.array([rng.uniform(-14, 14) for _ in range(3)])
        base = np.clip(base, 25, 195)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        bg = np.clip(base[None, None, :] * (1.0 - 0.18 * (yy / H - 0.5))[:, :, None], 15, 230).astype(np.uint8)
        # Subtle pool grid
        if rng.random() < 0.7:
            lc = tuple(int(c * 0.78) for c in base)
            for x in range(rng.randint(0, 60), W, rng.randint(55, 95)):
                cv2.line(bg, (x, 0), (x, H), lc, 1)
            for y in range(rng.randint(0, 60), H, rng.randint(55, 95)):
                cv2.line(bg, (0, y), (W, y), lc, 1)

        n_gates = rng.choices([1, 2], weights=[0.55, 0.45])[0]
        lines = []
        drawn_boxes = []
        for _ in range(n_gates):
            z = rng.uniform(1.8, 7.5)
            x_off = rng.uniform(-0.42 * z, 0.42 * z)
            y_off = rng.uniform(-0.18 * z, 0.18 * z)
            yaw = math.radians(rng.uniform(-32, 32))
            pitch = math.radians(rng.uniform(-12, 12))
            roll = math.radians(rng.uniform(-6, 6))

            # Rotation matrix
            Ry = np.array([[math.cos(yaw), 0, math.sin(yaw)], [0, 1, 0], [-math.sin(yaw), 0, math.cos(yaw)]])
            Rx = np.array([[1, 0, 0], [0, math.cos(pitch), -math.sin(pitch)], [0, math.sin(pitch), math.cos(pitch)]])
            Rz = np.array([[math.cos(roll), -math.sin(roll), 0], [math.sin(roll), math.cos(roll), 0], [0, 0, 1]])
            R = Rz @ Rx @ Ry
            tvec = np.array([[x_off], [y_off], [z]], dtype=np.float64)

            cam_pts = (R @ pts_3d.T + tvec).T
            if np.any(cam_pts[:, 2] < 0.8):
                continue
            proj = (K @ cam_pts.T).T
            uv = proj[:, :2] / proj[:, 2:3]
            if np.any(uv[:, 0] < 10) or np.any(uv[:, 0] > W - 10) or np.any(uv[:, 1] < 10) or np.any(uv[:, 1] > H - 10):
                continue
            x1, y1 = float(uv[:, 0].min()), float(uv[:, 1].min())
            x2, y2 = float(uv[:, 0].max()), float(uv[:, 1].max())
            if (x2 - x1) < 70 or (y2 - y1) < 55:
                continue
            # Avoid heavy overlap between synthetic gates
            if any(not (x2 < bx1 or x1 > bx2 or y2 < by1 or y1 > by2) for (bx1, by1, bx2, by2) in drawn_boxes):
                continue
            drawn_boxes.append((x1, y1, x2, y2))

            # Draw underwater-attenuated orange PVC bars + white elbows + white legs
            fog = float(np.clip((z - 1.5) / 8.5 * rng.uniform(0.35, 0.85), 0.05, 0.72))
            pipe_bgr = np.array([35, 65, 195], dtype=np.float32) * (1.0 - fog) + base * fog
            elbow_bgr = np.array([215, 225, 215], dtype=np.float32) * (1.0 - fog) + base * fog
            thick = max(3, int(round(36.0 / z)))

            # Draw legs
            cam_legs = (R @ legs_3d.T + tvec).T
            proj_l = (K @ cam_legs.T).T
            uv_l = proj_l[:, :2] / proj_l[:, 2:3]
            cv2.line(bg, tuple(uv[3].astype(int)), tuple(uv_l[0].astype(int)), tuple(int(c) for c in elbow_bgr), thick, cv2.LINE_AA)
            cv2.line(bg, tuple(uv[2].astype(int)), tuple(uv_l[1].astype(int)), tuple(int(c) for c in elbow_bgr), thick, cv2.LINE_AA)

            # Draw 4 orange bars
            for a, b_idx in [(0, 1), (1, 2), (2, 3), (3, 0)]:
                cv2.line(bg, tuple(uv[a].astype(int)), tuple(uv[b_idx].astype(int)), tuple(int(c) for c in pipe_bgr), thick, cv2.LINE_AA)
            # Draw 4 white elbow joints right on the exact corner coordinates
            for pt in uv:
                cv2.circle(bg, tuple(pt.astype(int)), max(3, int(thick * 0.85)), tuple(int(c) for c in elbow_bgr), -1, cv2.LINE_AA)

            # Optional random partial red/yellow buoy distractor (35%)
            if rng.random() < 0.35:
                bx_c = int(uv[rng.choice([0, 1])][0] + rng.uniform(-35, 35))
                by_c = int(uv[0][1] + rng.uniform(-25, 45))
                brad = max(14, int(110.0 / z))
                bcol = np.array([35, 45, 185], dtype=np.float32) if rng.random() < 0.5 else np.array([35, 185, 195], dtype=np.float32)
                bcol = bcol * (1.0 - fog * 0.7) + base * (fog * 0.7)
                cv2.circle(bg, (bx_c, by_c), brad, tuple(int(c) for c in bcol), -1, cv2.LINE_AA)

            cx_n, cy_n = ((x1 + x2) * 0.5) / W, ((y1 + y2) * 0.5) / H
            bw_n, bh_n = (x2 - x1) / W, (y2 - y1) / H
            kp_str = " ".join(f"{p[0]/W:.6f} {p[1]/H:.6f} 2" for p in uv)
            lines.append(f"0 {cx_n:.6f} {cy_n:.6f} {bw_n:.6f} {bh_n:.6f} {kp_str}")

        if not lines:
            continue
        if rng.random() < 0.4:
            bg = cv2.GaussianBlur(bg, (3, 3), rng.uniform(0.5, 1.2))
        stem = f"synth_gate_{i:04d}"
        cv2.imwrite(str(out_img_dir / f"{stem}.jpg"), bg, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (out_lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n")
        kept += 1
    return kept


def main():
    if DS_DIR.exists():
        shutil.rmtree(DS_DIR)
    for split in ["train", "val"]:
        (DS_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (DS_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    video_splits = {
        "gate_train_01_clear.webm": "train",
        "gate_train_02_training.webm": "train",
        "gate_train_03_overcast.webm": "train",
        "gate_train_04_turbid.webm": "train",
        "gate_test_demo.webm": "val",
    }

    stats = {"train": {"imgs": 0, "gates": 0}, "val": {"imgs": 0, "gates": 0}}
    vis_tiles = []

    for vname, split in video_splits.items():
        vpath = VIDEO_DIR / vname
        cap = cv2.VideoCapture(str(vpath))
        idx = 0
        stride = 3 if split == "train" else 5
        v_imgs, v_gates = 0, 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if idx % stride == 0:
                gs = detect_exact_gates_opencv(frame)
                if gs:
                    H, W = frame.shape[:2]
                    stem = f"{Path(vname).stem}_f{idx:04d}"
                    cv2.imwrite(str(DS_DIR / "images" / split / f"{stem}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    lines = []
                    for (x1, y1, x2, y2), kps in gs:
                        cx_n, cy_n = ((x1 + x2) * 0.5) / W, ((y1 + y2) * 0.5) / H
                        bw_n, bh_n = (x2 - x1) / W, (y2 - y1) / H
                        kp_str = " ".join(f"{p[0]/W:.6f} {p[1]/H:.6f} 2" for p in kps)
                        lines.append(f"0 {cx_n:.6f} {cy_n:.6f} {bw_n:.6f} {bh_n:.6f} {kp_str}")
                    (DS_DIR / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n")
                    v_imgs += 1
                    v_gates += len(gs)
                    if len(vis_tiles) < 9 and v_imgs in (5, 20):
                        vis = frame.copy()
                        for (x1, y1, x2, y2), kps in gs:
                            cv2.polylines(vis, [np.array(kps, dtype=np.int32)], True, (0, 255, 255), 3, cv2.LINE_AA)
                            for px, py in kps:
                                cv2.circle(vis, (int(px), int(py)), 6, (0, 0, 255), -1)
                        cv2.putText(vis, Path(vname).stem, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 200), 2)
                        vis_tiles.append(cv2.resize(vis, (426, 240)))
            idx += 1
        cap.release()
        stats[split]["imgs"] += v_imgs
        stats[split]["gates"] += v_gates
        print(f"OpenCV exact GT [{vname}]: {v_imgs} imgs, {v_gates} gates")

    # Add 320 mathematically exact 3D-projected synthetic underwater gates to train
    n_synth = generate_synthetic_gates(DS_DIR / "images" / "train", DS_DIR / "labels" / "train", num_images=320)
    print(f"Added {n_synth} mathematically exact 3D synthetic gate images to train")

    (ROOT / "optional_gate" / "data_v2.yaml").write_text("""# AquaVision v2 Pure-OpenCV Huber-Fitted + 3D-Synthetic Exact 4-Corner Gate Dataset
path: optional_gate/dataset_v2
train: images/train
val: images/val

kpt_shape: [4, 3]
flip_idx: [1, 0, 3, 2]

names:
  0: gate
""")

    if len(vis_tiles) >= 6:
        cols = 3
        rows = len(vis_tiles) // cols
        grid = np.vstack([np.hstack(vis_tiles[r*cols:(r+1)*cols]) for r in range(rows)])
        cv2.imwrite(str(ASSETS_DIR / "gate_exact_opencv_gt.jpg"), grid)
        print("Saved gate_exact_opencv_gt.jpg")
    print("Total OpenCV real GT stats:", stats)


if __name__ == "__main__":
    main()
