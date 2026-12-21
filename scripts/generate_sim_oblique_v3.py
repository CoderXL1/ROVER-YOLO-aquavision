"""v3 Targeted AquaVision Simulator Hardening Generator:
Simulates TRUE 3D projective foreshortening (camera pitch 0..68 deg + full 0..360 deg yaw)
of exact AquaVision-style floor number plates (white tag + zip-ties + 6/9 underline)
across all 4 simulator water conditions (heavily emphasizing dark overcast & turbid)
and multi-plate diagonal rope layouts (2-5 plates per frame, 24px..180px).
"""
import math
import random
import shutil
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("/Users/leoxia/.gemini/antigravity/scratch/aquavision-yolo")
ORIG_DS = ROOT / "datasets" / "digits"
V3_DS = ROOT / "datasets" / "digits_v3"
ASSETS = ROOT / "assets"

# Simulator-matching bold sans-serif fonts (plus slight variety for robustness)
SIM_FONTS = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Tahoma Bold.ttf",
    "/System/Library/Fonts/Supplemental/DIN Alternate Bold.ttf",
    "/System/Library/Fonts/SFNS.ttf",
]


def render_sim_plate(digit: int, font_path: str, rng: random.Random):
    """Render an exact AquaVision-style white number plate with zip-ties and 6/9 underline."""
    pw, ph = 220, 200
    wh = rng.randint(222, 245)
    img = Image.new("RGBA", (pw, ph), (wh, wh + 4, wh - 2, 255))
    draw = ImageDraw.Draw(img)

    # Subtle gradient like simulator lighting on flag
    arr = np.array(img, dtype=np.float32)
    yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
    shade = 1.0 + rng.uniform(-0.08, 0.08) * (xx / pw - 0.5) + rng.uniform(-0.08, 0.08) * (yy / ph - 0.5)
    arr[:, :, :3] = np.clip(arr[:, :, :3] * shade[:, :, None], 0, 255)
    img = Image.fromarray(arr.astype(np.uint8), "RGBA")
    draw = ImageDraw.Draw(img)

    font = ImageFont.truetype(font_path, int(ph * rng.uniform(0.56, 0.64)))
    text = str(digit)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    ink_v = rng.randint(15, 42)
    ink = (ink_v, ink_v, ink_v, 255)
    tx = (pw - tw) // 2 - bbox[0]
    ty = (ph - th) // 2 - bbox[1] - (10 if digit in (6, 9) else 0)
    draw.text((tx, ty), text, fill=ink, font=font)

    if digit in (6, 9):
        ul_y = min(ph - 16, ty + bbox[3] + 10)
        ul_w = int(tw * rng.uniform(0.85, 1.05))
        ul_x1 = (pw - ul_w) // 2
        draw.rectangle([ul_x1, ul_y, ul_x1 + ul_w, ul_y + 7], fill=ink)

    # Simulator black zip-ties on left or right edge
    side_x = 12 if rng.random() < 0.5 else pw - 16
    for hy in (int(ph * 0.28), int(ph * 0.72)):
        draw.rectangle([side_x - 8, hy - 3, side_x + 8, hy + 3], fill=(20, 20, 20, 255))

    return np.array(img)


def project_3d_plate(plate_rgba, K, R_cam_plate, t_plate, W=1280, H=720, phys_w=0.26, phys_h=0.24):
    """Exact 3D pinhole projection of a flat floor plate into the camera image."""
    ph, pw = plate_rgba.shape[:2]
    src = np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], dtype=np.float32)

    pts_3d = np.array([
        [-phys_w * 0.5, -phys_h * 0.5, 0.0],
        [ phys_w * 0.5, -phys_h * 0.5, 0.0],
        [ phys_w * 0.5,  phys_h * 0.5, 0.0],
        [-phys_w * 0.5,  phys_h * 0.5, 0.0],
    ], dtype=np.float64)

    cam_pts = (R_cam_plate @ pts_3d.T + t_plate.reshape(3, 1)).T
    if np.any(cam_pts[:, 2] < 0.35):
        return None
    proj = (K @ cam_pts.T).T
    dst = (proj[:, :2] / proj[:, 2:3]).astype(np.float32)

    x1, y1 = float(dst[:, 0].min()), float(dst[:, 1].min())
    x2, y2 = float(dst[:, 0].max()), float(dst[:, 1].max())
    bw, bh = x2 - x1, y2 - y1
    # Keep plates inside frame and at least 20px in each dimension
    if x1 < 4 or y1 < 4 or x2 >= W - 4 or y2 >= H - 4:
        return None
    if bw < 20 or bh < 18 or bw > 420 or bh > 420:
        return None
    return src, dst, (x1, y1, x2, y2)


def make_sim_pool_bg(W, H, water_mode, rng):
    """Synthesize realistic AquaVision-style tiled pool floor with exact water-mode palette."""
    # Exact BGR palettes measured from AquaVision simulator
    palettes = {
        "clear":    (138, 136, 74),
        "training": (118, 128, 60),
        "overcast": (64,  66,  30),
        "turbid":   (94,  104, 50),
    }
    base = np.array(palettes[water_mode], dtype=np.float32)
    base += np.array([rng.uniform(-10, 10) for _ in range(3)], dtype=np.float32)
    base = np.clip(base, 18, 195)

    # Render tiled floor in top-down plane then warp by random pitch/yaw homography!
    floor = np.full((H, W, 3), base, dtype=np.uint8)
    step = rng.randint(52, 95)
    grout = tuple(int(max(8, c * 0.68)) for c in base)
    ox, oy = rng.randint(0, step), rng.randint(0, step)
    for x in range(ox, W, step):
        cv2.line(floor, (x, 0), (x, H), grout, 2)
    for y in range(oy, H, step):
        cv2.line(floor, (0, y), (W, y), grout, 2)

    # Dark pool lane line
    lx = rng.randint(int(W * 0.15), int(W * 0.75))
    lw = rng.randint(65, 115)
    lane_c = tuple(int(max(6, c * 0.42)) for c in base)
    cv2.rectangle(floor, (lx, 0), (lx + lw, H), lane_c, -1)

    # Rotate + mildly tilt background tiles to match diagonal yaw/pitch camera view
    ang = rng.uniform(-180, 180)
    M_rot = cv2.getRotationMatrix2D((W * 0.5, H * 0.5), ang, rng.uniform(1.2, 1.5))
    bg = cv2.warpAffine(floor, M_rot, (W, H), borderMode=cv2.BORDER_REFLECT)

    # Caustics
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    f1, f2 = rng.uniform(0.015, 0.035), rng.uniform(0.015, 0.035)
    ph = rng.uniform(0, 6.28)
    caustic = ((np.sin(xx * f1 + np.sin(yy * f2 + ph) * 2.2) + 1.0) * 0.5) ** 3
    c_amp = {"clear": 26, "training": 20, "overcast": 10, "turbid": 14}[water_mode]
    bg = np.clip(bg.astype(np.float32) + caustic[:, :, None] * c_amp, 0, 255).astype(np.uint8)
    return bg, base


def main():
    fonts = [f for f in SIM_FONTS if Path(f).exists()]
    if V3_DS.exists():
        shutil.rmtree(V3_DS)
    for split in ["train", "val", "test"]:
        (V3_DS / "images" / split).mkdir(parents=True, exist_ok=True)
        (V3_DS / "labels" / split).mkdir(parents=True, exist_ok=True)

    # Copy all 955 real simulator train + 121 val + 372 test untouched
    for split in ["train", "val", "test"]:
        for p in (ORIG_DS / "images" / split).glob("*.jpg"):
            shutil.copy2(p, V3_DS / "images" / split / p.name)
        for p in (ORIG_DS / "labels" / split).glob("*.txt"):
            shutil.copy2(p, V3_DS / "labels" / split / p.name)

    W, H = 1280, 720
    fx = fy = 640.0 / math.tan(math.radians(40.0))
    K = np.array([[fx, 0, 640.0], [0, fy, 360.0], [0, 0, 1.0]], dtype=np.float64)

    rng = random.Random(20261221)
    np.random.seed(20261221)

    # Water distribution heavily weighting overcast & turbid (our exact weak spots!)
    water_choices = ["overcast", "turbid", "training", "clear"]
    water_weights = [0.38, 0.28, 0.22, 0.12]
    digit_weights = [1.2, 1.4, 1.0, 1.1, 1.3, 1.1, 1.2, 1.4, 1.0, 1.2]

    num_synth = 850
    vis_tiles = []
    tot_synth_boxes = 0

    for i in range(num_synth):
        wmode = rng.choices(water_choices, weights=water_weights)[0]
        bg, water_bgr = make_sim_pool_bg(W, H, wmode, rng)

        # True 3D camera orientation looking at the floor:
        # pitch_deg = 0 -> pure top-down; 35..68 deg -> strong oblique / front-looking pitch!
        r_p = rng.random()
        if r_p < 0.25:
            pitch_deg = rng.uniform(0, 25)       # near top-down + full 360 yaw
        elif r_p < 0.70:
            pitch_deg = rng.uniform(25, 52)      # strong pitched down-view (like 03_down_pitch_overcast!)
        else:
            pitch_deg = rng.uniform(52, 68)      # extreme oblique front-view (like 01/02_front!)

        yaw_deg = rng.uniform(-180, 180)         # FULL 360 deg yaw (includes 180° upside-down!)
        roll_deg = rng.uniform(-10, 10)

        px, py, pz = math.radians(pitch_deg), math.radians(yaw_deg), math.radians(roll_deg)
        Rx = np.array([[1, 0, 0], [0, math.cos(px), -math.sin(px)], [0, math.sin(px), math.cos(px)]])
        Rz = np.array([[math.cos(py), -math.sin(py), 0], [math.sin(py), math.cos(py), 0], [0, 0, 1]])
        R_roll = np.array([[math.cos(pz), -math.sin(pz), 0], [math.sin(pz), math.cos(pz), 0], [0, 0, 1]])
        R = R_roll @ Rx @ Rz

        # Place 2-5 plates along a virtual rope line on the floor in 3D!
        n_plates = rng.randint(2, 5)
        z_base = rng.uniform(1.0, 3.6)           # includes high-altitude small plates!
        x_base = rng.uniform(-0.35 * z_base, 0.35 * z_base)
        y_base = rng.uniform(-0.22 * z_base, 0.22 * z_base)

        # Draw a thin yellow rope along the 3D plate centers (matches simulator look!)
        rope_pts_2d = []
        plate_specs = []
        placed_boxes = []

        for k in range(n_plates):
            # Space plates ~0.55-0.85m apart along floor Y axis (rotated by R)
            offset_floor = np.array([rng.uniform(-0.08, 0.08), (k - n_plates * 0.5) * rng.uniform(0.55, 0.90), 0.0])
            t_p = np.array([x_base, y_base, z_base]) + (R @ offset_floor)
            digit = rng.choices(range(10), weights=digit_weights)[0]
            plate_rgba = render_sim_plate(digit, rng.choice(fonts), rng)
            proj = project_3d_plate(plate_rgba, K, R, t_p, W, H)
            if proj is None:
                continue
            src, dst, box = proj
            if any(not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3]) for b in placed_boxes):
                continue
            placed_boxes.append(box)
            plate_specs.append((digit, plate_rgba, src, dst, box, float(t_p[2])))
            rope_pts_2d.append(dst.mean(axis=0))

        if not plate_specs:
            continue

        # Draw subtle yellow rope connecting placed plates
        if len(rope_pts_2d) >= 2:
            rope_col = (45, 130, 145) if wmode in ("clear", "training") else (32, 85, 92)
            for p_a, p_b in zip(rope_pts_2d[:-1], rope_pts_2d[1:]):
                cv2.line(bg, tuple(p_a.astype(int)), tuple(p_b.astype(int)), rope_col, rng.randint(3, 6), cv2.LINE_AA)

        # Composite plates with physically consistent underwater attenuation/fog
        labels = []
        for digit, plate_rgba, src, dst, box, dist_z in plate_specs:
            plate_bgr = plate_rgba[:, :, [2, 1, 0]].astype(np.float32)
            alpha = plate_rgba[:, :, 3:4].astype(np.float32) / 255.0

            # Match exact simulator water brightness & tint
            water_norm = water_bgr / (water_bgr.max() + 1e-5)
            tint = 0.40 + 0.60 * water_norm
            br_map = {"clear": (0.82, 0.98), "training": (0.72, 0.92), "overcast": (0.42, 0.64), "turbid": (0.60, 0.80)}
            br = rng.uniform(*br_map[wmode])
            plate_bgr = np.clip(plate_bgr * tint[None, None, :] * br, 0, 255)

            # Distance-dependent underwater fog (stronger in turbid & overcast!)
            fog_k = {"clear": 0.06, "training": 0.11, "overcast": 0.16, "turbid": 0.22}[wmode]
            fog_a = float(np.clip(1.0 - math.exp(-fog_k * dist_z), 0.05, 0.58))
            plate_bgr = plate_bgr * (1.0 - fog_a) + water_bgr[None, None, :] * fog_a

            M = cv2.getPerspectiveTransform(src, dst)
            w_bgr = cv2.warpPerspective(plate_bgr.astype(np.uint8), M, (W, H), flags=cv2.INTER_LINEAR)
            w_a = cv2.warpPerspective((alpha[:, :, 0] * 255).astype(np.uint8), M, (W, H), flags=cv2.INTER_LINEAR)
            w_a = cv2.GaussianBlur(w_a, (3, 3), 0).astype(np.float32)[:, :, None] / 255.0
            bg = (bg.astype(np.float32) * (1.0 - w_a) + w_bgr.astype(np.float32) * w_a).astype(np.uint8)
            labels.append((digit, box))
            tot_synth_boxes += 1

        # Mild underwater blur / sensor noise
        if rng.random() < 0.35:
            bg = cv2.GaussianBlur(bg, (3, 3), rng.uniform(0.5, 1.1))
        if rng.random() < 0.35:
            bg = np.clip(bg.astype(np.float32) + np.random.normal(0, rng.uniform(1.5, 5.0), bg.shape), 0, 255).astype(np.uint8)

        stem = f"sim3d_{wmode}_{i:04d}"
        cv2.imwrite(str(V3_DS / "images" / "train" / f"{stem}.jpg"), bg, [cv2.IMWRITE_JPEG_QUALITY, 93])
        lines = []
        for digit, (x1, y1, x2, y2) in labels:
            lines.append(f"{digit} {((x1+x2)*0.5)/W:.6f} {((y1+y2)*0.5)/H:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}")
        (V3_DS / "labels" / "train" / f"{stem}.txt").write_text("\n".join(lines) + "\n")

        if len(vis_tiles) < 9 and i % (num_synth // 9) == 0:
            vis = bg.copy()
            for digit, (x1, y1, x2, y2) in labels:
                cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 3)
                cv2.putText(vis, str(digit), (int(x1), max(26, int(y1) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            cv2.putText(vis, f"{wmode} p={pitch_deg:.0f} y={yaw_deg:.0f}", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 180), 2)
            vis_tiles.append(cv2.resize(vis, (426, 240)))

    (V3_DS / "data.yaml").write_text("""# AquaVision v3: Simulator Real + True-3D Oblique/180-deg/Overcast Hardening
path: datasets/digits_v3
train: images/train
val: images/val
test: images/test

names:
  0: "0"
  1: "1"
  2: "2"
  3: "3"
  4: "4"
  5: "5"
  6: "6"
  7: "7"
  8: "8"
  9: "9"
""")

    if len(vis_tiles) >= 9:
        grid = np.vstack([np.hstack(vis_tiles[0:3]), np.hstack(vis_tiles[3:6]), np.hstack(vis_tiles[6:9])])
        cv2.imwrite(str(ASSETS / "sim3d_v3_examples.jpg"), grid)
    n_tr = len(list((V3_DS / "images" / "train").glob("*.jpg")))
    print(f"v3 dataset ready: {n_tr} train images ({tot_synth_boxes} new true-3D oblique/dark boxes + 1083 real sim boxes)")


if __name__ == "__main__":
    main()
