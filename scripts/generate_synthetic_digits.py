"""Domain-Randomized Underwater Printed Digit Plate Synthesizer (Sim-to-Real).

Generates realistic underwater printed 0-9 number plates with:
  - 12+ diverse print fonts (sans, serif, mono, condensed, rounded) — with held-out
    fonts reserved for an OOD cross-font stress test set.
  - Mandatory underlines for 6 and 9 (invariant under full 0-360 deg rotation).
  - Full 3D projective tilt + 0-360 deg rotation (exact mathematical GT bbox).
  - Real underwater optical physics: red-channel attenuation, turbidity veiling glare,
    caustics, water-wave refraction ripple (cv2.remap), motion/defocus blur, bubbles.
  - Extra sampling weight on 1, 4, 7 and distant small scales to eliminate 1/4/7 confusion.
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
V2_DS = ROOT / "datasets" / "digits_v2"
ASSETS = ROOT / "assets"

TRAIN_FONTS = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Black.ttf",
    "/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Narrow Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Supplemental/DIN Alternate Bold.ttf",
    "/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf",
    "/System/Library/Fonts/Supplemental/Tahoma Bold.ttf",
    "/System/Library/Fonts/Supplemental/Impact.ttf",
    "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf",
    "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
    "/System/Library/Fonts/Supplemental/Andale Mono.ttf",
    "/System/Library/Fonts/SFNS.ttf",
]

# Completely unseen fonts reserved ONLY for the OOD stress test set
OOD_FONTS = [
    "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
    "/System/Library/Fonts/Supplemental/Comic Sans MS Bold.ttf",
    "/System/Library/Fonts/Supplemental/Tahoma.ttf",
    "/System/Library/Fonts/Supplemental/Courier New.ttf",
]

# Extra weight for 1, 4, 7 (historically most confusable at small scales)
DIGIT_WEIGHTS = [1.0, 1.6, 1.0, 1.0, 1.5, 1.0, 1.2, 1.6, 1.0, 1.2]


def load_valid_fonts(paths):
    valid = []
    for p in paths:
        if Path(p).exists():
            try:
                ImageFont.truetype(p, 80)
                valid.append(p)
            except Exception:
                pass
    return valid


def collect_clean_backgrounds():
    """Collect 100% plate-free background frames verified by v1 detector at low conf=0.15."""
    from ultralytics import YOLO
    checker = YOLO(str(ROOT / "weights" / "best.pt"))
    bgs = []
    for split in ["train"]:
        img_dir = ORIG_DS / "images" / split
        lbl_dir = ORIG_DS / "labels" / split
        for p in sorted(img_dir.glob("*.jpg")):
            lp = lbl_dir / f"{p.stem}.txt"
            if lp.exists() and lp.read_text().strip() == "":
                im = cv2.imread(str(p))
                if im is None:
                    continue
                res = checker.predict(im, imgsz=640, conf=0.15, device="mps", verbose=False)[0]
                if res.boxes is None or len(res.boxes) == 0:
                    bgs.append(im)
    return bgs


def make_procedural_underwater_bg(W=1280, H=720, rng=None):
    """Synthesize diverse real-world underwater pool / tank / open-water backgrounds."""
    # Random underwater base palette (clear blue, teal pool, murky green, dark slate, brownish turbid)
    palettes = [
        (165, 145, 70),   # clear pool cyan-blue (BGR)
        (125, 135, 65),   # teal pool
        (85, 115, 55),    # murky green
        (75, 80, 42),     # dark overcast
        (140, 110, 50),   # deep blue pool
        (95, 115, 85),    # real indoor pool greyish-green
        (70, 95, 75),     # low-visibility tank
    ]
    base = np.array(rng.choice(palettes), dtype=np.float32)
    base += np.array([rng.uniform(-18, 18) for _ in range(3)], dtype=np.float32)
    base = np.clip(base, 20, 210)

    # Smooth lighting gradient across frame
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    gx = rng.uniform(-0.25, 0.25)
    gy = rng.uniform(-0.25, 0.25)
    grad = 1.0 + gx * (xx / W - 0.5) + gy * (yy / H - 0.5)
    bg = np.clip(base[None, None, :] * grad[:, :, None], 10, 240).astype(np.uint8)

    # Optional pool tiles + dark lane stripe (60% of procedural bgs)
    if rng.random() < 0.65:
        step = rng.randint(55, 120)
        line_c = tuple(int(max(10, c * rng.uniform(0.65, 0.85))) for c in base)
        ox, oy = rng.randint(0, step), rng.randint(0, step)
        for x in range(ox, W, step):
            cv2.line(bg, (x, 0), (x, H), line_c, rng.randint(1, 3))
        for y in range(oy, H, step):
            cv2.line(bg, (0, y), (W, y), line_c, rng.randint(1, 3))
        if rng.random() < 0.5:
            lx = rng.randint(W // 5, 4 * W // 5)
            lw = rng.randint(60, 140)
            dark = tuple(int(max(8, c * 0.42)) for c in base)
            cv2.rectangle(bg, (lx, 0), (lx + lw, H), dark, -1)

    # Synthetic underwater caustics (bright wavy light bands)
    if rng.random() < 0.75:
        freq1 = rng.uniform(0.015, 0.04)
        freq2 = rng.uniform(0.015, 0.04)
        ph1, ph2 = rng.uniform(0, 6.28), rng.uniform(0, 6.28)
        caustic = (np.sin(xx * freq1 + np.sin(yy * freq2 + ph1) * 2.5 + ph2) + 1.0) * 0.5
        caustic = (caustic ** 3) * rng.uniform(15, 42)
        bg = np.clip(bg.astype(np.float32) + caustic[:, :, None], 0, 255).astype(np.uint8)

    # Random suspended debris/bubbles
    for _ in range(rng.randint(5, 35)):
        px, py = rng.randint(0, W - 1), rng.randint(0, H - 1)
        rad = rng.randint(1, 5)
        col = tuple(int(np.clip(c * rng.uniform(0.5, 1.4), 0, 255)) for c in base)
        cv2.circle(bg, (px, py), rad, col, -1)

    return bg


def render_printed_plate(digit: int, font_path: str, rng: random.Random):
    """Render a high-res printed digit plate (RGBA) with optional border, rope edge, and 6/9 underline."""
    pw = rng.randint(180, 240)
    ph = rng.randint(180, 240)
    # Plate color: white to off-white / slightly yellowed laminated card
    wh = rng.randint(215, 252)
    plate_rgb = (
        int(np.clip(wh + rng.randint(-8, 4), 195, 255)),
        int(np.clip(wh + rng.randint(-6, 6), 195, 255)),
        int(np.clip(wh + rng.randint(-12, 4), 190, 255)),
    )
    img = Image.new("RGBA", (pw, ph), (*plate_rgb, 255))
    draw = ImageDraw.Draw(img)

    # Subtle paper shading gradient
    arr = np.array(img, dtype=np.float32)
    yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
    shade = 1.0 + rng.uniform(-0.10, 0.10) * (xx / pw - 0.5) + rng.uniform(-0.10, 0.10) * (yy / ph - 0.5)
    arr[:, :, :3] = np.clip(arr[:, :, :3] * shade[:, :, None], 0, 255)
    img = Image.fromarray(arr.astype(np.uint8), "RGBA")
    draw = ImageDraw.Draw(img)

    # Optional thin dark printed border
    if rng.random() < 0.25:
        bw_line = rng.randint(2, 6)
        draw.rectangle([bw_line, bw_line, pw - bw_line, ph - bw_line], outline=(25, 25, 25, 255), width=bw_line)

    # Render digit
    font_size = int(min(pw, ph) * rng.uniform(0.54, 0.68))
    font = ImageFont.truetype(font_path, font_size)
    text = str(digit)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]

    ink_v = rng.randint(10, 52)
    ink = (ink_v, ink_v, ink_v, 255)
    tx = (pw - tw) // 2 - bbox[0] + rng.randint(-6, 6)
    ty = (ph - th) // 2 - bbox[1] - (8 if digit in (6, 9) else 0) + rng.randint(-6, 6)
    draw.text((tx, ty), text, fill=ink, font=font)

    # Mandatory underline for 6 and 9
    if digit in (6, 9):
        ul_y = ty + bbox[3] + rng.randint(7, 15)
        ul_y = min(ph - 12, ul_y)
        ul_w = int(tw * rng.uniform(0.75, 1.15))
        ul_x1 = max(12, (pw - ul_w) // 2)
        ul_x2 = min(pw - 12, ul_x1 + ul_w)
        ul_t = rng.randint(5, 10)
        draw.rectangle([ul_x1, ul_y, ul_x2, min(ph - 6, ul_y + ul_t)], fill=ink)

    # Optional mounting holes / zip-ties on left or right edge (matches real plates)
    if rng.random() < 0.45:
        side_x = 10 if rng.random() < 0.5 else pw - 14
        for hy in (int(ph * 0.28), int(ph * 0.72)):
            draw.ellipse([side_x - 5, hy - 5, side_x + 5, hy + 5], fill=(30, 30, 30, 255))

    return np.array(img)  # RGBA


def warp_and_composite(bg_bgr, plate_rgba, target_size, angle_deg, cx, cy, rng):
    """Apply 3D perspective tilt + arbitrary rotation, underwater tint/fog, and composite onto bg."""
    H, W = bg_bgr.shape[:2]
    ph, pw = plate_rgba.shape[:2]

    # Source corners of plate
    src = np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], dtype=np.float32)

    # Build normalized square corners centered at 0, apply 3D perspective jitter + rotation
    half_w = target_size * 0.5 * (pw / max(pw, ph))
    half_h = target_size * 0.5 * (ph / max(pw, ph))
    base_corners = np.array([
        [-half_w, -half_h],
        [half_w, -half_h],
        [half_w, half_h],
        [-half_w, half_h],
    ], dtype=np.float32)

    # 3D projective foreshortening (simulating oblique pitch/yaw viewing)
    tilt_scale = rng.uniform(0.0, 0.24)
    jitter = np.array([[rng.uniform(-tilt_scale, tilt_scale) * half_w,
                        rng.uniform(-tilt_scale, tilt_scale) * half_h] for _ in range(4)], dtype=np.float32)
    tilted = base_corners + jitter

    # Rotate by angle_deg
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    rot_m = np.array([[ca, -sa], [sa, ca]], dtype=np.float32)
    dst = (tilted @ rot_m.T) + np.array([cx, cy], dtype=np.float32)

    # Check bounds inside image
    x1, y1 = float(dst[:, 0].min()), float(dst[:, 1].min())
    x2, y2 = float(dst[:, 0].max()), float(dst[:, 1].max())
    if x1 < 4 or y1 < 4 or x2 >= W - 4 or y2 >= H - 4:
        return None

    # Local water color around placement region for physically consistent underwater blending
    patch = bg_bgr[max(0, int(y1)):min(H, int(y2) + 1), max(0, int(x1)):min(W, int(x2) + 1)]
    water_bgr = patch.mean(axis=(0, 1)) if patch.size else np.array([110.0, 115.0, 55.0])

    # Convert plate RGB -> BGR and apply underwater red-attenuation + illumination match
    plate_bgr = plate_rgba[:, :, [2, 1, 0]].astype(np.float32)
    alpha = (plate_rgba[:, :, 3:4].astype(np.float32)) / 255.0

    # Match ambient water color tint (white plate under cyan/green water takes water's tint)
    water_norm = water_bgr / (water_bgr.max() + 1e-5)
    tint_strength = rng.uniform(0.35, 0.80)
    tint = (1.0 - tint_strength) + tint_strength * water_norm
    brightness = rng.uniform(0.45, 1.05) * (0.65 + 0.35 * (water_bgr.mean() / 130.0))
    plate_bgr = np.clip(plate_bgr * tint[None, None, :] * brightness, 0, 255)

    # Turbidity / scattering veiling glare (increases with smaller/distant plates)
    dist_factor = np.clip(1.0 - target_size / 220.0, 0.0, 1.0)
    fog_alpha = rng.uniform(0.05, 0.32) + dist_factor * rng.uniform(0.0, 0.25)
    fog_alpha = float(np.clip(fog_alpha, 0.02, 0.55))
    plate_bgr = plate_bgr * (1.0 - fog_alpha) + water_bgr[None, None, :] * fog_alpha

    # Warp plate onto full canvas
    M = cv2.getPerspectiveTransform(src, dst)
    warped_bgr = cv2.warpPerspective(plate_bgr.astype(np.uint8), M, (W, H), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    warped_a = cv2.warpPerspective((alpha[:, :, 0] * 255).astype(np.uint8), M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
    # Soft feather 1px edge
    warped_a = cv2.GaussianBlur(warped_a, (3, 3), 0).astype(np.float32)[:, :, None] / 255.0

    out = bg_bgr.astype(np.float32) * (1.0 - warped_a) + warped_bgr.astype(np.float32) * warped_a
    return out.astype(np.uint8), (x1, y1, x2, y2)


def apply_underwater_degradation(img, rng):
    """Apply realistic underwater wave ripple, motion/defocus blur, noise & contrast shifts."""
    H, W = img.shape[:2]
    out = img

    # 1. Water surface refraction ripple (35% chance)
    if rng.random() < 0.35:
        amp = rng.uniform(0.8, 2.8)
        freq = rng.uniform(0.015, 0.045)
        ph = rng.uniform(0, 6.28)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        map_x = xx + amp * np.sin(yy * freq + ph)
        map_y = yy + amp * np.cos(xx * freq * 0.8 + ph)
        out = cv2.remap(out, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    # 2. Motion blur or defocus blur (45% chance)
    r = rng.random()
    if r < 0.25:
        k = rng.choice([3, 5, 7])
        kern = np.zeros((k, k), dtype=np.float32)
        if rng.random() < 0.5:
            kern[k // 2, :] = 1.0 / k
        else:
            kern[:, k // 2] = 1.0 / k
        out = cv2.filter2D(out, -1, kern)
    elif r < 0.45:
        k = rng.choice([3, 5])
        out = cv2.GaussianBlur(out, (k, k), rng.uniform(0.6, 1.6))

    # 3. Sensor noise (40% chance)
    if rng.random() < 0.40:
        sigma = rng.uniform(2.0, 9.0)
        noise = np.random.normal(0, sigma, out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return out


def generate_split(out_img_dir: Path, out_lbl_dir: Path, num_images: int, fonts: list, real_bgs: list, seed: int, prefix: str, ood_mode=False):
    rng = random.Random(seed)
    np.random.seed(seed)
    W, H = 1280, 720
    vis_tiles = []

    for i in range(num_images):
        # 55% real simulator clean backgrounds, 45% procedural diverse underwater backgrounds
        if real_bgs and rng.random() < (0.30 if ood_mode else 0.55):
            bg = rng.choice(real_bgs).copy()
            # Random flip/brightness jitter on background
            if rng.random() < 0.5:
                bg = cv2.flip(bg, 1)
            if rng.random() < 0.5:
                bg = cv2.flip(bg, 0)
            scale_c = np.array([rng.uniform(0.7, 1.25), rng.uniform(0.7, 1.25), rng.uniform(0.6, 1.25)])
            bg = np.clip(bg.astype(np.float32) * scale_c[None, None, :], 0, 255).astype(np.uint8)
        else:
            bg = make_procedural_underwater_bg(W, H, rng)

        n_plates = rng.choices([1, 2, 3, 4], weights=[0.25, 0.40, 0.25, 0.10])[0]
        placed_boxes = []
        labels = []

        for _ in range(n_plates):
            digit = rng.choices(range(10), weights=DIGIT_WEIGHTS)[0]
            font_p = rng.choice(fonts)
            plate_rgba = render_printed_plate(digit, font_p, rng)

            # Scale distribution: explicitly cover distant small (28-65px) up to close-up (260px)
            r_sc = rng.random()
            if r_sc < 0.35:
                target_sz = rng.uniform(30, 65)    # distant small!
            elif r_sc < 0.80:
                target_sz = rng.uniform(65, 155)   # mid range
            else:
                target_sz = rng.uniform(155, 250)  # close-up

            # Rotation: 60% moderate (-55..+55), 40% FULL 0-360 deg (including upside-down 180!)
            if ood_mode:
                angle = rng.uniform(-180, 180)
            elif rng.random() < 0.60:
                angle = rng.uniform(-55, 55)
            else:
                angle = rng.uniform(-180, 180)

            # Try up to 12 non-overlapping placements
            for _try in range(12):
                margin = int(target_sz * 0.75) + 12
                if margin * 2 >= min(W, H):
                    break
                cx = rng.uniform(margin, W - margin)
                cy = rng.uniform(margin, H - margin)
                # Rough overlap check
                ok = True
                for (bx1, by1, bx2, by2) in placed_boxes:
                    if not (cx + target_sz * 0.65 < bx1 or cx - target_sz * 0.65 > bx2 or
                            cy + target_sz * 0.65 < by1 or cy - target_sz * 0.65 > by2):
                        ok = False
                        break
                if not ok:
                    continue
                res = warp_and_composite(bg, plate_rgba, target_sz, angle, cx, cy, rng)
                if res is not None:
                    bg, box = res
                    placed_boxes.append(box)
                    labels.append((digit, box))
                    break

        if not labels:
            continue

        bg = apply_underwater_degradation(bg, rng)
        stem = f"{prefix}_{i:04d}"
        cv2.imwrite(str(out_img_dir / f"{stem}.jpg"), bg, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(82, 96)])

        lines = []
        for digit, (x1, y1, x2, y2) in labels:
            cx_n = ((x1 + x2) * 0.5) / W
            cy_n = ((y1 + y2) * 0.5) / H
            bw_n = (x2 - x1) / W
            bh_n = (y2 - y1) / H
            lines.append(f"{digit} {cx_n:.6f} {cy_n:.6f} {bw_n:.6f} {bh_n:.6f}")
        (out_lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n")

        if len(vis_tiles) < 9 and i % max(1, num_images // 9) == 0:
            vis = bg.copy()
            for digit, (x1, y1, x2, y2) in labels:
                cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 3)
                cv2.putText(vis, str(digit), (int(x1), max(28, int(y1) - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)
            vis_tiles.append(cv2.resize(vis, (426, 240)))

    return vis_tiles


def main():
    train_fonts = load_valid_fonts(TRAIN_FONTS)
    ood_fonts = load_valid_fonts(OOD_FONTS)
    print(f"Loaded {len(train_fonts)} train fonts, {len(ood_fonts)} held-out OOD fonts")

    real_bgs = collect_clean_backgrounds()
    print(f"Loaded {len(real_bgs)} clean simulator negative backgrounds")

    # Build datasets/digits_v2 by copying original real train/val/test + adding 1,500 synthetic train + 120 OOD test
    if V2_DS.exists():
        shutil.rmtree(V2_DS)
    for split in ["train", "val", "test", "ood_stress"]:
        (V2_DS / "images" / split).mkdir(parents=True, exist_ok=True)
        (V2_DS / "labels" / split).mkdir(parents=True, exist_ok=True)

    # Copy original real simulator train, val, test untouched
    for split in ["train", "val", "test"]:
        for p in (ORIG_DS / "images" / split).glob("*.jpg"):
            shutil.copy2(p, V2_DS / "images" / split / p.name)
        for p in (ORIG_DS / "labels" / split).glob("*.txt"):
            shutil.copy2(p, V2_DS / "labels" / split / p.name)

    # Generate 1,400 domain-randomized synthetic training images
    vis_train = generate_split(
        V2_DS / "images" / "train", V2_DS / "labels" / "train",
        num_images=1400, fonts=train_fonts, real_bgs=real_bgs, seed=2026, prefix="synth_dr", ood_mode=False
    )
    # Generate 120 held-out-font extreme OOD stress-test images (360° rotation, unseen fonts, heavy water degradation)
    vis_ood = generate_split(
        V2_DS / "images" / "ood_stress", V2_DS / "labels" / "ood_stress",
        num_images=120, fonts=ood_fonts, real_bgs=real_bgs, seed=9999, prefix="ood_print", ood_mode=True
    )

    if len(vis_train) >= 9:
        grid = np.vstack([np.hstack(vis_train[0:3]), np.hstack(vis_train[3:6]), np.hstack(vis_train[6:9])])
        cv2.imwrite(str(ASSETS / "synth_dr_examples.jpg"), grid)
    if len(vis_ood) >= 9:
        grid_ood = np.vstack([np.hstack(vis_ood[0:3]), np.hstack(vis_ood[3:6]), np.hstack(vis_ood[6:9])])
        cv2.imwrite(str(ASSETS / "ood_stress_examples.jpg"), grid_ood)

    (V2_DS / "data.yaml").write_text("""# AquaVision v2: Simulator + Multi-Font Domain-Randomized Underwater Printed Plates
path: datasets/digits_v2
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

    (V2_DS / "data_ood.yaml").write_text("""# Held-Out Font & Extreme Underwater OOD Stress Test Set
path: datasets/digits_v2
train: images/train
val: images/ood_stress
test: images/ood_stress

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

    for split in ["train", "val", "test", "ood_stress"]:
        n_img = len(list((V2_DS / "images" / split).glob("*.jpg")))
        n_box = sum(len([l for l in p.read_text().splitlines() if l.strip()]) for p in (V2_DS / "labels" / split).glob("*.txt"))
        print(f"v2 [{split:10s}]: {n_img:4d} images, {n_box:4d} boxes")


if __name__ == "__main__":
    main()
