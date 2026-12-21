"""Build v4 Rotation-Invariant Dataset (Exact 0/90/180/270 deg on REAL simulator images)
to mathematically force the detector to distinguish 6 and 9 purely by the underline
relative to the digit loop at ANY orientation, plus a balanced 0+180 deg val split.
"""
import shutil
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parent.parent
ORIG_DS = ROOT / "datasets" / "digits"
V3_DS = ROOT / "datasets" / "digits_v3"
V4_DS = ROOT / "datasets" / "digits_v4"


def rot_boxes_180(lines):
    out = []
    for l in lines:
        c, cx, cy, bw, bh = l.split()[:5]
        out.append(f"{c} {1.0 - float(cx):.6f} {1.0 - float(cy):.6f} {float(bw):.6f} {float(bh):.6f}")
    return out


def rot_boxes_90cw(lines):
    # 90 deg CW: (x, y) -> (1 - y, x), (bw, bh) -> (bh, bw)
    out = []
    for l in lines:
        c, cx, cy, bw, bh = l.split()[:5]
        out.append(f"{c} {1.0 - float(cy):.6f} {float(cx):.6f} {float(bh):.6f} {float(bw):.6f}")
    return out


def rot_boxes_90ccw(lines):
    # 90 deg CCW: (x, y) -> (y, 1 - x), (bw, bh) -> (bh, bw)
    out = []
    for l in lines:
        c, cx, cy, bw, bh = l.split()[:5]
        out.append(f"{c} {float(cy):.6f} {1.0 - float(cx):.6f} {float(bh):.6f} {float(bw):.6f}")
    return out


def main():
    if V4_DS.exists():
        shutil.rmtree(V4_DS)
    for split in ["train", "val", "test"]:
        (V4_DS / "images" / split).mkdir(parents=True, exist_ok=True)
        (V4_DS / "labels" / split).mkdir(parents=True, exist_ok=True)

    # 1. Copy TEST untouched (372 real simulator test images)
    for p in (ORIG_DS / "images" / "test").glob("*.jpg"):
        shutil.copy2(p, V4_DS / "images" / "test" / p.name)
    for p in (ORIG_DS / "labels" / "test").glob("*.txt"):
        shutil.copy2(p, V4_DS / "labels" / "test" / p.name)

    # 2. Build VAL = 0 deg + 180 deg of real val_01_turbid (so best.pt optimizes BOTH 0 and 180!)
    n_val = 0
    for p in sorted((ORIG_DS / "images" / "val").glob("*.jpg")):
        lp = ORIG_DS / "labels" / "val" / f"{p.stem}.txt"
        lines = [l.strip() for l in lp.read_text().splitlines() if l.strip()] if lp.exists() else []
        im = cv2.imread(str(p))
        # 0 deg
        shutil.copy2(p, V4_DS / "images" / "val" / p.name)
        (V4_DS / "labels" / "val" / f"{p.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        # 180 deg
        cv2.imwrite(str(V4_DS / "images" / "val" / f"{p.stem}_r180.jpg"), cv2.rotate(im, cv2.ROTATE_180), [cv2.IMWRITE_JPEG_QUALITY, 95])
        r180 = rot_boxes_180(lines)
        (V4_DS / "labels" / "val" / f"{p.stem}_r180.txt").write_text("\n".join(r180) + ("\n" if r180 else ""))
        n_val += 2

    # 3. Build TRAIN:
    #    - All 955 real 0 deg + 955 real 180 deg (exact 1:1 balance!)
    #    - 90 deg CW & 270 deg CCW for all real frames containing 6 or 9 (forces underline attention at all angles!)
    #    - 350 oblique 3D sim frames from digits_v3 (preserves dark overcast / pitched oblique capability!)
    n_tr = 0
    n_69_extra = 0
    for p in sorted((ORIG_DS / "images" / "train").glob("*.jpg")):
        lp = ORIG_DS / "labels" / "train" / f"{p.stem}.txt"
        lines = [l.strip() for l in lp.read_text().splitlines() if l.strip()] if lp.exists() else []
        im = cv2.imread(str(p))

        # 0 deg
        shutil.copy2(p, V4_DS / "images" / "train" / p.name)
        (V4_DS / "labels" / "train" / f"{p.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        n_tr += 1

        # 180 deg
        cv2.imwrite(str(V4_DS / "images" / "train" / f"{p.stem}_r180.jpg"), cv2.rotate(im, cv2.ROTATE_180), [cv2.IMWRITE_JPEG_QUALITY, 95])
        r180 = rot_boxes_180(lines)
        (V4_DS / "labels" / "train" / f"{p.stem}_r180.txt").write_text("\n".join(r180) + ("\n" if r180 else ""))
        n_tr += 1

        classes = {int(l.split()[0]) for l in lines}
        if 6 in classes or 9 in classes:
            # 90 CW
            cv2.imwrite(str(V4_DS / "images" / "train" / f"{p.stem}_r90.jpg"), cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE), [cv2.IMWRITE_JPEG_QUALITY, 95])
            r90 = rot_boxes_90cw(lines)
            (V4_DS / "labels" / "train" / f"{p.stem}_r90.txt").write_text("\n".join(r90) + "\n")
            # 270 CCW
            cv2.imwrite(str(V4_DS / "images" / "train" / f"{p.stem}_r270.jpg"), cv2.rotate(im, cv2.ROTATE_90_COUNTERCLOCKWISE), [cv2.IMWRITE_JPEG_QUALITY, 95])
            r270 = rot_boxes_90ccw(lines)
            (V4_DS / "labels" / "train" / f"{p.stem}_r270.txt").write_text("\n".join(r270) + "\n")
            n_tr += 2
            n_69_extra += 2

    # Keep 350 diverse true-3D oblique/overcast frames from v3 so oblique/dark recall stays high
    sim3d = sorted((V3_DS / "images" / "train").glob("sim3d_*.jpg"))[::2][:350]
    for p in sim3d:
        shutil.copy2(p, V4_DS / "images" / "train" / p.name)
        shutil.copy2(V3_DS / "labels" / "train" / f"{p.stem}.txt", V4_DS / "labels" / "train" / f"{p.stem}.txt")
        n_tr += 1

    (V4_DS / "data.yaml").write_text("""# AquaVision v4: Exact 0/90/180/270-deg Real Simulator Rotation (Underline-Driven 6/9) + 3D Oblique
path: datasets/digits_v4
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
    print(f"v4 ready: train={n_tr} (incl {n_69_extra} extra 90/270 6&9 frames + {len(sim3d)} 3D oblique), val={n_val} (0+180 deg)")


if __name__ == "__main__":
    main()
