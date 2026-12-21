"""Convert optional_gate/dataset_v2 (exact OpenCV Huber-fitted + 3D synthetic 4-corner GT)
into a 5-class single-stage YOLO detection dataset:
  0: gate        (full gate bbox for multi-gate grouping)
  1: corner_tl   (local top-left PVC elbow patch centered exactly on TL)
  2: corner_tr   (local top-right PVC elbow patch centered exactly on TR)
  3: corner_br   (local bottom-right PVC T-joint patch centered exactly on BR)
  4: corner_bl   (local bottom-left PVC T-joint patch centered exactly on BL)

By detecting each corner locally via P3 (stride=8) features instead of regressing 250px
from an empty hollow gate center, single-frame corner jitter is eliminated at the neural
architecture level without requiring temporal filtering or CV line fitting.
"""
import shutil
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC_DS = ROOT / "optional_gate" / "dataset_v2"
DST_DS = ROOT / "optional_gate" / "dataset_corners"
ASSETS = ROOT / "optional_gate" / "assets"


def convert_split(split: str):
    src_img_dir = SRC_DS / "images" / split
    src_lbl_dir = SRC_DS / "labels" / split
    dst_img_dir = DST_DS / "images" / split
    dst_lbl_dir = DST_DS / "labels" / split
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    n_imgs, n_gates, n_corners = 0, 0, 0
    vis_tiles = []

    for p in sorted(src_img_dir.glob("*.jpg")):
        lp = src_lbl_dir / f"{p.stem}.txt"
        lines_in = [l.strip() for l in lp.read_text().splitlines() if l.strip()] if lp.exists() else []
        shutil.copy2(p, dst_img_dir / p.name)

        im = cv2.imread(str(p))
        H, W = im.shape[:2]
        lines_out = []
        drawn_corners = []
        drawn_gates = []

        for l in lines_in:
            parts = list(map(float, l.split()))
            # Pose format: 0 cx cy bw bh x1 y1 v1 x2 y2 v2 x3 y3 v3 x4 y4 v4
            if len(parts) < 17:
                continue
            cx, cy, bw, bh = parts[1:5]
            lines_out.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            n_gates += 1
            drawn_gates.append((cx, cy, bw, bh))

            # Adaptive local corner patch size (~18% of gate min side, clamped to [36, 92] px)
            gate_min_px = min(bw * W, bh * H)
            patch_px = float(np.clip(gate_min_px * 0.20, 36.0, 92.0))
            pw_n = patch_px / W
            ph_n = patch_px / H

            for k_idx in range(4):
                kx = parts[5 + k_idx * 3]
                ky = parts[6 + k_idx * 3]
                kv = parts[7 + k_idx * 3]
                if kv <= 0 or kx <= 0 or ky <= 0:
                    continue
                # Clamp corner box inside image while keeping center exact
                hw = min(pw_n * 0.5, kx, 1.0 - kx)
                hh = min(ph_n * 0.5, ky, 1.0 - ky)
                if hw * 2 * W < 16 or hh * 2 * H < 16:
                    continue
                cls_id = 1 + k_idx  # 1:tl, 2:tr, 3:br, 4:bl
                lines_out.append(f"{cls_id} {kx:.6f} {ky:.6f} {hw*2:.6f} {hh*2:.6f}")
                n_corners += 1
                drawn_corners.append((cls_id, kx, ky, hw * 2, hh * 2))

        (dst_lbl_dir / f"{p.stem}.txt").write_text("\n".join(lines_out) + ("\n" if lines_out else ""))
        n_imgs += 1

        if split == "train" and len(vis_tiles) < 6 and n_imgs % 75 == 1 and drawn_corners:
            vis = im.copy()
            names = {1: "TL", 2: "TR", 3: "BR", 4: "BL"}
            for cx, cy, bw, bh in drawn_gates:
                cv2.rectangle(vis, (int((cx-bw/2)*W), int((cy-bh/2)*H)), (int((cx+bw/2)*W), int((cy+bh/2)*H)), (0, 220, 100), 2)
            for cid, kx, ky, kw, kh in drawn_corners:
                x1, y1 = int((kx-kw/2)*W), int((ky-kh/2)*H)
                x2, y2 = int((kx+kw/2)*W), int((ky+kh/2)*H)
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 180, 255), 2)
                cv2.circle(vis, (int(kx*W), int(ky*H)), 5, (0, 0, 255), -1)
                cv2.putText(vis, names[cid], (x1, max(20, y1-4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 230, 255), 2)
            vis_tiles.append(cv2.resize(vis, (426, 240)))

    if vis_tiles:
        grid = np.vstack([np.hstack(vis_tiles[:3]), np.hstack(vis_tiles[3:6])])
        cv2.imwrite(str(ASSETS / "gate_corner_labels_check.jpg"), grid)
    print(f"[{split}] images={n_imgs}, gates={n_gates}, local_corners={n_corners}")


def main():
    if DST_DS.exists():
        shutil.rmtree(DST_DS)
    convert_split("train")
    convert_split("val")
    (ROOT / "optional_gate" / "data_corners.yaml").write_text("""# AquaVision Gate + 4 Local Elbow-Corner Single-Stage YOLO Dataset
path: optional_gate/dataset_corners
train: images/train
val: images/val

names:
  0: gate
  1: corner_tl
  2: corner_tr
  3: corner_br
  4: corner_bl
""")


if __name__ == "__main__":
    main()
