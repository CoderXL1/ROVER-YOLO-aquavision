"""Build the final source-grouped, deduplicated, 100%-verified YOLO digit dataset
(classes 0-9) from tracked video JSONs + human-verified track->digit mappings.
"""
import json
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np

ROOT = Path("/Users/leoxia/.gemini/antigravity/scratch/aquavision-yolo")
TRACK_DIR = ROOT / "work" / "tracks"
DS_DIR = ROOT / "datasets" / "digits"
ASSETS_DIR = ROOT / "assets"

# 100% visually verified track_id -> digit_class (0..9) for each independent video
TRACK_LABELS = {
    # TRAIN (5 independent shuffles across all 4 water conditions + extreme views)
    "train_01_clear": {
        0: 3, 1: 2, 2: 8, 3: 5, 4: 4, 5: 7, 6: 9, 7: 0, 8: 1, 9: 6,
    },
    "train_02_training": {
        0: 8, 1: 5, 2: 0, 3: 6, 4: 4, 5: 1, 6: 2, 7: 9, 8: 3, 9: 7,
    },
    "train_03_overcast": {
        0: 2, 1: 8, 2: 6, 3: 7, 4: 0, 5: 1, 6: 4, 7: 9, 8: 5, 9: 3,
    },
    "train_04_turbid": {
        0: 0, 1: 6, 2: 1, 3: 7, 4: 7, 5: 5, 6: 4, 7: 3, 8: 9, 9: 2, 10: 8,
    },
    "train_05_extreme": {
        0: 3, 1: 7, 2: 0, 3: 8, 4: 4, 5: 6, 6: 5, 7: 1, 8: 2,
    },
    # VAL (1 independent shuffle, turbid water)
    "val_01_turbid": {
        0: 9, 1: 5, 2: 0, 3: 8, 4: 1, 5: 6, 6: 3, 7: 4, 8: 7, 9: 2,
    },
    # TEST (2 completely isolated shuffles: standard training multi-pass + hard overcast)
    "test_01_demo_main": {
        0: 5, 1: 3, 2: 8, 3: 0, 4: 1, 5: 9, 6: 4, 7: 7, 8: 2, 9: 6,
        10: 6, 11: 2, 12: 7, 13: 4, 14: 9, 15: 1, 16: 0, 17: 8, 18: 3, 19: 5,
    },
    "test_02_hard_overcast": {
        0: 6, 1: 9, 2: 4, 3: 1, 4: 0, 5: 3, 6: 8, 7: 2, 8: 7, 9: 5,
    },
}

VIDEO_SPLIT = {
    "train_01_clear": "train",
    "train_02_training": "train",
    "train_03_overcast": "train",
    "train_04_turbid": "train",
    "train_05_extreme": "train",
    "val_01_turbid": "val",
    "test_01_demo_main": "test",
    "test_02_hard_overcast": "test",
}


def boxes_moved(prev_boxes, curr_boxes, thresh_px=12.0):
    if prev_boxes is None or len(prev_boxes) != len(curr_boxes):
        return True
    for pb, cb in zip(sorted(prev_boxes), sorted(curr_boxes)):
        if pb[0] != cb[0]:
            return True
        pcx, pcy = (pb[1] + pb[3]) * 0.5, (pb[2] + pb[4]) * 0.5
        ccx, ccy = (cb[1] + cb[3]) * 0.5, (cb[2] + cb[4]) * 0.5
        if abs(pcx - ccx) > thresh_px or abs(pcy - ccy) > thresh_px:
            return True
        if abs((pb[3] - pb[1]) - (cb[3] - cb[1])) > thresh_px:
            return True
    return False


def main():
    import shutil
    if DS_DIR.exists():
        shutil.rmtree(DS_DIR)
    for split in ["train", "val", "test"]:
        (DS_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (DS_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    stats = {
        split: {
            "images": 0,
            "neg_images": 0,
            "multi_digit_images": 0,
            "class_images": {str(c): 0 for c in range(10)},
            "class_boxes": {str(c): 0 for c in range(10)},
        }
        for split in ["train", "val", "test"]
    }

    vis_samples = []

    for vstem, split in VIDEO_SPLIT.items():
        data = json.loads((TRACK_DIR / f"{vstem}.json").read_text())
        vpath = data["video"]
        W, H = data["width"], data["height"]
        label_map = TRACK_LABELS[vstem]

        # Build frame -> list of (cls_id, x1, y1, x2, y2)
        frame_boxes = defaultdict(list)
        for t in data["tracks"]:
            tid = t["id"]
            if tid not in label_map:
                continue
            cls_id = label_map[tid]
            for o in t["obs"]:
                x1, y1, x2, y2 = o["box"]
                bw, bh = x2 - x1, y2 - y1
                # Filter unreadable tiny edge slivers
                if bw < 20 or bh < 20:
                    continue
                if bw / max(bh, 1) < 0.35 or bw / max(bh, 1) > 2.8:
                    continue
                frame_boxes[o["frame"]].append((cls_id, x1, y1, x2, y2))

        cap = cv2.VideoCapture(vpath)
        frames = []
        while True:
            ret, f = cap.read()
            if not ret:
                break
            frames.append(f)
        cap.release()

        stride = 2 if split == "train" else 3
        prev_kept_boxes = None
        neg_kept = 0
        max_neg = 12 if split == "train" else 5
        last_neg_idx = -999

        for fidx in range(0, len(frames), stride):
            boxes = frame_boxes.get(fidx, [])
            if not boxes:
                # Include some well-spaced negative background frames
                if neg_kept < max_neg and (fidx - last_neg_idx) >= 18:
                    # Make sure neighboring frames also have no plates (avoid missing-label false negatives!)
                    if all(len(frame_boxes.get(k, [])) == 0 for k in range(max(0, fidx - 3), min(len(frames), fidx + 4))):
                        img_name = f"{vstem}_f{fidx:04d}.jpg"
                        cv2.imwrite(str(DS_DIR / "images" / split / img_name), frames[fidx], [cv2.IMWRITE_JPEG_QUALITY, 95])
                        (DS_DIR / "labels" / split / f"{vstem}_f{fidx:04d}.txt").write_text("")
                        stats[split]["images"] += 1
                        stats[split]["neg_images"] += 1
                        neg_kept += 1
                        last_neg_idx = fidx
                continue

            # Deduplicate near-identical static frames
            move_thresh = 10.0 if split == "train" else 14.0
            if not boxes_moved(prev_kept_boxes, boxes, thresh_px=move_thresh):
                continue
            prev_kept_boxes = boxes

            img_name = f"{vstem}_f{fidx:04d}.jpg"
            cv2.imwrite(str(DS_DIR / "images" / split / img_name), frames[fidx], [cv2.IMWRITE_JPEG_QUALITY, 95])
            lines = []
            seen_cls = set()
            for (cls_id, x1, y1, x2, y2) in boxes:
                cx = max(0.0, min(1.0, ((x1 + x2) * 0.5) / W))
                cy = max(0.0, min(1.0, ((y1 + y2) * 0.5) / H))
                bw = max(0.0, min(1.0, (x2 - x1) / W))
                bh = max(0.0, min(1.0, (y2 - y1) / H))
                lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                stats[split]["class_boxes"][str(cls_id)] += 1
                seen_cls.add(cls_id)
            (DS_DIR / "labels" / split / f"{vstem}_f{fidx:04d}.txt").write_text("\n".join(lines) + "\n")

            stats[split]["images"] += 1
            if len(boxes) >= 2:
                stats[split]["multi_digit_images"] += 1
            for c in seen_cls:
                stats[split]["class_images"][str(c)] += 1

            # Collect diverse visualization examples (multi-digit, 6/9, varied water)
            if split == "train" and len(vis_samples) < 9:
                want = (len(boxes) >= 2) or (6 in seen_cls) or (9 in seen_cls)
                if want and (fidx % 12 == 0 or len(boxes) >= 2):
                    vis = frames[fidx].copy()
                    for (cls_id, x1, y1, x2, y2) in boxes:
                        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 3)
                        cv2.putText(vis, str(cls_id), (int(x1), max(25, int(y1) - 8)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)
                    vis_samples.append(cv2.resize(vis, (426, 240)))

    # Write data.yaml (relative path for portability across machines)
    yaml_content = """# AquaVision 0-9 Underwater Digit Detection Dataset
path: datasets/digits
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
"""
    (DS_DIR / "data.yaml").write_text(yaml_content)
    (ASSETS_DIR / "digit_dataset_stats.json").write_text(json.dumps(stats, indent=2))

    if len(vis_samples) >= 9:
        grid = np.vstack([
            np.hstack(vis_samples[0:3]),
            np.hstack(vis_samples[3:6]),
            np.hstack(vis_samples[6:9]),
        ])
        cv2.imwrite(str(ASSETS_DIR / "digit_label_examples.jpg"), grid)

    print("=== Digit Dataset Summary ===")
    for split in ["train", "val", "test"]:
        s = stats[split]
        tot_boxes = sum(s["class_boxes"].values())
        print(f"\n[{split.upper()}] images={s['images']} (neg={s['neg_images']}, multi={s['multi_digit_images']}), total_boxes={tot_boxes}")
        row = "  " + " | ".join(f"{c}:{s['class_boxes'][str(c)]}({s['class_images'][str(c)]})" for c in range(10))
        print("  cls:boxes(imgs) ->", row)


if __name__ == "__main__":
    main()
