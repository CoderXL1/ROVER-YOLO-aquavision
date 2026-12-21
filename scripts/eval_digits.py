"""Comprehensive evaluation script for 0-9 YOLO digit detection models.
Outputs:
  1. Official Ultralytics Precision, Recall, mAP50, mAP50-95 & confusion matrix.
  2. Exact 1-to-1 IoU-matched per-class (0-9) TP, Misclassified, FN (missed),
     and FP (background false positive) statistics at explicit conf & iou thresholds.
  3. Special 6 <-> 9 confusion check.
  4. Inference latency (mean / P95 ms) and FPS benchmark.
  5. Typical error case gallery (if any errors occur).
"""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO


def compute_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-9)


def load_gt(lbl_path: Path, W: int, H: int):
    gts = []
    if not lbl_path.exists():
        return gts
    for line in lbl_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        c, cx, cy, bw, bh = map(float, line.split()[:5])
        x1 = (cx - bw * 0.5) * W
        y1 = (cy - bh * 0.5) * H
        x2 = (cx + bw * 0.5) * W
        y2 = (cy + bh * 0.5) * H
        gts.append((int(c), [x1, y1, x2, y2]))
    return gts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to best.pt")
    ap.add_argument("--data", default="datasets/digits/data.yaml")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--iou-match", type=float, default=0.50)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out-json", default="assets/eval_report.json")
    ap.add_argument("--cm-out", default="", help="Optional path to save operating-threshold confusion matrix PNG")
    ap.add_argument("--error-grid", default="")
    ap.add_argument("--val-project", default="runs/eval")
    ap.add_argument("--val-name", default="eval_run")
    args = ap.parse_args()

    model = YOLO(args.model)

    # 1. Official Ultralytics validation metrics & confusion matrix
    metrics = model.val(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        device=args.device,
        plots=True,
        project=args.val_project,
        name=args.val_name,
        exist_ok=True,
        verbose=False,
    )
    official = {
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
    }

    # 2. Per-class exact 1-to-1 matching & latency benchmark
    ds_root = Path(args.data).parent
    img_dir = ds_root / "images" / args.split
    lbl_dir = ds_root / "labels" / args.split
    img_paths = sorted(img_dir.glob("*.jpg"))

    per_class = {
        c: {"gt": 0, "tp": 0, "miscls": 0, "fn": 0, "fp": 0}
        for c in range(10)
    }
    confusions = defaultdict(int)  # (gt_cls, pred_cls) -> count
    latencies_ms = []
    error_vis = []

    # Warmup
    if img_paths:
        warm_im = cv2.imread(str(img_paths[0]))
        for _ in range(5):
            model.predict(warm_im, imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)

    for p in img_paths:
        im = cv2.imread(str(p))
        H, W = im.shape[:2]
        gts = load_gt(lbl_dir / f"{p.stem}.txt", W, H)

        t0 = time.perf_counter()
        res = model.predict(im, imgsz=args.imgsz, conf=args.conf, iou=0.45, device=args.device, verbose=False)[0]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        preds = []
        if res.boxes is not None and len(res.boxes) > 0:
            for b in res.boxes:
                preds.append((int(b.cls.item()), float(b.conf.item()), b.xyxy[0].tolist()))
        # Sort predictions by confidence descending for standard greedy 1-to-1 matching
        preds.sort(key=lambda x: -x[1])

        matched_gt = set()
        matched_pred = set()
        img_errors = []

        # Pass 1: exact class matches (TP)
        for pi, (pc, pconf, pbox) in enumerate(preds):
            best_gi, best_iou = -1, args.iou_match
            for gi, (gc, gbox) in enumerate(gts):
                if gi in matched_gt or gc != pc:
                    continue
                ov = compute_iou(pbox, gbox)
                if ov >= best_iou:
                    best_iou = ov
                    best_gi = gi
            if best_gi >= 0:
                matched_gt.add(best_gi)
                matched_pred.add(pi)
                per_class[pc]["tp"] += 1

        # Pass 2: wrong-class localization matches (Misclassified)
        for pi, (pc, pconf, pbox) in enumerate(preds):
            if pi in matched_pred:
                continue
            best_gi, best_iou = -1, args.iou_match
            for gi, (gc, gbox) in enumerate(gts):
                if gi in matched_gt:
                    continue
                ov = compute_iou(pbox, gbox)
                if ov >= best_iou:
                    best_iou = ov
                    best_gi = gi
            if best_gi >= 0:
                gc = gts[best_gi][0]
                matched_gt.add(best_gi)
                matched_pred.add(pi)
                per_class[gc]["miscls"] += 1
                confusions[f"{gc}->{pc}"] += 1
                img_errors.append(("MISCLS", f"GT:{gc} Pred:{pc}({pconf:.2f})", pbox, gts[best_gi][1]))

        # Remaining unmatched GTs -> FN (missed)
        for gi, (gc, gbox) in enumerate(gts):
            per_class[gc]["gt"] += 1
            if gi not in matched_gt:
                per_class[gc]["fn"] += 1
                img_errors.append(("FN", f"Missed:{gc}", None, gbox))

        # Remaining unmatched Preds -> FP (background false positive)
        for pi, (pc, pconf, pbox) in enumerate(preds):
            if pi not in matched_pred:
                per_class[pc]["fp"] += 1
                img_errors.append(("FP", f"FP:{pc}({pconf:.2f})", pbox, None))

        if img_errors and args.error_grid and len(error_vis) < 6:
            vis = im.copy()
            for etype, label, pbox, gbox in img_errors:
                if gbox is not None:
                    cv2.rectangle(vis, (int(gbox[0]), int(gbox[1])), (int(gbox[2]), int(gbox[3])), (0, 255, 0), 3)
                if pbox is not None:
                    cv2.rectangle(vis, (int(pbox[0]), int(pbox[1])), (int(pbox[2]), int(pbox[3])), (0, 0, 255), 3)
                anchor = pbox if pbox is not None else gbox
                cv2.putText(vis, label, (int(anchor[0]), max(30, int(anchor[1]) - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 140, 255), 3)
            cv2.putText(vis, p.stem, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            error_vis.append(cv2.resize(vis, (426, 240)))

    if error_vis and args.error_grid:
        cols = min(3, len(error_vis))
        rows = (len(error_vis) + cols - 1) // cols
        blank = np.zeros((240, 426, 3), dtype=np.uint8)
        while len(error_vis) < rows * cols:
            error_vis.append(blank)
        grid = np.vstack([np.hstack(error_vis[r*cols:(r+1)*cols]) for r in range(rows)])
        Path(args.error_grid).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(args.error_grid, grid)

    mean_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    p95_ms = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0

    report = {
        "model": args.model,
        "split": args.split,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou_match": args.iou_match,
        "device": args.device,
        "num_images": len(img_paths),
        "official_metrics": official,
        "latency": {"mean_ms": round(mean_ms, 2), "p95_ms": round(p95_ms, 2), "fps": round(fps, 1)},
        "per_class": per_class,
        "confusions": dict(confusions),
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, indent=2, ensure_ascii=False))

    if args.cm_out:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cm = np.zeros((11, 11), dtype=int)
        for c in range(10):
            s = per_class[c]
            cm[c, c] = s["tp"]
            cm[10, c] = s["fn"]
            cm[c, 10] = s["fp"]
        for pair, cnt in confusions.items():
            gt_c, pr_c = map(int, pair.split("->"))
            cm[pr_c, gt_c] += cnt
        labels = [str(i) for i in range(10)] + ["background"]
        fig, ax = plt.subplots(figsize=(9.5, 8.2), dpi=180)
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(55, int(cm.max())))
        ax.set_xticks(range(11)); ax.set_yticks(range(11))
        ax.set_xticklabels(labels, fontsize=10); ax.set_yticklabels(labels, fontsize=10)
        ax.set_xlabel("True Class", fontsize=12, fontweight="bold")
        ax.set_ylabel("Predicted Class", fontsize=12, fontweight="bold")
        tot_gt = sum(per_class[c]["gt"] for c in range(10))
        tot_tp = sum(per_class[c]["tp"] for c in range(10))
        tot_mc = sum(per_class[c]["miscls"] for c in range(10))
        tot_fn = sum(per_class[c]["fn"] for c in range(10))
        tot_fp = sum(per_class[c]["fp"] for c in range(10))
        ax.set_title(
            f"Confusion Matrix (conf={args.conf}, IoU={args.iou_match})\n"
            f"Total GT={tot_gt} | TP={tot_tp} ({tot_tp/max(tot_gt,1)*100:.1f}%) | Miscls={tot_mc} | FN={tot_fn} | FP={tot_fp}",
            fontsize=11, pad=12,
        )
        thresh = cm.max() * 0.5
        for i in range(11):
            for j in range(11):
                if cm[i, j] > 0:
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                            color="white" if cm[i, j] > thresh else "#1a2b24",
                            fontsize=10, fontweight="bold" if i == j else "normal")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        plt.tight_layout()
        Path(args.cm_out).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(args.cm_out, dpi=180)
        plt.close(fig)

    print(f"\n=== Evaluation [{args.split.upper()}] {args.model} (imgsz={args.imgsz}, conf={args.conf}, iou={args.iou_match}) ===")
    print(f"Official: P={official['precision']:.4f}, R={official['recall']:.4f}, mAP50={official['mAP50']:.4f}, mAP50-95={official['mAP50_95']:.4f}")
    print(f"Latency : mean={mean_ms:.2f} ms, P95={p95_ms:.2f} ms, FPS={fps:.1f}")
    print("\nPer-Class Breakdown (0-9):")
    print(f"{'Class':>5} | {'GT':>4} | {'TP':>4} | {'Miscls':>6} | {'FN(Miss)':>8} | {'FP':>4}")
    print("-" * 46)
    tot = defaultdict(int)
    for c in range(10):
        s = per_class[c]
        for k in s:
            tot[k] += s[k]
        print(f"{c:>5} | {s['gt']:>4} | {s['tp']:>4} | {s['miscls']:>6} | {s['fn']:>8} | {s['fp']:>4}")
    print("-" * 46)
    print(f"{'TOTAL':>5} | {tot['gt']:>4} | {tot['tp']:>4} | {tot['miscls']:>6} | {tot['fn']:>8} | {tot['fp']:>4}")
    if confusions:
        print("Confusions:", dict(confusions))
    else:
        print("Confusions: NONE (0 misclassifications, including 0 between 6 and 9)")


if __name__ == "__main__":
    main()
