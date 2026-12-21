"""Real-time underwater 0-9 digit detection inference script (video file or camera).
Includes lightweight temporal tracking, velocity-adaptive box EMA smoothing, hysteresis
thresholding, and short-window confidence-weighted class voting (<0.2 ms/frame overhead).
Pass --raw to disable temporal smoothing and show pure per-frame YOLO predictions.

Usage:
    python infer_video.py --model weights/best.pt --source test.webm --output outputs/demo.mp4
    python infer_video.py --model weights/best.pt --source test.webm --raw --output outputs/raw.mp4
    python infer_video.py --model weights/best.pt --source 0 --show
"""
import argparse
import time
from collections import Counter, deque
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics import YOLO

COLORS = [
    (255, 100, 100), (100, 220, 100), (100, 180, 255), (255, 200, 80),
    (220, 120, 255), (80, 230, 230), (255, 140, 60), (160, 255, 120),
    (255, 100, 200), (120, 200, 255),
]


def resolve_device(req: str) -> str:
    if req != "auto":
        return req
    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class DigitTracker:
    """Lightweight IoU/centroid tracker with hysteresis, EMA box smoothing, and class voting."""
    def __init__(self, conf_high=0.35, max_miss=3, vote_win=9):
        self.conf_high = conf_high
        self.max_miss = max_miss
        self.vote_win = vote_win
        self.tracks = []
        self.next_id = 0

    def update(self, raw_dets):
        """raw_dets: list of (cls_id, conf, x1, y1, x2, y2) with conf >= conf_low."""
        used_t, used_d = set(), set()
        pairs = []
        for di, (c, cf, x1, y1, x2, y2) in enumerate(raw_dets):
            dcx, dcy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            dsize = max(x2 - x1, y2 - y1, 30.0)
            for ti, tr in enumerate(self.tracks):
                pb = tr["box"] + tr["vel"]
                pcx, pcy = 0.5 * (pb[0] + pb[2]), 0.5 * (pb[1] + pb[3])
                dist = float(np.hypot(dcx - pcx, dcy - pcy))
                if dist < max(55.0, 0.9 * dsize):
                    pairs.append((dist, di, ti))
        pairs.sort()

        for _, di, ti in pairs:
            if di in used_d or ti in used_t:
                continue
            used_d.add(di)
            used_t.add(ti)
            c, cf, x1, y1, x2, y2 = raw_dets[di]
            box = np.array([x1, y1, x2, y2], dtype=np.float32)
            tr = self.tracks[ti]
            pred_b = tr["box"] + tr["vel"] * 0.5
            motion = float(np.hypot(
                0.5 * (box[0] + box[2]) - 0.5 * (tr["box"][0] + tr["box"][2]),
                0.5 * (box[1] + box[3]) - 0.5 * (tr["box"][1] + tr["box"][3]),
            ))
            alpha = float(np.clip(0.35 + (motion / 20.0) * 0.45, 0.35, 0.80))
            new_b = alpha * box + (1.0 - alpha) * pred_b
            tr["vel"] = 0.5 * (new_b - tr["box"]) + 0.5 * tr["vel"]
            tr["box"] = new_b
            tr["votes"].append((c, cf))
            tr["conf"] = 0.6 * cf + 0.4 * tr["conf"]
            tr["miss"] = 0

        for di, (c, cf, x1, y1, x2, y2) in enumerate(raw_dets):
            if di not in used_d and cf >= self.conf_high:
                self.tracks.append({
                    "id": self.next_id,
                    "box": np.array([x1, y1, x2, y2], dtype=np.float32),
                    "vel": np.zeros(4, dtype=np.float32),
                    "votes": deque([(c, cf)], maxlen=self.vote_win),
                    "conf": cf,
                    "miss": 0,
                })
                self.next_id += 1

        alive = []
        outputs = []
        for ti, tr in enumerate(self.tracks):
            if ti not in used_t:
                tr["miss"] += 1
                tr["box"] = tr["box"] + tr["vel"] * 0.5
                tr["vel"] *= 0.5
            if tr["miss"] <= self.max_miss:
                alive.append(tr)
                # Confidence-weighted class vote with hysteresis (prevents single-frame flips)
                scores = {}
                for vc, vcf in tr["votes"]:
                    scores[vc] = scores.get(vc, 0.0) + vcf
                best_c, best_s = max(scores.items(), key=lambda kv: kv[1])
                cur_c = tr.get("locked_cls", best_c)
                if cur_c == best_c or best_s > scores.get(cur_c, 0.0) * 1.45:
                    tr["locked_cls"] = best_c
                b = tr["box"]
                outputs.append((tr["locked_cls"], tr["conf"], float(b[0]), float(b[1]), float(b[2]), float(b[3])))
        self.tracks = alive
        return outputs


def main():
    ap = argparse.ArgumentParser(description="AquaVision 0-9 Digit Real-Time YOLO Inference")
    ap.add_argument("--model", default="weights/best.pt", help="Path to YOLO weights")
    ap.add_argument("--source", required=True, help="Input video path or camera index (e.g. 0)")
    ap.add_argument("--output", default="", help="Optional output video path (.mp4)")
    ap.add_argument("--imgsz", type=int, default=832, help="Inference image size (default 832 for small-digit accuracy at >60 FPS)")
    ap.add_argument("--conf", type=float, default=0.35, help="Confidence threshold")
    ap.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    ap.add_argument("--device", default="auto", help="auto | mps | cpu | 0")
    ap.add_argument("--raw", action="store_true", help="Disable temporal tracking/smoothing (pure per-frame output)")
    ap.add_argument("--show", action="store_true", help="Show live preview window")
    args = ap.parse_args()

    device = resolve_device(args.device)
    model = YOLO(args.model)

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open source: {args.source}")

    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not src_fps or src_fps <= 1 or src_fps > 120:
        src_fps = 30.0
    out_fps = min(src_fps, 30.0)

    writer = None
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, out_fps, (W, H))

    dummy = np.zeros((H, W, 3), dtype=np.uint8)
    model.predict(dummy, imgsz=args.imgsz, conf=args.conf, iou=args.iou, device=device, verbose=False)
    tracker = DigitTracker(conf_high=args.conf, max_miss=3, vote_win=9)
    conf_infer = args.conf if args.raw else max(0.18, args.conf - 0.14)

    frame_idx = 0
    latencies_ms = []
    seen_counts = Counter()
    multi_frames = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            t0 = time.perf_counter()
            res = model.predict(
                frame, imgsz=args.imgsz, conf=conf_infer, iou=args.iou,
                device=device, verbose=False
            )[0]

            raw_dets = []
            if res.boxes is not None and len(res.boxes) > 0:
                for b in res.boxes:
                    cls_id = int(b.cls.item())
                    conf = float(b.conf.item())
                    x1, y1, x2, y2 = b.xyxy[0].tolist()
                    raw_dets.append((cls_id, conf, x1, y1, x2, y2))

            dets = raw_dets if args.raw else tracker.update(raw_dets)
            infer_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(infer_ms)

            for d in dets:
                seen_counts[d[0]] += 1
            if len(dets) >= 2:
                multi_frames += 1

            vis = frame.copy()
            for cls_id, conf, x1, y1, x2, y2 in dets:
                color = COLORS[cls_id % len(COLORS)]
                p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
                cv2.rectangle(vis, p1, p2, color, 3)
                label = f"{cls_id}  {conf:.2f}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
                ty = max(th + 8, p1[1])
                cv2.rectangle(vis, (p1[0], ty - th - 8), (p1[0] + tw + 10, ty), color, -1)
                cv2.putText(vis, label, (p1[0] + 5, ty - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.85, (15, 15, 15), 2, cv2.LINE_AA)

            fps_now = 1000.0 / max(infer_ms, 0.1)
            mode_tag = "RAW" if args.raw else "TRACKED"
            digits_str = ", ".join(str(d[0]) for d in sorted(dets, key=lambda x: x[3])) if dets else "-"
            hud = f"[{mode_tag}] F{frame_idx:04d} | {infer_ms:4.1f}ms ({fps_now:4.0f} FPS) | Det: [{digits_str}]"
            cv2.rectangle(vis, (12, 12), (min(W - 12, 820), 50), (20, 35, 30), -1)
            cv2.putText(vis, hud, (22, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (210, 240, 210), 2, cv2.LINE_AA)

            if writer is not None:
                writer.write(vis)
            if args.show:
                cv2.imshow("AquaVision Digit Detection", vis)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    mean_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    p95_ms = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
    print(f"Processed {frame_idx} frames on {device} ({'RAW' if args.raw else 'TRACKED'}) | "
          f"mean={mean_ms:.2f} ms, P95={p95_ms:.2f} ms, FPS={1000.0/max(mean_ms,0.1):.1f}")
    print(f"Multi-digit frames: {multi_frames}")
    print("Per-digit frame detections:", {k: seen_counts[k] for k in range(10)})
    missing = [k for k in range(10) if seen_counts[k] == 0]
    print("Missing digits:", missing if missing else "None (all 0-9 detected!)")


if __name__ == "__main__":
    main()
