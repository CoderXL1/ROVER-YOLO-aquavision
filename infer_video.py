"""Real-time underwater 0-9 digit detection inference script (video file or camera).

Usage:
    python infer_video.py --model weights/best.pt --source test.webm --output outputs/demo.mp4
    python infer_video.py --model weights/best.pt --source 0 --show
"""
import argparse
import time
from collections import Counter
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


def main():
    ap = argparse.ArgumentParser(description="AquaVision 0-9 Digit Real-Time YOLO Inference")
    ap.add_argument("--model", default="weights/best.pt", help="Path to YOLO weights")
    ap.add_argument("--source", required=True, help="Input video path or camera index (e.g. 0)")
    ap.add_argument("--output", default="", help="Optional output video path (.mp4)")
    ap.add_argument("--imgsz", type=int, default=832, help="Inference image size (default 832 for small-digit accuracy at >60 FPS)")
    ap.add_argument("--conf", type=float, default=0.35, help="Confidence threshold")
    ap.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    ap.add_argument("--device", default="auto", help="auto | mps | cpu | 0")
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
    # MediaRecorder WebM sometimes reports 60fps timebase for 30fps capture; keep 30fps cap for smooth playback
    out_fps = min(src_fps, 30.0)

    writer = None
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, out_fps, (W, H))

    # Warmup
    dummy = np.zeros((H, W, 3), dtype=np.uint8)
    model.predict(dummy, imgsz=args.imgsz, conf=args.conf, iou=args.iou, device=device, verbose=False)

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
                frame, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                device=device, verbose=False
            )[0]
            infer_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(infer_ms)

            dets = []
            if res.boxes is not None and len(res.boxes) > 0:
                for b in res.boxes:
                    cls_id = int(b.cls.item())
                    conf = float(b.conf.item())
                    x1, y1, x2, y2 = b.xyxy[0].tolist()
                    dets.append((cls_id, conf, x1, y1, x2, y2))
                    seen_counts[cls_id] += 1

            if len(dets) >= 2:
                multi_frames += 1

            # Draw detections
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

            # HUD overlay
            fps_now = 1000.0 / max(infer_ms, 0.1)
            digits_str = ", ".join(str(d[0]) for d in sorted(dets, key=lambda x: x[3])) if dets else "-"
            hud = f"Frame {frame_idx:04d} | Infer: {infer_ms:4.1f} ms ({fps_now:5.1f} FPS) | Det: [{digits_str}]"
            cv2.rectangle(vis, (12, 12), (min(W - 12, 740), 50), (20, 35, 30), -1)
            cv2.putText(vis, hud, (22, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (210, 240, 210), 2, cv2.LINE_AA)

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
    print(f"Processed {frame_idx} frames on {device} | mean={mean_ms:.2f} ms, P95={p95_ms:.2f} ms, FPS={1000.0/max(mean_ms,0.1):.1f}")
    print(f"Multi-digit frames: {multi_frames}")
    print("Per-digit frame detections:", {k: seen_counts[k] for k in range(10)})
    missing = [k for k in range(10) if seen_counts[k] == 0]
    print("Missing digits:", missing if missing else "None (all 0-9 detected!)")


if __name__ == "__main__":
    main()
