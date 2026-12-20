"""Optional Task: Underwater Gate Detection (4-Corner Pose), Optical-Axis Depth (Z),
and Horizontal Azimuth Angle (theta) Real-Time Inference.

Camera Intrinsics (AquaVision Simulator, 1280x720, HFOV = 80 deg, square pixels):
    fx = fy = 640 / tan(40 deg) = 762.722 px
    cx = 640.0 px, cy = 360.0 px

Physical Gate Size:
    W_GATE = 1.5 m, H_GATE = 1.2 m

Formulas (near-frontal pinhole approximation):
    Z_w   = fx * 1.5 / w
    Z_h   = fy * 1.2 / h
    theta = degrees(atan((u - cx) / fx))   # positive to the right
"""
import argparse
import math
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics import YOLO

W_GATE_M = 1.5
H_GATE_M = 1.2
HFOV_DEG = 80.0


def resolve_device(req: str) -> str:
    if req != "auto":
        return req
    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_intrinsics(width: int, height: int):
    cx = width * 0.5
    cy = height * 0.5
    fx = cx / math.tan(math.radians(HFOV_DEG * 0.5))
    fy = fx  # square pixels
    return fx, fy, cx, cy


def main():
    ap = argparse.ArgumentParser(description="AquaVision Gate Detection, Depth & Azimuth Inference")
    ap.add_argument("--model", default="optional_gate/weights/gate_best.pt", help="Path to gate YOLO-pose weights")
    ap.add_argument("--source", required=True, help="Input video path or camera index")
    ap.add_argument("--output", default="", help="Optional output video path (.mp4)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    device = resolve_device(args.device)
    model = YOLO(args.model)

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open source: {args.source}")

    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fx, fy, cx, cy = get_intrinsics(W, H)
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    out_fps = min(src_fps if (src_fps and 1 < src_fps <= 120) else 30.0, 30.0)

    writer = None
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (W, H))

    # Warmup
    model.predict(np.zeros((H, W, 3), dtype=np.uint8), imgsz=args.imgsz, conf=args.conf, device=device, verbose=False)

    frame_idx = 0
    latencies_ms = []
    z_history, theta_history = [], []

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            t0 = time.perf_counter()
            res = model.predict(frame, imgsz=args.imgsz, conf=args.conf, iou=0.45, device=device, verbose=False)[0]
            infer_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(infer_ms)

            vis = frame.copy()
            gates = []
            has_kpts = res.keypoints is not None and res.keypoints.xy is not None and len(res.keypoints.xy) > 0

            if res.boxes is not None and len(res.boxes) > 0:
                for idx_b, b in enumerate(res.boxes):
                    conf = float(b.conf.item())
                    x1, y1, x2, y2 = b.xyxy[0].tolist()
                    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)

                    kps = None
                    if has_kpts and idx_b < len(res.keypoints.xy):
                        pts = res.keypoints.xy[idx_b].cpu().numpy()  # (4, 2): TL, TR, BR, BL
                        if pts.shape[0] == 4 and np.all(pts > 0):
                            kps = pts
                            w_px = 0.5 * (np.linalg.norm(pts[1] - pts[0]) + np.linalg.norm(pts[2] - pts[3]))
                            h_px = 0.5 * (np.linalg.norm(pts[3] - pts[0]) + np.linalg.norm(pts[2] - pts[1]))
                            u_center = float(np.mean(pts[:, 0]))
                            v_center = float(np.mean(pts[:, 1]))
                        else:
                            w_px, h_px = bw, bh
                            u_center, v_center = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                    else:
                        w_px, h_px = bw, bh
                        u_center, v_center = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

                    z_w = fx * W_GATE_M / max(w_px, 1.0)
                    z_h = fy * H_GATE_M / max(h_px, 1.0)
                    # Vertical height h is less affected by horizontal yaw; blend when near-frontal
                    ratio = w_px / max(h_px, 1.0)
                    if 1.0 <= ratio <= 1.5:
                        z_est = 0.5 * (z_w + z_h)
                    else:
                        z_est = z_h
                    theta_deg = math.degrees(math.atan((u_center - cx) / fx))
                    gates.append({
                        "conf": conf, "box": (x1, y1, x2, y2), "kps": kps,
                        "u": u_center, "v": v_center, "z": z_est, "z_w": z_w, "z_h": z_h, "theta": theta_deg,
                    })

            # Sort closest gate first
            gates.sort(key=lambda g: g["z"])
            if gates:
                z_history.append(gates[0]["z"])
                theta_history.append(gates[0]["theta"])

            for rank, g in enumerate(gates):
                x1, y1, x2, y2 = g["box"]
                # Clean visualization: single 4-corner polygon (no redundant double bbox)
                # Bright green = nearest (primary) gate; soft cyan = secondary distant gates
                color = (0, 255, 120) if rank == 0 else (230, 210, 80)
                if g["kps"] is not None:
                    pts_i = g["kps"].astype(np.int32)
                    cv2.polylines(vis, [pts_i], True, color, 3 if rank == 0 else 2, cv2.LINE_AA)
                    for px, py in pts_i:
                        cv2.circle(vis, (int(px), int(py)), 6 if rank == 0 else 4, (0, 120, 255), -1)
                        cv2.circle(vis, (int(px), int(py)), 6 if rank == 0 else 4, (255, 255, 255), 1)
                else:
                    cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                cv2.circle(vis, (int(g["u"]), int(g["v"])), 5, (0, 0, 255), -1)

                tag = "PRIMARY" if rank == 0 else f"Gate#{rank+1}"
                lbl = f"{tag} {g['conf']:.2f} | Z={g['z']:.2f}m | theta={g['theta']:+.1f}deg"
                (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
                ty = max(th + 10, int(y1) - 6)
                tx = max(8, min(W - tw - 16, int(x1)))
                cv2.rectangle(vis, (tx, ty - th - 8), (tx + tw + 10, ty + 2), (18, 30, 26), -1)
                cv2.putText(vis, lbl, (tx + 5, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)

            # Center crosshair for visual azimuth reference
            cv2.line(vis, (int(cx), int(cy) - 16), (int(cx), int(cy) + 16), (200, 200, 200), 1)
            cv2.line(vis, (int(cx) - 16, int(cy)), (int(cx) + 16, int(cy)), (200, 200, 200), 1)

            fps_now = 1000.0 / max(infer_ms, 0.1)
            primary = f"Nearest Z={gates[0]['z']:.2f}m, theta={gates[0]['theta']:+.1f}deg" if gates else "No gate"
            hud = f"Frame {frame_idx:04d} | {infer_ms:4.1f} ms ({fps_now:5.1f} FPS) | {primary}"
            cv2.rectangle(vis, (12, 12), (min(W - 12, 860), 50), (20, 35, 30), -1)
            cv2.putText(vis, hud, (22, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (210, 240, 210), 2, cv2.LINE_AA)

            if writer is not None:
                writer.write(vis)
            if args.show:
                cv2.imshow("AquaVision Gate Pose & Ranging", vis)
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
    if z_history:
        print(f"Nearest Gate Z range: [{min(z_history):.2f} m, {max(z_history):.2f} m]")
        print(f"Nearest Gate theta range: [{min(theta_history):+.1f} deg, {max(theta_history):+.1f} deg]")


if __name__ == "__main__":
    main()
