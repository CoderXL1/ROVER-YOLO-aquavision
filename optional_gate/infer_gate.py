"""Optional Task: Underwater Gate Detection (5-Class Local Elbow-Corner YOLO11s or YOLO11s-pose),
Optional ROI Sub-Pixel Huber Pipe Refinement, Temporal Tracking/Smoothing,
Optical-Axis Depth (Z), and Azimuth (theta).

Camera Intrinsics (AquaVision Simulator, 1280x720, HFOV = 80 deg, square pixels):
    fx = fy = 640 / tan(40 deg) = 762.722 px
    cx = 640.0 px, cy = 360.0 px

Physical Gate Size:
    W_GATE = 1.5 m, H_GATE = 1.2 m

Formulas (near-frontal pinhole approximation):
    Z_w   = fx * 1.5 / w
    Z_h   = fy * 1.2 / h
    theta = degrees(atan((u - cx) / fx))   # positive to the right

Pass --raw to disable ROI sub-pixel refinement and temporal smoothing (pure single-frame YOLO output).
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


def _fit_huber_line(xs, ys):
    pts = np.stack([xs, ys], axis=1).astype(np.float32).reshape(-1, 1, 2)
    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
    return float(vx), float(vy), float(x0), float(y0)


def _line_from_pts(p1, p2):
    dx, dy = float(p2[0] - p1[0]), float(p2[1] - p1[1])
    norm = math.hypot(dx, dy) + 1e-6
    return dx / norm, dy / norm, float(p1[0]), float(p1[1])


def _intersect_lines(l1, l2):
    vx1, vy1, x1, y1 = l1
    vx2, vy2, x2, y2 = l2
    det = vx1 * (-vy2) - vy1 * (-vx2)
    if abs(det) < 1e-5:
        return None
    dx, dy = x2 - x1, y2 - y1
    t = (dx * (-vy2) - dy * (-vx2)) / det
    return np.array([x1 + t * vx1, y1 + t * vy1], dtype=np.float32)


def refine_gate_corners_roi(frame: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Sub-pixel refine YOLO-pose 4 corners (TL, TR, BR, BL) by Huber-fitting the 4 orange
    PVC pipe bars inside the local gate ROI. Falls back cleanly per-edge to YOLO if occluded.
    """
    H, W = frame.shape[:2]
    x1, y1 = float(pts[:, 0].min()), float(pts[:, 1].min())
    x2, y2 = float(pts[:, 0].max()), float(pts[:, 1].max())
    gw, gh = x2 - x1, y2 - y1
    if gw < 55 or gh < 45:
        return pts

    pad = int(max(18, 0.14 * max(gw, gh)))
    rx1, ry1 = max(0, int(x1) - pad), max(0, int(y1) - pad)
    rx2, ry2 = min(W, int(x2) + pad), min(H, int(y2) + pad)
    roi = frame[ry1:ry2, rx1:rx2]
    if roi.size == 0:
        return pts

    # Local Red-excess pipe mask inside ROI (water-visibility invariant)
    b, g, r = cv2.split(roi)
    rf, gf, bf = r.astype(np.float32), g.astype(np.float32), b.astype(np.float32)
    red_ex = rf - 0.55 * gf - 0.45 * bf
    bg = cv2.GaussianBlur(red_ex, (0, 0), 25)
    diff = red_ex - bg
    sigma = float(np.std(diff))
    thresh = max(5.0, 1.55 * sigma)
    mask = ((diff > thresh) & (rf > gf - 22.0)).astype(np.uint8) * 255

    # Suppress thick round red buoy inside ROI
    k_buoy = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    buoy = cv2.dilate(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_buoy),
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23)))
    pipes = cv2.bitwise_and(mask, cv2.bitwise_not(buoy))

    py, px = np.where(pipes > 0)
    if len(px) < 40:
        return pts
    px_g = px.astype(np.float32) + rx1
    py_g = py.astype(np.float32) + ry1

    # Fit each of the 4 edges within a narrow corridor around the YOLO edge (excluding corner elbows)
    band = max(14.0, 0.085 * max(gw, gh))
    edges = [(0, 1, True), (1, 2, False), (3, 2, True), (0, 3, False)]  # top, right, bottom, left
    fitted = []
    for i0, i1, is_horiz in edges:
        p0, p1 = pts[i0], pts[i1]
        v = p1 - p0
        length = float(np.linalg.norm(v)) + 1e-6
        u = v / length
        rel_x = px_g - p0[0]
        rel_y = py_g - p0[1]
        proj = rel_x * u[0] + rel_y * u[1]
        perp = np.abs(rel_x * (-u[1]) + rel_y * u[0])
        sel = (proj > 0.14 * length) & (proj < 0.86 * length) & (perp < band)
        if int(np.sum(sel)) >= 14:
            line = _fit_huber_line(px_g[sel], py_g[sel])
            # Sanity check slope against YOLO edge direction
            cos_sim = abs(line[0] * u[0] + line[1] * u[1])
            if cos_sim > 0.94:
                fitted.append(line)
                continue
        fitted.append(_line_from_pts(p0, p1))

    lt, lr, lb, ll = fitted
    tl = _intersect_lines(lt, ll)
    tr = _intersect_lines(lt, lr)
    br = _intersect_lines(lb, lr)
    bl = _intersect_lines(lb, ll)
    if any(p is None for p in (tl, tr, br, bl)):
        return pts

    refined = np.stack([tl, tr, br, bl], axis=0)
    # Reject if any corner deviates too wildly from YOLO prediction
    max_dev = max(24.0, 0.14 * max(gw, gh))
    if float(np.linalg.norm(refined - pts, axis=1).max()) > max_dev:
        return pts
    if not (refined[0, 0] < refined[1, 0] - 25 and refined[3, 0] < refined[2, 0] - 25 and
            refined[0, 1] < refined[3, 1] - 20 and refined[1, 1] < refined[2, 1] - 20):
        return pts
    return refined


class GateTracker:
    """Lightweight multi-gate tracker with velocity-adaptive EMA smoothing, corner-jump
    outlier clamping, and short dropout hold."""
    def __init__(self, max_miss=5):
        self.tracks = []  # {id, pts, vel, conf, miss}
        self.next_id = 0
        self.max_miss = max_miss

    def update(self, detections):
        """detections: list of (conf, pts_4x2)"""
        used_t = set()
        used_d = set()
        pairs = []
        for di, (conf, pts) in enumerate(detections):
            dc = pts.mean(axis=0)
            for ti, tr in enumerate(self.tracks):
                pred_pts = tr["pts"] + tr["vel"]
                tc = pred_pts.mean(axis=0)
                dist = float(np.linalg.norm(dc - tc))
                size = max(float(pts[:, 0].max() - pts[:, 0].min()), 60.0)
                if dist < max(85.0, 0.48 * size):
                    pairs.append((dist, di, ti))
        pairs.sort()

        for _, di, ti in pairs:
            if di in used_d or ti in used_t:
                continue
            used_d.add(di)
            used_t.add(ti)
            conf, pts = detections[di]
            tr = self.tracks[ti]
            pred_pts = tr["pts"] + tr["vel"] * 0.5
            # Separate rigid center shift from per-corner shape innovation (clamp wild single-frame corner spikes)
            c_old = pred_pts.mean(axis=0, keepdims=True)
            c_new = pts.mean(axis=0, keepdims=True)
            c_delta = c_new - c_old
            rel_old = pred_pts - c_old
            rel_new = pts - c_new
            rel_diff = rel_new - rel_old
            rel_norm = np.linalg.norm(rel_diff, axis=1, keepdims=True) + 1e-6
            rel_clamped = rel_diff * np.minimum(1.0, 8.0 / rel_norm)
            pts_safe = (c_old + c_delta) + (rel_old + rel_clamped)

            center_motion = float(np.linalg.norm(c_delta))
            alpha_c = float(np.clip(0.32 + (center_motion / 30.0) * 0.35, 0.32, 0.67))
            alpha_s = float(np.clip(0.22 + (center_motion / 40.0) * 0.25, 0.22, 0.47))
            new_c = alpha_c * (c_old + c_delta) + (1.0 - alpha_c) * c_old
            new_rel = alpha_s * (rel_old + rel_clamped) + (1.0 - alpha_s) * rel_old
            new_pts = new_c + new_rel
            tr["vel"] = 0.4 * (new_pts - tr["pts"]) + 0.6 * tr["vel"]
            tr["pts"] = new_pts
            tr["conf"] = 0.6 * conf + 0.4 * tr["conf"]
            tr["miss"] = 0

        # Create new tracks for unmatched detections
        for di, (conf, pts) in enumerate(detections):
            if di not in used_d:
                self.tracks.append({
                    "id": self.next_id,
                    "pts": pts.copy(),
                    "vel": np.zeros((4, 2), dtype=np.float32),
                    "conf": conf,
                    "miss": 0,
                })
                self.next_id += 1

        # Hold unmatched tracks briefly (eliminates single-frame dropout flicker)
        alive = []
        for ti, tr in enumerate(self.tracks):
            if ti not in used_t:
                tr["miss"] += 1
                tr["pts"] = tr["pts"] + tr["vel"] * 0.5
                tr["vel"] *= 0.6
            if tr["miss"] <= self.max_miss:
                alive.append(tr)
        self.tracks = alive
        return [(tr["conf"], tr["pts"]) for tr in self.tracks]


def extract_gates_from_5class(res, conf_gate: float = 0.45, conf_corner: float = 0.25):
    """Assemble 4-corner quads from 5-class local elbow-corner YOLO detections:
    class 0: gate, 1: corner_tl, 2: corner_tr, 3: corner_br, 4: corner_bl.
    Pure single-frame neural localization using each corner box center (cx, cy).
    """
    if res.boxes is None or len(res.boxes) == 0:
        return []

    gates = []
    corners = {1: [], 2: [], 3: [], 4: []}
    for b in res.boxes:
        cls_id = int(b.cls.item())
        conf = float(b.conf.item())
        x1, y1, x2, y2 = b.xyxy[0].tolist()
        if cls_id == 0 and conf >= conf_gate:
            gates.append((conf, x1, y1, x2, y2))
        elif cls_id in corners and conf >= conf_corner:
            corners[cls_id].append((conf, 0.5 * (x1 + x2), 0.5 * (y1 + y2)))

    out = []
    for gconf, gx1, gy1, gx2, gy2 in gates:
        gw, gh = max(gx2 - gx1, 1.0), max(gy2 - gy1, 1.0)
        expected = [
            (gx1, gy1),  # 0: tl (cls 1)
            (gx2, gy1),  # 1: tr (cls 2)
            (gx2, gy2),  # 2: br (cls 3)
            (gx1, gy2),  # 3: bl (cls 4)
        ]
        max_r = max(35.0, 0.30 * max(gw, gh))
        matched = {}
        for idx in range(4):
            ex, ey = expected[idx]
            best_score, best_pt = -1e9, None
            for cconf, cx_k, cy_k in corners[idx + 1]:
                dist = math.hypot(cx_k - ex, cy_k - ey)
                if dist <= max_r:
                    score = cconf - 0.5 * (dist / max(gw, gh))
                    if score > best_score:
                        best_score = score
                        best_pt = np.array([cx_k, cy_k], dtype=np.float32)
            if best_pt is not None:
                matched[idx] = best_pt

        if len(matched) == 4:
            pts = np.stack([matched[0], matched[1], matched[2], matched[3]], axis=0)
        elif len(matched) == 3:
            # Reconstruct 1 occluded corner via parallelogram geometry
            if 0 not in matched:
                matched[0] = matched[1] + matched[3] - matched[2]
            elif 1 not in matched:
                matched[1] = matched[0] + matched[2] - matched[3]
            elif 2 not in matched:
                matched[2] = matched[1] + matched[3] - matched[0]
            elif 3 not in matched:
                matched[3] = matched[0] + matched[2] - matched[1]
            pts = np.stack([matched[0], matched[1], matched[2], matched[3]], axis=0)
        else:
            pts = np.array([[gx1, gy1], [gx2, gy1], [gx2, gy2], [gx1, gy2]], dtype=np.float32)

        # Basic geometric sanity check
        if not (pts[0, 0] < pts[1, 0] - 20 and pts[3, 0] < pts[2, 0] - 20 and
                pts[0, 1] < pts[3, 1] - 15 and pts[1, 1] < pts[2, 1] - 15):
            pts = np.array([[gx1, gy1], [gx2, gy1], [gx2, gy2], [gx1, gy2]], dtype=np.float32)

        out.append((gconf, pts))
    return out


def main():
    ap = argparse.ArgumentParser(description="AquaVision Gate Detection, Depth & Azimuth Inference")
    ap.add_argument("--model", default="optional_gate/weights/gate_best.pt", help="Path to gate YOLO-pose weights")
    ap.add_argument("--source", required=True, help="Input video path or camera index")
    ap.add_argument("--output", default="", help="Optional output video path (.mp4)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--raw", action="store_true", help="Disable ROI Huber corner snap and temporal smoothing")
    ap.add_argument("--all-gates", action="store_true", help="Show distant/edge-clipped background gates too (default: foreground complete gates only)")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    device = resolve_device(args.device)
    model = YOLO(args.model)
    is_5class = isinstance(model.names, dict) and len(model.names) >= 5 and getattr(model, "task", "detect") == "detect"
    pred_conf = min(args.conf, 0.20) if is_5class else args.conf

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

    model.predict(np.zeros((H, W, 3), dtype=np.uint8), imgsz=args.imgsz, conf=pred_conf, device=device, verbose=False)
    tracker = GateTracker(max_miss=5)

    frame_idx = 0
    latencies_ms = []
    z_history, theta_history = [], []

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            t0 = time.perf_counter()
            res = model.predict(frame, imgsz=args.imgsz, conf=pred_conf, iou=0.45, device=device, verbose=False)[0]

            raw_dets = []
            if is_5class:
                candidates = extract_gates_from_5class(res, conf_gate=args.conf, conf_corner=0.20)
            else:
                candidates = []
                has_kpts = res.keypoints is not None and res.keypoints.xy is not None and len(res.keypoints.xy) > 0
                if res.boxes is not None and len(res.boxes) > 0:
                    for idx_b, b in enumerate(res.boxes):
                        conf = float(b.conf.item())
                        x1, y1, x2, y2 = b.xyxy[0].tolist()
                        if has_kpts and idx_b < len(res.keypoints.xy):
                            pts = res.keypoints.xy[idx_b].cpu().numpy().astype(np.float32)
                            if pts.shape != (4, 2) or not np.all(pts > 0):
                                pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
                        else:
                            pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
                        candidates.append((conf, pts))

            for conf, pts in candidates:
                # Filter edge-clipped & ultra-distant background gates unless --all-gates is passed
                if not args.all_gates:
                    px1, py1 = float(pts[:, 0].min()), float(pts[:, 1].min())
                    px2, py2 = float(pts[:, 0].max()), float(pts[:, 1].max())
                    gw_p, gh_p = px2 - px1, py2 - py1
                    # Reject gates clipped at viewport border or too small/far (> ~5.5m)
                    if px1 < 18 or px2 > W - 18 or py1 < 12 or py2 > H - 12:
                        continue
                    if gw_p < 180 or gh_p < 140:
                        continue
                if not args.raw:
                    pts = refine_gate_corners_roi(frame, pts)
                raw_dets.append((conf, pts))

            final_dets = raw_dets if args.raw else tracker.update(raw_dets)
            infer_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(infer_ms)

            vis = frame.copy()
            gates = []
            for conf, pts in final_dets:
                x1, y1 = float(pts[:, 0].min()), float(pts[:, 1].min())
                x2, y2 = float(pts[:, 0].max()), float(pts[:, 1].max())
                w_px = 0.5 * (float(np.linalg.norm(pts[1] - pts[0])) + float(np.linalg.norm(pts[2] - pts[3])))
                h_px = 0.5 * (float(np.linalg.norm(pts[3] - pts[0])) + float(np.linalg.norm(pts[2] - pts[1])))
                u_center = float(np.mean(pts[:, 0]))
                v_center = float(np.mean(pts[:, 1]))

                z_w = fx * W_GATE_M / max(w_px, 1.0)
                z_h = fy * H_GATE_M / max(h_px, 1.0)
                ratio = w_px / max(h_px, 1.0)
                z_est = 0.5 * (z_w + z_h) if (1.0 <= ratio <= 1.5) else z_h
                theta_deg = math.degrees(math.atan((u_center - cx) / fx))
                gates.append({
                    "conf": conf, "box": (x1, y1, x2, y2), "kps": pts,
                    "u": u_center, "v": v_center, "z": z_est, "theta": theta_deg,
                })

            gates.sort(key=lambda g: g["z"])
            if gates:
                z_history.append(gates[0]["z"])
                theta_history.append(gates[0]["theta"])

            for rank, g in enumerate(gates):
                x1, y1, x2, y2 = g["box"]
                color = (0, 255, 120) if rank == 0 else (230, 210, 80)
                pts_i = g["kps"].astype(np.int32)
                cv2.polylines(vis, [pts_i], True, color, 3 if rank == 0 else 2, cv2.LINE_AA)
                for px, py in pts_i:
                    cv2.circle(vis, (int(px), int(py)), 6 if rank == 0 else 4, (0, 120, 255), -1)
                    cv2.circle(vis, (int(px), int(py)), 6 if rank == 0 else 4, (255, 255, 255), 1)
                cv2.circle(vis, (int(g["u"]), int(g["v"])), 5, (0, 0, 255), -1)

                tag = "PRIMARY" if rank == 0 else f"Gate#{rank+1}"
                lbl = f"{tag} {g['conf']:.2f} | Z={g['z']:.2f}m | theta={g['theta']:+.1f}deg"
                (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
                ty = max(th + 10, int(y1) - 6)
                tx = max(8, min(W - tw - 16, int(x1)))
                cv2.rectangle(vis, (tx, ty - th - 8), (tx + tw + 10, ty + 2), (18, 30, 26), -1)
                cv2.putText(vis, lbl, (tx + 5, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)

            cv2.line(vis, (int(cx), int(cy) - 16), (int(cx), int(cy) + 16), (200, 200, 200), 1)
            cv2.line(vis, (int(cx) - 16, int(cy)), (int(cx) + 16, int(cy)), (200, 200, 200), 1)

            fps_now = 1000.0 / max(infer_ms, 0.1)
            mode_tag = "RAW" if args.raw else "HUBER+SMOOTH"
            primary = f"Nearest Z={gates[0]['z']:.2f}m, theta={gates[0]['theta']:+.1f}deg" if gates else "No gate"
            hud = f"[{mode_tag}] F{frame_idx:04d} | {infer_ms:4.1f}ms ({fps_now:4.0f} FPS) | {primary}"
            cv2.rectangle(vis, (12, 12), (min(W - 12, 920), 50), (20, 35, 30), -1)
            cv2.putText(vis, hud, (22, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (210, 240, 210), 2, cv2.LINE_AA)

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
    print(f"Processed {frame_idx} frames on {device} ({'RAW' if args.raw else 'HUBER+SMOOTH'}) | "
          f"mean={mean_ms:.2f} ms, P95={p95_ms:.2f} ms, FPS={1000.0/max(mean_ms,0.1):.1f}")
    if z_history:
        print(f"Nearest Gate Z range: [{min(z_history):.2f} m, {max(z_history):.2f} m]")
        print(f"Nearest Gate theta range: [{min(theta_history):+.1f} deg, {max(theta_history):+.1f} deg]")


if __name__ == "__main__":
    main()
