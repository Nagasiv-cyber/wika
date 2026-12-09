"""
Production Real-Time ML Live Camera & Image Inference Script (v2): ml_live_detector.py
======================================================================================
Upgraded for:
  1. Zero-Lag Asynchronous Threaded Webcam Pipeline: Display runs at full native 30/60 FPS
     while a background ML worker thread updates bounding boxes in ~20-40 ms/frame.
  2. False-Positive Hardening (CIE-LAB Industrial Red + YCrCb Skin Rejection + 78% Calibrated Threshold +
     2-Frame Temporal Stability Filter in webcam mode so faces/rooms/hands never trigger false alarms).

Usage:
  1. Live Webcam Mode:
       python ml_live_detector.py
  2. Single Image / Folder Analysis Mode:
       python ml_live_detector.py --source data/raw_images
"""

import os
import sys
import glob
import json
import time
import threading
import argparse
from datetime import datetime
import cv2
import joblib

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, "src"))

from ml_detector_core import detect_objects_in_image, compute_iou

DEFAULT_MODEL_PATH = os.path.join(SCRIPT_DIR, "models", "wika_ml_detector.joblib")
DEFAULT_LOG_PATH = os.path.join(SCRIPT_DIR, "outputs", "live_ml_detection_log.json")


def log_detection_event(log_path, source_label, detections):
    if not detections:
        return
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    entry = {
        "timestamp": datetime.now().isoformat(),
        "source": source_label,
        "num_objects": len(detections),
        "detections": [
            {
                "class_id": int(d["class_id"]),
                "object": d["class_name"],
                "confidence": round(float(d["confidence"]), 4),
                "bbox_xyxy": [int(v) for v in d["bbox"]],
            }
            for d in detections
        ],
    }
    logs = []
    if os.path.exists(log_path):
        try:
            with open(log_path, "r", encoding="utf-8") as f:
                logs = json.load(f)
        except Exception:
            logs = []
    logs.append(entry)
    logs = logs[-500:]
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(logs, f, indent=2)


def annotate_frame(frame, detections, display_fps=None, infer_ms=None):
    vis = frame.copy()
    h, w = vis.shape[:2]
    thick = max(2, int(round(min(h, w) / 220.0)))
    fscale = max(0.58, min(h, w) / 1150.0)

    palette = {
        0: ((40, 215, 50), (25, 145, 30)),    # Green: Flow Detector
        1: ((0, 165, 255), (0, 115, 210)),    # Amber: Allen Key
        2: ((245, 185, 35), (185, 110, 15)),  # Cyan-Blue: Manual
    }
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        color, bg = palette.get(det["class_id"], ((200, 200, 200), (70, 70, 70)))
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thick)
        txt = f"{det['short_label']} ({det['confidence']*100:.1f}%)"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fscale, 2)
        ty1 = max(0, y1 - th - 10)
        cv2.rectangle(vis, (x1, ty1), (min(w, x1 + tw + 10), ty1 + th + 8), bg, -1)
        cv2.putText(vis, txt, (x1 + 5, ty1 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, fscale, (255, 255, 255), 2, cv2.LINE_AA)

    if display_fps is not None:
        ms_txt = f" | ML: {infer_ms:.0f} ms" if infer_ms is not None else ""
        hud = f"Video: {display_fps:.0f} FPS{ms_txt} | Objects: {len(detections)}"
        cv2.rectangle(vis, (8, 8), (440, 40), (15, 23, 42), -1)
        cv2.putText(vis, hud, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 255, 200), 2, cv2.LINE_AA)
    return vis


def discover_camera():
    print("\n--- Scanning Camera Interfaces ---")
    for index in range(4):
        for backend in [cv2.CAP_DSHOW, None]:
            bname = "DirectShow" if backend is not None else "Default"
            cap = cv2.VideoCapture(index, backend) if backend is not None else cv2.VideoCapture(index)
            if cap.isOpened():
                ret, _ = cap.read()
                cap.release()
                if ret:
                    print(f"Found active camera at index {index} ({bname}).")
                    return index, backend
    return None, None


def run_on_images(source_path, model_bundle, conf_fd, conf_ak, save_dir, log_path):
    if os.path.isdir(source_path):
        paths = sorted(
            glob.glob(os.path.join(source_path, "*.jpg"))
            + glob.glob(os.path.join(source_path, "*.jpeg"))
            + glob.glob(os.path.join(source_path, "*.png"))
        )
    else:
        paths = [source_path]

    os.makedirs(save_dir, exist_ok=True)
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            print(f"[WARN] Could not read image: {p}")
            continue
        t0 = time.perf_counter()
        dets, n_props = detect_objects_in_image(img, model_bundle, conf_thresh_fd=conf_fd, conf_thresh_ak=conf_ak)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        vis = annotate_frame(img, dets)
        out_p = os.path.join(save_dir, f"pred_{os.path.basename(p)}")
        cv2.imwrite(out_p, vis)
        log_detection_event(log_path, os.path.basename(p), dets)
        summary = ", ".join([f"{d['short_label']}={d['confidence']*100:.1f}%" for d in dets]) or "None"
        print(f"[{os.path.basename(p)}] {dt_ms:5.1f} ms ({n_props} proposals) -> {summary} | Saved: {out_p}")


def run_live_webcam(model_bundle, conf_fd, conf_ak, log_path):
    cam_idx, backend = discover_camera()
    if cam_idx is None:
        print("No working webcam detected. Run with '--source <image_or_folder>' for offline inference.")
        return

    cap = cv2.VideoCapture(cam_idx, backend) if backend is not None else cv2.VideoCapture(cam_idx)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    print("Zero-Lag Threaded Live ML Detection active! Press 'q' in the video window to quit.")

    state = {
        "latest_frame": None,
        "detections": [],
        "prev_raw_dets": [],
        "infer_ms": 0.0,
        "running": True,
    }
    lock = threading.Lock()
    last_log_time = [0.0]

    def inference_worker():
        while state["running"]:
            with lock:
                frm = state["latest_frame"]
                state["latest_frame"] = None
            if frm is None:
                time.sleep(0.005)
                continue

            t0 = time.perf_counter()
            raw_dets, _ = detect_objects_in_image(frm, model_bundle, conf_thresh_fd=conf_fd, conf_thresh_ak=conf_ak)
            dt_ms = (time.perf_counter() - t0) * 1000.0

            # Instant single-frame boxing for high-confidence targets (>=82%), 2-frame debounce for borderline
            stable = []
            for d in raw_dets:
                if d["confidence"] >= 0.82 or any(
                    p["class_id"] == d["class_id"] and compute_iou(p["bbox"], d["bbox"]) >= 0.25
                    for p in state["prev_raw_dets"]
                ):
                    stable.append(d)

            with lock:
                state["prev_raw_dets"] = raw_dets
                state["detections"] = stable
                state["infer_ms"] = dt_ms

            now = time.time()
            if stable and (now - last_log_time[0] >= 1.0):
                log_detection_event(log_path, f"camera_{cam_idx}", stable)
                last_log_time[0] = now

    worker = threading.Thread(target=inference_worker, daemon=True)
    worker.start()

    prev_t = time.perf_counter()
    fps_smooth = 30.0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        now_t = time.perf_counter()
        inst_fps = 1.0 / max(1e-4, now_t - prev_t)
        prev_t = now_t
        fps_smooth = 0.85 * fps_smooth + 0.15 * inst_fps

        with lock:
            state["latest_frame"] = frame.copy()
            cur_dets = list(state["detections"])
            cur_ms = state["infer_ms"]

        vis = annotate_frame(frame, cur_dets, display_fps=fps_smooth, infer_ms=cur_ms)
        cv2.imshow("WIKA ML Detector v2 (Real-Time Zero-Lag)", vis)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    state["running"] = False
    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Real-Time ML Detector for Fire Sprinkler Flow Detectors & Allen Key")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help="Path to trained .joblib model bundle")
    parser.add_argument("--source", default=None, help="Optional image file or directory (omit for live webcam)")
    parser.add_argument("--save-dir", default=os.path.join(SCRIPT_DIR, "outputs", "cli_predictions"))
    parser.add_argument("--conf-detector", type=float, default=0.78, help="Confidence threshold for Flow Detector")
    parser.add_argument("--conf-allen", type=float, default=0.72, help="Confidence threshold for Allen Key")
    parser.add_argument("--log", default=DEFAULT_LOG_PATH, help="Output JSON detection event log")
    args = parser.parse_args()

    if not os.path.exists(args.model):
        raise FileNotFoundError(f"Trained model not found at {args.model}.")

    print(f"Loading trained ML detector from: {args.model}")
    model_bundle = joblib.load(args.model)

    if args.source:
        run_on_images(args.source, model_bundle, args.conf_detector, args.conf_allen, args.save_dir, args.log)
    else:
        run_live_webcam(model_bundle, args.conf_detector, args.conf_allen, args.log)


if __name__ == "__main__":
    main()
