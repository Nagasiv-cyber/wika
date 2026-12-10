"""
WIKA Industrial QC Set-Approval, Red/Green Traffic-Light, Auto-Screenshot & 6-Class ML Server (v7)
==================================================================================================
Full Set Definition (Required for GREEN LIGHT & Set Approval + Screenshot + Count +1):
  1. Flow Detector WITH Front Plate (Flow Detector + Metallic Silver Front Plate verified)
  2. Allen Key (With Cover)         (Empty 'Only Cover' or bare 'Allen Key (Without Cover)' -> RED ALERT!)
  3. WIKA Manual                    (Loose booklet or folded/tucked inside packed shipping bag)

If ANY required part is missing or defective (e.g., No Front Plate, Only Empty Cover, Bare Allen Key,
or Missing Manual), the system holds a BRIGHT RED LIGHT and flags the exact missing item(s).
Once all parts are verified, it switches to GREEN LIGHT, saves a stamped QC screenshot of the approved
set (`outputs/approved_sets/`), and increments the Approved Sets Counter!
"""

import os
import sys
import io
import csv
import json
import time
import base64
import socket
import sqlite3
import threading
import argparse
from datetime import datetime
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

import cv2
import numpy as np
import joblib

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, "src"))

from ml_detector_core import detect_objects_in_image, compute_iou, CLASS_NAMES, SHORT_LABELS

MODEL_PATH = os.path.join(SCRIPT_DIR, "models", "wika_ml_detector.joblib")
FEATURES_NPZ_V6 = os.path.join(SCRIPT_DIR, "data", "ml_features", "roi_features_v6.npz")
FEATURES_NPZ_V5 = os.path.join(SCRIPT_DIR, "data", "ml_features", "roi_features_v5.npz")
FEATURES_NPZ_V4 = os.path.join(SCRIPT_DIR, "data", "ml_features", "roi_features_v4.npz")
RAW_DIR = os.path.join(SCRIPT_DIR, "data", "raw_images")
KIT_DIR = os.path.join(SCRIPT_DIR, "data", "kit_images")
PACKED_DIR = os.path.join(SCRIPT_DIR, "data", "packed_product")
AUDIT_DIR = os.path.join(SCRIPT_DIR, "data", "audit_screenshots")
SYNTH_DIR = os.path.join(SCRIPT_DIR, "data", "synthetic_multi_object")
CALIB_DIR = os.path.join(SCRIPT_DIR, "data", "calibration_queue")
OUT_DIR = os.path.join(SCRIPT_DIR, "outputs")
APPROVED_DIR = os.path.join(OUT_DIR, "approved_sets")
os.makedirs(APPROVED_DIR, exist_ok=True)
DB_PATH = os.path.join(OUT_DIR, "recorded_items.db")
DB_LOCK = threading.Lock()
QC_LOCK = threading.Lock()


def init_sqlite_db():
    with DB_LOCK:
        conn = sqlite3.connect(DB_PATH)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS recorded_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                recorded_at TEXT NOT NULL,
                kit_session TEXT NOT NULL,
                source_mode TEXT NOT NULL,
                class_id INTEGER NOT NULL,
                item_name TEXT NOT NULL,
                confidence REAL NOT NULL,
                bbox_xyxy TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS approved_sets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                set_code TEXT NOT NULL,
                approved_at TEXT NOT NULL,
                source_mode TEXT NOT NULL,
                screenshot_file TEXT NOT NULL,
                items_verified TEXT NOT NULL
            )
        """)
        conn.commit()
        conn.close()


init_sqlite_db()


def get_approved_sets_count():
    with DB_LOCK:
        conn = sqlite3.connect(DB_PATH)
        cnt = int(conn.execute("SELECT COUNT(*) FROM approved_sets").fetchone()[0])
        conn.close()
    return cnt


def list_approved_sets(limit=16):
    with DB_LOCK:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        rows = [
            dict(r)
            for r in conn.execute(
                "SELECT id, set_code, approved_at, source_mode, screenshot_file, items_verified FROM approved_sets ORDER BY id DESC LIMIT ?",
                (limit,),
            )
        ]
        cnt = int(conn.execute("SELECT COUNT(*) FROM approved_sets").fetchone()[0])
        conn.close()
    return {"approved_count": cnt, "approved_sets": rows}


def insert_approved_set_db(set_code, approved_at, source_mode, screenshot_file, items_verified):
    with DB_LOCK:
        conn = sqlite3.connect(DB_PATH)
        conn.execute(
            "INSERT INTO approved_sets (set_code, approved_at, source_mode, screenshot_file, items_verified) VALUES (?, ?, ?, ?, ?)",
            (set_code, approved_at, source_mode, screenshot_file, items_verified),
        )
        conn.commit()
        cnt = int(conn.execute("SELECT COUNT(*) FROM approved_sets").fetchone()[0])
        conn.close()
    return cnt


def reset_approved_sets_db():
    global PREV_WEBCAM_DETS
    with DB_LOCK:
        conn = sqlite3.connect(DB_PATH)
        conn.execute("DELETE FROM approved_sets")
        conn.execute("DELETE FROM recorded_items")
        try:
            conn.execute("DELETE FROM sqlite_sequence WHERE name IN ('approved_sets', 'recorded_items')")
        except Exception:
            pass
        conn.commit()
        conn.close()
    try:
        for fn in os.listdir(APPROVED_DIR):
            if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                os.remove(os.path.join(APPROVED_DIR, fn))
    except Exception:
        pass
    PREV_WEBCAM_DETS = []
    for k in list(LAST_AUTO_RECORD_BY_CLASS.keys()):
        LAST_AUTO_RECORD_BY_CLASS[k] = 0.0


def insert_recorded_items(detections, source_mode="live_camera", kit_session="SET-001"):
    if not detections:
        return 0
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rows = [
        (
            ts,
            kit_session,
            source_mode,
            int(d["class_id"]),
            d["class_name"],
            round(float(d["confidence"]), 4),
            json.dumps([int(v) for v in d["bbox"]]),
        )
        for d in detections
    ]
    with DB_LOCK:
        conn = sqlite3.connect(DB_PATH)
        conn.executemany(
            "INSERT INTO recorded_items (recorded_at, kit_session, source_mode, class_id, item_name, confidence, bbox_xyxy) VALUES (?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        conn.commit()
        conn.close()
    return len(rows)


def query_records_summary(limit=25):
    with DB_LOCK:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        counts = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
        for row in conn.execute("SELECT class_id, item_name, COUNT(*) AS cnt FROM recorded_items GROUP BY class_id, item_name"):
            cid = int(row["class_id"])
            nm = str(row["item_name"])
            cnt = int(row["cnt"])
            if cid == 5 or nm == "Front Plate":
                counts[5] += cnt
            elif "Flow Detector" in nm or cid == 0:
                counts[0] += cnt
            elif nm == "Allen Key (With Cover)":
                counts[1] += cnt
            elif nm in ("Allen Key (Without Cover)", "Allen Key"):
                counts[2] += cnt
            elif nm == "Only Cover":
                counts[3] += cnt
            elif nm == "WIKA Manual" or cid == 4:
                counts[4] += cnt
        items = [
            dict(r)
            for r in conn.execute(
                "SELECT id, recorded_at, kit_session, source_mode, class_id, item_name, confidence, bbox_xyxy FROM recorded_items ORDER BY id DESC LIMIT ?",
                (limit,),
            )
        ]
        approved_cnt = int(conn.execute("SELECT COUNT(*) FROM approved_sets").fetchone()[0])
        approved_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT id, set_code, approved_at, source_mode, screenshot_file, items_verified FROM approved_sets ORDER BY id DESC LIMIT 12"
            )
        ]
        conn.close()
    return {
        "approved_count": approved_cnt,
        "approved_sets": approved_rows,
        "counts": {
            "flow_detector": counts[0],
            "allen_with_cover": counts[1],
            "allen_without_cover": counts[2],
            "only_cover": counts[3],
            "manual": counts[4],
            "front_plate": counts[5],
            "total": sum(counts.values()),
        },
        "records": items,
    }


def export_records_csv():
    with DB_LOCK:
        conn = sqlite3.connect(DB_PATH)
        sets = conn.execute(
            "SELECT id, set_code, approved_at, source_mode, screenshot_file, items_verified FROM approved_sets ORDER BY id DESC"
        ).fetchall()
        rows = conn.execute(
            "SELECT id, recorded_at, kit_session, source_mode, item_name, confidence, bbox_xyxy FROM recorded_items ORDER BY id DESC"
        ).fetchall()
        conn.close()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["=== APPROVED FULL SETS ==="])
    writer.writerow(["Set_ID", "Set_Code", "Approved_Timestamp", "Source", "Screenshot_File", "Verified_Parts"])
    writer.writerows(sets)
    writer.writerow([])
    writer.writerow(["=== INDIVIDUAL PART DETECTIONS ==="])
    writer.writerow(["ID", "Timestamp", "Set_Code", "Source", "Item_Name", "Confidence", "Bounding_Box_XYXY"])
    writer.writerows(rows)
    return buf.getvalue()


def clear_all_records():
    with DB_LOCK:
        conn = sqlite3.connect(DB_PATH)
        conn.execute("DELETE FROM recorded_items")
        conn.commit()
        conn.close()


def load_or_rebuild_cloud_model():
    if os.path.exists(MODEL_PATH):
        try:
            bundle = joblib.load(MODEL_PATH)
            if bundle.get("feature_dim") == 416:
                mdl = bundle.get("fast_model", bundle["best_model"])
                _ = mdl.predict_proba(np.zeros((1, 416), dtype=np.float32))
                ver = bundle.get("calibration_version") or bundle.get("version") or "v7.0-qc-set"
                print(f"Loaded v7 QC Set-Approval 6-Class ML model ({ver}) from {MODEL_PATH}")
                return bundle
        except Exception as exc:
            print(f"[Cloud ABI Notice] Rebuilding v7 6-class model natively ({exc})...")

    npz_path = next((p for p in [FEATURES_NPZ_V6, FEATURES_NPZ_V5, FEATURES_NPZ_V4] if os.path.exists(p)), None)
    if not npz_path:
        raise RuntimeError("Model features .npz not found!")

    from sklearn.ensemble import HistGradientBoostingClassifier
    arr = np.load(npz_path)
    X, y = arr["X"], arr["y"]
    hgb = HistGradientBoostingClassifier(
        max_iter=360, learning_rate=0.065, max_depth=10, min_samples_leaf=8, l2_regularization=1.2, random_state=42
    )
    hgb.fit(X, y)
    bundle = {
        "fast_model": hgb,
        "best_model": hgb,
        "class_names": CLASS_NAMES,
        "short_labels": SHORT_LABELS,
        "feature_dim": int(X.shape[1]),
        "calibration_version": "7.0-cloud-native-qc",
    }
    try:
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        joblib.dump(bundle, MODEL_PATH)
    except Exception:
        pass
    return bundle


MODEL_BUNDLE = load_or_rebuild_cloud_model()
PREV_WEBCAM_DETS = []
LAST_AUTO_RECORD_BY_CLASS = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: 0.0}
LAST_RESET_TS = 0.0

# -------------------------------------------------------------------------
# QC Set-Approval, Red/Green Light & Auto-Screenshot State Machine
# -------------------------------------------------------------------------
QC_STATE = {
    "current_set_approved": False,
    "last_approved_info": None,
    "step1_streak": 0,
    "complete_streak": 0,
    "empty_streak": 0,
    # 2-Step Guided QC Memory (Step 1: 3 Parts Locked -> Step 2: Front Plate Verification -> Green + Screenshot!)
    "three_parts_locked": False,
    "plate_side_ts": 0.0,
    "plate_side_vis": None,
    "ubolt_kit_ts": 0.0,
    "ubolt_kit_vis": None,
}


def reset_current_set_cycle():
    QC_STATE["current_set_approved"] = False
    QC_STATE["last_approved_info"] = None
    QC_STATE["step1_streak"] = 0
    QC_STATE["complete_streak"] = 0
    QC_STATE["empty_streak"] = 0
    QC_STATE["three_parts_locked"] = False
    QC_STATE["plate_side_ts"] = 0.0
    QC_STATE["plate_side_vis"] = None
    QC_STATE["ubolt_kit_ts"] = 0.0
    QC_STATE["ubolt_kit_vis"] = None


def annotate_frame_v6(frame, detections):
    vis = frame.copy()
    h, w = vis.shape[:2]
    thick = max(3, int(round(min(h, w) / 200.0)))
    fscale = max(0.54, min(h, w) / 1120.0)
    palette = {
        0: ((50, 215, 40), (25, 145, 30)),     # Green: Flow Detector (With Plate / Side)
        1: ((0, 165, 255), (0, 115, 210)),     # Amber: Allen Key (With Cover)
        2: ((94, 63, 244), (65, 35, 195)),     # Rose-Pink: Allen Key (Without Cover)
        3: ((247, 85, 168), (180, 45, 120)),   # Purple: Only Cover
        4: ((248, 189, 56), (185, 115, 18)),   # Sky-Blue: Manual
        5: ((212, 184, 20), (140, 115, 10)),   # Teal-Aqua: Front Plate
    }
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        color, bg = palette.get(det["class_id"], ((200, 200, 200), (70, 70, 70)))
        if det["class_id"] == 0 and det.get("plate_status") == "no_plate":
            color, bg = ((35, 55, 240), (20, 30, 175))  # Bright Red Warning when Front Plate is missing!
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thick)
        txt = f"{det['short_label']} ({det['confidence']*100:.1f}%)"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fscale, 2)
        ty1 = min(h - th - 10, y2 + 4) if det["class_id"] == 5 else max(0, y1 - th - 10)
        cv2.rectangle(vis, (x1, ty1), (min(w, x1 + tw + 10), ty1 + th + 8), bg, -1)
        cv2.putText(vis, txt, (x1 + 5, ty1 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, fscale, (255, 255, 255), 2, cv2.LINE_AA)
    return vis


def stamp_approved_set_screenshot(vis_primary, set_code, ts_str, vis_secondary=None):
    """Creates an official stamped QC Approved Set Screenshot (stitching 2-side packed scans when applicable)."""
    if vis_secondary is not None:
        th = 460
        w1 = int(round(vis_primary.shape[1] * (th / float(vis_primary.shape[0]))))
        w2 = int(round(vis_secondary.shape[1] * (th / float(vis_secondary.shape[0]))))
        p1 = cv2.resize(vis_primary, (w1, th), interpolation=cv2.INTER_AREA)
        p2 = cv2.resize(vis_secondary, (w2, th), interpolation=cv2.INTER_AREA)
        sep = np.full((th, 8, 3), (34, 197, 94), dtype=np.uint8)
        body = np.hstack([p1, sep, p2])
    else:
        max_w = 960
        if vis_primary.shape[1] > max_w:
            sc = max_w / float(vis_primary.shape[1])
            body = cv2.resize(vis_primary, (max_w, int(round(vis_primary.shape[0] * sc))), interpolation=cv2.INTER_AREA)
        else:
            body = vis_primary.copy()

    bw = body.shape[1]
    banner = np.full((56, bw, 3), (22, 118, 52), dtype=np.uint8)
    cv2.circle(banner, (28, 28), 13, (80, 250, 120), -1)
    cv2.putText(
        banner,
        f"QC APPROVED {set_code} | {ts_str} | FD (With Plate) + Allen (With Cover) + Manual",
        (48, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.42, min(0.58, bw / 1450.0)),
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    framed = np.vstack([banner, body])
    cv2.rectangle(framed, (0, 0), (framed.shape[1] - 1, framed.shape[0] - 1), (50, 220, 95), 6)
    return framed


def evaluate_qc_set_status(img_bgr, detections_scaled, raw_img_dets, source_mode="live_camera"):
    """
    2-Step Guided Full-Set QC Engine:
      - STEP 1: Detect all 3 main parts first (Flow Detector + Allen Key With Cover + WIKA Manual).
      - STEP 2: Once the 3 parts are locked in, prompt operator to show the Flow Detector Front Plate.
      - STEP 3: When Front Plate is verified (or if all 3 parts + Front Plate are visible together),
                turn GREEN LIGHT, auto-save stamped QC screenshot, and increment Approved Sets (+1)!
    """
    with QC_LOCK:
        now = time.time()
        approved_so_far = get_approved_sets_count()
        next_num = approved_so_far if QC_STATE["current_set_approved"] else (approved_so_far + 1)
        active_set_code = f"SET-{next_num:03d}"

        cids = {int(d["class_id"]) for d in raw_img_dets}
        fds = [d for d in raw_img_dets if int(d["class_id"]) == 0]

        has_fd_now = 0 in cids
        has_plate_now = (5 in cids) or any(d.get("plate_status") == "with_plate" for d in fds)
        saw_no_plate_now = any(d.get("plate_status") == "no_plate" for d in fds)

        has_allen_cov_now = 1 in cids
        saw_bare_allen_now = 2 in cids
        saw_only_cover_now = 3 in cids
        has_manual_now = 4 in cids

        # Auto-advance to next set on live camera once operator removes the approved set (5 empty frames)
        if source_mode == "live_camera":
            if len(raw_img_dets) == 0:
                QC_STATE["empty_streak"] += 1
                if QC_STATE["current_set_approved"] and QC_STATE["empty_streak"] >= 5:
                    reset_current_set_cycle()
                    next_num = approved_so_far + 1
                    active_set_code = f"SET-{next_num:03d}"
            else:
                QC_STATE["empty_streak"] = 0

        # Expire Step-1 lock only if idle for > 300 seconds (5 minutes) without finishing Step-2
        if QC_STATE["three_parts_locked"] and (now - QC_STATE["ubolt_kit_ts"] > 300.0):
            QC_STATE["three_parts_locked"] = False
            QC_STATE["ubolt_kit_vis"] = None

        # If a bare front housing WITHOUT plate is seen, clear any plate memory & unapprove if previously green!
        if saw_no_plate_now:
            QC_STATE["plate_side_ts"] = 0.0
            QC_STATE["plate_side_vis"] = None
            if QC_STATE["current_set_approved"]:
                reset_current_set_cycle()
                next_num = approved_so_far + 1
                active_set_code = f"SET-{next_num:03d}"

        # If already approved on live camera, check if operator placed a defective cover/bare-allen kit
        if QC_STATE["current_set_approved"] and source_mode == "live_camera":
            if (saw_only_cover_now and not has_allen_cov_now) or (saw_bare_allen_now and not has_allen_cov_now):
                reset_current_set_cycle()
                next_num = approved_so_far + 1
                active_set_code = f"SET-{next_num:03d}"

        # STEP 1 CHECK: Are all 3 main parts (Flow Detector + Allen Key With Cover + WIKA Manual) present right now?
        three_parts_now = has_fd_now and has_allen_cov_now and has_manual_now
        req_streak = 2 if source_mode == "live_camera" else 1

        if not QC_STATE["current_set_approved"]:
            if three_parts_now and not saw_no_plate_now:
                QC_STATE["step1_streak"] += 1
                if QC_STATE["step1_streak"] >= req_streak:
                    QC_STATE["three_parts_locked"] = True
                    QC_STATE["ubolt_kit_ts"] = now
                    QC_STATE["ubolt_kit_vis"] = annotate_frame_v6(img_bgr, raw_img_dets)
            else:
                QC_STATE["step1_streak"] = 0

            if has_fd_now and has_plate_now and not saw_no_plate_now:
                QC_STATE["plate_side_ts"] = now
                QC_STATE["plate_side_vis"] = annotate_frame_v6(img_bgr, raw_img_dets)

        step1_locked = QC_STATE["three_parts_locked"] and (QC_STATE["ubolt_kit_vis"] is not None)

        # Determine effective 4 checkpoints & whether two-side stitch is used:
        used_two_side_stitch = False
        if three_parts_now and has_plate_now and not saw_no_plate_now:
            chk_fd = chk_allen_cov = chk_manual = chk_plate = True
            used_two_side_stitch = False
        elif step1_locked and has_fd_now and has_plate_now and not saw_no_plate_now and not saw_only_cover_now and not saw_bare_allen_now:
            chk_fd = chk_allen_cov = chk_manual = chk_plate = True
            used_two_side_stitch = True
        elif step1_locked:
            chk_fd = True
            chk_allen_cov = True
            chk_manual = True
            chk_plate = False
        else:
            chk_fd = has_fd_now
            chk_allen_cov = has_allen_cov_now
            chk_manual = has_manual_now
            chk_plate = has_plate_now and not saw_no_plate_now

        all_complete_now = (chk_fd and chk_allen_cov and chk_manual and chk_plate)
        newly_approved = False
        approved_payload = None

        if QC_STATE["current_set_approved"] and source_mode == "live_camera":
            light = "GREEN"
            step_num = 3
            status_msg = f"✓ {active_set_code} APPROVED & SCREENSHOT SAVED — Remove set or click 'Next Set' for SET-{approved_so_far + 1:03d}"
            checks_out = {"flow_detector": True, "front_plate": True, "allen_with_cover": True, "manual": True}
            missing_out = []
        elif all_complete_now:
            # Once Step 1 (3 parts) is locked, approve IMMEDIATELY on the very first frame where Front Plate is verified!
            req_approve = 1 if (step1_locked or source_mode != "live_camera") else 2
            QC_STATE["complete_streak"] += 1
            if QC_STATE["complete_streak"] >= req_approve:
                new_idx = approved_so_far + 1
                active_set_code = f"SET-{new_idx:03d}"
                ts_human = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                ts_file = datetime.now().strftime("%Y%m%d_%H%M%S")
                fname = f"{active_set_code}_{ts_file}.jpg"

                vis_now = annotate_frame_v6(img_bgr, raw_img_dets)
                if used_two_side_stitch and QC_STATE["ubolt_kit_vis"] is not None:
                    stamped = stamp_approved_set_screenshot(QC_STATE["ubolt_kit_vis"], active_set_code, ts_human, vis_now)
                else:
                    stamped = stamp_approved_set_screenshot(vis_now, active_set_code, ts_human)

                fpath = os.path.join(APPROVED_DIR, fname)
                cv2.imwrite(fpath, stamped, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                _, s_buf = cv2.imencode(".jpg", stamped, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                s_b64 = base64.b64encode(s_buf.tobytes()).decode("ascii")

                items_str = "Step 1 (Flow Detector + Allen Key With Cover + Manual) + Step 2 (Front Plate Verified)"
                approved_so_far = insert_approved_set_db(active_set_code, ts_human, source_mode, fname, items_str)

                newly_approved = True
                approved_payload = {
                    "set_code": active_set_code,
                    "approved_at": ts_human,
                    "source_mode": source_mode,
                    "screenshot_file": fname,
                    "screenshot_url": f"/api/approved_sets/image/{fname}",
                    "screenshot_b64": s_b64,
                    "items_verified": items_str,
                }
                if source_mode == "live_camera":
                    QC_STATE["current_set_approved"] = True
                    QC_STATE["last_approved_info"] = approved_payload
                else:
                    reset_current_set_cycle()

                light = "GREEN"
                step_num = 3
                status_msg = f"✓ {active_set_code} APPROVED! Front Plate Verified, Screenshot Saved & Set Count = {approved_so_far}"
                checks_out = {"flow_detector": True, "front_plate": True, "allen_with_cover": True, "manual": True}
                missing_out = []
            else:
                light = "RED"
                step_num = 2
                status_msg = "Verifying Front Plate steady (1/2)..."
                checks_out = {
                    "flow_detector": chk_fd,
                    "front_plate": chk_plate,
                    "allen_with_cover": chk_allen_cov,
                    "manual": chk_manual,
                }
                missing_out = ["Hold Front Plate steady..."]
        elif step1_locked:
            # STEP 2: All 3 main parts are locked in -> explicitly ask for Front Plate!
            QC_STATE["complete_streak"] = 0
            light = "RED"
            step_num = 2
            if saw_no_plate_now:
                missing_out = ["Front Plate MISSING on Flow Detector!"]
                status_msg = "STEP 2/2 — FRONT PLATE IS MISSING ON FLOW DETECTOR! DO NOT PACK!"
            else:
                missing_out = ["Turn & Show Front Plate Now"]
                status_msg = "✓ 3 PARTS DETECTED (Flow Detector + Allen Key + Manual) — STEP 2/2: NOW TURN & SHOW FRONT PLATE!"
            checks_out = {
                "flow_detector": True,
                "front_plate": False,
                "allen_with_cover": True,
                "manual": True,
            }
        else:
            # STEP 1: Focus strictly on detecting the 3 main parts first!
            QC_STATE["complete_streak"] = 0
            light = "RED"
            step_num = 1
            missing_step1 = []
            if not chk_fd:
                missing_step1.append("Flow Detector")
            if not chk_allen_cov:
                if saw_only_cover_now:
                    missing_step1.append("Allen Key Inside Cover (Empty Cover Detected!)")
                elif saw_bare_allen_now:
                    missing_step1.append("Cover Pouch for Allen Key (Bare Allen Key Detected!)")
                else:
                    missing_step1.append("Allen Key (With Cover)")
            if not chk_manual:
                missing_step1.append("WIKA Manual")
            if not missing_step1 and saw_no_plate_now:
                missing_step1.append("Front Plate MISSING on Flow Detector!")
                step_num = 2
                status_msg = "STEP 2/2 — 3 PARTS SEEN, BUT FRONT PLATE IS MISSING ON FLOW DETECTOR!"
            else:
                status_msg = "STEP 1/2 — DETECT ALL 3 PARTS FIRST (Missing: " + " | ".join(missing_step1) + ")"
            checks_out = {
                "flow_detector": chk_fd,
                "front_plate": chk_plate,
                "allen_with_cover": chk_allen_cov,
                "manual": chk_manual,
            }
            missing_out = missing_step1

        return {
            "light": light,
            "step": step_num,
            "saw_no_plate": saw_no_plate_now,
            "active_set_code": active_set_code,
            "approved_count": approved_so_far,
            "checks": checks_out,
            "missing_parts": missing_out,
            "status_message": status_msg,
            "newly_approved": newly_approved,
            "approved_set": approved_payload,
        }


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>WIKA QC Set-Approval, Traffic-Light & Screenshot Inspector (v7)</title>
<style>
  :root {
    --bg: #0b1120; --card: #172033; --border: #2b3954;
    --text: #f8fafc; --muted: #94a3b8;
    --green: #22c55e; --teal: #14b8a6; --amber: #f59e0b; --rose: #f43f5e; --purple: #a855f7; --cyan: #38bdf8;
    --blue: #3b82f6; --red: #ef4444;
  }
  * { box-sizing: border-box; font-family: 'Segoe UI', system-ui, sans-serif; }
  body { margin: 0; background: var(--bg); color: var(--text); padding: 16px; }
  .header { max-width: 1420px; margin: 0 auto 14px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; }
  h1 { margin: 0; font-size: 1.34rem; }
  .badge { background: #0d9488; padding: 6px 13px; border-radius: 999px; font-size: 0.82rem; font-weight: 700; }
  .grid { max-width: 1420px; margin: 0 auto; display: grid; grid-template-columns: 355px 1fr; gap: 16px; }
  @media (max-width: 980px) { .grid { grid-template-columns: 1fr; } }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 16px; }
  h2 { margin-top: 0; font-size: 1.0rem; color: #e2e8f0; margin-bottom: 10px; }
  button {
    background: var(--blue); color: white; border: none; padding: 10px 14px; border-radius: 8px;
    font-weight: 600; cursor: pointer; width: 100%; margin-bottom: 8px; font-size: 0.89rem;
  }
  button:hover { filter: brightness(1.1); }
  button.secondary { background: #2d3b55; }
  button.next-btn { background: #059669; }
  button.cam-active { background: var(--red); }
  select, input[type=text] {
    width: 100%; padding: 8px 10px; border-radius: 8px; background: #0b1120;
    color: white; border: 1px solid var(--border); margin-bottom: 8px;
  }
  .dropzone {
    border: 2px dashed #475569; border-radius: 10px; padding: 14px 10px; text-align: center;
    cursor: pointer; background: rgba(15,23,42,0.5); margin-bottom: 10px;
  }
  .dropzone:hover, .dropzone.drag { border-color: var(--cyan); background: rgba(56,189,248,0.1); }
  label { display: block; font-size: 0.80rem; color: var(--muted); margin: 7px 0 3px; }
  input[type=range] { width: 100%; }

  /* Industrial Red / Green QC Traffic Light & Set Counter Hero */
  .qc-beacon {
    display: grid; grid-template-columns: auto 1fr auto; align-items: center; gap: 16px;
    padding: 14px 18px; border-radius: 12px; margin-bottom: 12px;
    border: 2px solid #ef4444; background: rgba(239, 68, 68, 0.13); transition: 0.22s;
  }
  .qc-beacon.green {
    border-color: #22c55e; background: rgba(34, 197, 94, 0.16);
  }
  .traffic-housing {
    display: flex; align-items: center; gap: 10px; background: #090d16;
    padding: 8px 12px; border-radius: 999px; border: 1px solid #334155;
  }
  .lamp { width: 32px; height: 32px; border-radius: 50%; background: #27303f; transition: 0.2s; }
  .lamp.red.on { background: #ef4444; box-shadow: 0 0 24px #ef4444, 0 0 8px #fca5a5 inset; }
  .lamp.green.on { background: #22c55e; box-shadow: 0 0 26px #22c55e, 0 0 8px #bbf7d0 inset; }
  .set-counter-box {
    background: #090d16; border: 1px solid #334155; border-radius: 10px;
    padding: 8px 16px; text-align: center; min-width: 138px;
  }
  .set-counter-box .big { font-size: 1.95rem; font-weight: 900; color: #4ade80; line-height: 1.05; }
  .set-counter-box .sub { font-size: 0.72rem; color: var(--muted); font-weight: 700; text-transform: uppercase; }

  .req-pills { display: flex; flex-wrap: wrap; gap: 7px; margin-top: 7px; }
  .req-pill {
    padding: 4px 10px; border-radius: 999px; font-size: 0.77rem; font-weight: 700;
    background: rgba(239,68,68,0.22); color: #fca5a5; border: 1px solid rgba(239,68,68,0.45);
  }
  .req-pill.ok {
    background: rgba(34,197,94,0.20); color: #86efac; border-color: rgba(34,197,94,0.45);
  }
  .req-pill.ask {
    background: rgba(245,158,11,0.24); color: #fde68a; border-color: #f59e0b; box-shadow: 0 0 12px rgba(245,158,11,0.35);
  }

  .viewer {
    display: flex; align-items: center; justify-content: center; min-height: 400px;
    background: #060911; border-radius: 10px; overflow: hidden; position: relative;
    border: 3px solid #ef4444; transition: border-color 0.2s;
  }
  .viewer.green { border-color: #22c55e; box-shadow: 0 0 24px rgba(34,197,94,0.22); }
  .stage { position: relative; display: inline-block; max-width: 100%; }
  #webcamVideo, #resultImg { max-width: 100%; max-height: 510px; display: none; border-radius: 6px; }
  #overlayCanvas { position: absolute; top: 0; left: 0; width: 100%; height: 100%; pointer-events: none; display: none; }

  .shots-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(215px, 1fr)); gap: 12px; margin-top: 10px; }
  .shot-card {
    background: #0b1120; border: 1px solid #15803d; border-radius: 10px; overflow: hidden;
  }
  .shot-card img { width: 100%; height: 135px; object-fit: cover; display: block; cursor: pointer; }
  .shot-meta { padding: 7px 10px; font-size: 0.76rem; display: flex; justify-content: space-between; align-items: center; }
</style>
</head>
<body>
<div class="header">
  <div>
    <h1>WIKA Full-Set QC Approval, Red/Green Light &amp; Auto-Screenshot System (v7)</h1>
    <div style="font-size:0.82rem;color:#94a3b8">
      Full Set Rule: <b style="color:#4ade80">Flow Detector + Front Plate</b> &bull;
      <b style="color:#fbbf24">Allen Key (With Cover)</b> &bull;
      <b style="color:#38bdf8">WIKA Manual</b> &rarr; Auto-Screenshot + <b style="color:#4ade80">GREEN LIGHT</b> + Count +1
    </div>
  </div>
  <span class="badge">v7 QC Set-Approval Engine</span>
</div>

<div class="grid">
  <div class="card">
    <h2>1. Camera &amp; Set Inspection</h2>
    <select id="camFacing" onchange="if(camActive){toggleWebcam().then(()=>toggleWebcam());}">
      <option value="environment">Rear / Back Camera (Phones &amp; Tablets)</option>
      <option value="user">Front / Laptop Webcam</option>
    </select>
    <button id="camBtn" onclick="toggleWebcam()">Start Live QC Set Camera</button>
    <button class="next-btn" onclick="armNextSet()">&rarr; Arm / Inspect Next Set</button>

    <div class="dropzone" id="dropzone" onclick="document.getElementById('fileInput').click()">
      <strong>Upload / Drop Set Photo</strong><br>
      <span style="font-size:0.76rem;color:#94a3b8">Evaluates Red/Green Set Approval &amp; captures screenshot</span>
      <input type="file" id="fileInput" accept="image/*" style="display:none">
    </div>

    <h2>2. Sample &amp; Full-Set Gallery</h2>
    <select id="sampleSelect"></select>
    <button class="secondary" onclick="runSample()">Test Selected Set / Photo</button>

    <h2 style="margin-top:12px">3. Confidence Thresholds</h2>
    <label>Flow Detector &amp; Front Plate: <span id="fdVal">76%</span></label>
    <input type="range" id="fdConf" min="40" max="98" value="76" oninput="document.getElementById('fdVal').innerText=this.value+'%'">
    <label>Allen Key &amp; Cover States: <span id="akVal">68%</span></label>
    <input type="range" id="akConf" min="40" max="98" value="68" oninput="document.getElementById('akVal').innerText=this.value+'%'">
    <label>WIKA Manual: <span id="mnVal">74%</span></label>
    <input type="range" id="mnConf" min="40" max="98" value="74" oninput="document.getElementById('mnVal').innerText=this.value+'%'">

    <div style="display:flex;gap:8px;margin-top:12px">
      <button class="secondary" style="margin:0" onclick="window.location.href='/api/records/csv'">Export CSV</button>
      <button class="secondary" style="margin:0;background:#7f1d1d" onclick="resetSetCounter()">Reset All Data (0)</button>
    </div>
  </div>

  <div style="display:flex;flex-direction:column;gap:16px">
    <div class="card">
      <!-- RED / GREEN TRAFFIC LIGHT + APPROVED SETS COUNTER -->
      <div class="qc-beacon" id="qcBeacon">
        <div class="traffic-housing">
          <div class="lamp red on" id="redLamp" title="RED: Incomplete / Missing Part"></div>
          <div class="lamp green" id="greenLamp" title="GREEN: Full Set Approved!"></div>
        </div>
        <div>
          <div id="qcHeadline" style="font-size:1.06rem;font-weight:800;color:#fca5a5">
            RED LIGHT — STEP 1/2: DETECT ALL 3 PARTS FIRST (Flow Detector + Allen Key With Cover + Manual)
          </div>
          <div class="req-pills">
            <span class="req-pill" id="pillFD">✗ 1. Flow Detector</span>
            <span class="req-pill" id="pillAK">✗ 2. Allen Key (With Cover)</span>
            <span class="req-pill" id="pillMN">✗ 3. WIKA Manual</span>
            <span class="req-pill" id="pillPL">⋯ Step 2: Front Plate</span>
          </div>
          <div id="perfStats" style="font-size:0.78rem;color:#94a3b8;margin-top:5px">Ready.</div>
        </div>
        <div class="set-counter-box">
          <div class="big" id="approvedSetsNum">0</div>
          <div class="sub">Approved Sets</div>
        </div>
      </div>

      <div class="viewer" id="viewerBox">
        <div id="placeholder" style="color:#64748b;padding:24px;text-align:center">
          Click <b>Start Live QC Set Camera</b> or test a Full-Set image.<br>
          <span style="font-size:0.82rem">Stays <b style="color:#f87171">RED</b> if any part/plate is missing; turns <b style="color:#4ade80">GREEN</b> &amp; saves screenshot when complete!</span>
        </div>
        <div class="stage">
          <video id="webcamVideo" autoplay playsinline muted></video>
          <img id="resultImg" alt="Detection output">
          <canvas id="overlayCanvas"></canvas>
        </div>
      </div>
    </div>

    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center">
        <h2 style="margin:0">Approved Set Screenshots Archive (<span id="archCount">0</span> sets approved)</h2>
        <span style="font-size:0.78rem;color:#94a3b8">Click any screenshot to open full size</span>
      </div>
      <div class="shots-grid" id="shotsGrid">
        <div style="color:#64748b;font-size:0.85rem">No sets approved yet — show all 3 parts (including Front Plate) to approve SET-001.</div>
      </div>
    </div>
  </div>
</div>

<script>
let camStream = null, camActive = false;
let smoothBoxes = {};
let resetLockUntil = 0;
const sendCanvas = document.createElement('canvas');

const COLORS = {
  0: { stroke: '#22c55e', bg: '#15803d' },
  1: { stroke: '#f59e0b', bg: '#b45309' },
  2: { stroke: '#f43f5e', bg: '#be123c' },
  3: { stroke: '#a855f7', bg: '#7e22ce' },
  4: { stroke: '#38bdf8', bg: '#0369a1' },
  5: { stroke: '#14b8a6', bg: '#0f766e' }
};

function playApprovalChime() {
  try {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    [587.33, 880.0].forEach((freq, i) => {
      const osc = ctx.createOscillator(), g = ctx.createGain();
      osc.type = 'sine'; osc.frequency.value = freq;
      osc.connect(g); g.connect(ctx.destination);
      const t = ctx.currentTime + i * 0.11;
      g.gain.setValueAtTime(0.16, t);
      g.gain.exponentialRampToValueAtTime(0.001, t + 0.22);
      osc.start(t); osc.stop(t + 0.23);
    });
  } catch (e) {}
}

function setPill(id, ok, label, askNow) {
  const el = document.getElementById(id);
  if (ok) {
    el.className = 'req-pill ok';
    el.textContent = '✓ ' + label;
  } else if (askNow) {
    el.className = 'req-pill ask';
    el.textContent = '➜ SHOW ' + label.toUpperCase() + ' NOW!';
  } else {
    el.className = 'req-pill';
    el.textContent = '✗ ' + label;
  }
}

function applyQcStatusUI(qc) {
  if (!qc) return;
  const isGreen = (qc.light === 'GREEN');
  const isStep2Prompt = (!isGreen && qc.step === 2 && !qc.saw_no_plate);
  document.getElementById('qcBeacon').className = isGreen ? 'qc-beacon green' : 'qc-beacon';
  document.getElementById('viewerBox').className = isGreen ? 'viewer green' : 'viewer';
  document.getElementById('redLamp').className = isGreen ? 'lamp red' : 'lamp red on';
  document.getElementById('greenLamp').className = isGreen ? 'lamp green on' : 'lamp green';

  const hl = document.getElementById('qcHeadline');
  hl.textContent = (isGreen ? '🟢 GREEN LIGHT — ' : '🔴 RED LIGHT — ') + qc.status_message;
  hl.style.color = isGreen ? '#4ade80' : (isStep2Prompt ? '#fde047' : '#fca5a5');

  document.getElementById('approvedSetsNum').textContent = qc.approved_count;
  setPill('pillFD', qc.checks.flow_detector, '1. Flow Detector', false);
  setPill('pillAK', qc.checks.allen_with_cover, '2. Allen Key (With Cover)', false);
  setPill('pillMN', qc.checks.manual, '3. WIKA Manual', false);
  setPill('pillPL', qc.checks.front_plate, 'Front Plate', isStep2Prompt);

  if (qc.newly_approved) {
    playApprovalChime();
    refreshApprovedGallery();
  }
}

async function refreshApprovedGallery() {
  try {
    const r = await fetch('/api/approved_sets');
    const d = await r.json();
    document.getElementById('approvedSetsNum').textContent = d.approved_count;
    document.getElementById('archCount').textContent = d.approved_count;
    const grid = document.getElementById('shotsGrid');
    if (!d.approved_sets || d.approved_sets.length === 0) {
      grid.innerHTML = '<div style="color:#64748b;font-size:0.85rem">No sets approved yet — show all 3 parts (including Front Plate) to approve SET-001.</div>';
      return;
    }
    grid.innerHTML = d.approved_sets.map(s => {
      const url = '/api/approved_sets/image/' + encodeURIComponent(s.screenshot_file);
      return `<div class="shot-card">
        <a href="${url}" target="_blank"><img src="${url}" alt="${s.set_code}"></a>
        <div class="shot-meta"><b style="color:#4ade80">✓ ${s.set_code}</b><span style="color:#94a3b8">${s.approved_at}</span></div>
      </div>`;
    }).join('');
  } catch (e) {}
}

async function armNextSet() {
  const r = await fetch('/api/qc/next_set', { method: 'POST' });
  const d = await r.json();
  applyQcStatusUI({
    light: 'RED',
    approved_count: d.approved_count,
    checks: {flow_detector: false, front_plate: false, allen_with_cover: false, manual: false},
    status_message: `Armed for ${d.next_set_code} — place Flow Detector (With Plate), Allen Key (With Cover) & Manual`
  });
}

async function resetSetCounter() {
  if (!confirm('Reset ALL data (Approved Sets, Recorded Items & Screenshots) back to 0?')) return;
  resetLockUntil = Date.now() + 1600;
  smoothBoxes = {};
  await fetch('/api/qc/reset_sets', { method: 'POST' });
  await fetch('/api/records/clear', { method: 'POST' });
  document.getElementById('approvedSetsNum').textContent = '0';
  document.getElementById('archCount').textContent = '0';
  document.getElementById('shotsGrid').innerHTML = '<div style="color:#64748b;font-size:0.85rem">All data reset to 0 — show all 3 parts then Front Plate to approve SET-001.</div>';
  applyQcStatusUI({
    light: 'RED',
    step: 1,
    saw_no_plate: false,
    approved_count: 0,
    checks: {flow_detector: false, front_plate: false, allen_with_cover: false, manual: false},
    status_message: 'ALL DATA RESET TO 0 — STEP 1/2: SHOW FLOW DETECTOR + ALLEN KEY (WITH COVER) + MANUAL FOR SET-001'
  });
  await refreshApprovedGallery();
}

async function initPage() {
  const sRes = await fetch('/api/samples');
  const sData = await sRes.json();
  const sel = document.getElementById('sampleSelect');
  sData.samples.forEach(s => {
    const opt = document.createElement('option');
    opt.value = s; opt.textContent = s;
    sel.appendChild(opt);
  });
  refreshApprovedGallery();
}
initPage();

function drawFastBoxes(videoEl, detections, inferMs, qc) {
  const canvas = document.getElementById('overlayCanvas');
  const vw = videoEl.videoWidth, vh = videoEl.videoHeight;
  if (!vw || !vh) return;
  if (canvas.width !== vw || canvas.height !== vh) { canvas.width = vw; canvas.height = vh; }
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, vw, vh);

  const isGreen = qc && qc.light === 'GREEN';
  const isStep2Prompt = (!isGreen && qc && qc.step === 2 && !qc.saw_no_plate);
  ctx.fillStyle = isGreen ? 'rgba(20, 83, 45, 0.90)' : (isStep2Prompt ? 'rgba(146, 64, 14, 0.92)' : 'rgba(127, 29, 29, 0.88)');
  ctx.fillRect(10, 10, Math.min(vw - 20, 620), 36);
  ctx.fillStyle = isGreen ? '#4ade80' : (isStep2Prompt ? '#fde047' : '#fca5a5');
  ctx.font = 'bold 14px Segoe UI, sans-serif';
  const hudTxt = isGreen
    ? `GREEN — ${qc.active_set_code} APPROVED & SCREENSHOT SAVED! (Total Sets: ${qc.approved_count})`
    : (isStep2Prompt
        ? `✓ 3/3 PARTS DETECTED — STEP 2/2: NOW TURN & SHOW FRONT PLATE!`
        : `RED (STEP ${qc && qc.step ? qc.step : 1}/2) — MISSING: ${(qc && qc.missing_parts && qc.missing_parts.length) ? qc.missing_parts.join(', ') : 'Show 3 Parts'}`);
  ctx.fillText(hudTxt, 18, 33);

  const activeKeys = new Set();
  detections.forEach((d, idx) => {
    const key = d.class_id + '_' + idx;
    activeKeys.add(key);
    let [x1, y1, x2, y2] = d.bbox;
    if (smoothBoxes[key]) {
      const p = smoothBoxes[key], a = 0.68;
      x1 = p[0]*(1-a) + x1*a; y1 = p[1]*(1-a) + y1*a;
      x2 = p[2]*(1-a) + x2*a; y2 = p[3]*(1-a) + y2*a;
    }
    smoothBoxes[key] = [x1, y1, x2, y2];

    const isNoPlate = (d.class_id === 0 && d.plate_status === 'no_plate');
    const pal = isNoPlate ? { stroke: '#ef4444', bg: '#991b1b' } : (COLORS[d.class_id] || COLORS[0]);
    ctx.strokeStyle = pal.stroke;
    ctx.lineWidth = 4;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

    const lbl = `${d.short_label}: ${(d.confidence * 100).toFixed(1)}%`;
    ctx.font = 'bold 14px Segoe UI, sans-serif';
    const tw = ctx.measureText(lbl).width;
    const ty = (d.class_id === 5) ? Math.min(vh - 25, y2 + 4) : Math.max(0, y1 - 26);
    ctx.fillStyle = pal.bg;
    ctx.fillRect(x1, ty, tw + 14, 24);
    ctx.fillStyle = '#fff';
    ctx.fillText(lbl, x1 + 7, ty + 17);
  });
  Object.keys(smoothBoxes).forEach(k => { if (!activeKeys.has(k)) delete smoothBoxes[k]; });
}

function stopWebcamIfActive() {
  if (camActive) {
    camActive = false;
    if (camStream) camStream.getTracks().forEach(t => t.stop());
    const btn = document.getElementById('camBtn');
    btn.innerText = 'Start Live QC Set Camera';
    btn.classList.remove('cam-active');
    document.getElementById('webcamVideo').style.display = 'none';
    document.getElementById('overlayCanvas').style.display = 'none';
  }
}

async function toggleWebcam() {
  if (camActive) {
    stopWebcamIfActive();
    document.getElementById('placeholder').style.display = 'block';
    return;
  }
  try {
    const facing = document.getElementById('camFacing').value;
    camStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: facing }, width: { ideal: 960 }, height: { ideal: 540 }, frameRate: { ideal: 30 } }
    });
    const video = document.getElementById('webcamVideo');
    video.srcObject = camStream;
    camActive = true;

    document.getElementById('placeholder').style.display = 'none';
    document.getElementById('resultImg').style.display = 'none';
    video.style.display = 'block';
    document.getElementById('overlayCanvas').style.display = 'block';

    const btn = document.getElementById('camBtn');
    btn.innerText = 'Stop Live Camera';
    btn.classList.add('cam-active');

    const detectLoop = async () => {
      if (!camActive) return;
      if (video.videoWidth > 0) {
        const scale = Math.min(1.0, 608.0 / video.videoWidth);
        const sw = Math.round(video.videoWidth * scale);
        const sh = Math.round(video.videoHeight * scale);
        sendCanvas.width = sw; sendCanvas.height = sh;
        sendCanvas.getContext('2d').drawImage(video, 0, 0, sw, sh);
        const b64 = sendCanvas.toDataURL('image/jpeg', 0.72).split(',')[1];

        try {
          const fdThr = document.getElementById('fdConf').value / 100.0;
          const akThr = document.getElementById('akConf').value / 100.0;
          const res = await fetch('/api/detect_boxes', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({
              image_b64: b64,
              orig_w: video.videoWidth,
              orig_h: video.videoHeight,
              conf_fd: fdThr,
              conf_plate: Math.max(0.60, fdThr - 0.08),
              conf_ak: akThr,
              conf_cover: akThr,
              conf_man: document.getElementById('mnConf').value / 100.0
            })
          });
          const out = await res.json();
          if (camActive && Date.now() >= resetLockUntil) {
            drawFastBoxes(video, out.detections || [], out.inference_ms, out.qc_set);
            applyQcStatusUI(out.qc_set);
            document.getElementById('perfStats').innerText =
              `ML Speed: ${out.inference_ms} ms | Visible Items: ${(out.detections||[]).length}`;
          }
        } catch (e) {}
      }
      if (camActive) requestAnimationFrame(detectLoop);
    };
    setTimeout(detectLoop, 180);
  } catch (err) {
    alert('Camera access error: ' + err.message);
  }
}

async function sendStaticImage(b64Data, sourceName) {
  stopWebcamIfActive();
  document.getElementById('perfStats').innerText = 'Evaluating set...';
  const fdThr = document.getElementById('fdConf').value / 100.0;
  const akThr = document.getElementById('akConf').value / 100.0;
  const res = await fetch('/api/detect', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      image_b64: b64Data,
      source: sourceName,
      conf_fd: fdThr,
      conf_plate: Math.max(0.60, fdThr - 0.08),
      conf_ak: akThr,
      conf_cover: akThr,
      conf_man: document.getElementById('mnConf').value / 100.0
    })
  });
  const out = await res.json();
  if (out.annotated_b64) {
    const img = document.getElementById('resultImg');
    img.src = 'data:image/jpeg;base64,' + out.annotated_b64;
    img.style.display = 'block';
    document.getElementById('placeholder').style.display = 'none';
    applyQcStatusUI(out.qc_set);
    document.getElementById('perfStats').innerText =
      `Analyzed in ${out.inference_ms} ms | Found ${(out.detections||[]).length} item(s)`;
  }
}

function handleFile(file) {
  if (!file) return;
  const reader = new FileReader();
  reader.onload = e => sendStaticImage(e.target.result.split(',')[1], file.name);
  reader.readAsDataURL(file);
}

document.getElementById('fileInput').addEventListener('change', e => handleFile(e.target.files[0]));
const dz = document.getElementById('dropzone');
dz.addEventListener('dragover', e => { e.preventDefault(); dz.classList.add('drag'); });
dz.addEventListener('dragleave', () => dz.classList.remove('drag'));
dz.addEventListener('drop', e => { e.preventDefault(); dz.classList.remove('drag'); handleFile(e.dataTransfer.files[0]); });

async function runSample() {
  stopWebcamIfActive();
  const name = document.getElementById('sampleSelect').value;
  const fd = document.getElementById('fdConf').value / 100.0;
  const ak = document.getElementById('akConf').value / 100.0;
  const mn = document.getElementById('mnConf').value / 100.0;
  const res = await fetch(`/api/run_sample?name=${encodeURIComponent(name)}&conf_fd=${fd}&conf_ak=${ak}&conf_man=${mn}`);
  const out = await res.json();
  if (out.annotated_b64) {
    const img = document.getElementById('resultImg');
    img.src = 'data:image/jpeg;base64,' + out.annotated_b64;
    img.style.display = 'block';
    document.getElementById('placeholder').style.display = 'none';
    applyQcStatusUI(out.qc_set);
    document.getElementById('perfStats').innerText =
      `Sample analyzed in ${out.inference_ms} ms | Found ${(out.detections||[]).length} item(s)`;
  }
}
</script>
</body>
</html>
"""


def run_static_detection(img_bgr, conf_fd, conf_plate, conf_ak, conf_cover, conf_man, source_name, auto_record=True, kit_session="SET-001"):
    t0 = time.perf_counter()
    dets, n_props = detect_objects_in_image(
        img_bgr,
        MODEL_BUNDLE,
        conf_thresh_fd=conf_fd,
        conf_thresh_plate=conf_plate,
        conf_thresh_ak=conf_ak,
        conf_thresh_cover=conf_cover,
        conf_thresh_man=conf_man,
    )
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    qc_set = evaluate_qc_set_status(img_bgr, dets, dets, source_mode=source_name)
    vis = annotate_frame_v6(img_bgr, dets)
    _, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    b64_out = base64.b64encode(buf.tobytes()).decode("ascii")

    rec_count = insert_recorded_items(dets, source_name, qc_set["active_set_code"]) if (auto_record and dets) else 0
    return {
        "inference_ms": dt_ms,
        "proposals": n_props,
        "detections": dets,
        "qc_set": qc_set,
        "recorded_new": rec_count,
        "annotated_b64": b64_out,
    }


def run_webcam_boxes_only(img_bgr, orig_w, orig_h, conf_fd, conf_plate, conf_ak, conf_cover, conf_man, auto_record=True, kit_session="SET-001"):
    global PREV_WEBCAM_DETS
    t0 = time.perf_counter()
    raw_dets, n_props = detect_objects_in_image(
        img_bgr,
        MODEL_BUNDLE,
        conf_thresh_fd=conf_fd,
        conf_thresh_plate=conf_plate,
        conf_thresh_ak=conf_ak,
        conf_thresh_cover=conf_cover,
        conf_thresh_man=conf_man,
        max_scan_dim=544,
    )
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    # Keep unscaled copy for crisp screenshot annotation on img_bgr
    raw_for_qc = [dict(d, bbox=list(d["bbox"])) for d in raw_dets]

    h, w = img_bgr.shape[:2]
    sx, sy = float(orig_w) / float(w), float(orig_h) / float(h)
    for d in raw_dets:
        x1, y1, x2, y2 = d["bbox"]
        d["bbox"] = [int(round(x1 * sx)), int(round(y1 * sy)), int(round(x2 * sx)), int(round(y2 * sy))]

    if time.time() - LAST_RESET_TS < 1.3:
        return {
            "inference_ms": dt_ms,
            "proposals": n_props,
            "detections": [],
            "qc_set": {
                "light": "RED",
                "step": 1,
                "saw_no_plate": False,
                "active_set_code": "SET-001",
                "approved_count": 0,
                "checks": {"flow_detector": False, "front_plate": False, "allen_with_cover": False, "manual": False},
                "missing_parts": ["Flow Detector", "Allen Key (With Cover)", "WIKA Manual"],
                "status_message": "ALL DATA RESET TO 0 — STEP 1/2: DETECT ALL 3 PARTS FIRST",
                "newly_approved": False,
                "approved_set": None,
            },
            "recorded_new": 0,
        }

    stable_dets = []
    stable_raw_qc = []
    for d, r_qc in zip(raw_dets, raw_for_qc):
        if d["class_id"] == 5 or d["confidence"] >= 0.74 or any(
            p["class_id"] == d["class_id"] and compute_iou(p["bbox"], d["bbox"]) >= 0.25
            for p in PREV_WEBCAM_DETS
        ):
            stable_dets.append(d)
            stable_raw_qc.append(r_qc)
    PREV_WEBCAM_DETS = raw_dets

    qc_set = evaluate_qc_set_status(img_bgr, stable_dets, stable_raw_qc, source_mode="live_camera")

    rec_count = 0
    if auto_record and stable_dets:
        now = time.time()
        to_record = []
        for d in stable_dets:
            cid = int(d["class_id"])
            if now - LAST_AUTO_RECORD_BY_CLASS.get(cid, 0.0) >= 4.0:
                to_record.append(d)
                LAST_AUTO_RECORD_BY_CLASS[cid] = now
        if to_record:
            rec_count = insert_recorded_items(to_record, "live_camera", qc_set["active_set_code"])

    return {
        "inference_ms": dt_ms,
        "proposals": n_props,
        "detections": stable_dets,
        "qc_set": qc_set,
        "recorded_new": rec_count,
    }


class DetectorHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def _send_cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def do_OPTIONS(self):
        self.send_response(204)
        self._send_cors_headers()
        self.end_headers()

    def _send_json(self, obj, code=200):
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self._send_cors_headers()
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        elif parsed.path == "/api/health":
            self._send_json({
                "status": "ok",
                "engine": "v7.0-qc-set-approval",
                "approved_count": get_approved_sets_count(),
                "classes": list(SHORT_LABELS.values()),
            })
        elif parsed.path == "/api/approved_sets":
            self._send_json(list_approved_sets(limit=16))
        elif parsed.path.startswith("/api/approved_sets/image/"):
            fname = os.path.basename(parsed.path[len("/api/approved_sets/image/"):])
            fpath = os.path.join(APPROVED_DIR, fname)
            if not os.path.exists(fpath):
                self.send_response(404)
                self.end_headers()
                return
            with open(fpath, "rb") as f:
                data = f.read()
            self.send_response(200)
            self._send_cors_headers()
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif parsed.path == "/api/records":
            self._send_json(query_records_summary(limit=25))
        elif parsed.path == "/api/records/csv":
            csv_data = export_records_csv().encode("utf-8")
            self.send_response(200)
            self._send_cors_headers()
            self.send_header("Content-Type", "text/csv; charset=utf-8")
            self.send_header("Content-Disposition", 'attachment; filename="wika_qc_approved_sets_v7.csv"')
            self.send_header("Content-Length", str(len(csv_data)))
            self.end_headers()
            self.wfile.write(csv_data)
        elif parsed.path == "/api/samples":
            samples = []
            for prefix, dpath in [("packed", PACKED_DIR), ("audit", AUDIT_DIR), ("kit", KIT_DIR), ("multi", SYNTH_DIR), ("calib", CALIB_DIR), ("raw", RAW_DIR)]:
                if os.path.exists(dpath):
                    samples.extend([f"{prefix}/{f}" for f in sorted(os.listdir(dpath)) if f.endswith(".jpg") and not f.startswith("vp9_")])
            self._send_json({"samples": samples})
        elif parsed.path == "/api/run_sample":
            qs = parse_qs(parsed.query)
            name = qs.get("name", [""])[0]
            conf_fd = float(qs.get("conf_fd", ["0.76"])[0])
            conf_plate = float(qs.get("conf_plate", [str(max(0.60, conf_fd - 0.08))])[0])
            conf_ak = float(qs.get("conf_ak", ["0.68"])[0])
            conf_cover = float(qs.get("conf_cover", [str(conf_ak)])[0])
            conf_man = float(qs.get("conf_man", ["0.74"])[0])
            folder_map = {"packed/": PACKED_DIR, "audit/": AUDIT_DIR, "kit/": KIT_DIR, "calib/": CALIB_DIR, "multi/": SYNTH_DIR, "raw/": RAW_DIR}
            folder = next((v for k, v in folder_map.items() if name.startswith(k)), RAW_DIR)
            img = cv2.imread(os.path.join(folder, os.path.basename(name)))
            if img is None:
                self._send_json({"error": "Sample not found"}, 404)
                return
            self._send_json(run_static_detection(img, conf_fd, conf_plate, conf_ak, conf_cover, conf_man, os.path.basename(name)))
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}

        if self.path == "/api/qc/next_set":
            with QC_LOCK:
                reset_current_set_cycle()
                cnt = get_approved_sets_count()
            self._send_json({"armed": True, "approved_count": cnt, "next_set_code": f"SET-{cnt + 1:03d}"})
            return
        if self.path == "/api/qc/reset_sets":
            global LAST_RESET_TS
            with QC_LOCK:
                LAST_RESET_TS = time.time()
                reset_approved_sets_db()
                clear_all_records()
                reset_current_set_cycle()
            self._send_json({"reset": True, "approved_count": 0, "records_cleared": True})
            return
        if self.path == "/api/records/clear":
            clear_all_records()
            self._send_json({"cleared": True})
            return
        if self.path == "/api/reload_model":
            global MODEL_BUNDLE
            MODEL_BUNDLE = load_or_rebuild_cloud_model()
            self._send_json({"reloaded": True, "version": MODEL_BUNDLE.get("calibration_version")})
            return
        if self.path == "/api/record_manual":
            n = insert_recorded_items(body.get("detections", []), body.get("source", "manual"), body.get("kit_session", "SET-001"))
            self._send_json({"recorded": n})
            return

        raw_bytes = base64.b64decode(body["image_b64"])
        img = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            self._send_json({"error": "Invalid image"}, 400)
            return

        conf_fd = float(body.get("conf_fd", 0.76))
        conf_plate = float(body.get("conf_plate", max(0.60, conf_fd - 0.08)))
        conf_ak = float(body.get("conf_ak", 0.68))
        conf_cover = float(body.get("conf_cover", conf_ak))
        conf_man = float(body.get("conf_man", 0.74))
        auto_rec = bool(body.get("auto_record", True))
        kit_sess = str(body.get("kit_session", "SET-001"))

        if self.path == "/api/detect_boxes":
            orig_w = int(body.get("orig_w", img.shape[1]))
            orig_h = int(body.get("orig_h", img.shape[0]))
            self._send_json(run_webcam_boxes_only(img, orig_w, orig_h, conf_fd, conf_plate, conf_ak, conf_cover, conf_man, auto_rec, kit_sess))
        elif self.path == "/api/detect":
            self._send_json(run_static_detection(img, conf_fd, conf_plate, conf_ak, conf_cover, conf_man, body.get("source", "upload"), auto_rec, kit_sess))
        else:
            self.send_response(404)
            self.end_headers()


class ExclusiveThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = False

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def main():
    default_host = "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1"
    default_port = int(os.environ.get("PORT", "8098"))
    parser = argparse.ArgumentParser(description="WIKA v7 QC Set-Approval, Traffic-Light & Screenshot Server")
    parser.add_argument("--host", default=default_host)
    parser.add_argument("--port", type=int, default=default_port)
    args = parser.parse_args()

    server = ExclusiveThreadingHTTPServer((args.host, args.port), DetectorHandler)
    print("\n===================================================================")
    print(" WIKA QC Set-Approval, Traffic-Light & Auto-Screenshot Server (v7):")
    print(f"   http://{args.host}:{args.port}")
    print("===================================================================\n")
    server.serve_forever()


if __name__ == "__main__":
    main()
