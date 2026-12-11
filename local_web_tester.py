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
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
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

from ml_detector_core import (
    detect_objects_in_image,
    render_segmentation_overlay,
    load_locateanything_yolo,
    compute_iou,
    CLASS_NAMES,
    SHORT_LABELS,
)

MODEL_PATH = os.path.join(SCRIPT_DIR, "models", "wika_ml_detector.joblib")
PIXEL_NPZ_V8_4 = os.path.join(SCRIPT_DIR, "data", "ml_features", "pixel_seg_v8_4.npz")
PIXEL_NPZ_V8 = os.path.join(SCRIPT_DIR, "data", "ml_features", "pixel_seg_v8.npz")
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


LA_ENGINE_CACHE = None


def attach_locateanything_engine(bundle):
    global LA_ENGINE_CACHE
    if LA_ENGINE_CACHE is None:
        LA_ENGINE_CACHE = load_locateanything_yolo(os.path.join(SCRIPT_DIR, "models"))
        if LA_ENGINE_CACHE is not None:
            print(f"Attached LocateAnything YOLO11m-Seg v4 Hybrid Co-Calibrator ({LA_ENGINE_CACHE['device']}) from {LA_ENGINE_CACHE['weights_path']}")
    bundle["locateanything_engine"] = LA_ENGINE_CACHE
    return bundle


def load_or_rebuild_cloud_model():
    if os.path.exists(MODEL_PATH):
        try:
            bundle = joblib.load(MODEL_PATH)
            if bundle.get("feature_dim") == 416:
                mdl = bundle.get("fast_model", bundle["best_model"])
                _ = mdl.predict_proba(np.zeros((1, 416), dtype=np.float32))
                pix_mdl = bundle.get("pixel_seg_model")
                if pix_mdl is not None:
                    p_dim = int(getattr(pix_mdl, "n_features_in_", bundle.get("pixel_feature_dim", 42)))
                    _ = pix_mdl.predict_proba(np.zeros((1, p_dim), dtype=np.float32))
                ver = bundle.get("calibration_version") or bundle.get("version") or "v8.4-fine-seg-anti-paddle"
                print(f"Loaded WIKA 6-Class Hybrid Segmentation ML model ({ver}) from {MODEL_PATH}")
                return attach_locateanything_engine(bundle)
        except Exception as exc:
            print(f"[Cloud ABI Notice] Rebuilding 6-class model natively ({exc})...")

    npz_path = next((p for p in [FEATURES_NPZ_V6, FEATURES_NPZ_V5, FEATURES_NPZ_V4] if os.path.exists(p)), None)
    if not npz_path:
        raise RuntimeError("Model features .npz not found!")

    from sklearn.ensemble import HistGradientBoostingClassifier
    pix_mdl = None
    pix_dim = 42
    pix_npz = next((p for p in [PIXEL_NPZ_V8_4, PIXEL_NPZ_V8] if os.path.exists(p)), None)
    if pix_npz:
        parr = np.load(pix_npz)
        pix_dim = int(parr["X"].shape[1])
        pix_mdl = HistGradientBoostingClassifier(
            max_iter=120, learning_rate=0.09, max_depth=8, min_samples_leaf=14, l2_regularization=1.2, early_stopping=True, random_state=42
        )
        pix_mdl.fit(parr["X"], parr["y"])

    arr = np.load(npz_path)
    X, y = arr["X"], arr["y"]
    hgb = HistGradientBoostingClassifier(
        max_iter=180, learning_rate=0.09, max_depth=9, min_samples_leaf=8, l2_regularization=1.2, early_stopping=True, random_state=42
    )
    hgb.fit(X, y)
    bundle = {
        "pixel_seg_model": pix_mdl,
        "fast_model": hgb,
        "best_model": hgb,
        "classes": CLASS_NAMES,
        "short_labels": SHORT_LABELS,
        "feature_dim": int(X.shape[1]),
        "pixel_feature_dim": pix_dim,
        "calibration_version": "8.4-cloud-native-fine-seg",
    }
    try:
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        joblib.dump(bundle, MODEL_PATH)
    except Exception:
        pass
    return attach_locateanything_engine(bundle)


MODEL_BUNDLE = load_or_rebuild_cloud_model()
PREV_WEBCAM_DETS = []
LAST_AUTO_RECORD_BY_CLASS = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: 0.0}
LAST_RESET_TS = 0.0

# -------------------------------------------------------------------------
# v8 4-Stage Sequential 30-Second Guided Segmentation QC State Machine
#   Stage 1: Flow Detector -> Stage 2: Allen Key in Cover -> Stage 3: Manual -> Stage 4: Front Plate
# -------------------------------------------------------------------------
MAX_CHECK_SECONDS = 30.0

QC_STATE = {
    "stage": 1,  # 1=Flow Detector, 2=Allen Key in Cover, 3=WIKA Manual, 4=Front Plate, 5=Approved
    "current_set_approved": False,
    "last_approved_info": None,
    "empty_streak": 0,
    "timer_start_ts": 0.0,
    "last_checked_duration": 0.0,
    "timeout_notice_until": 0.0,
    "stage1_vis": None,
    "stage2_vis": None,
    "stage3_vis": None,
    "stage4_vis": None,
}


def reset_current_set_cycle(keep_timeout_notice=False):
    QC_STATE["stage"] = 1
    QC_STATE["current_set_approved"] = False
    QC_STATE["last_approved_info"] = None
    QC_STATE["empty_streak"] = 0
    QC_STATE["timer_start_ts"] = 0.0
    if not keep_timeout_notice:
        QC_STATE["timeout_notice_until"] = 0.0
    QC_STATE["stage1_vis"] = None
    QC_STATE["stage2_vis"] = None
    QC_STATE["stage3_vis"] = None
    QC_STATE["stage4_vis"] = None


def annotate_frame_v6(frame, detections):
    """Renders true pixel-level polygon segmentation masks instead of rectangular bounding boxes."""
    return render_segmentation_overlay(frame, detections, alpha=0.35)


def _tile_panel_with_title(vis_img, title_txt, tile_w=460, tile_h=300):
    canvas = np.full((tile_h, tile_w, 3), (14, 20, 32), dtype=np.uint8)
    h, w = vis_img.shape[:2]
    avail_h = tile_h - 34
    sc = min((tile_w - 8) / float(max(1, w)), (avail_h - 6) / float(max(1, h)))
    nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
    rsz = cv2.resize(vis_img, (nw, nh), interpolation=cv2.INTER_AREA)
    ox, oy = (tile_w - nw) // 2, 34 + (avail_h - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = rsz
    cv2.rectangle(canvas, (0, 0), (tile_w, 32), (24, 98, 48), -1)
    cv2.putText(canvas, title_txt, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 255, 240), 2, cv2.LINE_AA)
    cv2.rectangle(canvas, (0, 0), (tile_w - 1, tile_h - 1), (42, 165, 80), 2)
    return canvas


def stamp_approved_set_screenshot(vis_primary, set_code, ts_str, stage_panels=None, elapsed_sec=0.0):
    """Creates an official stamped 4-Stage Segmented QC Approved Set Screenshot."""
    if stage_panels and len(stage_panels) == 4 and all(p is not None for p in stage_panels):
        t1 = _tile_panel_with_title(stage_panels[0], "STAGE 1/4: Flow Detector Segmented")
        t2 = _tile_panel_with_title(stage_panels[1], "STAGE 2/4: Allen Key (In Cover) Segmented")
        t3 = _tile_panel_with_title(stage_panels[2], "STAGE 3/4: WIKA Manual Segmented")
        t4 = _tile_panel_with_title(stage_panels[3], "STAGE 4/4: Front Plate Segmented")
        body = np.vstack([np.hstack([t1, t2]), np.hstack([t3, t4])])
    else:
        max_w = 960
        if vis_primary.shape[1] > max_w:
            sc = max_w / float(vis_primary.shape[1])
            body = cv2.resize(vis_primary, (max_w, int(round(vis_primary.shape[0] * sc))), interpolation=cv2.INTER_AREA)
        else:
            body = vis_primary.copy()

    bw = body.shape[1]
    banner = np.full((58, bw, 3), (20, 118, 50), dtype=np.uint8)
    cv2.circle(banner, (28, 29), 13, (80, 250, 120), -1)
    dur_txt = f"{elapsed_sec:.1f}s / 30s" if elapsed_sec > 0 else "<30s"
    cv2.putText(
        banner,
        f"QC APPROVED {set_code} ({dur_txt}) | {ts_str} | 4/4 Segmented Masks Verified",
        (48, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.44, min(0.60, bw / 1420.0)),
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    framed = np.vstack([banner, body])
    cv2.rectangle(framed, (0, 0), (framed.shape[1] - 1, framed.shape[0] - 1), (50, 225, 95), 6)
    return framed


def get_active_webcam_stage():
    with QC_LOCK:
        now = time.time()
        if not QC_STATE["current_set_approved"] and QC_STATE["timer_start_ts"] > 0.0:
            if (now - QC_STATE["timer_start_ts"]) > MAX_CHECK_SECONDS:
                QC_STATE["timeout_notice_until"] = now + 3.5
                reset_current_set_cycle(keep_timeout_notice=True)
        stg = int(QC_STATE["stage"])
        return stg if stg in (1, 2, 3, 4) else None


def evaluate_qc_set_status(img_bgr, detections_scaled, raw_img_dets, source_mode="live_camera"):
    """
    4-Stage Sequential 30-Second Employee Segmentation QC Engine:
      Stage 1: Flow Detector -> Stage 2: Allen Key in Cover -> Stage 3: WIKA Manual -> Stage 4: Front Plate!
      Must finish within 30.0 seconds once Stage 1 is approved; auto-resets to Stage 1 if 30s expires.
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

        # Auto-advance to next set on live camera once employee removes the approved unit (5 empty frames)
        if source_mode == "live_camera":
            if len(raw_img_dets) == 0:
                QC_STATE["empty_streak"] += 1
                if QC_STATE["current_set_approved"] and QC_STATE["empty_streak"] >= 5:
                    reset_current_set_cycle()
                    next_num = approved_so_far + 1
                    active_set_code = f"SET-{next_num:03d}"
            else:
                QC_STATE["empty_streak"] = 0

        # Enforce strict 30.0-second max inspection timer once Stage 1 has started the timer!
        timed_out_now = False
        if not QC_STATE["current_set_approved"] and QC_STATE["timer_start_ts"] > 0.0:
            if (now - QC_STATE["timer_start_ts"]) > MAX_CHECK_SECONDS:
                QC_STATE["timeout_notice_until"] = now + 3.5
                reset_current_set_cycle(keep_timeout_notice=True)
                timed_out_now = True

        # Single-shot complete table photo convenience (when testing a static photo containing all 4 items at once):
        if (
            source_mode != "live_camera"
            and not QC_STATE["current_set_approved"]
            and QC_STATE["stage"] == 1
            and has_fd_now
            and has_allen_cov_now
            and has_manual_now
            and has_plate_now
            and not saw_no_plate_now
        ):
            QC_STATE["timer_start_ts"] = now - 0.8
            QC_STATE["stage1_vis"] = annotate_frame_v6(img_bgr, [d for d in raw_img_dets if d["class_id"] == 0])
            QC_STATE["stage2_vis"] = annotate_frame_v6(img_bgr, [d for d in raw_img_dets if d["class_id"] == 1])
            QC_STATE["stage3_vis"] = annotate_frame_v6(img_bgr, [d for d in raw_img_dets if d["class_id"] == 4])
            QC_STATE["stage"] = 4

        defect_alert = False
        newly_approved = False
        approved_payload = None

        if not QC_STATE["current_set_approved"]:
            stg = int(QC_STATE["stage"])

            # STAGE 1: Segment & Approve Flow Detector -> Start 30s Timer -> Go to Stage 2!
            if stg == 1:
                if has_fd_now:
                    QC_STATE["timer_start_ts"] = now
                    QC_STATE["timeout_notice_until"] = 0.0
                    QC_STATE["stage1_vis"] = annotate_frame_v6(img_bgr, [d for d in raw_img_dets if d["class_id"] == 0])
                    QC_STATE["stage"] = 2
                    stg = 2

            # STAGE 2: Segment & Verify Allen Key IS Inside Cover (Reject Empty Cover or Bare Allen Key!) -> Go to Stage 3!
            elif stg == 2:
                if has_allen_cov_now:
                    QC_STATE["stage2_vis"] = annotate_frame_v6(img_bgr, [d for d in raw_img_dets if d["class_id"] == 1])
                    QC_STATE["stage"] = 3
                    stg = 3
                elif saw_only_cover_now or saw_bare_allen_now:
                    defect_alert = True

            # STAGE 3: Segment & Verify WIKA Manual -> Go to Stage 4!
            elif stg == 3:
                if has_manual_now:
                    QC_STATE["stage3_vis"] = annotate_frame_v6(img_bgr, [d for d in raw_img_dets if d["class_id"] == 4])
                    QC_STATE["stage"] = 4
                    stg = 4

            # STAGE 4: Segment & Verify Front Plate -> GREEN LIGHT + 4-Stage Screenshot + Count +1!
            if stg == 4 and (source_mode != "live_camera" or has_plate_now or saw_no_plate_now):
                if has_plate_now and not saw_no_plate_now:
                    QC_STATE["stage4_vis"] = annotate_frame_v6(img_bgr, [d for d in raw_img_dets if d["class_id"] in (0, 5)])
                    elapsed_sec = round(max(0.5, min(MAX_CHECK_SECONDS, now - (QC_STATE["timer_start_ts"] or now))), 1)
                    QC_STATE["last_checked_duration"] = elapsed_sec

                    new_idx = approved_so_far + 1
                    active_set_code = f"SET-{new_idx:03d}"
                    ts_human = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    ts_file = datetime.now().strftime("%Y%m%d_%H%M%S")
                    fname = f"{active_set_code}_{ts_file}.jpg"

                    panels = [QC_STATE["stage1_vis"], QC_STATE["stage2_vis"], QC_STATE["stage3_vis"], QC_STATE["stage4_vis"]]
                    vis_now = QC_STATE["stage4_vis"]
                    stamped = stamp_approved_set_screenshot(vis_now, active_set_code, ts_human, stage_panels=panels, elapsed_sec=elapsed_sec)

                    fpath = os.path.join(APPROVED_DIR, fname)
                    cv2.imwrite(fpath, stamped, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                    _, s_buf = cv2.imencode(".jpg", stamped, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                    s_b64 = base64.b64encode(s_buf.tobytes()).decode("ascii")

                    items_str = f"4-Stage Segmentation Approved in {elapsed_sec}s/30s (1.FD -> 2.Allen+Cover -> 3.Manual -> 4.Front Plate)"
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
                        "checked_in_sec": elapsed_sec,
                    }
                    if source_mode == "live_camera":
                        QC_STATE["current_set_approved"] = True
                        QC_STATE["stage"] = 5
                        QC_STATE["last_approved_info"] = approved_payload
                    else:
                        reset_current_set_cycle()
                elif saw_no_plate_now:
                    defect_alert = True

        stg_now = 5 if (newly_approved or QC_STATE["current_set_approved"]) else int(QC_STATE["stage"])
        if stg_now == 5:
            light = "GREEN"
            dur = QC_STATE["last_checked_duration"] or (approved_payload["checked_in_sec"] if approved_payload else 1.0)
            elapsed_out = dur
            rem_out = round(max(0.0, MAX_CHECK_SECONDS - dur), 1)
            timer_active = False
            checks_out = {"flow_detector": True, "allen_with_cover": True, "manual": True, "front_plate": True}
            missing_out = []
            status_msg = f"✓ {active_set_code} APPROVED IN {dur:.1f}s / 30s! 4-Stage Segmented Screenshot Saved (Count = {approved_so_far})"
        else:
            light = "RED"
            timer_active = QC_STATE["timer_start_ts"] > 0.0
            elapsed_out = round(now - QC_STATE["timer_start_ts"], 1) if timer_active else 0.0
            rem_out = round(max(0.0, MAX_CHECK_SECONDS - elapsed_out), 1) if timer_active else MAX_CHECK_SECONDS
            checks_out = {
                "flow_detector": stg_now > 1,
                "allen_with_cover": stg_now > 2,
                "manual": stg_now > 3,
                "front_plate": False,
            }
            if stg_now == 1:
                missing_out = ["Stage 1/4: Show Flow Detector"]
                if timed_out_now or now < QC_STATE["timeout_notice_until"]:
                    defect_alert = True
                    status_msg = "⏱ 30s TIME LIMIT EXCEEDED! RESTARTING SET — STAGE 1/4: SHOW FLOW DETECTOR"
                else:
                    status_msg = f"STAGE 1/4 — SHOW FLOW DETECTOR TO START 30s CHECK ({active_set_code})"
            elif stg_now == 2:
                if saw_only_cover_now:
                    defect_alert = True
                    missing_out = ["DEFECT: Empty Cover (No Allen Key Inside!)"]
                    status_msg = f"🚨 STAGE 2/4 DEFECT — EMPTY COVER DETECTED! INSERT ALLEN KEY ({rem_out:.1f}s left)"
                elif saw_bare_allen_now:
                    defect_alert = True
                    missing_out = ["DEFECT: Bare Allen Key Without Cover!"]
                    status_msg = f"🚨 STAGE 2/4 DEFECT — BARE ALLEN KEY! PUT INSIDE COVER ({rem_out:.1f}s left)"
                else:
                    missing_out = ["Stage 2/4: Show Allen Key (In Cover)"]
                    status_msg = f"✓ FLOW DETECTOR APPROVED — STAGE 2/4: NOW SHOW ALLEN KEY IN COVER ({rem_out:.1f}s left)"
            elif stg_now == 3:
                missing_out = ["Stage 3/4: Show WIKA Manual"]
                status_msg = f"✓ ALLEN KEY IN COVER APPROVED — STAGE 3/4: NOW SHOW WIKA MANUAL ({rem_out:.1f}s left)"
            else:
                if saw_no_plate_now:
                    defect_alert = True
                    missing_out = ["DEFECT: Front Plate MISSING on Flow Detector!"]
                    status_msg = f"🚨 STAGE 4/4 DEFECT — FRONT PLATE MISSING! DO NOT PACK! ({rem_out:.1f}s left)"
                else:
                    missing_out = ["Stage 4/4: Show Front Plate"]
                    status_msg = f"✓ MANUAL APPROVED — STAGE 4/4: NOW SHOW FRONT PLATE FOR GREEN LIGHT! ({rem_out:.1f}s left)"

        return {
            "light": light,
            "step": stg_now,
            "defect_alert": defect_alert,
            "saw_no_plate": saw_no_plate_now,
            "timer_active": timer_active,
            "elapsed_sec": elapsed_out,
            "remaining_sec": rem_out,
            "max_sec": MAX_CHECK_SECONDS,
            "active_set_code": active_set_code,
            "approved_count": approved_so_far,
            "checks": checks_out,
            "missing_parts": missing_out,
            "status_message": status_msg,
            "newly_approved": newly_approved,
            "approved_set": approved_payload,
        }


HTML_PAGE = """<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>WIKA Smart Vision QC Studio — 4-Stage 30s Segmentation Inspector</title>
<style>
  :root {
    --bg-main: #070b14;
    --bg-elev: #0e1525;
    --bg-card: rgba(17, 25, 42, 0.88);
    --bg-sub: #090e1a;
    --bg-hover: #17223a;
    --border: rgba(148, 163, 184, 0.16);
    --border-strong: rgba(148, 163, 184, 0.28);
    --text: #f8fafc;
    --text-sec: #cbd5e1;
    --muted: #8b9bb4;
    --wika-blue: #00549f;
    --wika-blue-bright: #2581dc;
    --wika-orange: #f58220;
    --green: #10b981;
    --teal: #14b8a6;
    --amber: #f59e0b;
    --rose: #f43f5e;
    --purple: #a855f7;
    --cyan: #38bdf8;
    --red: #ef4444;
    --shadow-lg: 0 18px 40px -14px rgba(0, 0, 0, 0.65);
    --radius-lg: 16px;
    --radius-md: 12px;
    --radius-sm: 8px;
  }

  html[data-theme="light"] {
    --bg-main: #eef2f7;
    --bg-elev: #ffffff;
    --bg-card: rgba(255, 255, 255, 0.96);
    --bg-sub: #f4f7fb;
    --bg-hover: #e8eef7;
    --border: rgba(15, 23, 42, 0.11);
    --border-strong: rgba(15, 23, 42, 0.22);
    --text: #0f172a;
    --text-sec: #334155;
    --muted: #64748b;
    --shadow-lg: 0 14px 32px -12px rgba(15, 23, 42, 0.12);
  }

  * { box-sizing: border-box; }
  body {
    margin: 0;
    background:
      radial-gradient(circle at 12% 0%, rgba(0, 84, 159, 0.20), transparent 38%),
      radial-gradient(circle at 88% 4%, rgba(16, 185, 129, 0.10), transparent 34%),
      var(--bg-main);
    color: var(--text);
    font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
    min-height: 100vh;
    line-height: 1.45;
  }

  .navbar {
    position: sticky;
    top: 0;
    z-index: 40;
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    background: rgba(7, 11, 20, 0.80);
    border-bottom: 1px solid var(--border);
  }
  html[data-theme="light"] .navbar { background: rgba(255, 255, 255, 0.88); }
  .navbar-inner {
    max-width: 1520px;
    margin: 0 auto;
    padding: 12px 22px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
  }
  .brand { display: flex; align-items: center; gap: 14px; }
  .wika-logo {
    background: linear-gradient(135deg, #00549f 0%, #003b73 100%);
    color: #fff;
    font-weight: 900;
    letter-spacing: 0.12em;
    font-size: 1.05rem;
    padding: 8px 13px;
    border-radius: 8px;
    border-bottom: 3px solid var(--wika-orange);
    box-shadow: 0 4px 14px rgba(0, 84, 159, 0.45);
    user-select: none;
  }
  .brand-title h1 {
    margin: 0;
    font-size: 1.16rem;
    font-weight: 800;
    letter-spacing: -0.015em;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .ver-tag {
    font-size: 0.68rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    padding: 2px 8px;
    border-radius: 999px;
    background: rgba(56, 189, 248, 0.16);
    color: #38bdf8;
    border: 1px solid rgba(56, 189, 248, 0.35);
  }
  .brand-sub { font-size: 0.77rem; color: var(--muted); margin-top: 1px; }

  .nav-actions { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .status-chip {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 6px 12px;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 700;
    border: 1px solid rgba(16, 185, 129, 0.4);
    background: rgba(16, 185, 129, 0.11);
    color: #34d399;
  }
  html[data-theme="light"] .status-chip { color: #047857; }
  .status-dot { width: 8px; height: 8px; border-radius: 50%; background: #10b981; box-shadow: 0 0 8px #10b981; }
  .theme-btn {
    width: 34px;
    height: 34px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--bg-sub);
    color: var(--text);
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    padding: 0;
    margin: 0;
    font-size: 0.95rem;
    transition: 0.18s;
  }
  .theme-btn:hover { border-color: var(--wika-blue-bright); transform: translateY(-1px); }

  .workspace {
    max-width: 1520px;
    margin: 0 auto;
    padding: 18px 22px 32px;
    display: grid;
    grid-template-columns: 350px 1fr;
    gap: 20px;
    align-items: start;
  }
  @media (max-width: 1080px) { .workspace { grid-template-columns: 1fr; } }

  .panel {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    box-shadow: var(--shadow-lg);
    backdrop-filter: blur(12px);
  }
  .panel-pad { padding: 18px; }
  .section-label {
    font-size: 0.70rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: var(--muted);
    margin: 0 0 10px;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }

  .rail { display: flex; flex-direction: column; gap: 16px; position: sticky; top: 76px; }
  @media (max-width: 1080px) { .rail { position: static; } }

  .ctrl-select {
    width: 100%;
    padding: 9px 12px;
    border-radius: var(--radius-sm);
    background: var(--bg-sub);
    color: var(--text);
    border: 1px solid var(--border);
    font-size: 0.82rem;
    font-weight: 600;
    margin-bottom: 10px;
    outline: none;
  }
  .ctrl-select:focus { border-color: var(--wika-blue-bright); }

  .btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 8px;
    width: 100%;
    padding: 11px 14px;
    border-radius: 10px;
    border: 1px solid transparent;
    font-size: 0.88rem;
    font-weight: 700;
    cursor: pointer;
    transition: all 0.18s ease;
    color: #fff;
    margin-bottom: 9px;
  }
  .btn:active { transform: scale(0.99); }
  .btn-camera {
    background: linear-gradient(135deg, #00549f 0%, #2563eb 100%);
    box-shadow: 0 6px 18px rgba(37, 99, 235, 0.35);
  }
  .btn-camera:hover { filter: brightness(1.08); transform: translateY(-1px); }
  .btn-camera.cam-active {
    background: linear-gradient(135deg, #dc2626 0%, #b91c1c 100%);
    box-shadow: 0 6px 18px rgba(239, 68, 68, 0.38);
  }
  .live-dot { width: 9px; height: 9px; border-radius: 50%; background: #fff; }
  .btn-camera.cam-active .live-dot { background: #fecaca; animation: pulseDot 1.1s infinite; }
  @keyframes pulseDot {
    0%, 100% { transform: scale(1); opacity: 1; }
    50% { transform: scale(1.45); opacity: 0.55; }
  }
  .btn-arm {
    background: linear-gradient(135deg, #059669 0%, #10b981 100%);
    box-shadow: 0 6px 16px rgba(16, 185, 129, 0.25);
  }
  .btn-arm:hover { filter: brightness(1.07); transform: translateY(-1px); }
  .btn-ghost {
    background: var(--bg-sub);
    color: var(--text-sec);
    border: 1px solid var(--border);
    font-size: 0.81rem;
    padding: 9px 12px;
    margin-bottom: 0;
  }
  .btn-ghost:hover { background: var(--bg-hover); color: var(--text); border-color: var(--border-strong); }
  .btn-danger {
    background: rgba(239, 68, 68, 0.12);
    color: #f87171;
    border: 1px solid rgba(239, 68, 68, 0.32);
    font-size: 0.81rem;
    padding: 9px 12px;
    margin-bottom: 0;
  }
  html[data-theme="light"] .btn-danger { color: #dc2626; }
  .btn-danger:hover { background: #dc2626; color: #fff; border-color: #dc2626; }

  .upload-zone {
    border: 1.5px dashed var(--border-strong);
    border-radius: var(--radius-md);
    padding: 13px 12px;
    text-align: center;
    cursor: pointer;
    background: var(--bg-sub);
    transition: 0.2s;
    margin-top: 2px;
  }
  .upload-zone:hover, .upload-zone.drag { border-color: var(--cyan); background: rgba(56, 189, 248, 0.08); }
  .upload-zone .uz-title { font-size: 0.83rem; font-weight: 700; color: var(--text); }
  .upload-zone .uz-sub { font-size: 0.73rem; color: var(--muted); margin-top: 2px; }

  .telemetry-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 9px; }
  .stat-tile {
    background: var(--bg-sub);
    border: 1px solid var(--border);
    border-radius: 11px;
    padding: 10px 11px;
    position: relative;
    overflow: hidden;
  }
  .stat-tile::before {
    content: "";
    position: absolute;
    left: 0; top: 0; bottom: 0;
    width: 4px;
    background: var(--accent, var(--green));
  }
  .stat-tile.pl  { --accent: var(--teal); }
  .stat-tile.akc { --accent: var(--amber); }
  .stat-tile.mn  { --accent: var(--cyan); }
  .stat-tile.akb { --accent: var(--rose); }
  .stat-tile.oc  { --accent: var(--purple); }
  .stat-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 0.69rem;
    font-weight: 700;
    color: var(--muted);
    text-transform: uppercase;
  }
  .stat-tag { font-size: 0.62rem; padding: 1px 5px; border-radius: 4px; background: rgba(16, 185, 129, 0.13); color: #34d399; }
  html[data-theme="light"] .stat-tag { color: #047857; }
  .stat-tag.warn { background: rgba(244, 63, 94, 0.15); color: #fb7185; }
  html[data-theme="light"] .stat-tag.warn { color: #be123c; }
  .stat-num { font-size: 1.45rem; font-weight: 800; font-variant-numeric: tabular-nums; margin-top: 3px; color: var(--text); }
  .stat-name { font-size: 0.75rem; font-weight: 600; color: var(--text-sec); margin-top: 1px; }

  details.calib-drawer {
    background: var(--bg-sub);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    padding: 10px 12px;
    margin-bottom: 10px;
  }
  details.calib-drawer summary {
    cursor: pointer;
    font-size: 0.78rem;
    font-weight: 700;
    color: var(--text-sec);
    list-style: none;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }
  details.calib-drawer summary::-webkit-details-marker { display: none; }
  .calib-body { margin-top: 10px; padding-top: 10px; border-top: 1px solid var(--border); }
  .slider-row { margin-bottom: 9px; }
  .slider-hdr { display: flex; justify-content: space-between; font-size: 0.76rem; color: var(--muted); font-weight: 600; margin-bottom: 4px; }
  .slider-val { color: var(--cyan); font-weight: 800; font-variant-numeric: tabular-nums; }
  input[type=range] {
    -webkit-appearance: none;
    appearance: none;
    width: 100%;
    height: 6px;
    border-radius: 999px;
    background: rgba(148, 163, 184, 0.24);
    outline: none;
  }
  input[type=range]::-webkit-slider-thumb {
    -webkit-appearance: none;
    width: 16px;
    height: 16px;
    border-radius: 50%;
    background: var(--wika-blue-bright);
    border: 2px solid #fff;
    cursor: pointer;
  }

  .main-col { display: flex; flex-direction: column; gap: 18px; }
  .qc-hero {
    padding: 18px 20px;
    border-radius: var(--radius-lg);
    background: linear-gradient(135deg, rgba(239, 68, 68, 0.12) 0%, var(--bg-card) 62%);
    border: 1.5px solid rgba(239, 68, 68, 0.48);
    transition: all 0.25s ease;
  }
  .qc-hero.green {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.18) 0%, var(--bg-card) 65%);
    border-color: #10b981;
    box-shadow: 0 0 34px rgba(16, 185, 129, 0.18);
  }
  .qc-hero.defect {
    background: linear-gradient(135deg, rgba(239, 68, 68, 0.24) 0%, var(--bg-card) 68%);
    border-color: #ef4444;
    box-shadow: 0 0 32px rgba(239, 68, 68, 0.24);
  }
  .hero-top {
    display: grid;
    grid-template-columns: auto 1fr auto auto;
    align-items: center;
    gap: 18px;
  }
  @media (max-width: 860px) { .hero-top { grid-template-columns: 1fr; } }

  .signal-pod {
    display: flex;
    align-items: center;
    gap: 10px;
    background: #060911;
    padding: 9px 14px;
    border-radius: 999px;
    border: 1px solid rgba(148, 163, 184, 0.25);
  }
  .lamp { width: 32px; height: 32px; border-radius: 50%; background: #1e2636; transition: all 0.2s ease; }
  .lamp.red.on { background: radial-gradient(circle at 35% 35%, #fca5a5, #ef4444 55%, #991b1b); box-shadow: 0 0 24px #ef4444; }
  .lamp.green.on { background: radial-gradient(circle at 35% 35%, #bbf7d0, #10b981 55%, #065f46); box-shadow: 0 0 26px #10b981; }

  .hero-status-tag {
    display: inline-flex;
    align-items: center;
    font-size: 0.70rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    padding: 3px 9px;
    border-radius: 999px;
    background: rgba(245, 158, 11, 0.16);
    color: #fbbf24;
    margin-bottom: 5px;
  }
  html[data-theme="light"] .hero-status-tag { color: #b45309; }
  .qc-hero.green .hero-status-tag { background: rgba(16, 185, 129, 0.18); color: #34d399; }
  html[data-theme="light"] .qc-hero.green .hero-status-tag { color: #047857; }
  .qc-hero.defect .hero-status-tag { background: rgba(239, 68, 68, 0.20); color: #fca5a5; }
  html[data-theme="light"] .qc-hero.defect .hero-status-tag { color: #b91c1c; }

  #qcHeadline { font-size: 1.06rem; font-weight: 800; letter-spacing: -0.01em; color: var(--text); }
  .hero-meta-row { display: flex; align-items: center; gap: 12px; margin-top: 8px; }
  .timer-track { flex: 1; height: 7px; background: var(--bg-sub); border-radius: 999px; overflow: hidden; border: 1px solid var(--border); }
  .timer-fill { height: 100%; width: 100%; background: linear-gradient(90deg, #10b981, #38bdf8); transition: width 0.16s linear; }

  .radial-timer { position: relative; width: 72px; height: 72px; display: flex; align-items: center; justify-content: center; flex-shrink: 0; }
  .radial-timer svg { width: 72px; height: 72px; transform: rotate(-90deg); }
  .radial-bg { fill: none; stroke: rgba(148, 163, 184, 0.16); stroke-width: 6; }
  .radial-fg {
    fill: none;
    stroke: #38bdf8;
    stroke-width: 6;
    stroke-linecap: round;
    stroke-dasharray: 188.5;
    stroke-dashoffset: 0;
    transition: stroke-dashoffset 0.18s linear, stroke 0.2s;
  }
  .radial-label { position: absolute; text-align: center; line-height: 1.05; }
  .radial-sec { font-size: 0.92rem; font-weight: 900; font-variant-numeric: tabular-nums; color: var(--text); }
  .radial-cap { font-size: 0.58rem; font-weight: 700; text-transform: uppercase; color: var(--muted); }

  .approved-counter {
    background: var(--bg-sub);
    border: 1px solid rgba(16, 185, 129, 0.35);
    border-radius: 14px;
    padding: 10px 20px;
    text-align: center;
    min-width: 138px;
  }
  .approved-counter .big { font-size: 2.15rem; font-weight: 900; font-variant-numeric: tabular-nums; color: #10b981; line-height: 1; }
  .approved-counter .sub { font-size: 0.68rem; font-weight: 800; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); margin-top: 4px; }

  .stepper-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-top: 15px; }
  @media (max-width: 780px) { .stepper-grid { grid-template-columns: repeat(2, 1fr); } }
  .step-card {
    background: var(--bg-sub);
    border: 1.5px solid var(--border);
    border-radius: 12px;
    padding: 10px 12px;
    display: flex;
    align-items: center;
    gap: 10px;
    transition: all 0.2s ease;
    opacity: 0.68;
  }
  .step-badge {
    width: 30px;
    height: 30px;
    border-radius: 8px;
    background: rgba(148, 163, 184, 0.14);
    color: var(--muted);
    font-weight: 900;
    font-size: 0.80rem;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
  }
  .step-info { min-width: 0; }
  .step-title { font-size: 0.80rem; font-weight: 800; color: var(--text); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .step-state { font-size: 0.69rem; font-weight: 700; color: var(--muted); }
  .step-card.ask { opacity: 1; border-color: #f59e0b; background: rgba(245, 158, 11, 0.11); box-shadow: 0 0 18px rgba(245, 158, 11, 0.18); }
  .step-card.ask .step-badge { background: #f59e0b; color: #090d16; }
  .step-card.ask .step-state { color: #fbbf24; }
  html[data-theme="light"] .step-card.ask .step-state { color: #b45309; }
  .step-card.ok { opacity: 1; border-color: rgba(16, 185, 129, 0.55); background: rgba(16, 185, 129, 0.11); }
  .step-card.ok .step-badge { background: #10b981; color: #052e16; }
  .step-card.ok .step-state { color: #34d399; }
  html[data-theme="light"] .step-card.ok .step-state { color: #047857; }
  .step-card.defect { opacity: 1; border-color: #ef4444; background: rgba(239, 68, 68, 0.16); box-shadow: 0 0 18px rgba(239, 68, 68, 0.25); }
  .step-card.defect .step-badge { background: #ef4444; color: #fff; }
  .step-card.defect .step-state { color: #fca5a5; }
  html[data-theme="light"] .step-card.defect .step-state { color: #b91c1c; }

  .viewport-card { padding: 14px; }
  .viewport-bar { display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 10px; flex-wrap: wrap; }
  .legend-strip { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .leg-item { display: inline-flex; align-items: center; gap: 5px; font-size: 0.72rem; font-weight: 700; color: var(--text-sec); }
  .leg-swatch { width: 10px; height: 10px; border-radius: 3px; }
  .perf-pill {
    font-size: 0.74rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    padding: 4px 10px;
    border-radius: 999px;
    background: var(--bg-sub);
    border: 1px solid var(--border);
    color: var(--muted);
  }
  .viewer {
    position: relative;
    background:
      linear-gradient(rgba(148, 163, 184, 0.04) 1px, transparent 1px),
      linear-gradient(90deg, rgba(148, 163, 184, 0.04) 1px, transparent 1px),
      #050811;
    background-size: 28px 28px;
    border-radius: 13px;
    min-height: 450px;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    border: 2px solid rgba(239, 68, 68, 0.55);
    transition: border-color 0.22s, box-shadow 0.22s;
  }
  .viewer.green { border-color: #10b981; box-shadow: 0 0 32px rgba(16, 185, 129, 0.25); }
  .reticle { position: absolute; width: 22px; height: 22px; border-color: rgba(56, 189, 248, 0.45); border-style: solid; pointer-events: none; z-index: 4; }
  .reticle.tl { top: 12px; left: 12px; border-width: 2px 0 0 2px; border-top-left-radius: 4px; }
  .reticle.tr { top: 12px; right: 12px; border-width: 2px 2px 0 0; border-top-right-radius: 4px; }
  .reticle.bl { bottom: 12px; left: 12px; border-width: 0 0 2px 2px; border-bottom-left-radius: 4px; }
  .reticle.br { bottom: 12px; right: 12px; border-width: 0 2px 2px 0; border-bottom-right-radius: 4px; }

  .empty-stage { max-width: 460px; padding: 32px 24px; text-align: center; }
  .empty-icon {
    width: 58px;
    height: 58px;
    margin: 0 auto 14px;
    border-radius: 16px;
    background: rgba(0, 84, 159, 0.18);
    border: 1px solid rgba(37, 129, 220, 0.35);
    display: flex;
    align-items: center;
    justify-content: center;
    color: #38bdf8;
    font-size: 1.55rem;
  }
  .empty-stage h3 { margin: 0 0 6px; font-size: 1.02rem; color: #f8fafc; }
  .empty-stage p { margin: 0; font-size: 0.82rem; color: #94a3b8; }

  .stage { position: relative; display: inline-block; max-width: 100%; }
  #webcamVideo, #resultImg { max-width: 100%; max-height: 540px; display: none; border-radius: 8px; }
  #overlayCanvas { position: absolute; top: 0; left: 0; width: 100%; height: 100%; pointer-events: none; display: none; }

  .tabs-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 14px 18px;
    border-bottom: 1px solid var(--border);
    flex-wrap: wrap;
  }
  .tab-group { display: inline-flex; background: var(--bg-sub); padding: 4px; border-radius: 10px; border: 1px solid var(--border); gap: 4px; }
  .tab-btn {
    padding: 6px 13px;
    border-radius: 7px;
    border: none;
    background: transparent;
    color: var(--muted);
    font-size: 0.79rem;
    font-weight: 700;
    cursor: pointer;
    width: auto;
    margin: 0;
  }
  .tab-btn.active { background: var(--wika-blue); color: #fff; }
  .tab-pane { padding: 16px 18px; }
  .tab-pane.hidden { display: none; }

  .shots-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: 14px; }
  .shot-card {
    background: var(--bg-sub);
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
    transition: transform 0.18s, border-color 0.18s;
    cursor: pointer;
  }
  .shot-card:hover { transform: translateY(-3px); border-color: #10b981; }
  .shot-thumb-wrap { position: relative; overflow: hidden; background: #050811; }
  .shot-card img { width: 100%; height: 145px; object-fit: cover; display: block; transition: transform 0.25s; }
  .shot-card:hover img { transform: scale(1.03); }
  .shot-pill {
    position: absolute;
    top: 8px;
    left: 8px;
    padding: 3px 8px;
    border-radius: 999px;
    font-size: 0.68rem;
    font-weight: 800;
    background: rgba(6, 95, 70, 0.92);
    color: #6ee7b7;
    border: 1px solid rgba(52, 211, 153, 0.4);
  }
  .shot-meta { padding: 9px 12px; font-size: 0.76rem; display: flex; justify-content: space-between; align-items: center; color: var(--muted); }

  .table-wrap { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 0.81rem; }
  th, td { text-align: left; padding: 9px 11px; border-bottom: 1px solid var(--border); }
  th { font-size: 0.71rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); font-weight: 800; background: var(--bg-sub); }
  tbody tr:hover { background: var(--bg-hover); }
  .conf-badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.73rem; font-weight: 700; background: rgba(56, 189, 248, 0.13); color: #38bdf8; }
  html[data-theme="light"] .conf-badge { color: #0369a1; }

  .lightbox {
    position: fixed;
    inset: 0;
    z-index: 90;
    background: rgba(3, 7, 18, 0.86);
    backdrop-filter: blur(8px);
    display: none;
    align-items: center;
    justify-content: center;
    padding: 24px;
  }
  .lightbox.open { display: flex; }
  .lightbox-box {
    max-width: 1080px;
    width: 100%;
    background: var(--bg-elev);
    border: 1px solid var(--border-strong);
    border-radius: 16px;
    overflow: hidden;
    box-shadow: 0 25px 60px rgba(0,0,0,0.75);
  }
  .lightbox-hdr { padding: 12px 18px; display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid var(--border); }
  .lightbox-body { background: #050811; text-align: center; padding: 12px; }
  .lightbox-body img { max-width: 100%; max-height: 78vh; border-radius: 8px; }
  .nav-link {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 6px 12px;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 700;
    text-decoration: none;
    color: var(--text-sec);
    background: var(--bg-sub);
    border: 1px solid var(--border);
  }
</style>
</head>
<body>

<header class="navbar">
  <div class="navbar-inner">
    <div class="brand">
      <div class="wika-logo">WIKA</div>
      <div class="brand-title">
        <h1>Smart Vision QC Studio <span class="ver-tag">v8.1 Pixel-Mask AI</span></h1>
        <div class="brand-sub">FSFD Flow Detector 4-Stage Sequential Packaging Inspection &bull; 30.0s Cycle Standard</div>
      </div>
    </div>
    <div class="nav-actions">
      <span class="status-chip"><span class="status-dot"></span><span>v8.1 Segmentation Engine Online</span></span>
      <button class="theme-btn" onclick="toggleTheme()" title="Switch Dark / Light Factory Theme">&#9788;</button>
    </div>
  </div>
</header>

<main class="workspace">
  <aside class="rail">
    <div class="panel panel-pad">
      <div class="section-label">
        <span>Station Camera &amp; Controls</span>
        <span id="timerBadge" style="color:var(--cyan)">30.0s Max</span>
      </div>

      <select id="camFacing" class="ctrl-select" onchange="if(camActive){toggleWebcam().then(()=>toggleWebcam());}">
        <option value="environment">Rear / Tablet Inspection Cam</option>
        <option value="user">Front / Workstation Webcam</option>
      </select>

      <button id="camBtn" class="btn btn-camera" onclick="toggleWebcam()">
        <span class="live-dot"></span>
        <span id="camBtnLabel">Start Live QC Camera</span>
      </button>

      <button class="btn btn-arm" onclick="armNextSet()">
        <span>&#10230; Arm / Inspect Next Set</span>
      </button>

      <div class="upload-zone" id="dropzone" onclick="document.getElementById('fileInput').click()">
        <div class="uz-title">&#8682; Drop or Upload Full-Set Photo</div>
        <div class="uz-sub">Runs 6-class polygon mask audit &amp; saves proof</div>
        <input type="file" id="fileInput" accept="image/*" style="display:none">
      </div>
    </div>

    <div class="panel panel-pad">
      <div class="section-label">
        <span>Session Part Telemetry</span>
        <span>6 Classes</span>
      </div>
      <div class="telemetry-grid">
        <div class="stat-tile">
          <div class="stat-top"><span>Stage 1</span><span class="stat-tag">PASS</span></div>
          <div class="stat-num" id="fdCount">0</div>
          <div class="stat-name">Flow Detector</div>
        </div>
        <div class="stat-tile pl">
          <div class="stat-top"><span>Stage 4</span><span class="stat-tag">PASS</span></div>
          <div class="stat-num" id="plateCount">0</div>
          <div class="stat-name">Front Plate</div>
        </div>
        <div class="stat-tile akc">
          <div class="stat-top"><span>Stage 2</span><span class="stat-tag">PASS</span></div>
          <div class="stat-num" id="akCovCount">0</div>
          <div class="stat-name">Allen (In Cover)</div>
        </div>
        <div class="stat-tile mn">
          <div class="stat-top"><span>Stage 3</span><span class="stat-tag">PASS</span></div>
          <div class="stat-num" id="mnCount">0</div>
          <div class="stat-name">WIKA Manual</div>
        </div>
        <div class="stat-tile akb">
          <div class="stat-top"><span>Defect</span><span class="stat-tag warn">ALERT</span></div>
          <div class="stat-num" id="akBareCount">0</div>
          <div class="stat-name">Bare Allen Key</div>
        </div>
        <div class="stat-tile oc">
          <div class="stat-top"><span>Defect</span><span class="stat-tag warn">ALERT</span></div>
          <div class="stat-num" id="onlyCovCount">0</div>
          <div class="stat-name">Empty Cover</div>
        </div>
      </div>
    </div>

    <div class="panel panel-pad">
      <details class="calib-drawer">
        <summary>
          <span>&#128247; Benchmark Sample Gallery</span>
          <span style="font-size:0.71rem;color:var(--muted)">Test &▾;</span>
        </summary>
        <div class="calib-body">
          <select id="sampleSelect" class="ctrl-select"></select>
          <button class="btn btn-ghost" style="width:100%" onclick="runSample()">&#9654; Run Selected Sample</button>
        </div>
      </details>

      <details class="calib-drawer" style="margin-bottom:0">
        <summary>
          <span>&#9881; AI Confidence Thresholds</span>
          <span style="font-size:0.71rem;color:var(--muted)">Tune &▾;</span>
        </summary>
        <div class="calib-body">
          <div class="slider-row">
            <div class="slider-hdr"><span>Flow Detector &amp; Plate</span><span class="slider-val" id="fdVal">76%</span></div>
            <input type="range" id="fdConf" min="40" max="98" value="76" oninput="document.getElementById('fdVal').innerText=this.value+'%'">
          </div>
          <div class="slider-row">
            <div class="slider-hdr"><span>Allen Key &amp; Cover</span><span class="slider-val" id="akVal">68%</span></div>
            <input type="range" id="akConf" min="40" max="98" value="68" oninput="document.getElementById('akVal').innerText=this.value+'%'">
          </div>
          <div class="slider-row" style="margin-bottom:2px">
            <div class="slider-hdr"><span>WIKA Manual</span><span class="slider-val" id="mnVal">74%</span></div>
            <input type="range" id="mnConf" min="40" max="98" value="74" oninput="document.getElementById('mnVal').innerText=this.value+'%'">
          </div>
        </div>
      </details>

      <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:12px">
        <button class="btn btn-ghost" onclick="window.location.href='/api/records/csv'">&#8681; Export CSV</button>
        <button class="btn btn-danger" onclick="resetSetCounter()">&#8635; Reset All (0)</button>
      </div>
    </div>
  </aside>

  <section class="main-col">
    <div class="panel qc-hero" id="qcBeacon">
      <div class="hero-top">
        <div class="signal-pod">
          <div class="lamp red on" id="redLamp" title="Hold / Incomplete Set"></div>
          <div class="lamp green" id="greenLamp" title="Full Set Approved!"></div>
        </div>

        <div style="min-width:0">
          <div class="hero-status-tag" id="qcStateTag">GUIDED 4-STAGE INSPECTION</div>
          <div id="qcHeadline">STAGE 1/4 &mdash; SHOW FLOW DETECTOR TO START 30s SEGMENTATION CHECK</div>
          <div class="hero-meta-row">
            <div class="timer-track"><div class="timer-fill" id="timerFill"></div></div>
          </div>
        </div>

        <div class="radial-timer" title="30-Second Inspection Cycle Timer">
          <svg viewBox="0 0 68 68">
            <circle class="radial-bg" cx="34" cy="34" r="30"></circle>
            <circle class="radial-fg" id="radialArc" cx="34" cy="34" r="30"></circle>
          </svg>
          <div class="radial-label">
            <div class="radial-sec" id="radialSec">30.0s</div>
            <div class="radial-cap" id="radialCap">Window</div>
          </div>
        </div>

        <div class="approved-counter">
          <div class="big" id="approvedSetsNum">0</div>
          <div class="sub">Approved Sets</div>
        </div>
      </div>

      <div class="stepper-grid">
        <div class="step-card ask" id="pillFD">
          <div class="step-badge" id="badgeFD">01</div>
          <div class="step-info">
            <div class="step-title">Flow Detector</div>
            <div class="step-state" id="stateFD">Show Now &rarr;</div>
          </div>
        </div>
        <div class="step-card" id="pillAK">
          <div class="step-badge" id="badgeAK">02</div>
          <div class="step-info">
            <div class="step-title">Allen Key in Cover</div>
            <div class="step-state" id="stateAK">Queued</div>
          </div>
        </div>
        <div class="step-card" id="pillMN">
          <div class="step-badge" id="badgeMN">03</div>
          <div class="step-info">
            <div class="step-title">WIKA Manual</div>
            <div class="step-state" id="stateMN">Queued</div>
          </div>
        </div>
        <div class="step-card" id="pillPL">
          <div class="step-badge" id="badgePL">04</div>
          <div class="step-info">
            <div class="step-title">Front Plate</div>
            <div class="step-state" id="statePL">Queued</div>
          </div>
        </div>
      </div>
    </div>

    <div class="panel viewport-card">
      <div class="viewport-bar">
        <div class="legend-strip">
          <span class="leg-item"><span class="leg-swatch" style="background:#22c55e"></span>Flow Detector</span>
          <span class="leg-item"><span class="leg-swatch" style="background:#f59e0b"></span>Allen (In Cover)</span>
          <span class="leg-item"><span class="leg-swatch" style="background:#38bdf8"></span>WIKA Manual</span>
          <span class="leg-item"><span class="leg-swatch" style="background:#14b8a6"></span>Front Plate</span>
          <span class="leg-item"><span class="leg-swatch" style="background:#a855f7"></span>Empty Cover</span>
          <span class="leg-item"><span class="leg-swatch" style="background:#f43f5e"></span>Bare Key</span>
        </div>
        <div class="perf-pill" id="perfStats">Ready &bull; Pixel-Polygon Mask Engine Idle</div>
      </div>

      <div class="viewer" id="viewerBox">
        <div class="reticle tl"></div><div class="reticle tr"></div>
        <div class="reticle bl"></div><div class="reticle br"></div>

        <div id="placeholder" class="empty-stage">
          <div class="empty-icon">&#9673;</div>
          <h3>Live Pixel-Polygon Segmentation Stage</h3>
          <p>Click <b>Start Live QC Camera</b> or drop a kit photo. Each of the 4 parts is segmented with real-time contour masks inside a <b>30-second</b> window before triggering <b>GREEN LIGHT</b> &amp; archiving the 4-panel QC proof.</p>
        </div>

        <div class="stage">
          <video id="webcamVideo" autoplay playsinline muted></video>
          <img id="resultImg" alt="Detection output">
          <canvas id="overlayCanvas"></canvas>
        </div>
      </div>
    </div>

    <div class="panel">
      <div class="tabs-header">
        <div class="tab-group">
          <button class="tab-btn active" id="tabBtnShots" onclick="switchTab('shots')">Approved QC Proofs (<span id="archCount">0</span>)</button>
          <button class="tab-btn" id="tabBtnLogs" onclick="switchTab('logs')">Recorded Detection Log</button>
          <button class="tab-btn" id="tabBtnBoth" onclick="switchTab('both')">Split View</button>
        </div>
        <span style="font-size:0.76rem;color:var(--muted)">Click any proof card to inspect full 4-stage stamped screenshot</span>
      </div>

      <div class="tab-pane" id="paneShots">
        <div class="shots-grid" id="shotsGrid">
          <div style="color:var(--muted);font-size:0.84rem">No sets approved yet — complete Stages 1–4 within 30s to approve SET-001.</div>
        </div>
      </div>

      <div class="tab-pane hidden" id="paneLogs">
        <div class="table-wrap">
          <table>
            <thead>
              <tr><th>ID</th><th>Timestamp</th><th>Set</th><th>Source</th><th>Segmented Part</th><th>Confidence</th></tr>
            </thead>
            <tbody id="recRows">
              <tr><td colspan="6" style="color:var(--muted)">Loading recorded detections...</td></tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  </section>
</main>

<div class="lightbox" id="lightbox" onclick="if(event.target===this)closeLightbox()">
  <div class="lightbox-box">
    <div class="lightbox-hdr">
      <div>
        <strong id="lbTitle" style="color:#34d399;font-size:0.95rem">QC Approved Set Proof</strong>
        <span id="lbSub" style="color:var(--muted);font-size:0.78rem;margin-left:10px"></span>
      </div>
      <div style="display:flex;gap:8px;align-items:center">
        <a id="lbRawLink" href="#" target="_blank" class="nav-link">Open Raw Image &nearr;</a>
        <button class="theme-btn" onclick="closeLightbox()" title="Close">&times;</button>
      </div>
    </div>
    <div class="lightbox-body">
      <img id="lbImg" src="" alt="QC Proof Full Preview">
    </div>
  </div>
</div>

<script>
let camStream = null, camActive = false;
let smoothBoxes = {};
let resetLockUntil = 0;
const sendCanvas = document.createElement('canvas');

const COLORS = {
  0: { stroke: '#22c55e', fill: 'rgba(34, 197, 94, 0.34)', bg: '#15803d', txt: '#34d399' },
  1: { stroke: '#f59e0b', fill: 'rgba(245, 158, 11, 0.34)', bg: '#b45309', txt: '#fbbf24' },
  2: { stroke: '#f43f5e', fill: 'rgba(244, 63, 94, 0.36)', bg: '#be123c', txt: '#fb7185' },
  3: { stroke: '#a855f7', fill: 'rgba(168, 85, 247, 0.36)', bg: '#7e22ce', txt: '#c084fc' },
  4: { stroke: '#38bdf8', fill: 'rgba(56, 189, 248, 0.34)', bg: '#0369a1', txt: '#38bdf8' },
  5: { stroke: '#14b8a6', fill: 'rgba(20, 184, 166, 0.40)', bg: '#0f766e', txt: '#2dd4bf' }
};

function toggleTheme() {
  const html = document.documentElement;
  const next = html.getAttribute('data-theme') === 'light' ? 'dark' : 'light';
  html.setAttribute('data-theme', next);
  localStorage.setItem('wika_qc_theme', next);
}
(function initSavedTheme() {
  const saved = localStorage.getItem('wika_qc_theme');
  if (saved === 'light' || saved === 'dark') document.documentElement.setAttribute('data-theme', saved);
})();

function switchTab(mode) {
  document.getElementById('tabBtnShots').classList.toggle('active', mode === 'shots');
  document.getElementById('tabBtnLogs').classList.toggle('active', mode === 'logs');
  document.getElementById('tabBtnBoth').classList.toggle('active', mode === 'both');
  document.getElementById('paneShots').classList.toggle('hidden', mode === 'logs');
  document.getElementById('paneLogs').classList.toggle('hidden', mode === 'shots');
}

function openLightbox(url, setCode, ts) {
  document.getElementById('lbImg').src = url;
  document.getElementById('lbRawLink').href = url;
  document.getElementById('lbTitle').textContent = '✓ ' + setCode + ' — 4-Stage Segmented QC Proof';
  document.getElementById('lbSub').textContent = ts || '';
  document.getElementById('lightbox').classList.add('open');
}
function closeLightbox() { document.getElementById('lightbox').classList.remove('open'); }
document.addEventListener('keydown', e => { if (e.key === 'Escape') closeLightbox(); });

function playStageTick(freq) {
  try {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const osc = ctx.createOscillator(), g = ctx.createGain();
    osc.type = 'sine'; osc.frequency.value = freq || 660;
    osc.connect(g); g.connect(ctx.destination);
    g.gain.setValueAtTime(0.09, ctx.currentTime);
    g.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.10);
    osc.start(); osc.stop(ctx.currentTime + 0.11);
  } catch (e) {}
}

let prevStageSeen = 1;

function setStepCard(cardId, badgeId, stateId, stageIdx, curStep, isDone, numStr, isDefect) {
  const card = document.getElementById(cardId);
  const badge = document.getElementById(badgeId);
  const st = document.getElementById(stateId);
  if (isDone) {
    card.className = 'step-card ok';
    badge.textContent = '✓';
    st.textContent = 'Verified';
  } else if (curStep === stageIdx) {
    if (isDefect) {
      card.className = 'step-card defect';
      badge.textContent = '!';
      st.textContent = 'Defect — Fix Now';
    } else {
      card.className = 'step-card ask';
      badge.textContent = numStr;
      st.textContent = 'Scanning Now →';
    }
  } else {
    card.className = 'step-card';
    badge.textContent = numStr;
    st.textContent = 'Queued';
  }
}

function applyQcStatusUI(qc) {
  if (!qc) return;
  const isGreen = (qc.light === 'GREEN');
  const curStep = qc.step || 1;
  const isDefect = !!qc.defect_alert;

  if (!isGreen && curStep > prevStageSeen && curStep <= 4) {
    playStageTick(520 + curStep * 90);
  }
  prevStageSeen = curStep;

  const beacon = document.getElementById('qcBeacon');
  beacon.className = isGreen ? 'panel qc-hero green' : (isDefect ? 'panel qc-hero defect' : 'panel qc-hero');
  document.getElementById('viewerBox').className = isGreen ? 'viewer green' : 'viewer';
  document.getElementById('redLamp').className = isGreen ? 'lamp red' : 'lamp red on';
  document.getElementById('greenLamp').className = isGreen ? 'lamp green on' : 'lamp green';

  document.getElementById('qcStateTag').textContent = isGreen
    ? '✓ FULL SET APPROVED — GREEN LIGHT'
    : (isDefect ? '🚨 PACKAGING DEFECT ALERT — HOLD' : `STAGE ${curStep} OF 4 ACTIVE`);
  document.getElementById('qcHeadline').textContent = qc.status_message;

  document.getElementById('approvedSetsNum').textContent = qc.approved_count;
  setStepCard('pillFD', 'badgeFD', 'stateFD', 1, curStep, qc.checks.flow_detector, '01', isDefect);
  setStepCard('pillAK', 'badgeAK', 'stateAK', 2, curStep, qc.checks.allen_with_cover, '02', isDefect);
  setStepCard('pillMN', 'badgeMN', 'stateMN', 3, curStep, qc.checks.manual, '03', isDefect);
  setStepCard('pillPL', 'badgePL', 'statePL', 4, curStep, qc.checks.front_plate, '04', isDefect);

  const tf = document.getElementById('timerFill');
  const tb = document.getElementById('timerBadge');
  const arc = document.getElementById('radialArc');
  const rSec = document.getElementById('radialSec');
  const rCap = document.getElementById('radialCap');
  const maxS = qc.max_sec || 30.0;
  const circum = 188.5;

  if (isGreen) {
    tf.style.width = '100%';
    tf.style.background = '#10b981';
    arc.style.strokeDashoffset = '0';
    arc.style.stroke = '#10b981';
    rSec.textContent = `${(qc.elapsed_sec || 0).toFixed(1)}s`;
    rCap.textContent = 'Approved';
    tb.style.color = '#10b981';
    tb.textContent = `✓ ${(qc.elapsed_sec || 0).toFixed(1)}s / 30s`;
  } else if (qc.timer_active) {
    const rem = Math.max(0, qc.remaining_sec !== undefined ? qc.remaining_sec : 30.0);
    const pct = Math.max(0, Math.min(100, (rem / maxS) * 100));
    const col = rem <= 6 ? '#ef4444' : (rem <= 12 ? '#f59e0b' : '#38bdf8');
    tf.style.width = pct + '%';
    tf.style.background = rem <= 6 ? '#ef4444' : (rem <= 12 ? '#f59e0b' : 'linear-gradient(90deg, #10b981, #38bdf8)');
    arc.style.strokeDashoffset = String(circum * (1 - pct / 100));
    arc.style.stroke = col;
    rSec.textContent = `${rem.toFixed(1)}s`;
    rCap.textContent = 'Left';
    tb.style.color = col;
    tb.textContent = `${rem.toFixed(1)}s left`;
  } else {
    tf.style.width = '100%';
    tf.style.background = 'linear-gradient(90deg, #10b981, #38bdf8)';
    arc.style.strokeDashoffset = '0';
    arc.style.stroke = '#38bdf8';
    rSec.textContent = '30.0s';
    rCap.textContent = 'Ready';
    tb.style.color = 'var(--cyan)';
    tb.textContent = '30.0s Max';
  }

  if (qc.newly_approved) {
    playApprovalChime();
    refreshApprovedGallery();
  }
}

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

async function refreshApprovedGallery() {
  try {
    const [rSets, rRecs] = await Promise.all([fetch('/api/approved_sets'), fetch('/api/records')]);
    const d = await rSets.json();
    const rec = await rRecs.json();

    document.getElementById('approvedSetsNum').textContent = d.approved_count;
    document.getElementById('archCount').textContent = d.approved_count;

    if (rec && rec.counts) {
      document.getElementById('fdCount').textContent = rec.counts.flow_detector || 0;
      document.getElementById('plateCount').textContent = rec.counts.front_plate || 0;
      document.getElementById('akCovCount').textContent = rec.counts.allen_with_cover || 0;
      document.getElementById('akBareCount').textContent = rec.counts.allen_without_cover || 0;
      document.getElementById('onlyCovCount').textContent = rec.counts.only_cover || 0;
      document.getElementById('mnCount').textContent = rec.counts.manual || 0;
    }

    const tb = document.getElementById('recRows');
    if (!rec.records || rec.records.length === 0) {
      tb.innerHTML = '<tr><td colspan="6" style="color:var(--muted)">No detections recorded yet.</td></tr>';
    } else {
      tb.innerHTML = rec.records.map(row => {
        const pal = COLORS[row.class_id] || COLORS[4];
        return `<tr><td style="color:var(--muted)">#${row.id}</td><td>${row.recorded_at}</td><td><b>${row.kit_session||''}</b></td><td>${row.source_mode}</td>` +
          `<td style="font-weight:700;color:${pal.txt}">${row.item_name}</td>` +
          `<td><span class="conf-badge">${(row.confidence*100).toFixed(1)}%</span></td></tr>`;
      }).join('');
    }

    const grid = document.getElementById('shotsGrid');
    if (!d.approved_sets || d.approved_sets.length === 0) {
      grid.innerHTML = '<div style="color:var(--muted);font-size:0.84rem">No sets approved yet — complete Stages 1–4 within 30s to approve SET-001.</div>';
      return;
    }
    grid.innerHTML = d.approved_sets.map(s => {
      const url = '/api/approved_sets/image/' + encodeURIComponent(s.screenshot_file);
      const safeCode = String(s.set_code || '').replace(/'/g, '');
      const safeTs = String(s.approved_at || '').replace(/'/g, '');
      return `<div class="shot-card" onclick="openLightbox('${url}', '${safeCode}', '${safeTs}')">
        <div class="shot-thumb-wrap">
          <img src="${url}" alt="${safeCode}" loading="lazy">
          <span class="shot-pill">✓ ${safeCode}</span>
        </div>
        <div class="shot-meta"><b style="color:var(--text-sec)">4-Stage Proof</b><span>${safeTs}</span></div>
      </div>`;
    }).join('');
  } catch (e) {}
}

async function armNextSet() {
  const r = await fetch('/api/qc/next_set', { method: 'POST' });
  const d = await r.json();
  prevStageSeen = 1;
  applyQcStatusUI({
    light: 'RED',
    step: 1,
    timer_active: false,
    remaining_sec: 30.0,
    max_sec: 30.0,
    approved_count: d.approved_count,
    checks: {flow_detector: false, front_plate: false, allen_with_cover: false, manual: false},
    status_message: `STAGE 1/4 — SHOW FLOW DETECTOR TO START 30s CHECK (${d.next_set_code})`
  });
}

async function resetSetCounter() {
  if (!confirm('Reset ALL data (Approved Sets, All 6 Part Counters, Recorded Items & Screenshots) back to 0?')) return;
  resetLockUntil = Date.now() + 1800;
  smoothBoxes = {};
  await fetch('/api/qc/reset_sets', { method: 'POST' });
  await fetch('/api/records/clear', { method: 'POST' });
  ['approvedSetsNum', 'archCount', 'fdCount', 'plateCount', 'akCovCount', 'akBareCount', 'onlyCovCount', 'mnCount'].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.textContent = '0';
  });
  document.getElementById('shotsGrid').innerHTML = '<div style="color:var(--muted);font-size:0.84rem">All data reset to 0 — show Flow Detector to start SET-001.</div>';
  document.getElementById('recRows').innerHTML = '<tr><td colspan="6" style="color:var(--muted)">No detections recorded yet (all data reset to 0).</td></tr>';
  applyQcStatusUI({
    light: 'RED',
    step: 1,
    saw_no_plate: false,
    approved_count: 0,
    checks: {flow_detector: false, front_plate: false, allen_with_cover: false, manual: false},
    status_message: 'ALL DATA RESET TO 0 — STAGE 1/4: SHOW FLOW DETECTOR FOR SET-001'
  });
  await refreshApprovedGallery();
}

async function initPage() {
  try {
    const sRes = await fetch('/api/samples');
    const sData = await sRes.json();
    const sel = document.getElementById('sampleSelect');
    sData.samples.forEach(s => {
      const opt = document.createElement('option');
      opt.value = s; opt.textContent = s;
      sel.appendChild(opt);
    });
  } catch (e) {}
  refreshApprovedGallery();
  setInterval(refreshApprovedGallery, 5000);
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
  const isDefect = qc && qc.defect_alert;
  const barW = Math.min(vw - 24, 700);
  ctx.save();
  ctx.fillStyle = isGreen ? 'rgba(6, 78, 59, 0.90)' : (isDefect ? 'rgba(127, 29, 29, 0.92)' : 'rgba(15, 23, 42, 0.88)');
  ctx.strokeStyle = isGreen ? '#10b981' : (isDefect ? '#ef4444' : 'rgba(56, 189, 248, 0.5)');
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  if (ctx.roundRect) ctx.roundRect(12, 12, barW, 38, 10);
  else ctx.rect(12, 12, barW, 38);
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = isGreen ? '#6ee7b7' : (isDefect ? '#fca5a5' : '#fde047');
  ctx.font = 'bold 13.5px Inter, Segoe UI, sans-serif';
  const hudTxt = qc && qc.status_message ? qc.status_message : 'STAGE 1/4 — SHOW FLOW DETECTOR';
  ctx.fillText(hudTxt, 22, 36);
  ctx.restore();

  const ordered = [...detections].sort((a, b) => (a.class_id === 5 ? 1 : 0) - (b.class_id === 5 ? 1 : 0));
  ordered.forEach((d) => {
    const isNoPlate = (d.class_id === 0 && d.plate_status === 'no_plate');
    const isShowPlate = (d.class_id === 0 && d.plate_status === 'show_plate');
    const pal = isNoPlate
      ? { stroke: '#ef4444', fill: 'rgba(239, 68, 68, 0.36)', bg: '#991b1b' }
      : (isShowPlate
          ? { stroke: '#f97316', fill: 'rgba(249, 115, 22, 0.34)', bg: '#9a3412' }
          : (COLORS[d.class_id] || COLORS[0]));

    const poly = (d.polygon && d.polygon.length >= 3)
      ? d.polygon
      : [[d.bbox[0], d.bbox[1]], [d.bbox[2], d.bbox[1]], [d.bbox[2], d.bbox[3]], [d.bbox[0], d.bbox[3]]];

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(poly[0][0], poly[0][1]);
    for (let i = 1; i < poly.length; i++) {
      ctx.lineTo(poly[i][0], poly[i][1]);
    }
    ctx.closePath();
    ctx.fillStyle = pal.fill;
    ctx.fill();

    // Dense interior wireframe mesh lines clipped cleanly inside the 48-vertex segmentation mask!
    ctx.save();
    ctx.clip();
    let minX = poly[0][0], maxX = poly[0][0], minY_m = poly[0][1], maxY_m = poly[0][1];
    for (let i = 1; i < poly.length; i++) {
      if (poly[i][0] < minX) minX = poly[i][0];
      if (poly[i][0] > maxX) maxX = poly[i][0];
      if (poly[i][1] < minY_m) minY_m = poly[i][1];
      if (poly[i][1] > maxY_m) maxY_m = poly[i][1];
    }
    const meshStep = Math.max(14, Math.round(Math.min(vw, vh) / 34));
    ctx.beginPath();
    for (let x = Math.floor(minX / meshStep) * meshStep; x <= maxX; x += meshStep) {
      ctx.moveTo(x, minY_m); ctx.lineTo(x, maxY_m);
    }
    for (let y = Math.floor(minY_m / meshStep) * meshStep; y <= maxY_m; y += meshStep) {
      ctx.moveTo(minX, y); ctx.lineTo(maxX, y);
    }
    const spanY = maxY_m - minY_m;
    for (let x = Math.floor(minX / meshStep) * meshStep - spanY; x <= maxX + spanY; x += meshStep * 2) {
      ctx.moveTo(x, minY_m); ctx.lineTo(x + spanY, maxY_m);
      ctx.moveTo(x + spanY, minY_m); ctx.lineTo(x, maxY_m);
    }
    ctx.lineWidth = 0.8;
    ctx.globalAlpha = 0.44;
    ctx.strokeStyle = pal.stroke;
    ctx.stroke();
    ctx.restore();

    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.lineWidth = 3.2;
    ctx.strokeStyle = pal.stroke;
    ctx.shadowColor = pal.stroke;
    ctx.shadowBlur = 11;
    ctx.stroke();
    ctx.restore();

    const step = Math.max(1, Math.floor(poly.length / 16));
    ctx.fillStyle = '#ffffff';
    for (let i = 0; i < poly.length; i += step) {
      ctx.beginPath();
      ctx.arc(poly[i][0], poly[i][1], 2.2, 0, Math.PI * 2);
      ctx.fill();
    }

    const cx = d.centroid ? d.centroid[0] : 0.5 * (d.bbox[0] + d.bbox[2]);
    let minY = poly[0][1], maxY = poly[0][1];
    poly.forEach(pt => { if (pt[1] < minY) minY = pt[1]; if (pt[1] > maxY) maxY = pt[1]; });

    const areaTxt = d.mask_area_pct ? ` • ${d.mask_area_pct}%` : '';
    const lbl = `${d.short_label} ${(d.confidence * 100).toFixed(1)}%${areaTxt}`;
    ctx.font = 'bold 12.5px Inter, Segoe UI, sans-serif';
    const tw = ctx.measureText(lbl).width;
    const lx = Math.max(6, Math.min(vw - tw - 18, cx - tw / 2));
    const ly = (d.class_id === 5) ? Math.min(vh - 28, maxY + 6) : Math.max(6, minY - 28);
    ctx.fillStyle = pal.bg;
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(lx, ly, tw + 16, 24, 6);
    else ctx.rect(lx, ly, tw + 16, 24);
    ctx.fill();
    ctx.strokeStyle = pal.stroke;
    ctx.lineWidth = 1.2;
    ctx.stroke();
    ctx.fillStyle = '#fff';
    ctx.fillText(lbl, lx + 8, ly + 16);
  });
}

function stopWebcamIfActive() {
  if (camActive) {
    camActive = false;
    if (camStream) camStream.getTracks().forEach(t => t.stop());
    const btn = document.getElementById('camBtn');
    document.getElementById('camBtnLabel').innerText = 'Start Live QC Camera';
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
    document.getElementById('camBtnLabel').innerText = 'Stop Live Camera';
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
              `Latency: ${out.inference_ms} ms • Segmented Masks: ${(out.detections||[]).length}`;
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
  document.getElementById('perfStats').innerText = 'Analyzing photo masks...';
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
    refreshApprovedGallery();
    document.getElementById('perfStats').innerText =
      `Analyzed in ${out.inference_ms} ms • Found ${(out.detections||[]).length} mask(s)`;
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
    refreshApprovedGallery();
    document.getElementById('perfStats').innerText =
      `Sample analyzed in ${out.inference_ms} ms • Found ${(out.detections||[]).length} mask(s)`;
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


WEBCAM_MISS_STREAK = 0


def run_webcam_boxes_only(img_bgr, orig_w, orig_h, conf_fd, conf_plate, conf_ak, conf_cover, conf_man, auto_record=True, kit_session="SET-001"):
    global PREV_WEBCAM_DETS, WEBCAM_MISS_STREAK
    t0 = time.perf_counter()
    active_stg = get_active_webcam_stage()
    la_eng = MODEL_BUNDLE.get("locateanything_engine")
    is_cuda_la = bool(la_eng and str(la_eng.get("device", "")).startswith("cuda"))
    # Run LocateAnything on every frame on CUDA (<40ms); on CPU keep Stage 2 blazing fast (<80ms) and trigger v4 miss-rescue quickly after 3 misses!
    use_la_now = is_cuda_la or (la_eng is not None and active_stg in (2, 3, 4) and WEBCAM_MISS_STREAK >= 3 and (WEBCAM_MISS_STREAK % 5 == 3))
    scan_dim_live = 416 if active_stg == 2 else 512
    raw_dets, n_props = detect_objects_in_image(
        img_bgr,
        MODEL_BUNDLE,
        conf_thresh_fd=conf_fd,
        conf_thresh_plate=conf_plate,
        conf_thresh_ak=conf_ak,
        conf_thresh_cover=conf_cover,
        conf_thresh_man=conf_man,
        max_scan_dim=scan_dim_live,
        active_stage=active_stg,
        use_locateanything=use_la_now,
    )
    if raw_dets:
        WEBCAM_MISS_STREAK = 0
    else:
        WEBCAM_MISS_STREAK += 1
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    # Keep unscaled copy (including unscaled segmentation polygon!) for crisp 4-stage QC screenshot rendering on img_bgr
    raw_for_qc = [
        dict(
            d,
            bbox=list(d["bbox"]),
            polygon=[list(pt) for pt in d.get("polygon", [])],
            centroid=list(d.get("centroid", [0, 0])),
        )
        for d in raw_dets
    ]

    h, w = img_bgr.shape[:2]
    sx, sy = float(orig_w) / float(w), float(orig_h) / float(h)
    for d in raw_dets:
        x1, y1, x2, y2 = d["bbox"]
        d["bbox"] = [int(round(x1 * sx)), int(round(y1 * sy)), int(round(x2 * sx)), int(round(y2 * sy))]
        if "polygon" in d and d["polygon"]:
            d["polygon"] = [[int(round(px * sx)), int(round(py * sy))] for px, py in d["polygon"]]
        if "centroid" in d and d["centroid"]:
            d["centroid"] = [int(round(d["centroid"][0] * sx)), int(round(d["centroid"][1] * sy))]

    if time.time() - LAST_RESET_TS < 1.3:
        return {
            "inference_ms": dt_ms,
            "proposals": n_props,
            "detections": [],
            "qc_set": {
                "light": "RED",
                "step": 1,
                "defect_alert": False,
                "saw_no_plate": False,
                "timer_active": False,
                "elapsed_sec": 0.0,
                "remaining_sec": MAX_CHECK_SECONDS,
                "max_sec": MAX_CHECK_SECONDS,
                "active_set_code": "SET-001",
                "approved_count": 0,
                "checks": {"flow_detector": False, "front_plate": False, "allen_with_cover": False, "manual": False},
                "missing_parts": ["Stage 1/4: Show Flow Detector"],
                "status_message": "ALL DATA RESET TO 0 — STAGE 1/4: SHOW FLOW DETECTOR TO START 30s CHECK",
                "newly_approved": False,
                "approved_set": None,
            },
            "recorded_new": 0,
        }

    # Instant single-frame response for fast 30s sequential flow (filtering only weak <72% transient noise)
    stable_dets = []
    stable_raw_qc = []
    for d, r_qc in zip(raw_dets, raw_for_qc):
        if d["class_id"] == 5 or d["confidence"] >= 0.72 or any(
            p["class_id"] == d["class_id"] and compute_iou(p["bbox"], d["bbox"]) >= 0.22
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
            la_eng = MODEL_BUNDLE.get("locateanything_engine")
            self._send_json({
                "status": "ok",
                "engine": MODEL_BUNDLE.get("calibration_version", "8.3-hybrid-locateanything-tucked-manual"),
                "locateanything_hybrid": bool(la_eng is not None),
                "locateanything_device": la_eng.get("device") if la_eng else "distilled_priors",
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
