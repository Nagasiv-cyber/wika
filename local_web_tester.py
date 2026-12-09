"""
Ultra-Fast 6-Class Real-Time ML Web App, Packed-Kit & Front-Plate Recorder (v6): local_web_tester.py
====================================================================================================
Detects & Records 6 Target Classes at High Speed:
  - Class 0: Fire Sprinkler Flow Detector — automatically tagged With Plate / No Plate / Packed (Green #22c55e)
  - Class 1: Allen Key (With Cover) — yellow CAUTION or white side up, desk or U-bolt strapped (Amber #f59e0b)
  - Class 2: Allen Key (Without Cover) — bare metallic L-shaped Allen key (Rose-Pink #f43f5e)
  - Class 3: Only Cover — empty ziplock cover pouch without Allen key (Purple #a855f7)
  - Class 4: WIKA Manual — loose booklet OR folded/tucked inside packed shipping bag (Sky-Blue #38bdf8)
  - Class 5: Front Plate — metallic silver WIKA FSFD 4 specification plate on Flow Detector (Teal #14b8a6)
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
os.makedirs(OUT_DIR, exist_ok=True)
DB_PATH = os.path.join(OUT_DIR, "recorded_items.db")
DB_LOCK = threading.Lock()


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
        conn.commit()
        conn.close()


init_sqlite_db()


def insert_recorded_items(detections, source_mode="live_camera", kit_session="KIT-001"):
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


def query_records_summary(limit=30):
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
        conn.close()
    return {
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
        rows = conn.execute(
            "SELECT id, recorded_at, kit_session, source_mode, item_name, confidence, bbox_xyxy FROM recorded_items ORDER BY id DESC"
        ).fetchall()
        conn.close()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["ID", "Timestamp", "Kit_Session", "Source", "Item_Name", "Confidence", "Bounding_Box_XYXY"])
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
                ver = bundle.get("calibration_version") or bundle.get("version") or "v6.0-6class"
                print(f"Loaded v6 Ultra-Fast 6-Class ML model ({ver}) from {MODEL_PATH}")
                return bundle
        except Exception as exc:
            print(f"[Cloud ABI Notice] Rebuilding v6 6-class model natively ({exc})...")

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
        "calibration_version": "6.0-cloud-native-6class",
    }
    try:
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        joblib.dump(bundle, MODEL_PATH)
    except Exception:
        pass
    print("Cloud-native v6 6-class ML model built and ready!")
    return bundle


MODEL_BUNDLE = load_or_rebuild_cloud_model()
PREV_WEBCAM_DETS = []
LAST_AUTO_RECORD_BY_CLASS = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: 0.0}


def annotate_frame_v6(frame, detections):
    vis = frame.copy()
    h, w = vis.shape[:2]
    thick = max(3, int(round(min(h, w) / 200.0)))
    fscale = max(0.54, min(h, w) / 1120.0)
    palette = {
        0: ((50, 215, 40), (25, 145, 30)),     # Green: Flow Detector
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
            color, bg = ((30, 195, 245), (15, 120, 175))
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thick)
        txt = f"{det['short_label']} ({det['confidence']*100:.1f}%)"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fscale, 2)
        ty1 = min(h - th - 10, y2 + 4) if det["class_id"] == 5 else max(0, y1 - th - 10)
        cv2.rectangle(vis, (x1, ty1), (min(w, x1 + tw + 10), ty1 + th + 8), bg, -1)
        cv2.putText(vis, txt, (x1 + 5, ty1 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, fscale, (255, 255, 255), 2, cv2.LINE_AA)
    return vis


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>WIKA 6-Class Packed Kit & Front-Plate Inspector (v6)</title>
<style>
  :root {
    --bg: #0b1120; --card: #172033; --border: #2b3954;
    --text: #f8fafc; --muted: #94a3b8;
    --green: #22c55e; --teal: #14b8a6; --amber: #f59e0b; --rose: #f43f5e; --purple: #a855f7; --cyan: #38bdf8;
    --blue: #3b82f6; --red: #ef4444;
  }
  * { box-sizing: border-box; font-family: 'Segoe UI', system-ui, sans-serif; }
  body { margin: 0; background: var(--bg); color: var(--text); padding: 18px; }
  .header { max-width: 1400px; margin: 0 auto 16px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; }
  h1 { margin: 0; font-size: 1.35rem; }
  .badge { background: #0d9488; padding: 6px 13px; border-radius: 999px; font-size: 0.82rem; font-weight: 700; }
  .grid { max-width: 1400px; margin: 0 auto; display: grid; grid-template-columns: 365px 1fr; gap: 18px; }
  @media (max-width: 980px) { .grid { grid-template-columns: 1fr; } }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 16px; }
  h2 { margin-top: 0; font-size: 1.02rem; color: #e2e8f0; margin-bottom: 10px; }
  button {
    background: var(--blue); color: white; border: none; padding: 10px 14px; border-radius: 8px;
    font-weight: 600; cursor: pointer; width: 100%; margin-bottom: 8px; font-size: 0.9rem;
  }
  button:hover { filter: brightness(1.1); }
  button.secondary { background: #2d3b55; }
  button.record-btn { background: #059669; }
  button.cam-active { background: var(--red); }
  select, input[type=text] {
    width: 100%; padding: 8px 10px; border-radius: 8px; background: #0b1120;
    color: white; border: 1px solid var(--border); margin-bottom: 8px;
  }
  .dropzone {
    border: 2px dashed #475569; border-radius: 10px; padding: 16px 12px; text-align: center;
    cursor: pointer; background: rgba(15,23,42,0.5); margin-bottom: 10px;
  }
  .dropzone:hover, .dropzone.drag { border-color: var(--cyan); background: rgba(56,189,248,0.1); }
  label { display: block; font-size: 0.81rem; color: var(--muted); margin: 8px 0 3px; }
  input[type=range] { width: 100%; }

  .kit-banner {
    display: flex; justify-content: space-between; align-items: center; padding: 10px 14px;
    border-radius: 10px; background: #0f172a; border: 1px solid var(--border); margin-bottom: 12px;
  }
  .kit-banner.complete { border-color: var(--green); background: rgba(34,197,94,0.14); }
  .kit-banner.warn { border-color: var(--amber); background: rgba(245,158,11,0.14); }
  .kpis { display: grid; grid-template-columns: repeat(6, 1fr); gap: 7px; margin-bottom: 12px; }
  @media (max-width: 1180px) { .kpis { grid-template-columns: repeat(3, 1fr); } }
  .kpi {
    background: #0b1120; border: 1px solid var(--border); border-radius: 10px; padding: 9px 5px;
    text-align: center; border-top: 3px solid #475569; transition: 0.2s;
  }
  .kpi.c0.seen { border-top-color: var(--green); background: rgba(34,197,94,0.10); }
  .kpi.c5.seen { border-top-color: var(--teal); background: rgba(20,184,166,0.12); }
  .kpi.c1.seen { border-top-color: var(--amber); background: rgba(245,158,11,0.10); }
  .kpi.c2.seen { border-top-color: var(--rose); background: rgba(244,63,94,0.10); }
  .kpi.c3.seen { border-top-color: var(--purple); background: rgba(168,85,247,0.12); }
  .kpi.c4.seen { border-top-color: var(--cyan); background: rgba(56,189,248,0.10); }
  .kpi .num { font-size: 1.25rem; font-weight: 800; }
  .kpi .lbl { font-size: 0.71rem; color: var(--muted); margin-top: 2px; }
  .kpi .chk { font-size: 0.70rem; font-weight: 700; margin-top: 4px; }

  .viewer {
    display: flex; align-items: center; justify-content: center; min-height: 410px;
    background: #060911; border-radius: 10px; overflow: hidden; position: relative;
  }
  .stage { position: relative; display: inline-block; max-width: 100%; }
  #webcamVideo, #resultImg { max-width: 100%; max-height: 530px; display: none; border-radius: 8px; }
  #overlayCanvas { position: absolute; top: 0; left: 0; width: 100%; height: 100%; pointer-events: none; display: none; }

  table { width: 100%; border-collapse: collapse; font-size: 0.83rem; margin-top: 8px; }
  th, td { text-align: left; padding: 7px 9px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 600; }
  .tag { padding: 2px 8px; border-radius: 999px; font-weight: 700; font-size: 0.75rem; }
  .tag.c0 { background: rgba(34,197,94,0.2); color: #4ade80; }
  .tag.c1 { background: rgba(245,158,11,0.2); color: #fbbf24; }
  .tag.c2 { background: rgba(244,63,94,0.2); color: #fb7185; }
  .tag.c3 { background: rgba(168,85,247,0.22); color: #c084fc; }
  .tag.c4 { background: rgba(56,189,248,0.2); color: #38bdf8; }
  .tag.c5 { background: rgba(20,184,166,0.22); color: #2dd4bf; }
  .row-actions { display: flex; gap: 8px; flex-wrap: wrap; }
  .row-actions button { width: auto; flex: 1; margin-bottom: 0; padding: 8px 12px; font-size: 0.82rem; }
</style>
</head>
<body>
<div class="header">
  <div>
    <h1>WIKA 6-Class Packed Kit &amp; Front-Plate Inspector (v6)</h1>
    <div style="font-size:0.82rem;color:#94a3b8">
      Detects &amp; Records:
      <b style="color:#4ade80">Flow Detector (With/No Plate)</b> &bull;
      <b style="color:#2dd4bf">Front Plate</b> &bull;
      <b style="color:#fbbf24">Allen Key (With Cover)</b> &bull;
      <b style="color:#fb7185">Allen Key (Without Cover)</b> &bull;
      <b style="color:#c084fc">Only Cover</b> &bull;
      <b style="color:#38bdf8">Manual</b>
    </div>
  </div>
  <span class="badge">v6 Packed Kit + Front Plate Engine</span>
</div>

<div class="grid">
  <div class="card">
    <h2>1. Camera &amp; Upload Controls</h2>
    <select id="camFacing" onchange="if(camActive){toggleWebcam().then(()=>toggleWebcam());}">
      <option value="environment">Rear / Back Camera (Phones &amp; Tablets)</option>
      <option value="user">Front / Laptop Webcam</option>
    </select>
    <button id="camBtn" onclick="toggleWebcam()">Start High-Speed Live Camera</button>

    <div class="dropzone" id="dropzone" onclick="document.getElementById('fileInput').click()">
      <strong>Upload / Drag &amp; Drop Packed or Kit Photo</strong><br>
      <span style="font-size:0.78rem;color:#94a3b8">Checks Front Plate, Cover States, Allen Key &amp; Manual</span>
      <input type="file" id="fileInput" accept="image/*" style="display:none">
    </div>

    <h2>2. Recording &amp; Kit Session</h2>
    <label>Active Kit / Batch ID:</label>
    <div style="display:flex;gap:6px;margin-bottom:8px">
      <input type="text" id="kitSession" value="KIT-001" style="margin-bottom:0">
      <button class="secondary" style="width:auto;margin-bottom:0;white-space:nowrap" onclick="nextKitSession()">New Kit</button>
    </div>
    <label style="display:flex;align-items:center;gap:8px;color:#e2e8f0;cursor:pointer;margin-bottom:10px">
      <input type="checkbox" id="autoRecord" checked> Auto-record detected items (4s cooldown/class)
    </label>
    <button class="record-btn" onclick="manualRecordCurrent()">+ Record Detected Items Now</button>

    <h2 style="margin-top:14px">3. Packed Product &amp; Audit Gallery</h2>
    <select id="sampleSelect"></select>
    <button class="secondary" onclick="runSample()">Test Selected Sample</button>

    <h2 style="margin-top:14px">4. Confidence Thresholds</h2>
    <label>Flow Detector &amp; Front Plate: <span id="fdVal">76%</span></label>
    <input type="range" id="fdConf" min="40" max="98" value="76" oninput="document.getElementById('fdVal').innerText=this.value+'%'">
    <label>Allen Key &amp; Cover States: <span id="akVal">68%</span></label>
    <input type="range" id="akConf" min="40" max="98" value="68" oninput="document.getElementById('akVal').innerText=this.value+'%'">
    <label>WIKA Manual: <span id="mnVal">74%</span></label>
    <input type="range" id="mnConf" min="40" max="98" value="74" oninput="document.getElementById('mnVal').innerText=this.value+'%'">
  </div>

  <div style="display:flex;flex-direction:column;gap:16px">
    <div class="card">
      <div class="kit-banner" id="kitBanner">
        <div>
          <strong id="kitTitle">Current Session Status (0 / 4 Packed Kit Checks Verified)</strong>
          <div style="font-size:0.79rem;color:#94a3b8" id="perfStats">Ready — start camera or test a packed product photo.</div>
        </div>
        <span id="kitBadge" style="font-weight:700;font-size:0.85rem;color:#fbbf24">IN PROGRESS</span>
      </div>

      <div class="kpis">
        <div class="kpi c0" id="kpi0">
          <div class="num" id="cnt0">0</div>
          <div class="lbl">Flow Detector</div>
          <div class="chk" id="chk0" style="color:#64748b">Pending</div>
        </div>
        <div class="kpi c5" id="kpi5">
          <div class="num" id="cnt5">0</div>
          <div class="lbl">Front Plate</div>
          <div class="chk" id="chk5" style="color:#64748b">Check Front</div>
        </div>
        <div class="kpi c1" id="kpi1">
          <div class="num" id="cnt1">0</div>
          <div class="lbl">Allen (With Cover)</div>
          <div class="chk" id="chk1" style="color:#64748b">Pending</div>
        </div>
        <div class="kpi c2" id="kpi2">
          <div class="num" id="cnt2">0</div>
          <div class="lbl">Allen (No Cover)</div>
          <div class="chk" id="chk2" style="color:#64748b">Bare Key</div>
        </div>
        <div class="kpi c3" id="kpi3">
          <div class="num" id="cnt3">0</div>
          <div class="lbl">Only Cover</div>
          <div class="chk" id="chk3" style="color:#64748b">Empty Cover</div>
        </div>
        <div class="kpi c4" id="kpi4">
          <div class="num" id="cnt4">0</div>
          <div class="lbl">WIKA Manual</div>
          <div class="chk" id="chk4" style="color:#64748b">Pending</div>
        </div>
      </div>

      <div class="viewer">
        <div id="placeholder" style="color:#64748b;padding:24px;text-align:center">
          Click <b>Start High-Speed Live Camera</b> or upload/select a photo
        </div>
        <div class="stage">
          <video id="webcamVideo" autoplay playsinline muted></video>
          <img id="resultImg" alt="Detection output">
          <canvas id="overlayCanvas"></canvas>
        </div>
      </div>
    </div>

    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px">
        <h2 style="margin:0">Recorded Items Log (<span id="totalRecs">0</span> total)</h2>
        <div class="row-actions">
          <button class="secondary" onclick="window.location.href='/api/records/csv'">Download CSV</button>
          <button class="secondary" style="background:#7f1d1d" onclick="clearRecords()">Clear Log</button>
        </div>
      </div>
      <div style="overflow-x:auto">
        <table>
          <thead><tr><th>#</th><th>Time</th><th>Kit ID</th><th>Source</th><th>Item Detected</th><th>Confidence</th></tr></thead>
          <tbody id="recTable"><tr><td colspan="6" style="color:#64748b">No items recorded yet.</td></tr></tbody>
        </table>
      </div>
    </div>
  </div>
</div>

<script>
let camStream = null, camActive = false;
let latestDetections = [];
let smoothBoxes = {};
let kitSeen = {0: false, 1: false, 2: false, 3: false, 4: false, 5: false};
let sawMissingPlate = false;
let kitNum = 1;
const sendCanvas = document.createElement('canvas');

const COLORS = {
  0: { stroke: '#22c55e', bg: '#15803d' },
  1: { stroke: '#f59e0b', bg: '#b45309' },
  2: { stroke: '#f43f5e', bg: '#be123c' },
  3: { stroke: '#a855f7', bg: '#7e22ce' },
  4: { stroke: '#38bdf8', bg: '#0369a1' },
  5: { stroke: '#14b8a6', bg: '#0f766e' }
};

function updateKitChecklistUI(detections) {
  detections.forEach(d => {
    kitSeen[d.class_id] = true;
    if (d.class_id === 0 && d.plate_status === 'no_plate' && !kitSeen[5]) sawMissingPlate = true;
    if (d.class_id === 5) sawMissingPlate = false;
  });
  [0, 1, 2, 3, 4, 5].forEach(cid => {
    const kpi = document.getElementById('kpi' + cid);
    const chk = document.getElementById('chk' + cid);
    if (kitSeen[cid]) {
      kpi.classList.add('seen');
      chk.textContent = cid === 3 ? '⚠ Empty Cover' : (cid === 5 ? '✓ Plate Present' : '✓ Detected');
      chk.style.color = COLORS[cid].stroke;
    } else if (cid === 5 && sawMissingPlate) {
      kpi.classList.remove('seen');
      chk.textContent = '✗ NO PLATE';
      chk.style.color = '#f59e0b';
    } else {
      kpi.classList.remove('seen');
      chk.textContent = cid === 3 ? 'Empty Cover' : (cid === 2 ? 'Bare Key' : (cid === 5 ? 'Check Front' : 'Pending'));
      chk.style.color = '#64748b';
    }
  });
  const coreCount = (kitSeen[0]?1:0) + (kitSeen[5]?1:0) + (kitSeen[1]?1:0) + (kitSeen[4]?1:0);
  const banner = document.getElementById('kitBanner');
  const badge = document.getElementById('kitBadge');
  document.getElementById('kitTitle').textContent =
    `${document.getElementById('kitSession').value} Packed Kit Checklist (${coreCount} / 4 Checks Verified)`;

  banner.classList.remove('complete', 'warn');
  if (sawMissingPlate && !kitSeen[5]) {
    banner.classList.add('warn');
    badge.textContent = '⚠ FRONT PLATE MISSING';
    badge.style.color = '#fbbf24';
  } else if (kitSeen[3] && !kitSeen[1]) {
    banner.classList.add('warn');
    badge.textContent = '⚠ ONLY COVER (NO ALLEN KEY)';
    badge.style.color = '#c084fc';
  } else if (coreCount === 4) {
    banner.classList.add('complete');
    badge.textContent = '✓ FULL PACKED KIT + PLATE (4/4)';
    badge.style.color = '#4ade80';
  } else {
    badge.textContent = `${coreCount}/4 VERIFIED`;
    badge.style.color = '#fbbf24';
  }
}

function nextKitSession() {
  kitNum++;
  document.getElementById('kitSession').value = 'KIT-' + String(kitNum).padStart(3, '0');
  kitSeen = {0: false, 1: false, 2: false, 3: false, 4: false, 5: false};
  sawMissingPlate = false;
  updateKitChecklistUI([]);
}

async function loadSamplesAndRecords() {
  const sRes = await fetch('/api/samples');
  const sData = await sRes.json();
  const sel = document.getElementById('sampleSelect');
  sData.samples.forEach(s => {
    const opt = document.createElement('option');
    opt.value = s; opt.textContent = s;
    sel.appendChild(opt);
  });
  refreshRecordsUI();
}
loadSamplesAndRecords();

async function refreshRecordsUI() {
  try {
    const r = await fetch('/api/records');
    const d = await r.json();
    document.getElementById('cnt0').textContent = d.counts.flow_detector;
    document.getElementById('cnt1').textContent = d.counts.allen_with_cover;
    document.getElementById('cnt2').textContent = d.counts.allen_without_cover;
    document.getElementById('cnt3').textContent = d.counts.only_cover;
    document.getElementById('cnt4').textContent = d.counts.manual;
    document.getElementById('cnt5').textContent = d.counts.front_plate;
    document.getElementById('totalRecs').textContent = d.counts.total;

    const tb = document.getElementById('recTable');
    if (!d.records || d.records.length === 0) {
      tb.innerHTML = '<tr><td colspan="6" style="color:#64748b">No items recorded yet.</td></tr>';
      return;
    }
    tb.innerHTML = d.records.map(row =>
      `<tr><td>#${row.id}</td><td>${row.recorded_at}</td><td><b>${row.kit_session}</b></td><td>${row.source_mode}</td>` +
      `<td><span class="tag c${row.class_id}">${row.item_name}</span></td><td>${(row.confidence*100).toFixed(1)}%</td></tr>`
    ).join('');
  } catch (e) {}
}

async function manualRecordCurrent() {
  if (!latestDetections || latestDetections.length === 0) {
    alert('No detected items in the current frame to record.');
    return;
  }
  await fetch('/api/record_manual', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      kit_session: document.getElementById('kitSession').value,
      source: camActive ? 'manual_cam_snap' : 'manual_photo',
      detections: latestDetections
    })
  });
  refreshRecordsUI();
}

async function clearRecords() {
  if (!confirm('Clear all recorded items from database?')) return;
  await fetch('/api/records/clear', { method: 'POST' });
  kitSeen = {0: false, 1: false, 2: false, 3: false, 4: false, 5: false};
  sawMissingPlate = false;
  updateKitChecklistUI([]);
  refreshRecordsUI();
}

function drawFastBoxes(videoEl, detections, inferMs) {
  const canvas = document.getElementById('overlayCanvas');
  const vw = videoEl.videoWidth, vh = videoEl.videoHeight;
  if (!vw || !vh) return;
  if (canvas.width !== vw || canvas.height !== vh) { canvas.width = vw; canvas.height = vh; }
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, vw, vh);

  ctx.fillStyle = 'rgba(11, 17, 32, 0.84)';
  ctx.fillRect(10, 10, 345, 32);
  ctx.fillStyle = '#34d399';
  ctx.font = 'bold 13.5px Segoe UI, sans-serif';
  ctx.fillText(`v6 Live 60 FPS | ML: ${inferMs} ms | Items: ${detections.length}`, 18, 31);

  const activeKeys = new Set();
  detections.forEach((d, idx) => {
    const key = d.class_id + '_' + idx;
    activeKeys.add(key);
    let [x1, y1, x2, y2] = d.bbox;
    if (smoothBoxes[key]) {
      const p = smoothBoxes[key];
      const alpha = 0.68;
      x1 = p[0] * (1 - alpha) + x1 * alpha;
      y1 = p[1] * (1 - alpha) + y1 * alpha;
      x2 = p[2] * (1 - alpha) + x2 * alpha;
      y2 = p[3] * (1 - alpha) + y2 * alpha;
    }
    smoothBoxes[key] = [x1, y1, x2, y2];

    const isNoPlate = (d.class_id === 0 && d.plate_status === 'no_plate');
    const pal = isNoPlate ? { stroke: '#eab308', bg: '#a16207' } : (COLORS[d.class_id] || COLORS[0]);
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
    btn.innerText = 'Start High-Speed Live Camera';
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
        sendCanvas.width = sw;
        sendCanvas.height = sh;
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
              conf_plate: Math.max(0.60, fdThr - 0.05),
              conf_ak: akThr,
              conf_cover: akThr,
              conf_man: document.getElementById('mnConf').value / 100.0,
              auto_record: document.getElementById('autoRecord').checked,
              kit_session: document.getElementById('kitSession').value
            })
          });
          const out = await res.json();
          if (camActive) {
            latestDetections = out.detections || [];
            drawFastBoxes(video, latestDetections, out.inference_ms);
            document.getElementById('perfStats').innerText =
              `ML Boxing Speed: ${out.inference_ms} ms | Active Targets: ${latestDetections.length}`;
            if (latestDetections.length > 0) updateKitChecklistUI(latestDetections);
            if (out.recorded_new > 0) refreshRecordsUI();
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
  document.getElementById('perfStats').innerText = 'Analyzing image...';
  const fdThr = document.getElementById('fdConf').value / 100.0;
  const akThr = document.getElementById('akConf').value / 100.0;
  const res = await fetch('/api/detect', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      image_b64: b64Data,
      source: sourceName,
      conf_fd: fdThr,
      conf_plate: Math.max(0.60, fdThr - 0.05),
      conf_ak: akThr,
      conf_cover: akThr,
      conf_man: document.getElementById('mnConf').value / 100.0,
      auto_record: document.getElementById('autoRecord').checked,
      kit_session: document.getElementById('kitSession').value
    })
  });
  const out = await res.json();
  if (out.annotated_b64) {
    latestDetections = out.detections || [];
    const img = document.getElementById('resultImg');
    img.src = 'data:image/jpeg;base64,' + out.annotated_b64;
    img.style.display = 'block';
    document.getElementById('placeholder').style.display = 'none';
    document.getElementById('perfStats').innerText =
      `Analyzed in ${out.inference_ms} ms | Found ${latestDetections.length} item(s)`;
    if (latestDetections.length > 0) updateKitChecklistUI(latestDetections);
    if (out.recorded_new > 0) refreshRecordsUI();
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
  const ar = document.getElementById('autoRecord').checked ? 1 : 0;
  const ks = encodeURIComponent(document.getElementById('kitSession').value);
  const res = await fetch(`/api/run_sample?name=${encodeURIComponent(name)}&conf_fd=${fd}&conf_ak=${ak}&conf_man=${mn}&auto_record=${ar}&kit_session=${ks}`);
  const out = await res.json();
  if (out.annotated_b64) {
    latestDetections = out.detections || [];
    const img = document.getElementById('resultImg');
    img.src = 'data:image/jpeg;base64,' + out.annotated_b64;
    img.style.display = 'block';
    document.getElementById('placeholder').style.display = 'none';
    document.getElementById('perfStats').innerText =
      `Sample analyzed in ${out.inference_ms} ms | Found ${latestDetections.length} item(s)`;
    if (latestDetections.length > 0) updateKitChecklistUI(latestDetections);
    if (out.recorded_new > 0) refreshRecordsUI();
  }
}
</script>
</body>
</html>
"""


def run_static_detection(img_bgr, conf_fd, conf_plate, conf_ak, conf_cover, conf_man, source_name, auto_record=False, kit_session="KIT-001"):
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

    vis = annotate_frame_v6(img_bgr, dets)
    _, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    b64_out = base64.b64encode(buf.tobytes()).decode("ascii")

    rec_count = insert_recorded_items(dets, source_name, kit_session) if (auto_record and dets) else 0
    return {
        "inference_ms": dt_ms,
        "proposals": n_props,
        "detections": dets,
        "recorded_new": rec_count,
        "annotated_b64": b64_out,
    }


def run_webcam_boxes_only(img_bgr, orig_w, orig_h, conf_fd, conf_plate, conf_ak, conf_cover, conf_man, auto_record=True, kit_session="KIT-001"):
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

    h, w = img_bgr.shape[:2]
    sx, sy = float(orig_w) / float(w), float(orig_h) / float(h)
    for d in raw_dets:
        x1, y1, x2, y2 = d["bbox"]
        d["bbox"] = [int(round(x1 * sx)), int(round(y1 * sy)), int(round(x2 * sx)), int(round(y2 * sy))]

    stable_dets = []
    for d in raw_dets:
        if d["confidence"] >= 0.78 or any(
            p["class_id"] == d["class_id"] and compute_iou(p["bbox"], d["bbox"]) >= 0.25
            for p in PREV_WEBCAM_DETS
        ):
            stable_dets.append(d)
    PREV_WEBCAM_DETS = raw_dets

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
            rec_count = insert_recorded_items(to_record, "live_camera", kit_session)

    return {
        "inference_ms": dt_ms,
        "proposals": n_props,
        "detections": stable_dets,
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
            self._send_json({"status": "ok", "engine": "v6.0-packed-kit-plate", "classes": list(SHORT_LABELS.values())})
        elif parsed.path == "/api/records":
            self._send_json(query_records_summary(limit=30))
        elif parsed.path == "/api/records/csv":
            csv_data = export_records_csv().encode("utf-8")
            self.send_response(200)
            self._send_cors_headers()
            self.send_header("Content-Type", "text/csv; charset=utf-8")
            self.send_header("Content-Disposition", 'attachment; filename="wika_recorded_items_v6.csv"')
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
            conf_plate = float(qs.get("conf_plate", [str(max(0.60, conf_fd - 0.05))])[0])
            conf_ak = float(qs.get("conf_ak", ["0.68"])[0])
            conf_cover = float(qs.get("conf_cover", [str(conf_ak)])[0])
            conf_man = float(qs.get("conf_man", ["0.74"])[0])
            auto_rec = qs.get("auto_record", ["0"])[0] == "1"
            kit_sess = qs.get("kit_session", ["KIT-001"])[0]
            folder_map = {"packed/": PACKED_DIR, "audit/": AUDIT_DIR, "kit/": KIT_DIR, "calib/": CALIB_DIR, "multi/": SYNTH_DIR, "raw/": RAW_DIR}
            folder = next((v for k, v in folder_map.items() if name.startswith(k)), RAW_DIR)
            img = cv2.imread(os.path.join(folder, os.path.basename(name)))
            if img is None:
                self._send_json({"error": "Sample not found"}, 404)
                return
            self._send_json(run_static_detection(img, conf_fd, conf_plate, conf_ak, conf_cover, conf_man, os.path.basename(name), auto_rec, kit_sess))
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}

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
            n = insert_recorded_items(body.get("detections", []), body.get("source", "manual"), body.get("kit_session", "KIT-001"))
            self._send_json({"recorded": n})
            return

        raw_bytes = base64.b64decode(body["image_b64"])
        img = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            self._send_json({"error": "Invalid image"}, 400)
            return

        conf_fd = float(body.get("conf_fd", 0.76))
        conf_plate = float(body.get("conf_plate", max(0.60, conf_fd - 0.05)))
        conf_ak = float(body.get("conf_ak", 0.68))
        conf_cover = float(body.get("conf_cover", conf_ak))
        conf_man = float(body.get("conf_man", 0.74))
        auto_rec = bool(body.get("auto_record", True))
        kit_sess = str(body.get("kit_session", "KIT-001"))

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
    parser = argparse.ArgumentParser(description="WIKA v6 Packed Kit & Front-Plate ML Web App")
    parser.add_argument("--host", default=default_host)
    parser.add_argument("--port", type=int, default=default_port)
    args = parser.parse_args()

    server = ExclusiveThreadingHTTPServer((args.host, args.port), DetectorHandler)
    print("\n============================================================")
    print(" WIKA ML Kit Inspector v6 (6-Class Packed + Front Plate):")
    print(f"   http://{args.host}:{args.port}")
    print("============================================================\n")
    server.serve_forever()


if __name__ == "__main__":
    main()
