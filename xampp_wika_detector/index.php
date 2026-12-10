<?php
/**
 * XAMPP Apache + MySQL Dashboard for WIKA Full-Set QC Approval, Red/Green Light & Screenshot System (v7)
 * Access via: http://localhost:8080/xampp_wika_detector/
 */
?>
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>WIKA Full-Set QC Approval &amp; Red/Green Traffic-Light Portal — XAMPP</title>
<style>
  :root {
    --bg: #0f172a; --card: #1e293b; --border: #334155;
    --text: #f8fafc; --muted: #94a3b8;
    --green: #22c55e; --teal: #14b8a6; --amber: #f59e0b; --rose: #f43f5e; --purple: #a855f7; --cyan: #38bdf8;
    --blue: #3b82f6; --red: #ef4444;
  }
  * { box-sizing: border-box; font-family: 'Segoe UI', system-ui, sans-serif; }
  body { margin: 0; background: var(--bg); color: var(--text); padding: 18px; }
  .topbar { max-width: 1400px; margin: 0 auto 16px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }
  h1 { margin: 0; font-size: 1.34rem; }
  .pills { display: flex; gap: 10px; flex-wrap: wrap; }
  .pill { padding: 6px 12px; border-radius: 999px; font-size: 0.81rem; font-weight: 600; background: #334155; }
  .pill.ok { background: #15803d; }
  .pill.err { background: #b91c1c; }
  .layout { max-width: 1400px; margin: 0 auto; display: grid; grid-template-columns: 360px 1fr; gap: 18px; }
  @media (max-width: 980px) { .layout { grid-template-columns: 1fr; } }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 16px; }
  h2 { margin-top: 0; font-size: 1.02rem; }
  button { background: var(--blue); color: white; border: none; padding: 10px 14px; border-radius: 8px; font-weight: 600; cursor: pointer; width: 100%; margin-bottom: 8px; }
  button.cam-active { background: var(--red); }
  button.next-btn { background: #059669; }
  button.secondary { background: #334155; }
  .dropzone { border: 2px dashed #475569; border-radius: 10px; padding: 16px 12px; text-align: center; cursor: pointer; margin-bottom: 12px; }
  label { display: block; font-size: 0.81rem; color: var(--muted); margin: 8px 0 3px; }
  input[type=range] { width: 100%; }

  /* Industrial Red / Green Traffic Light + Approved Sets Counter */
  .qc-beacon {
    display: grid; grid-template-columns: auto 1fr auto; align-items: center; gap: 16px;
    padding: 14px 18px; border-radius: 12px; margin-bottom: 14px;
    border: 2px solid #ef4444; background: rgba(239, 68, 68, 0.14); transition: 0.22s;
  }
  .qc-beacon.green {
    border-color: #22c55e; background: rgba(34, 197, 94, 0.18);
  }
  .traffic-housing {
    display: flex; align-items: center; gap: 10px; background: #090d16;
    padding: 8px 13px; border-radius: 999px; border: 1px solid #334155;
  }
  .lamp { width: 34px; height: 34px; border-radius: 50%; background: #27303f; transition: 0.2s; }
  .lamp.red.on { background: #ef4444; box-shadow: 0 0 26px #ef4444, 0 0 8px #fca5a5 inset; }
  .lamp.green.on { background: #22c55e; box-shadow: 0 0 28px #22c55e, 0 0 8px #bbf7d0 inset; }
  .set-counter-box {
    background: #090d16; border: 1px solid #334155; border-radius: 10px;
    padding: 8px 18px; text-align: center; min-width: 142px;
  }
  .set-counter-box .big { font-size: 2.0rem; font-weight: 900; color: #4ade80; line-height: 1.05; }
  .set-counter-box .sub { font-size: 0.72rem; color: var(--muted); font-weight: 700; text-transform: uppercase; }

  .req-pills { display: flex; flex-wrap: wrap; gap: 7px; margin-top: 7px; }
  .req-pill {
    padding: 4px 10px; border-radius: 999px; font-size: 0.77rem; font-weight: 700;
    background: rgba(239,68,68,0.22); color: #fca5a5; border: 1px solid rgba(239,68,68,0.45);
  }
  .req-pill.ok {
    background: rgba(34,197,94,0.22); color: #86efac; border-color: rgba(34,197,94,0.45);
  }

  .kpis { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; margin-top: 12px; }
  .kpi { background: #0f172a; border-radius: 10px; padding: 8px 6px; text-align: center; border-bottom: 3px solid var(--green); }
  .kpi.pl  { border-bottom-color: var(--teal); }
  .kpi.akc { border-bottom-color: var(--amber); }
  .kpi.akb { border-bottom-color: var(--rose); }
  .kpi.oc  { border-bottom-color: var(--purple); }
  .kpi.mn  { border-bottom-color: var(--cyan); }
  .kpi .num { font-size: 1.32rem; font-weight: 700; }

  .viewer {
    background: #090d16; border-radius: 10px; min-height: 420px; display: flex; align-items: center;
    justify-content: center; overflow: hidden; border: 3px solid #ef4444; transition: 0.2s;
  }
  .viewer.green { border-color: #22c55e; box-shadow: 0 0 26px rgba(34,197,94,0.24); }
  .stage { position: relative; display: inline-block; max-width: 100%; }
  #webcamVideo, #resultImg { max-width: 100%; max-height: 520px; display: none; border-radius: 6px; }
  #overlayCanvas { position: absolute; top: 0; left: 0; width: 100%; height: 100%; pointer-events: none; display: none; }

  .shots-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(215px, 1fr)); gap: 12px; margin-top: 10px; }
  .shot-card { background: #0f172a; border: 1px solid #15803d; border-radius: 10px; overflow: hidden; }
  .shot-card img { width: 100%; height: 135px; object-fit: cover; display: block; cursor: pointer; }
  .shot-meta { padding: 7px 10px; font-size: 0.76rem; display: flex; justify-content: space-between; align-items: center; }

  table { width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 0.83rem; }
  th, td { text-align: left; padding: 7px 9px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); }
  a { color: #60a5fa; text-decoration: none; }
</style>
</head>
<body>
<div class="topbar">
  <div>
    <h1>WIKA Full-Set QC Approval, Red/Green Traffic Light &amp; Auto-Screenshot Portal (v7)</h1>
    <div style="font-size:0.82rem;color:#94a3b8">
      Full Set = <b style="color:#4ade80">Flow Detector + Front Plate</b> +
      <b style="color:#fbbf24">Allen Key (With Cover)</b> +
      <b style="color:#38bdf8">WIKA Manual</b> &rarr; Auto-Screenshot + <b style="color:#4ade80">GREEN LIGHT</b> + Approved Count +1
    </div>
  </div>
  <div class="pills">
    <span id="mlPill" class="pill" style="cursor:pointer" onclick="autoStartML()">Python ML (:8098): Checking...</span>
    <span id="dbPill" class="pill">XAMPP MySQL (:3306): Checking...</span>
    <a href="/wika-flowswitch-dashboard/" target="_blank" class="pill" style="color:white;background:#2563eb">Flowswitch Dashboard &rarr;</a>
    <a href="/phpmyadmin/index.php?route=/sql&db=wika_ml_db&table=approved_sets" target="_blank" class="pill" style="color:white">phpMyAdmin (Approved Sets) &rarr;</a>
  </div>
</div>

<div class="layout">
  <div class="card">
    <h2>QC Set Controls</h2>
    <button id="camBtn" onclick="toggleWebcam()">Start Live QC Set Camera</button>
    <button class="next-btn" onclick="armNextSet()">&rarr; Arm / Inspect Next Set</button>
    <div class="dropzone" onclick="document.getElementById('fileInput').click()">
      <strong>Upload / Drop Full-Set Photo</strong><br>
      <span style="font-size:0.77rem;color:#94a3b8">Checks Red/Green Set Approval &amp; saves screenshot</span>
      <input type="file" id="fileInput" accept="image/*" style="display:none">
    </div>

    <label>Flow Detector &amp; Front Plate Threshold: <span id="fdVal">76%</span></label>
    <input type="range" id="fdConf" min="40" max="98" value="76" oninput="document.getElementById('fdVal').innerText=this.value+'%'">
    <label>Allen Key &amp; Cover Threshold: <span id="akVal">68%</span></label>
    <input type="range" id="akConf" min="40" max="98" value="68" oninput="document.getElementById('akVal').innerText=this.value+'%'">
    <label>WIKA Manual Threshold: <span id="mnVal">74%</span></label>
    <input type="range" id="mnConf" min="40" max="98" value="74" oninput="document.getElementById('mnVal').innerText=this.value+'%'">

    <div style="display:flex;gap:8px;margin-top:10px">
      <button class="secondary" style="margin:0" onclick="window.open(ML_API + '/api/records/csv')">Export CSV</button>
      <button class="secondary" style="margin:0;background:#7f1d1d" onclick="resetSetCounter()">Reset All Data (0)</button>
    </div>

    <div class="kpis">
      <div class="kpi"><div class="num" id="fdCount">0</div><div style="font-size:0.72rem;color:#94a3b8">Flow Detector</div></div>
      <div class="kpi pl"><div class="num" id="plateCount">0</div><div style="font-size:0.72rem;color:#94a3b8">Front Plate</div></div>
      <div class="kpi akc"><div class="num" id="akCovCount">0</div><div style="font-size:0.72rem;color:#94a3b8">Allen (With Cover)</div></div>
      <div class="kpi akb"><div class="num" id="akBareCount">0</div><div style="font-size:0.72rem;color:#94a3b8">Allen (No Cover)</div></div>
      <div class="kpi oc"><div class="num" id="onlyCovCount">0</div><div style="font-size:0.72rem;color:#94a3b8">Only Cover (Empty)</div></div>
      <div class="kpi mn"><div class="num" id="mnCount">0</div><div style="font-size:0.72rem;color:#94a3b8">WIKA Manual</div></div>
    </div>
  </div>

  <div style="display:flex;flex-direction:column;gap:18px">
    <div class="card">
      <!-- RED / GREEN TRAFFIC LIGHT + APPROVED SETS COUNTER -->
      <div class="qc-beacon" id="qcBeacon">
        <div class="traffic-housing">
          <div class="lamp red on" id="redLamp" title="RED: Missing Part — Do Not Pack!"></div>
          <div class="lamp green" id="greenLamp" title="GREEN: Full Set Approved!"></div>
        </div>
        <div>
          <div id="qcHeadline" style="font-size:1.06rem;font-weight:800;color:#fca5a5">
            🔴 RED LIGHT — STEP 1/2: DETECT ALL 3 PARTS FIRST (Flow Detector + Allen Key With Cover + Manual)
          </div>
          <div class="req-pills">
            <span class="req-pill" id="pillFD">✗ 1. Flow Detector</span>
            <span class="req-pill" id="pillAK">✗ 2. Allen Key (With Cover)</span>
            <span class="req-pill" id="pillMN">✗ 3. WIKA Manual</span>
            <span class="req-pill" id="pillPL">⋯ Step 2: Front Plate</span>
          </div>
          <div id="perfStats" style="font-size:0.79rem;color:#94a3b8;margin-top:5px">Ready.</div>
        </div>
        <div class="set-counter-box">
          <div class="big" id="approvedSetsNum">0</div>
          <div class="sub">Approved Sets</div>
        </div>
      </div>

      <div class="viewer" id="viewerBox">
        <div id="placeholder" style="color:#64748b;padding:24px;text-align:center">
          Start <b>Live QC Set Camera</b> or upload a set photo.<br>
          <span style="font-size:0.82rem">Holds <b style="color:#f87171">RED</b> and flags missing parts until all 3 parts + Front Plate are present, then shows <b style="color:#4ade80">GREEN</b> &amp; captures screenshot!</span>
        </div>
        <div class="stage">
          <video id="webcamVideo" autoplay playsinline muted></video>
          <img id="resultImg" alt="Detection result">
          <canvas id="overlayCanvas"></canvas>
        </div>
      </div>
    </div>

    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center">
        <h2 style="margin:0">Approved Set Screenshots (`wika_ml_db.approved_sets` — <span id="archCount">0</span> approved)</h2>
        <span style="font-size:0.78rem;color:#94a3b8">Click any screenshot to view full QC proof</span>
      </div>
      <div class="shots-grid" id="shotsGrid">
        <div style="color:#64748b;font-size:0.85rem">No sets approved yet.</div>
      </div>
    </div>

    <div class="card">
      <h2>XAMPP MySQL Part Detection Log (`wika_ml_db.detection_logs`)</h2>
      <table>
        <thead><tr><th>ID</th><th>Timestamp</th><th>Source</th><th>Detected Object</th><th>Confidence</th><th>Bounding Box</th></tr></thead>
        <tbody id="sqlRows"><tr><td colspan="6" style="color:#64748b">Loading MySQL records...</td></tr></tbody>
      </table>
    </div>
  </div>
</div>

<script>
const ML_API = 'http://127.0.0.1:8098';
let camStream = null, camActive = false, lastSqlLogTs = 0, resetLockUntil = 0;
const sendCanvas = document.createElement('canvas');

const STROKE_COLS = {0: '#22c55e', 1: '#f59e0b', 2: '#f43f5e', 3: '#a855f7', 4: '#38bdf8', 5: '#14b8a6'};
const BG_COLS     = {0: '#15803d', 1: '#b45309', 2: '#be123c', 3: '#7e22ce', 4: '#0369a1', 5: '#0f766e'};
const TEXT_COLS   = {0: '#4ade80', 1: '#fbbf24', 2: '#fb7185', 3: '#c084fc', 4: '#38bdf8', 5: '#2dd4bf'};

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
    el.className = 'req-pill';
    el.style.background = 'rgba(245,158,11,0.24)';
    el.style.color = '#fde68a';
    el.style.borderColor = '#f59e0b';
    el.textContent = '➜ SHOW ' + label.toUpperCase() + ' NOW!';
    return;
  } else {
    el.className = 'req-pill';
    el.textContent = '✗ ' + label;
  }
  el.style.background = '';
  el.style.color = '';
  el.style.borderColor = '';
}

async function applyQcStatusUI(qc, sourceMode) {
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

  if (qc.newly_approved && qc.approved_set) {
    playApprovalChime();
    try {
      await fetch('api_log.php', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
          action: 'log_approved_set',
          set_code: qc.approved_set.set_code,
          source: sourceMode || 'live_webcam',
          screenshot_file: qc.approved_set.screenshot_file,
          screenshot_b64: qc.approved_set.screenshot_b64,
          items_verified: qc.approved_set.items_verified
        })
      });
    } catch (e) {}
    checkStatusAndLoadLogs();
  }
}

async function armNextSet() {
  try {
    const r = await fetch(ML_API + '/api/qc/next_set', { method: 'POST' });
    const d = await r.json();
    applyQcStatusUI({
      light: 'RED',
      approved_count: d.approved_count,
      checks: {flow_detector: false, front_plate: false, allen_with_cover: false, manual: false},
      status_message: `Armed for ${d.next_set_code} — place Flow Detector (With Plate), Allen Key (With Cover) & Manual`
    });
  } catch (e) {}
}

async function resetSetCounter() {
  if (!confirm('Reset ALL data (Approved Sets, All 6 Part Counters, MySQL Logs & Screenshots) back to 0?')) return;
  resetLockUntil = Date.now() + 2400;
  lastSqlLogTs = Date.now() + 2400;
  try { await fetch(ML_API + '/api/qc/reset_sets', { method: 'POST' }); } catch (e) {}
  try { await fetch(ML_API + '/api/records/clear', { method: 'POST' }); } catch (e) {}
  try {
    await fetch('api_log.php', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ action: 'reset_all' })
    });
  } catch (e) {}

  ['approvedSetsNum', 'archCount', 'fdCount', 'plateCount', 'akCovCount', 'akBareCount', 'onlyCovCount', 'mnCount'].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.textContent = '0';
  });
  document.getElementById('shotsGrid').innerHTML = '<div style="color:#64748b;font-size:0.85rem">All data reset to 0 — show all 3 parts then Front Plate to approve SET-001.</div>';
  document.getElementById('sqlRows').innerHTML = '<tr><td colspan="6" style="color:#64748b">No detections logged yet (all data reset to 0).</td></tr>';
  await applyQcStatusUI({
    light: 'RED',
    step: 1,
    saw_no_plate: false,
    approved_count: 0,
    checks: {flow_detector: false, front_plate: false, allen_with_cover: false, manual: false},
    status_message: 'ALL DATA RESET TO 0 — STEP 1/2: DETECT ALL 3 PARTS FIRST FOR SET-001'
  });
  await checkStatusAndLoadLogs();
}

let autoStartAttempted = false;
async function autoStartML() {
  const p = document.getElementById('mlPill');
  p.textContent = 'Python ML: Starting background engine...';
  try {
    await fetch('start_ml.php');
    setTimeout(checkStatusAndLoadLogs, 3500);
  } catch (e) {}
}

async function checkStatusAndLoadLogs() {
  let mlSets = null;
  try {
    const r = await fetch(ML_API + '/api/approved_sets');
    mlSets = await r.json();
    const p = document.getElementById('mlPill');
    p.textContent = 'Python ML (:8098): Online (v7 QC Set Engine)';
    p.className = 'pill ok';
  } catch (e) {
    const p = document.getElementById('mlPill');
    p.textContent = 'Python ML: Starting... (Click to retry)';
    p.className = 'pill err';
    if (!autoStartAttempted) {
      autoStartAttempted = true;
      autoStartML();
    }
  }

  try {
    const r = await fetch('api_log.php');
    const d = await r.json();
    const p = document.getElementById('dbPill');
    if (d.mysql_ok) {
      p.textContent = 'XAMPP MySQL (:3306): Connected';
      p.className = 'pill ok';
      document.getElementById('fdCount').textContent = d.counts.fd || 0;
      document.getElementById('plateCount').textContent = d.counts.plate || 0;
      document.getElementById('akCovCount').textContent = d.counts.ak_cov || 0;
      document.getElementById('akBareCount').textContent = d.counts.ak_bare || 0;
      document.getElementById('onlyCovCount').textContent = d.counts.only_cov || 0;
      document.getElementById('mnCount').textContent = d.counts.mn || 0;

      const setsList = (d.approved_sets && d.approved_sets.length > 0) ? d.approved_sets : ((mlSets && mlSets.approved_sets) || []);
      const totalApproved = Math.max(d.approved_count || 0, (mlSets && mlSets.approved_count) || 0);
      document.getElementById('approvedSetsNum').textContent = totalApproved;
      document.getElementById('archCount').textContent = totalApproved;

      const grid = document.getElementById('shotsGrid');
      if (setsList.length === 0) {
        grid.innerHTML = '<div style="color:#64748b;font-size:0.85rem">No sets approved yet — show Flow Detector (With Plate) + Allen Key (With Cover) + Manual.</div>';
      } else {
        grid.innerHTML = setsList.map(s => {
          const url = ML_API + '/api/approved_sets/image/' + encodeURIComponent(s.screenshot_file);
          return `<div class="shot-card">
            <a href="${url}" target="_blank"><img src="${url}" alt="${s.set_code}"></a>
            <div class="shot-meta"><b style="color:#4ade80">✓ ${s.set_code}</b><span style="color:#94a3b8">${s.approved_at}</span></div>
          </div>`;
        }).join('');
      }

      const tb = document.getElementById('sqlRows');
      if (d.logs.length === 0) {
        tb.innerHTML = '<tr><td colspan="6" style="color:#64748b">No detections logged yet.</td></tr>';
      } else {
        tb.innerHTML = d.logs.map(row =>
          `<tr><td>#${row.id}</td><td>${row.detected_at}</td><td>${row.source_mode}</td>` +
          `<td style="font-weight:600;color:${TEXT_COLS[row.class_id]||'#fff'}">${row.object_name}</td>` +
          `<td>${(row.confidence*100).toFixed(1)}%</td><td><code>${row.bbox_xyxy}</code></td></tr>`
        ).join('');
      }
    } else {
      p.textContent = 'XAMPP MySQL: Start MySQL in XAMPP!';
      p.className = 'pill err';
    }
  } catch (e) {}
}
checkStatusAndLoadLogs();
setInterval(checkStatusAndLoadLogs, 4000);

async function logToMySQL(source, detections) {
  if (!detections || detections.length === 0) return;
  const now = Date.now();
  if (now < resetLockUntil) return;
  if (source === 'live_webcam' && now - lastSqlLogTs < 2000) return;
  lastSqlLogTs = now;
  await fetch('api_log.php', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ source, detections })
  });
}

function drawOverlay(videoEl, detections, ms, qc) {
  const c = document.getElementById('overlayCanvas');
  const vw = videoEl.videoWidth, vh = videoEl.videoHeight;
  if (!vw || !vh) return;
  if (c.width !== vw || c.height !== vh) { c.width = vw; c.height = vh; }
  const ctx = c.getContext('2d');
  ctx.clearRect(0, 0, vw, vh);

  const isGreen = qc && qc.light === 'GREEN';
  const isStep2Prompt = (!isGreen && qc && qc.step === 2 && !qc.saw_no_plate);
  ctx.fillStyle = isGreen ? 'rgba(20,83,45,0.90)' : (isStep2Prompt ? 'rgba(146,64,14,0.92)' : 'rgba(127,29,29,0.88)');
  ctx.fillRect(10, 10, Math.min(vw - 20, 620), 36);
  ctx.fillStyle = isGreen ? '#4ade80' : (isStep2Prompt ? '#fde047' : '#fca5a5');
  ctx.font = 'bold 14px Segoe UI, sans-serif';
  const hud = isGreen
    ? `GREEN — ${qc.active_set_code} APPROVED & SCREENSHOT SAVED! (Approved Sets: ${qc.approved_count})`
    : (isStep2Prompt
        ? `✓ 3/3 PARTS DETECTED — STEP 2/2: NOW TURN & SHOW FRONT PLATE!`
        : `RED (STEP ${qc && qc.step ? qc.step : 1}/2) — MISSING: ${(qc && qc.missing_parts && qc.missing_parts.length) ? qc.missing_parts.join(', ') : 'Show 3 Parts'}`);
  ctx.fillText(hud, 18, 33);

  detections.forEach(d => {
    const [x1, y1, x2, y2] = d.bbox;
    const isNoPlate = (d.class_id === 0 && d.plate_status === 'no_plate');
    ctx.strokeStyle = isNoPlate ? '#ef4444' : (STROKE_COLS[d.class_id] || '#22c55e');
    ctx.lineWidth = 4;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const lbl = `${d.short_label}: ${(d.confidence*100).toFixed(1)}%`;
    ctx.font = 'bold 14px Segoe UI, sans-serif';
    const tw = ctx.measureText(lbl).width;
    const ty = (d.class_id === 5) ? Math.min(vh - 26, y2 + 4) : Math.max(0, y1 - 27);
    ctx.fillStyle = isNoPlate ? '#991b1b' : (BG_COLS[d.class_id] || '#15803d');
    ctx.fillRect(x1, ty, tw + 16, 25);
    ctx.fillStyle = '#fff';
    ctx.fillText(lbl, x1 + 8, ty + 17);
  });
}

async function toggleWebcam() {
  const video = document.getElementById('webcamVideo');
  const btn = document.getElementById('camBtn');
  if (camActive) {
    camActive = false;
    if (camStream) camStream.getTracks().forEach(t => t.stop());
    video.style.display = 'none';
    document.getElementById('overlayCanvas').style.display = 'none';
    document.getElementById('placeholder').style.display = 'block';
    btn.textContent = 'Start Live QC Set Camera';
    btn.classList.remove('cam-active');
    return;
  }
  camStream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 960 }, height: { ideal: 540 } } });
  video.srcObject = camStream;
  camActive = true;
  document.getElementById('placeholder').style.display = 'none';
  document.getElementById('resultImg').style.display = 'none';
  video.style.display = 'block';
  document.getElementById('overlayCanvas').style.display = 'block';
  btn.textContent = 'Stop Live Camera';
  btn.classList.add('cam-active');

  const loop = async () => {
    if (!camActive) return;
    if (video.videoWidth > 0) {
      const sc = Math.min(1.0, 608.0 / video.videoWidth);
      sendCanvas.width = Math.round(video.videoWidth * sc);
      sendCanvas.height = Math.round(video.videoHeight * sc);
      sendCanvas.getContext('2d').drawImage(video, 0, 0, sendCanvas.width, sendCanvas.height);
      const b64 = sendCanvas.toDataURL('image/jpeg', 0.72).split(',')[1];
      try {
        const fdThr = document.getElementById('fdConf').value / 100.0;
        const akThr = document.getElementById('akConf').value / 100.0;
        const res = await fetch(ML_API + '/api/detect_boxes', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({
            image_b64: b64, orig_w: video.videoWidth, orig_h: video.videoHeight,
            conf_fd: fdThr,
            conf_plate: Math.max(0.60, fdThr - 0.08),
            conf_ak: akThr,
            conf_cover: akThr,
            conf_man: document.getElementById('mnConf').value / 100.0,
            auto_record: true
          })
        });
        const out = await res.json();
        if (camActive && Date.now() >= resetLockUntil) {
          drawOverlay(video, out.detections || [], out.inference_ms, out.qc_set);
          await applyQcStatusUI(out.qc_set, 'live_webcam');
          document.getElementById('perfStats').textContent = `ML Latency: ${out.inference_ms} ms | Targets: ${(out.detections||[]).length}`;
          logToMySQL('live_webcam', out.detections);
        }
      } catch (e) {}
    }
    if (camActive) requestAnimationFrame(() => setTimeout(loop, 15));
  };
  setTimeout(loop, 250);
}

document.getElementById('fileInput').addEventListener('change', e => {
  const f = e.target.files[0];
  if (!f) return;
  const r = new FileReader();
  r.onload = async ev => {
    if (camActive) toggleWebcam();
    const b64 = ev.target.result.split(',')[1];
    const fdThr = document.getElementById('fdConf').value / 100.0;
    const akThr = document.getElementById('akConf').value / 100.0;
    const res = await fetch(ML_API + '/api/detect', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        image_b64: b64, source: f.name,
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
      await applyQcStatusUI(out.qc_set, 'upload:' + f.name);
      document.getElementById('perfStats').textContent = `Photo analyzed in ${out.inference_ms} ms (${out.detections.length} objects)`;
      logToMySQL('upload:' + f.name, out.detections);
    }
  };
  r.readAsDataURL(f);
});
</script>
</body>
</html>
