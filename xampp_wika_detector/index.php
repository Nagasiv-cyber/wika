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
  .req-pill.ask {
    background: rgba(245,158,11,0.26); color: #fde68a; border-color: #f59e0b; box-shadow: 0 0 14px rgba(245,158,11,0.38);
  }
  .req-pill.wait {
    background: rgba(51,65,85,0.45); color: #94a3b8; border-color: #475569;
  }
  .timer-wrap {
    margin-top: 8px; display: flex; align-items: center; gap: 10px;
  }
  .timer-track {
    flex: 1; height: 9px; background: #090d16; border-radius: 999px; overflow: hidden; border: 1px solid #334155;
  }
  .timer-fill {
    height: 100%; width: 100%; background: linear-gradient(90deg, #22c55e, #38bdf8); transition: width 0.18s linear;
  }
  .timer-badge {
    font-size: 0.79rem; font-weight: 800; color: #38bdf8; min-width: 138px; text-align: right;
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
    <h1>WIKA 4-Stage 30s Employee Image-Segmentation QC Portal (v8)</h1>
    <div style="font-size:0.82rem;color:#94a3b8">
      30s Sequential Flow: <b style="color:#4ade80">1. Flow Detector</b> &rarr;
      <b style="color:#fbbf24">2. Allen Key (In Cover)</b> &rarr;
      <b style="color:#38bdf8">3. WIKA Manual</b> &rarr;
      <b style="color:#2dd4bf">4. Front Plate</b> &rarr; <b style="color:#4ade80">GREEN LIGHT + Segmented Screenshot</b>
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
          <div id="qcHeadline" style="font-size:1.05rem;font-weight:800;color:#fde047">
            🟡 GUIDED CHECK — STAGE 1/4: SHOW FLOW DETECTOR TO START 30s SEGMENTATION CHECK
          </div>
          <div class="req-pills">
            <span class="req-pill ask" id="pillFD">&rarr; 1. Flow Detector</span>
            <span class="req-pill wait" id="pillAK">&hellip; 2. Allen Key (In Cover)</span>
            <span class="req-pill wait" id="pillMN">&hellip; 3. WIKA Manual</span>
            <span class="req-pill wait" id="pillPL">&hellip; 4. Front Plate</span>
          </div>
          <div class="timer-wrap">
            <div class="timer-track"><div class="timer-fill" id="timerFill"></div></div>
            <div class="timer-badge" id="timerBadge">&#9201; 30.0s Max Window</div>
          </div>
          <div id="perfStats" style="font-size:0.79rem;color:#94a3b8;margin-top:5px">Ready (Polygon Mask Segmentation Active).</div>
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
const FILL_COLS   = {
  0: 'rgba(34, 197, 94, 0.34)',
  1: 'rgba(245, 158, 11, 0.34)',
  2: 'rgba(244, 63, 94, 0.36)',
  3: 'rgba(168, 85, 247, 0.36)',
  4: 'rgba(56, 189, 248, 0.34)',
  5: 'rgba(20, 184, 166, 0.40)'
};
const BG_COLS     = {0: '#15803d', 1: '#b45309', 2: '#be123c', 3: '#7e22ce', 4: '#0369a1', 5: '#0f766e'};
const TEXT_COLS   = {0: '#4ade80', 1: '#fbbf24', 2: '#fb7185', 3: '#c084fc', 4: '#38bdf8', 5: '#2dd4bf'};
let prevStageSeen = 1;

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

function setPill(id, stageIdx, curStep, isDone, label, isDefect) {
  const el = document.getElementById(id);
  if (isDone) {
    el.className = 'req-pill ok';
    el.textContent = '✓ ' + label;
  } else if (curStep === stageIdx) {
    if (isDefect) {
      el.className = 'req-pill';
      el.textContent = '✗ ' + label + ' (FIX!)';
    } else {
      el.className = 'req-pill ask';
      el.textContent = '➜ SHOW ' + label.toUpperCase();
    }
  } else {
    el.className = 'req-pill wait';
    el.textContent = '⋯ ' + label;
  }
}

async function applyQcStatusUI(qc, sourceMode) {
  if (!qc) return;
  const isGreen = (qc.light === 'GREEN');
  const curStep = qc.step || 1;
  const isDefect = !!qc.defect_alert;

  if (!isGreen && curStep > prevStageSeen && curStep <= 4) {
    playStageTick(520 + curStep * 90);
  }
  prevStageSeen = curStep;

  document.getElementById('qcBeacon').className = isGreen ? 'qc-beacon green' : 'qc-beacon';
  document.getElementById('viewerBox').className = isGreen ? 'viewer green' : 'viewer';
  document.getElementById('redLamp').className = isGreen ? 'lamp red' : 'lamp red on';
  document.getElementById('greenLamp').className = isGreen ? 'lamp green on' : 'lamp green';

  const hl = document.getElementById('qcHeadline');
  hl.textContent = (isGreen ? '🟢 GREEN LIGHT — ' : (isDefect ? '🔴 DEFECT / ALERT — ' : '🟡 GUIDED CHECK — ')) + qc.status_message;
  hl.style.color = isGreen ? '#4ade80' : (isDefect ? '#fca5a5' : '#fde047');

  document.getElementById('approvedSetsNum').textContent = qc.approved_count;
  setPill('pillFD', 1, curStep, qc.checks.flow_detector, '1. Flow Detector', isDefect);
  setPill('pillAK', 2, curStep, qc.checks.allen_with_cover, '2. Allen Key (In Cover)', isDefect);
  setPill('pillMN', 3, curStep, qc.checks.manual, '3. WIKA Manual', isDefect);
  setPill('pillPL', 4, curStep, qc.checks.front_plate, '4. Front Plate', isDefect);

  const tf = document.getElementById('timerFill');
  const tb = document.getElementById('timerBadge');
  const maxS = qc.max_sec || 30.0;
  if (isGreen) {
    tf.style.width = '100%';
    tf.style.background = '#22c55e';
    tb.style.color = '#4ade80';
    tb.textContent = `✓ Done in ${(qc.elapsed_sec || 0).toFixed(1)}s / 30s`;
  } else if (qc.timer_active) {
    const rem = Math.max(0, qc.remaining_sec !== undefined ? qc.remaining_sec : 30.0);
    const pct = Math.max(0, Math.min(100, (rem / maxS) * 100));
    tf.style.width = pct + '%';
    tf.style.background = rem <= 6 ? '#ef4444' : (rem <= 12 ? '#f59e0b' : 'linear-gradient(90deg, #22c55e, #38bdf8)');
    tb.style.color = rem <= 6 ? '#f87171' : '#fde047';
    tb.textContent = `⏱ ${rem.toFixed(1)}s / 30.0s left`;
  } else {
    tf.style.width = '100%';
    tf.style.background = 'linear-gradient(90deg, #22c55e, #38bdf8)';
    tb.style.color = '#38bdf8';
    tb.textContent = '⏱ 30.0s Max Window';
  }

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
    p.textContent = 'Python ML (:8098): Online (v8 Segmentation 30s Flow)';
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
  const isDefect = qc && qc.defect_alert;
  ctx.fillStyle = isGreen ? 'rgba(20,83,45,0.90)' : (isDefect ? 'rgba(127,29,29,0.92)' : 'rgba(30,41,59,0.90)');
  ctx.fillRect(10, 10, Math.min(vw - 20, 680), 38);
  ctx.fillStyle = isGreen ? '#4ade80' : (isDefect ? '#fca5a5' : '#fde047');
  ctx.font = 'bold 14px Segoe UI, sans-serif';
  const hud = qc && qc.status_message ? qc.status_message : 'STAGE 1/4 — SHOW FLOW DETECTOR';
  ctx.fillText(hud, 18, 34);

  // Render true pixel-accurate polygon segmentation masks (NO rectangular bounding boxes!)
  const ordered = [...detections].sort((a, b) => (a.class_id === 5 ? 1 : 0) - (b.class_id === 5 ? 1 : 0));
  ordered.forEach(d => {
    const isNoPlate = (d.class_id === 0 && d.plate_status === 'no_plate');
    const isShowPlate = (d.class_id === 0 && d.plate_status === 'show_plate');
    const strokeCol = isNoPlate ? '#ef4444' : (isShowPlate ? '#f97316' : (STROKE_COLS[d.class_id] || '#22c55e'));
    const fillCol   = isNoPlate ? 'rgba(239, 68, 68, 0.36)' : (isShowPlate ? 'rgba(249, 115, 22, 0.34)' : (FILL_COLS[d.class_id] || 'rgba(34, 197, 94, 0.34)'));
    const bgCol     = isNoPlate ? '#991b1b' : (isShowPlate ? '#9a3412' : (BG_COLS[d.class_id] || '#15803d'));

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
    ctx.fillStyle = fillCol;
    ctx.fill();

    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.lineWidth = 3.5;
    ctx.strokeStyle = strokeCol;
    ctx.shadowColor = strokeCol;
    ctx.shadowBlur = 10;
    ctx.stroke();
    ctx.restore();

    const step = Math.max(1, Math.floor(poly.length / 8));
    ctx.fillStyle = '#ffffff';
    for (let i = 0; i < poly.length; i += step) {
      ctx.beginPath();
      ctx.arc(poly[i][0], poly[i][1], 3, 0, Math.PI * 2);
      ctx.fill();
    }

    const cx = d.centroid ? d.centroid[0] : 0.5 * (d.bbox[0] + d.bbox[2]);
    let minY = poly[0][1], maxY = poly[0][1];
    poly.forEach(pt => { if (pt[1] < minY) minY = pt[1]; if (pt[1] > maxY) maxY = pt[1]; });

    const areaTxt = d.mask_area_pct ? ` • ${d.mask_area_pct}%` : '';
    const lbl = `${d.short_label} ${(d.confidence*100).toFixed(1)}%${areaTxt}`;
    ctx.font = 'bold 13px Segoe UI, sans-serif';
    const tw = ctx.measureText(lbl).width;
    const lx = Math.max(6, Math.min(vw - tw - 18, cx - tw / 2));
    const ly = (d.class_id === 5) ? Math.min(vh - 26, maxY + 6) : Math.max(6, minY - 28);
    ctx.fillStyle = bgCol;
    ctx.fillRect(lx, ly, tw + 14, 24);
    ctx.strokeStyle = strokeCol;
    ctx.lineWidth = 1.2;
    ctx.strokeRect(lx, ly, tw + 14, 24);
    ctx.fillStyle = '#fff';
    ctx.fillText(lbl, lx + 7, ly + 16);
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
