<?php
/**
 * XAMPP Apache + MySQL Dashboard for WIKA 6-Class ML Inspection System (v6)
 * Access via: http://localhost:8080/xampp_wika_detector/
 */
?>
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>WIKA 6-Class ML &amp; Front-Plate Portal — XAMPP Apache + MySQL</title>
<style>
  :root {
    --bg: #0f172a; --card: #1e293b; --border: #334155;
    --text: #f8fafc; --muted: #94a3b8;
    --green: #22c55e; --teal: #14b8a6; --amber: #f59e0b; --rose: #f43f5e; --purple: #a855f7; --cyan: #38bdf8;
    --blue: #3b82f6; --red: #ef4444;
  }
  * { box-sizing: border-box; font-family: 'Segoe UI', system-ui, sans-serif; }
  body { margin: 0; background: var(--bg); color: var(--text); padding: 20px; }
  .topbar { max-width: 1360px; margin: 0 auto 18px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }
  h1 { margin: 0; font-size: 1.35rem; }
  .pills { display: flex; gap: 10px; flex-wrap: wrap; }
  .pill { padding: 6px 12px; border-radius: 999px; font-size: 0.82rem; font-weight: 600; background: #334155; }
  .pill.ok { background: #15803d; }
  .pill.err { background: #b91c1c; }
  .layout { max-width: 1360px; margin: 0 auto; display: grid; grid-template-columns: 365px 1fr; gap: 18px; }
  @media (max-width: 980px) { .layout { grid-template-columns: 1fr; } }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 18px; }
  h2 { margin-top: 0; font-size: 1.04rem; }
  button { background: var(--blue); color: white; border: none; padding: 10px 14px; border-radius: 8px; font-weight: 600; cursor: pointer; width: 100%; margin-bottom: 8px; }
  button.cam-active { background: var(--red); }
  .dropzone { border: 2px dashed #475569; border-radius: 10px; padding: 18px 12px; text-align: center; cursor: pointer; margin-bottom: 12px; }
  label { display: block; font-size: 0.82rem; color: var(--muted); margin: 9px 0 3px; }
  input[type=range] { width: 100%; }
  .kpis { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; margin-top: 14px; }
  .kpi { background: #0f172a; border-radius: 10px; padding: 9px 6px; text-align: center; border-bottom: 3px solid var(--green); }
  .kpi.pl  { border-bottom-color: var(--teal); }
  .kpi.akc { border-bottom-color: var(--amber); }
  .kpi.akb { border-bottom-color: var(--rose); }
  .kpi.oc  { border-bottom-color: var(--purple); }
  .kpi.mn  { border-bottom-color: var(--cyan); }
  .kpi .num { font-size: 1.4rem; font-weight: 700; }
  .viewer { background: #090d16; border-radius: 10px; min-height: 430px; display: flex; align-items: center; justify-content: center; overflow: hidden; }
  .stage { position: relative; display: inline-block; max-width: 100%; }
  #webcamVideo, #resultImg { max-width: 100%; max-height: 540px; display: none; border-radius: 8px; }
  #overlayCanvas { position: absolute; top: 0; left: 0; width: 100%; height: 100%; pointer-events: none; display: none; }
  table { width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 0.84rem; }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); }
  a { color: #60a5fa; text-decoration: none; }
</style>
</head>
<body>
<div class="topbar">
  <div>
    <h1>WIKA 6-Class Packed Kit &amp; Front-Plate Portal (v6) — XAMPP</h1>
    <div style="font-size:0.82rem;color:#94a3b8">
      Detects: <b style="color:#4ade80">Flow Detector (With/No Plate)</b> &bull;
      <b style="color:#2dd4bf">Front Plate</b> &bull;
      <b style="color:#fbbf24">Allen Key (With Cover)</b> &bull;
      <b style="color:#fb7185">Allen Key (Without Cover)</b> &bull;
      <b style="color:#c084fc">Only Cover</b> &bull;
      <b style="color:#38bdf8">Manual</b>
    </div>
  </div>
  <div class="pills">
    <span id="mlPill" class="pill" style="cursor:pointer" onclick="autoStartML()">Python ML (:8098): Checking...</span>
    <span id="dbPill" class="pill">XAMPP MySQL (:3306): Checking...</span>
    <a href="/wika-flowswitch-dashboard/" target="_blank" class="pill" style="color:white;background:#2563eb">Flowswitch Dashboard &rarr;</a>
    <a href="/phpmyadmin/index.php?route=/sql&db=wika_ml_db&table=detection_logs" target="_blank" class="pill" style="color:white">phpMyAdmin &rarr;</a>
  </div>
</div>

<div class="layout">
  <div class="card">
    <h2>Inspection Controls</h2>
    <button id="camBtn" onclick="toggleWebcam()">Start 60 FPS Live Webcam</button>
    <div class="dropzone" onclick="document.getElementById('fileInput').click()">
      <strong>Upload / Drop Packed or Kit Photo</strong><br>
      <span style="font-size:0.78rem;color:#94a3b8">Checks Front Plate, Cover State, Allen Key &amp; Manual</span>
      <input type="file" id="fileInput" accept="image/*" style="display:none">
    </div>

    <label>Flow Detector &amp; Front Plate Threshold: <span id="fdVal">76%</span></label>
    <input type="range" id="fdConf" min="40" max="98" value="76" oninput="document.getElementById('fdVal').innerText=this.value+'%'">
    <label>Allen Key &amp; Cover Threshold: <span id="akVal">68%</span></label>
    <input type="range" id="akConf" min="40" max="98" value="68" oninput="document.getElementById('akVal').innerText=this.value+'%'">
    <label>WIKA Manual Threshold: <span id="mnVal">74%</span></label>
    <input type="range" id="mnConf" min="40" max="98" value="74" oninput="document.getElementById('mnVal').innerText=this.value+'%'">

    <div class="kpis">
      <div class="kpi"><div class="num" id="fdCount">0</div><div style="font-size:0.73rem;color:#94a3b8">Flow Detector</div></div>
      <div class="kpi pl"><div class="num" id="plateCount">0</div><div style="font-size:0.73rem;color:#94a3b8">Front Plate Verified</div></div>
      <div class="kpi akc"><div class="num" id="akCovCount">0</div><div style="font-size:0.73rem;color:#94a3b8">Allen Key (With Cover)</div></div>
      <div class="kpi akb"><div class="num" id="akBareCount">0</div><div style="font-size:0.73rem;color:#94a3b8">Allen Key (Without Cover)</div></div>
      <div class="kpi oc"><div class="num" id="onlyCovCount">0</div><div style="font-size:0.73rem;color:#94a3b8">Only Cover (Empty)</div></div>
      <div class="kpi mn"><div class="num" id="mnCount">0</div><div style="font-size:0.73rem;color:#94a3b8">WIKA Manual</div></div>
    </div>
    <div id="perfStats" style="font-size:0.83rem;color:#94a3b8;margin-top:12px">Ready.</div>
  </div>

  <div style="display:flex;flex-direction:column;gap:18px">
    <div class="card">
      <h2>Live Vision Feed</h2>
      <div class="viewer">
        <div id="placeholder" style="color:#64748b;padding:24px">Start Live Webcam or upload an image</div>
        <div class="stage">
          <video id="webcamVideo" autoplay playsinline muted></video>
          <img id="resultImg" alt="Detection result">
          <canvas id="overlayCanvas"></canvas>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>XAMPP MySQL Live Detection Log (`wika_ml_db.detection_logs`)</h2>
      <table>
        <thead><tr><th>ID</th><th>Timestamp</th><th>Source</th><th>Detected Object</th><th>Confidence</th><th>Bounding Box</th></tr></thead>
        <tbody id="sqlRows"><tr><td colspan="6" style="color:#64748b">Loading MySQL records...</td></tr></tbody>
      </table>
    </div>
  </div>
</div>

<script>
const ML_API = 'http://127.0.0.1:8098';
let camStream = null, camActive = false, lastSqlLogTs = 0;
const sendCanvas = document.createElement('canvas');

const STROKE_COLS = {0: '#22c55e', 1: '#f59e0b', 2: '#f43f5e', 3: '#a855f7', 4: '#38bdf8', 5: '#14b8a6'};
const BG_COLS     = {0: '#15803d', 1: '#b45309', 2: '#be123c', 3: '#7e22ce', 4: '#0369a1', 5: '#0f766e'};
const TEXT_COLS   = {0: '#4ade80', 1: '#fbbf24', 2: '#fb7185', 3: '#c084fc', 4: '#38bdf8', 5: '#2dd4bf'};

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
  try {
    const r = await fetch(ML_API + '/api/health');
    const d = await r.json();
    const p = document.getElementById('mlPill');
    p.textContent = 'Python ML (:8098): Online (' + d.engine + ')';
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
  if (source === 'live_webcam' && now - lastSqlLogTs < 2000) return;
  lastSqlLogTs = now;
  await fetch('api_log.php', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ source, detections })
  });
  checkStatusAndLoadLogs();
}

function drawOverlay(videoEl, detections, ms) {
  const c = document.getElementById('overlayCanvas');
  const vw = videoEl.videoWidth, vh = videoEl.videoHeight;
  if (!vw || !vh) return;
  if (c.width !== vw || c.height !== vh) { c.width = vw; c.height = vh; }
  const ctx = c.getContext('2d');
  ctx.clearRect(0, 0, vw, vh);
  ctx.fillStyle = 'rgba(15,23,42,0.84)';
  ctx.fillRect(10, 10, 355, 34);
  ctx.fillStyle = '#34d399';
  ctx.font = 'bold 14px Segoe UI, sans-serif';
  ctx.fillText(`XAMPP v6 Live | ML: ${ms} ms | Targets: ${detections.length}`, 18, 32);

  detections.forEach(d => {
    const [x1, y1, x2, y2] = d.bbox;
    const isNoPlate = (d.class_id === 0 && d.plate_status === 'no_plate');
    ctx.strokeStyle = isNoPlate ? '#eab308' : (STROKE_COLS[d.class_id] || '#22c55e');
    ctx.lineWidth = 4;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const lbl = `${d.short_label}: ${(d.confidence*100).toFixed(1)}%`;
    ctx.font = 'bold 14px Segoe UI, sans-serif';
    const tw = ctx.measureText(lbl).width;
    const ty = (d.class_id === 5) ? Math.min(vh - 26, y2 + 4) : Math.max(0, y1 - 27);
    ctx.fillStyle = isNoPlate ? '#a16207' : (BG_COLS[d.class_id] || '#15803d');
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
    btn.textContent = 'Start 60 FPS Live Webcam';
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
  btn.textContent = 'Stop Live Webcam';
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
            conf_plate: Math.max(0.60, fdThr - 0.05),
            conf_ak: akThr,
            conf_cover: akThr,
            conf_man: document.getElementById('mnConf').value / 100.0,
            auto_record: true
          })
        });
        const out = await res.json();
        if (camActive) {
          drawOverlay(video, out.detections || [], out.inference_ms);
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
        conf_plate: Math.max(0.60, fdThr - 0.05),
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
      document.getElementById('perfStats').textContent = `Photo analyzed in ${out.inference_ms} ms (${out.detections.length} objects)`;
      logToMySQL('upload:' + f.name, out.detections);
    }
  };
  r.readAsDataURL(f);
});
</script>
</body>
</html>
