<?php
/**
 * WIKA Smart Vision QC Studio — 4-Stage 30s Pixel-Polygon Segmentation Portal (v8.1)
 * Access via: http://localhost:8080/xampp_wika_detector/
 */
?>
<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>WIKA Smart Vision QC Studio — 4-Stage 30s Segmentation Portal</title>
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
    --green-bright: #34d399;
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

  /* Top Enterprise Command Navbar */
  .navbar {
    position: sticky;
    top: 0;
    z-index: 40;
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    background: rgba(7, 11, 20, 0.80);
    border-bottom: 1px solid var(--border);
  }
  html[data-theme="light"] .navbar {
    background: rgba(255, 255, 255, 0.88);
  }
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
  .brand {
    display: flex;
    align-items: center;
    gap: 14px;
  }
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
  .brand-sub {
    font-size: 0.77rem;
    color: var(--muted);
    margin-top: 1px;
  }

  .nav-actions {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }
  .status-chip {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 6px 12px;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 700;
    background: var(--bg-sub);
    border: 1px solid var(--border);
    color: var(--text-sec);
    transition: 0.2s;
  }
  .status-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #64748b;
  }
  .status-chip.ok {
    border-color: rgba(16, 185, 129, 0.4);
    background: rgba(16, 185, 129, 0.11);
    color: #34d399;
  }
  html[data-theme="light"] .status-chip.ok { color: #047857; }
  .status-chip.ok .status-dot {
    background: #10b981;
    box-shadow: 0 0 8px #10b981;
  }
  .status-chip.err {
    border-color: rgba(239, 68, 68, 0.45);
    background: rgba(239, 68, 68, 0.12);
    color: #f87171;
  }
  .status-chip.err .status-dot {
    background: #ef4444;
    box-shadow: 0 0 8px #ef4444;
  }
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
    transition: 0.18s;
  }
  .nav-link:hover {
    border-color: var(--wika-blue-bright);
    color: #fff;
    background: var(--wika-blue);
  }
  .nav-link.primary {
    background: linear-gradient(135deg, #00549f, #1d6ec2);
    color: #fff;
    border-color: rgba(255,255,255,0.14);
  }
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

  /* Main Workspace Grid */
  .workspace {
    max-width: 1520px;
    margin: 0 auto;
    padding: 18px 22px 32px;
    display: grid;
    grid-template-columns: 350px 1fr;
    gap: 20px;
    align-items: start;
  }
  @media (max-width: 1080px) {
    .workspace { grid-template-columns: 1fr; }
  }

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

  /* Left Operator Control Rail */
  .rail {
    display: flex;
    flex-direction: column;
    gap: 16px;
    position: sticky;
    top: 76px;
  }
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
  .live-dot {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: #fff;
  }
  .btn-camera.cam-active .live-dot {
    background: #fecaca;
    animation: pulseDot 1.1s infinite;
  }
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
  .upload-zone:hover, .upload-zone.drag {
    border-color: var(--cyan);
    background: rgba(56, 189, 248, 0.08);
  }
  .upload-zone .uz-title { font-size: 0.83rem; font-weight: 700; color: var(--text); }
  .upload-zone .uz-sub { font-size: 0.73rem; color: var(--muted); margin-top: 2px; }

  /* 6-Class Part Telemetry Grid */
  .telemetry-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 9px;
  }
  .stat-tile {
    background: var(--bg-sub);
    border: 1px solid var(--border);
    border-radius: 11px;
    padding: 10px 11px;
    position: relative;
    overflow: hidden;
    transition: 0.2s;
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
    letter-spacing: 0.03em;
  }
  .stat-tag {
    font-size: 0.62rem;
    padding: 1px 5px;
    border-radius: 4px;
    background: rgba(16, 185, 129, 0.13);
    color: #34d399;
  }
  html[data-theme="light"] .stat-tag { color: #047857; }
  .stat-tag.warn {
    background: rgba(244, 63, 94, 0.15);
    color: #fb7185;
  }
  html[data-theme="light"] .stat-tag.warn { color: #be123c; }
  .stat-num {
    font-size: 1.45rem;
    font-weight: 800;
    font-variant-numeric: tabular-nums;
    margin-top: 3px;
    color: var(--text);
  }
  .stat-name {
    font-size: 0.75rem;
    font-weight: 600;
    color: var(--text-sec);
    margin-top: 1px;
  }

  /* Collapsible Threshold Drawer */
  details.calib-drawer {
    background: var(--bg-sub);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    padding: 10px 12px;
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
  .slider-hdr {
    display: flex;
    justify-content: space-between;
    font-size: 0.76rem;
    color: var(--muted);
    font-weight: 600;
    margin-bottom: 4px;
  }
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
    box-shadow: 0 2px 6px rgba(0,0,0,0.4);
  }

  /* Right Main Inspection Stage */
  .main-col {
    display: flex;
    flex-direction: column;
    gap: 18px;
  }

  /* Hero QC Command Beacon + Radial 30s Timer + Set Counter */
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
  @media (max-width: 860px) {
    .hero-top { grid-template-columns: 1fr; text-align: left; }
  }

  .signal-pod {
    display: flex;
    align-items: center;
    gap: 10px;
    background: #060911;
    padding: 9px 14px;
    border-radius: 999px;
    border: 1px solid rgba(148, 163, 184, 0.25);
    box-shadow: inset 0 2px 6px rgba(0,0,0,0.65);
  }
  .lamp {
    width: 32px;
    height: 32px;
    border-radius: 50%;
    background: #1e2636;
    transition: all 0.2s ease;
    border: 2px solid rgba(255,255,255,0.06);
  }
  .lamp.red.on {
    background: radial-gradient(circle at 35% 35%, #fca5a5, #ef4444 55%, #991b1b);
    box-shadow: 0 0 24px #ef4444;
  }
  .lamp.green.on {
    background: radial-gradient(circle at 35% 35%, #bbf7d0, #10b981 55%, #065f46);
    box-shadow: 0 0 26px #10b981;
  }

  .hero-status-tag {
    display: inline-flex;
    align-items: center;
    gap: 6px;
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
  .qc-hero.green .hero-status-tag {
    background: rgba(16, 185, 129, 0.18);
    color: #34d399;
  }
  html[data-theme="light"] .qc-hero.green .hero-status-tag { color: #047857; }
  .qc-hero.defect .hero-status-tag {
    background: rgba(239, 68, 68, 0.20);
    color: #fca5a5;
  }
  html[data-theme="light"] .qc-hero.defect .hero-status-tag { color: #b91c1c; }

  #qcHeadline {
    font-size: 1.06rem;
    font-weight: 800;
    letter-spacing: -0.01em;
    color: var(--text);
  }
  .hero-meta-row {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-top: 8px;
  }
  .timer-track {
    flex: 1;
    height: 7px;
    background: var(--bg-sub);
    border-radius: 999px;
    overflow: hidden;
    border: 1px solid var(--border);
  }
  .timer-fill {
    height: 100%;
    width: 100%;
    background: linear-gradient(90deg, #10b981, #38bdf8);
    transition: width 0.16s linear;
  }

  /* Radial 30s Countdown Gauge */
  .radial-timer {
    position: relative;
    width: 72px;
    height: 72px;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
  }
  .radial-timer svg {
    width: 72px;
    height: 72px;
    transform: rotate(-90deg);
  }
  .radial-bg {
    fill: none;
    stroke: rgba(148, 163, 184, 0.16);
    stroke-width: 6;
  }
  .radial-fg {
    fill: none;
    stroke: #38bdf8;
    stroke-width: 6;
    stroke-linecap: round;
    stroke-dasharray: 188.5;
    stroke-dashoffset: 0;
    transition: stroke-dashoffset 0.18s linear, stroke 0.2s;
  }
  .radial-label {
    position: absolute;
    text-align: center;
    line-height: 1.05;
  }
  .radial-sec {
    font-size: 0.92rem;
    font-weight: 900;
    font-variant-numeric: tabular-nums;
    color: var(--text);
  }
  .radial-cap {
    font-size: 0.58rem;
    font-weight: 700;
    text-transform: uppercase;
    color: var(--muted);
  }

  /* Approved Sets Counter Card */
  .approved-counter {
    background: var(--bg-sub);
    border: 1px solid rgba(16, 185, 129, 0.35);
    border-radius: 14px;
    padding: 10px 20px;
    text-align: center;
    min-width: 138px;
  }
  .approved-counter .big {
    font-size: 2.15rem;
    font-weight: 900;
    font-variant-numeric: tabular-nums;
    color: #10b981;
    line-height: 1;
  }
  .approved-counter .sub {
    font-size: 0.68rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--muted);
    margin-top: 4px;
  }

  /* 4-Stage Visual Stepper Cards */
  .stepper-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin-top: 15px;
  }
  @media (max-width: 780px) {
    .stepper-grid { grid-template-columns: repeat(2, 1fr); }
  }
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
  .step-title {
    font-size: 0.80rem;
    font-weight: 800;
    color: var(--text);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .step-state {
    font-size: 0.69rem;
    font-weight: 700;
    color: var(--muted);
  }
  .step-card.ask {
    opacity: 1;
    border-color: #f59e0b;
    background: rgba(245, 158, 11, 0.11);
    box-shadow: 0 0 18px rgba(245, 158, 11, 0.18);
  }
  .step-card.ask .step-badge { background: #f59e0b; color: #090d16; }
  .step-card.ask .step-state { color: #fbbf24; }
  html[data-theme="light"] .step-card.ask .step-state { color: #b45309; }

  .step-card.ok {
    opacity: 1;
    border-color: rgba(16, 185, 129, 0.55);
    background: rgba(16, 185, 129, 0.11);
  }
  .step-card.ok .step-badge { background: #10b981; color: #052e16; }
  .step-card.ok .step-state { color: #34d399; }
  html[data-theme="light"] .step-card.ok .step-state { color: #047857; }

  .step-card.defect {
    opacity: 1;
    border-color: #ef4444;
    background: rgba(239, 68, 68, 0.16);
    box-shadow: 0 0 18px rgba(239, 68, 68, 0.25);
  }
  .step-card.defect .step-badge { background: #ef4444; color: #fff; }
  .step-card.defect .step-state { color: #fca5a5; }
  html[data-theme="light"] .step-card.defect .step-state { color: #b91c1c; }

  /* Cinema Vision Viewport */
  .viewport-card {
    padding: 14px;
  }
  .viewport-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 10px;
    flex-wrap: wrap;
  }
  .legend-strip {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  .leg-item {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 0.72rem;
    font-weight: 700;
    color: var(--text-sec);
  }
  .leg-swatch {
    width: 10px;
    height: 10px;
    border-radius: 3px;
  }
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
  .viewer.green {
    border-color: #10b981;
    box-shadow: 0 0 32px rgba(16, 185, 129, 0.25);
  }
  /* Precision HUD Corner Reticles */
  .reticle {
    position: absolute;
    width: 22px;
    height: 22px;
    border-color: rgba(56, 189, 248, 0.45);
    border-style: solid;
    pointer-events: none;
    z-index: 4;
  }
  .reticle.tl { top: 12px; left: 12px; border-width: 2px 0 0 2px; border-top-left-radius: 4px; }
  .reticle.tr { top: 12px; right: 12px; border-width: 2px 2px 0 0; border-top-right-radius: 4px; }
  .reticle.bl { bottom: 12px; left: 12px; border-width: 0 0 2px 2px; border-bottom-left-radius: 4px; }
  .reticle.br { bottom: 12px; right: 12px; border-width: 0 2px 2px 0; border-bottom-right-radius: 4px; }

  .empty-stage {
    max-width: 460px;
    padding: 32px 24px;
    text-align: center;
  }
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
  .empty-stage h3 {
    margin: 0 0 6px;
    font-size: 1.02rem;
    color: #f8fafc;
  }
  .empty-stage p {
    margin: 0;
    font-size: 0.82rem;
    color: #94a3b8;
  }

  .stage { position: relative; display: inline-block; max-width: 100%; }
  #webcamVideo, #resultImg { max-width: 100%; max-height: 540px; display: none; border-radius: 8px; }
  #overlayCanvas { position: absolute; top: 0; left: 0; width: 100%; height: 100%; pointer-events: none; display: none; }

  /* Bottom Records & Proof Gallery Tabs */
  .tabs-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 14px 18px;
    border-bottom: 1px solid var(--border);
    flex-wrap: wrap;
  }
  .tab-group {
    display: inline-flex;
    background: var(--bg-sub);
    padding: 4px;
    border-radius: 10px;
    border: 1px solid var(--border);
    gap: 4px;
  }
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
    transition: 0.16s;
  }
  .tab-btn.active {
    background: var(--wika-blue);
    color: #fff;
  }
  .tab-pane { padding: 16px 18px; }
  .tab-pane.hidden { display: none; }

  .shots-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(230px, 1fr));
    gap: 14px;
  }
  .shot-card {
    background: var(--bg-sub);
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
    transition: transform 0.18s, border-color 0.18s;
    cursor: pointer;
  }
  .shot-card:hover {
    transform: translateY(-3px);
    border-color: #10b981;
  }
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
  .shot-meta {
    padding: 9px 12px;
    font-size: 0.76rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    color: var(--muted);
  }

  .table-wrap { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 0.81rem; }
  th, td { text-align: left; padding: 9px 11px; border-bottom: 1px solid var(--border); }
  th {
    font-size: 0.71rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
    font-weight: 800;
    background: var(--bg-sub);
  }
  tbody tr:hover { background: var(--bg-hover); }
  .conf-badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.73rem;
    font-weight: 700;
    background: rgba(56, 189, 248, 0.13);
    color: #38bdf8;
  }
  html[data-theme="light"] .conf-badge { color: #0369a1; }

  /* Full-Screen QC Proof Lightbox Modal */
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
  .lightbox-hdr {
    padding: 12px 18px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid var(--border);
  }
  .lightbox-body {
    background: #050811;
    text-align: center;
    padding: 12px;
  }
  .lightbox-body img {
    max-width: 100%;
    max-height: 78vh;
    border-radius: 8px;
  }
</style>
</head>
<body>

<!-- Top Enterprise Command Bar -->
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
      <span id="mlPill" class="status-chip" style="cursor:pointer" onclick="autoStartML()" title="Click to verify/start Python ML Engine">
        <span class="status-dot"></span>
        <span id="mlPillText">ML Engine (:8098): Checking...</span>
      </span>
      <span id="dbPill" class="status-chip">
        <span class="status-dot"></span>
        <span id="dbPillText">MySQL (:3306): Checking...</span>
      </span>
      <a href="/wika-flowswitch-dashboard/" target="_blank" class="nav-link primary">Flowswitch Dashboard &nearr;</a>
      <a href="/phpmyadmin/index.php?route=/sql&db=wika_ml_db&table=approved_sets" target="_blank" class="nav-link">phpMyAdmin &nearr;</a>
      <button class="theme-btn" onclick="toggleTheme()" id="themeBtn" title="Switch Dark / Light Factory Theme">&#9788;</button>
    </div>
  </div>
</header>

<main class="workspace">
  <!-- Left Operator Control Rail -->
  <aside class="rail">
    <div class="panel panel-pad">
      <div class="section-label">
        <span>Station Camera &amp; Controls</span>
        <span id="timerBadge" style="color:var(--cyan)">30.0s Max</span>
      </div>

      <select id="camFacing" class="ctrl-select" onchange="if(camActive){toggleWebcam().then(()=>toggleWebcam());}">
        <option value="user">Front / Workstation Webcam</option>
        <option value="environment">Rear / Tablet Inspection Cam</option>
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
        <button class="btn btn-ghost" onclick="window.open(ML_API + '/api/records/csv')">&#8681; Export CSV</button>
        <button class="btn btn-danger" onclick="resetSetCounter()">&#8635; Reset All (0)</button>
      </div>
    </div>
  </aside>

  <!-- Right Main Inspection Cockpit -->
  <section class="main-col">
    <!-- Traffic-Light Status Beacon + 30s Radial Timer + 4-Stage Visual Stepper -->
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

      <!-- 4-Stage Sequential Stepper -->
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
            <div class="step-state" id="stateAK">Waiting</div>
          </div>
        </div>
        <div class="step-card" id="pillMN">
          <div class="step-badge" id="badgeMN">03</div>
          <div class="step-info">
            <div class="step-title">WIKA Manual</div>
            <div class="step-state" id="stateMN">Waiting</div>
          </div>
        </div>
        <div class="step-card" id="pillPL">
          <div class="step-badge" id="badgePL">04</div>
          <div class="step-info">
            <div class="step-title">Front Plate</div>
            <div class="step-state" id="statePL">Waiting</div>
          </div>
        </div>
      </div>
    </div>

    <!-- Live Segmentation Vision Stage -->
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
          <img id="resultImg" alt="Segmented detection result">
          <canvas id="overlayCanvas"></canvas>
        </div>
      </div>
    </div>

    <!-- Tabbed Archive & MySQL Audit Log Panel -->
    <div class="panel">
      <div class="tabs-header">
        <div class="tab-group">
          <button class="tab-btn active" id="tabBtnShots" onclick="switchTab('shots')">Approved QC Proofs (<span id="archCount">0</span>)</button>
          <button class="tab-btn" id="tabBtnLogs" onclick="switchTab('logs')">MySQL Detection Log</button>
          <button class="tab-btn" id="tabBtnBoth" onclick="switchTab('both')">Split View</button>
        </div>
        <span style="font-size:0.76rem;color:var(--muted)">Click any proof card to inspect full 4-stage stamped screenshot</span>
      </div>

      <div class="tab-pane" id="paneShots">
        <div class="shots-grid" id="shotsGrid">
          <div style="color:var(--muted);font-size:0.84rem">No sets approved yet.</div>
        </div>
      </div>

      <div class="tab-pane hidden" id="paneLogs">
        <div class="table-wrap">
          <table>
            <thead>
              <tr><th>ID</th><th>Timestamp</th><th>Source</th><th>Segmented Part</th><th>Confidence</th><th>Region (x1,y1,x2,y2)</th></tr>
            </thead>
            <tbody id="sqlRows">
              <tr><td colspan="6" style="color:var(--muted)">Loading MySQL records...</td></tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  </section>
</main>

<!-- In-Page QC Proof Lightbox Modal -->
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
const TEXT_COLS   = {0: '#34d399', 1: '#fbbf24', 2: '#fb7185', 3: '#c084fc', 4: '#38bdf8', 5: '#2dd4bf'};
let prevStageSeen = 1;

function toggleTheme() {
  const html = document.documentElement;
  const next = html.getAttribute('data-theme') === 'light' ? 'dark' : 'light';
  html.setAttribute('data-theme', next);
  localStorage.setItem('wika_qc_theme', next);
}
(function initSavedTheme() {
  const saved = localStorage.getItem('wika_qc_theme');
  if (saved === 'light' || saved === 'dark') {
    document.documentElement.setAttribute('data-theme', saved);
  }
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
function closeLightbox() {
  document.getElementById('lightbox').classList.remove('open');
}
document.addEventListener('keydown', e => {
  if (e.key === 'Escape') closeLightbox();
});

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

async function applyQcStatusUI(qc, sourceMode) {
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

  const stTag = document.getElementById('qcStateTag');
  stTag.textContent = isGreen ? '✓ FULL SET APPROVED — GREEN LIGHT' : (isDefect ? '🚨 PACKAGING DEFECT ALERT — HOLD' : `STAGE ${curStep} OF 4 ACTIVE`);

  const hl = document.getElementById('qcHeadline');
  hl.textContent = qc.status_message;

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
  document.getElementById('shotsGrid').innerHTML = '<div style="color:var(--muted);font-size:0.84rem">All data reset to 0 — show Flow Detector to start SET-001.</div>';
  document.getElementById('sqlRows').innerHTML = '<tr><td colspan="6" style="color:var(--muted)">No detections logged yet (all data reset to 0).</td></tr>';
  await applyQcStatusUI({
    light: 'RED',
    step: 1,
    saw_no_plate: false,
    approved_count: 0,
    checks: {flow_detector: false, front_plate: false, allen_with_cover: false, manual: false},
    status_message: 'ALL DATA RESET TO 0 — STAGE 1/4: SHOW FLOW DETECTOR FOR SET-001'
  });
  await checkStatusAndLoadLogs();
}

let autoStartAttempted = false;
async function autoStartML() {
  document.getElementById('mlPillText').textContent = 'ML Engine: Starting...';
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
    document.getElementById('mlPillText').textContent = 'ML (:8098): Online • v8.1 Seg';
    p.className = 'status-chip ok';
  } catch (e) {
    const p = document.getElementById('mlPill');
    document.getElementById('mlPillText').textContent = 'ML (:8098): Starting...';
    p.className = 'status-chip err';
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
      document.getElementById('dbPillText').textContent = 'MySQL (:3306): Connected';
      p.className = 'status-chip ok';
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
        grid.innerHTML = '<div style="color:var(--muted);font-size:0.84rem">No sets approved yet — complete Stages 1–4 within 30s to archive SET-001.</div>';
      } else {
        grid.innerHTML = setsList.map(s => {
          const url = ML_API + '/api/approved_sets/image/' + encodeURIComponent(s.screenshot_file);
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
      }

      const tb = document.getElementById('sqlRows');
      if (d.logs.length === 0) {
        tb.innerHTML = '<tr><td colspan="6" style="color:var(--muted)">No detections logged yet.</td></tr>';
      } else {
        tb.innerHTML = d.logs.map(row =>
          `<tr><td style="color:var(--muted)">#${row.id}</td><td>${row.detected_at}</td><td>${row.source_mode}</td>` +
          `<td style="font-weight:700;color:${TEXT_COLS[row.class_id]||'#38bdf8'}">${row.object_name}</td>` +
          `<td><span class="conf-badge">${(row.confidence*100).toFixed(1)}%</span></td>` +
          `<td><code style="font-size:0.76rem;color:var(--muted)">${row.bbox_xyxy}</code></td></tr>`
        ).join('');
      }
    } else {
      document.getElementById('dbPillText').textContent = 'MySQL: Offline';
      p.className = 'status-chip err';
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
  const hud = qc && qc.status_message ? qc.status_message : 'STAGE 1/4 — SHOW FLOW DETECTOR';
  ctx.fillText(hud, 22, 36);
  ctx.restore();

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
    ctx.shadowBlur = 11;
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
    ctx.font = 'bold 12.5px Inter, Segoe UI, sans-serif';
    const tw = ctx.measureText(lbl).width;
    const lx = Math.max(6, Math.min(vw - tw - 18, cx - tw / 2));
    const ly = (d.class_id === 5) ? Math.min(vh - 28, maxY + 6) : Math.max(6, minY - 28);
    ctx.fillStyle = bgCol;
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(lx, ly, tw + 16, 24, 6);
    else ctx.rect(lx, ly, tw + 16, 24);
    ctx.fill();
    ctx.strokeStyle = strokeCol;
    ctx.lineWidth = 1.2;
    ctx.stroke();
    ctx.fillStyle = '#fff';
    ctx.fillText(lbl, lx + 8, ly + 16);
  });
}

async function toggleWebcam() {
  const video = document.getElementById('webcamVideo');
  const btn = document.getElementById('camBtn');
  const btnLbl = document.getElementById('camBtnLabel');
  if (camActive) {
    camActive = false;
    if (camStream) camStream.getTracks().forEach(t => t.stop());
    video.style.display = 'none';
    document.getElementById('overlayCanvas').style.display = 'none';
    document.getElementById('placeholder').style.display = 'block';
    btnLbl.textContent = 'Start Live QC Camera';
    btn.classList.remove('cam-active');
    return;
  }
  const facing = document.getElementById('camFacing').value;
  camStream = await navigator.mediaDevices.getUserMedia({
    video: { facingMode: { ideal: facing }, width: { ideal: 960 }, height: { ideal: 540 } }
  });
  video.srcObject = camStream;
  camActive = true;
  document.getElementById('placeholder').style.display = 'none';
  document.getElementById('resultImg').style.display = 'none';
  video.style.display = 'block';
  document.getElementById('overlayCanvas').style.display = 'block';
  btnLbl.textContent = 'Stop Live Camera';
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
          document.getElementById('perfStats').textContent =
            `Latency: ${out.inference_ms} ms • Segmented Masks: ${(out.detections||[]).length}`;
          logToMySQL('live_webcam', out.detections);
        }
      } catch (e) {}
    }
    if (camActive) requestAnimationFrame(() => setTimeout(loop, 15));
  };
  setTimeout(loop, 220);
}

function handleUploadFile(f) {
  if (!f) return;
  const r = new FileReader();
  r.onload = async ev => {
    if (camActive) await toggleWebcam();
    document.getElementById('perfStats').textContent = 'Analyzing photo masks...';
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
      document.getElementById('perfStats').textContent =
        `Analyzed in ${out.inference_ms} ms • ${out.detections.length} mask(s)`;
      logToMySQL('upload:' + f.name, out.detections);
    }
  };
  r.readAsDataURL(f);
}

document.getElementById('fileInput').addEventListener('change', e => handleUploadFile(e.target.files[0]));
const dz = document.getElementById('dropzone');
dz.addEventListener('dragover', e => { e.preventDefault(); dz.classList.add('drag'); });
dz.addEventListener('dragleave', () => dz.classList.remove('drag'));
dz.addEventListener('drop', e => { e.preventDefault(); dz.classList.remove('drag'); handleUploadFile(e.dataTransfer.files[0]); });
</script>
</body>
</html>
