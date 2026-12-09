@echo off
cd /d "%~dp0"
echo Starting WIKA Flow Detector ^& Allen Key Local ML Testing Dashboard (v3.1)...
start "" "http://127.0.0.1:8098"
python local_web_tester.py --port 8098
pause
