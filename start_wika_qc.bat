@echo off
title WIKA QC Live Inspection Server (v9.5)
set OMP_NUM_THREADS=4
set OPENBLAS_NUM_THREADS=4
set MKL_NUM_THREADS=4
cd /d "%~dp0"
echo Starting WIKA QC Server on http://0.0.0.0:8098 ...
python -u local_web_tester.py --host 0.0.0.0 --port 8098
pause
