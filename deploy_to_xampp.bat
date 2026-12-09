@echo off
cd /d "%~dp0"
set "XAMPP_HTDOCS=C:\xampp\htdocs"

echo Syncing WIKA XAMPP PHP + MySQL Portal to "%XAMPP_HTDOCS%\xampp_wika_detector"...
mkdir "%XAMPP_HTDOCS%\xampp_wika_detector" 2>nul
xcopy /E /Y "xampp_wika_detector\*" "%XAMPP_HTDOCS%\xampp_wika_detector\" >nul

echo.
echo ====================================================================
echo  No XAMPP port config changes needed! Both websites run on :8080:
echo    1. Flowswitch Dashboard : http://localhost:8080/wika-flowswitch-dashboard/
echo    2. ML Object Detector   : http://localhost:8080/xampp_wika_detector/
echo ====================================================================
echo.

start "" "http://localhost:8080/xampp_wika_detector/"
python local_web_tester.py --port 8098
pause
