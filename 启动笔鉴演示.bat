@echo off
rem BiJian launcher - starts backend service and opens frontend
cd /d "%~dp0"
python tools\launch.py > launcher.log 2>&1
exit /b 0
