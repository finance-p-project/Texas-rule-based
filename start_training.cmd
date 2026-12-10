@echo off
setlocal
cd /d "%~dp0"
where python >nul 2>&1
if errorlevel 1 (
  set "PY=py -3"
) else (
  set "PY=python"
)
%PY% -c "import numpy" >nul 2>&1
if errorlevel 1 %PY% -m pip install numpy
if errorlevel 1 goto failed
%PY% holdem_reinforce.py --train 100000 --eval 5000 --seeds 42 43 44 45 46 47 48 49 50 51 --rebuild-app
if errorlevel 1 goto failed
start "" "%~dp0holdem_ai_arena_v3.html"
echo Training finished.
pause
exit /b 0
:failed
echo Training failed or interrupted. Run this file again to skip completed seeds.
pause
exit /b 1
