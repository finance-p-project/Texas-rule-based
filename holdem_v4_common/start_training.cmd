@echo off
cd /d "%~dp0.."
python -u -m holdem_v4_common.train --workers 3 --eval-workers 3 --out "%USERPROFILE%\holdem_pr12_results" --evaluate
pause
