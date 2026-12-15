@echo off
cd /d "%~dp0.."
python -m holdem_common.test_engine
if errorlevel 1 exit /b 1
python -m unittest -v holdem_v4_common.test_adapter holdem_v4_common.test_selection
if errorlevel 1 exit /b 1
python -u -m holdem_v4_common.train --warmup 20 --selfplay 40 --checkpoint 20 --rollout 16 --eval 10 --out "%USERPROFILE%\holdem_pr12_quick_test" --evaluate
pause
