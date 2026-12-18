@echo off
cd /d "%~dp0"
python test_v4.py
if errorlevel 1 goto done
python train.py --warmup 12 --selfplay 18 --seeds 42 --snapshot 6 --checkpoint 6 --rollout 6 --equity-samples 2 --eval 10 --out test_results
:done
pause
