LOCAL ENGINE RESEARCH ONLY. Official submission requires team confirmation and common-engine compatibility. No official evaluation is included.
Main command (only after team approves local-engine learning):
python .\nashpg_main_v1\main.py --confirm-local-training --out .\results\pr11_main_v1
Optional local smoke (600 hands total, count in extra-prior if used):
python .\nashpg_main_v1\main.py --smoke --hands 100 --out .\results\pr11_main_smoke
Then main command must include --extra-prior 600.
Prior budget: 833000; main reserved 6000000; remaining 167000 before extra tests.
Training uses exact pilot environment, PPO update, model and opponent mix. Alpha .2, batch 64, seed 42, fixed warmup 10000, 1 thread, 2 workers. C/D shared actor-critic trunk, width 64; other types 3 independent trunks, width 79. Not parameter matched across all types. Single hand terminal returns, no across-hand discount. All runs fresh.
Checkpoints every >=50000 hands and final; full optimizer/anchor/opponent/pool state saved. Automatic resume NOT implemented; preserve failure logs and do not rerun without reconciling actual hands and rules. Time cap is checked before each hand and update; final already-started update and saving can exceed cap briefly. Log progress every 100 updates. No official act() adapter until common API is available.
