Provisional KL exploration only. Not approved for official training/submission.
From the existing Texas-holdem directory, extract the ZIP so nashpg_pilot_v1/pilot.py exists.
Run with the existing activated Python venv:
 python .\nashpg_pilot_v1\pilot.py --out .\results\pr11_kl_pilot_v1
The launcher runs B with alpha 0, .05, .1, .2, 200000 hands each, two at a time.
Each is initialized afresh with seed 42; previous 33000 smoke hands are recorded in plan.json.
Do not rerun under another directory without accounting for the additional training budget.
Checkpoints include optimizer, anchor, opponent and historical pool; automatic resume is not implemented.
Evaluation uses local random/calling/heuristic controls, not the official common engine bots.
The common engine, observation contract, formal evaluation and main training remain pending.
