# Team 1 — NashPG-inspired PPO (B)

Official common engine 1.0.0, seed 42. B: three independent actor-critics, teammate cards shared, individual terminal chip profit / 100. No central coordinator. Frozen policy uses the same Policy class as full evaluation, including engine-provided RNG.

Representative selected by internal mean BB/100 (+145.960958), ahead of A, C, D, F, E. Full evaluation: 15 internal and 18 fixed-bot matches, 10,000 duplicate deals per match, seed 1000, 660,000 hands, no updates. Smoke evaluation 132 hands is separate. See evidence CSVs for paired 95% intervals. Single training seed; scores do not imply cross-algorithm superiority.

Actual official training: 22,400 trials + 6,000,000 main hands = 6,022,400. Windows ledger replacement failures interrupted C and D; restored same-seed checkpoints, with lost 4,480 and 3,200 hands counted in budget. Final C/D models contain 995,520/996,800 hands respectively. A/B/E/F contain 1,000,000 each. Original failure logs retained. Earlier separate local-engine experiments (PR #16) are provisional and not used as weights; exclusion from official budget is subject to the common rules and team confirmation. KL coefficient 0.2 carried over from earlier experiments.

The source commit in entry.json registers the exact training source after execution (source hashes in evidence). No claim that the commit existed before training. Local validation and GitHub CI results are to be recorded separately.
