"""Train one run: individual-reward team (I) vs team-reward team (C), IPPO or MAPPO.

    python -m holdem_ppo.train --seed 42 --critic local     # IPPO
    python -m holdem_ppo.train --seed 42 --critic global    # MAPPO

Resumable: a checkpoint is written after every PPO update (atomic write, previous one kept).
Running the same command again continues from the last completed update and gives the same
result as an uninterrupted run. Only the in-progress rollout (one update) is lost on a crash.
"""
import argparse
import csv
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .bots import BOT_NAMES
from .engine import Table, KIND_NAMES
from .features import OBS_DIM, CRITICS
from .ppo import TeamAgent, RunningVar, gae, ppo_update
from .rollout import NetController, BotController, play, duplicate_match, bb100

DEFAULTS = dict(
    total_hands=1_000_000, n_tables=256, hands_per_table=16, hidden=256,
    epochs=4, minibatches=16, lr=3e-4, clip=0.2, vf_coef=0.5, ent_start=0.01, ent_end=0.001,
    gae_lambda=0.95, max_grad_norm=0.5,
    value_clip=0.0,           # 0 = off; > 0 = clip critic moves to +-value_clip per update (old pilot: 0.2)
    separate_grad_clip=1,     # 1 = clip actor and critic gradients separately; 0 = jointly (old pilot)
    warmup_frac=0.05, p_both=0.5, pool_snapshot_frac=0.6,
    snapshot_every=20, pool_size=20, eval_every_hands=50_000, eval_deals=2000, final_eval_deals=10_000,
)
TEAMS = {"I": "individual", "C": "team"}
OPP_KINDS = ("current", "snapshot", "bot")


# ----- small utilities ---------------------------------------------------------
class RunLock:
    """Refuse to start a second process on the same run folder (released when the process dies)."""

    def __init__(self, path):
        self.f = open(path, "a+")
        try:
            if os.name == "nt":
                import msvcrt
                self.f.seek(0)
                msvcrt.locking(self.f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SystemExit(f"{path.parent} is already being trained by another process.")


class CsvLog:
    """Append-only CSV; on resume rows written after the checkpoint are dropped."""

    def __init__(self, path, keep_upto):
        self.path = path
        self.fields = None
        if path.exists():
            with path.open(encoding="utf-8-sig", newline="") as f:
                rows = [r for r in csv.DictReader(f) if int(r["update"]) <= keep_upto]
            if rows:
                self.fields = list(rows[0])
                self._write(rows, "w")
            else:
                path.unlink()

    def _write(self, rows, mode):
        with self.path.open(mode, encoding="utf-8-sig" if mode == "w" else "utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.fields)
            if mode == "w":
                w.writeheader()
            w.writerows(rows)

    def append(self, row):
        row = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()}
        if self.fields is None:
            self.fields = list(row)
            self._write([row], "w")
        else:
            self._write([row], "a")


def atomic_save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    if path.exists():
        os.replace(path, path.with_name(path.stem + "_prev.pt"))
    os.replace(tmp, path)


def fmt_time(sec):
    sec = int(sec)
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m" if sec >= 3600 else f"{sec // 60}m{sec % 60:02d}s"


# ----- the run -------------------------------------------------------------------
class Run:
    def __init__(self, cfg, out):
        self.cfg, self.out = cfg, out
        seed = cfg["seed"]
        self.critic_dim, _, prefix = CRITICS[cfg["critic"]]
        self.tag = f"{prefix} s{seed}"
        self.per_update = cfg["n_tables"] * cfg["hands_per_table"]
        self.total_updates = math.ceil(cfg["total_hands"] / self.per_update)
        self.warmup_updates = math.ceil(cfg["warmup_frac"] * self.total_updates)
        self.eval_every = max(1, round(cfg["eval_every_hands"] / self.per_update))

        torch.manual_seed(seed)
        self.agents = {k: TeamAgent(OBS_DIM, self.critic_dim, cfg["hidden"]) for k in TEAMS}
        self.opts = {k: torch.optim.Adam(a.parameters(), lr=cfg["lr"], eps=1e-5) for k, a in self.agents.items()}
        self.rvar = {k: RunningVar() for k in TEAMS}
        self.tables = [Table(random.Random(seed * 1_000_003 + i)) for i in range(cfg["n_tables"])]
        self.rng = np.random.default_rng(seed)
        self.gen = torch.Generator().manual_seed(seed)
        self.update = 0
        self.elapsed = 0.0
        self.pool = {k: [] for k in TEAMS}  # snapshot file names, oldest first
        self._snap_cache = {}
        self.learners = {k: NetController(a, k, TEAMS[k], learn=True, critic=cfg["critic"])
                         for k, a in self.agents.items()}
        self.bots = {b: BotController(b) for b in BOT_NAMES}
        (out / "pool").mkdir(parents=True, exist_ok=True)

    # --- checkpoint ---
    def state(self):
        return {
            "config": self.cfg, "update": self.update, "elapsed": self.elapsed,
            "agents": {k: a.state_dict() for k, a in self.agents.items()},
            "opts": {k: o.state_dict() for k, o in self.opts.items()},
            "rvar": {k: r.state_dict() for k, r in self.rvar.items()},
            "pool": self.pool,
            "tables": [t.deck_rng.getstate() for t in self.tables],
            "np_rng": self.rng.bit_generator.state,
            "torch_gen": self.gen.get_state(),
        }

    def load(self, s):
        self.update, self.elapsed = s["update"], s["elapsed"]
        for k in TEAMS:
            self.agents[k].load_state_dict(s["agents"][k])
            self.opts[k].load_state_dict(s["opts"][k])
            self.rvar[k].load_state_dict(s["rvar"][k])
        self.pool = s["pool"]
        for t, st in zip(self.tables, s["tables"]):
            t.deck_rng.setstate(st)
        self.rng.bit_generator.state = s["np_rng"]
        self.gen.set_state(s["torch_gen"])

    # --- opponents ---
    def snapshot_ctrl(self, team, fname):
        ctrl = self._snap_cache.get(fname)
        if ctrl is None:
            agent = TeamAgent(OBS_DIM, 1, self.cfg["hidden"])
            agent.actor.load_state_dict(torch.load(self.out / "pool" / fname, weights_only=True))
            ctrl = self._snap_cache[fname] = NetController(agent, f"snap:{fname}")
        return ctrl

    def pool_opponent(self, team):
        snaps = self.pool[team]
        if snaps and self.rng.random() < self.cfg["pool_snapshot_frac"]:
            return self.snapshot_ctrl(team, snaps[int(self.rng.integers(len(snaps)))]), "snapshot"
        return self.bots[BOT_NAMES[int(self.rng.integers(len(BOT_NAMES)))]], "bot"

    def lineups(self):
        I, C = self.learners["I"], self.learners["C"]
        lineups, kinds = [], []
        warm = self.update < self.warmup_updates
        p_both = self.cfg["p_both"]
        for i in range(len(self.tables)):
            if warm:
                bot = self.bots[BOT_NAMES[int(self.rng.integers(len(BOT_NAMES)))]]
                lineups.append((I, bot) if i % 2 == 0 else (bot, C))
                kinds.append("bot")
                continue
            r = self.rng.random()
            if r < p_both:
                lineups.append((I, C))
                kinds.append("current")
            elif r < p_both + (1 - p_both) / 2:
                opp, kind = self.pool_opponent("C")
                lineups.append((I, opp))
                kinds.append(kind)
            else:
                opp, kind = self.pool_opponent("I")
                lineups.append((opp, C))
                kinds.append(kind)
        return lineups, kinds

    # --- one PPO iteration ---
    def train_step(self):
        cfg = self.cfg
        frac = 1.0 - self.update / self.total_updates
        lr = cfg["lr"] * frac
        ent = cfg["ent_end"] + (cfg["ent_start"] - cfg["ent_end"]) * frac
        lineups, kinds = self.lineups()
        for c in self.learners.values():
            c.episodes = []
        results, kind_counts = play(self.tables, lineups, cfg["hands_per_table"], self.rng, kinds)

        row = {"update": self.update + 1, "hands": (self.update + 1) * self.per_update,
               "warmup": int(self.update < self.warmup_updates), "lr": lr, "ent_coef": ent}
        profits = {k: {o: [] for o in OPP_KINDS} for k in TEAMS}
        for i, _, profit in results:
            left, right = lineups[i]
            if left is self.learners["I"]:
                profits["I"][kinds[i]].append(sum(profit[:3]))
            if right is self.learners["C"]:
                profits["C"][kinds[i]].append(sum(profit[3:]))
        for k, ctrl in self.learners.items():
            for o in OPP_KINDS:
                row[f"{k}_bb100_vs_{o}"] = bb100(profits[k][o])[0] if profits[k][o] else float("nan")
            if not ctrl.episodes:
                row[f"{k}_samples"] = 0
                continue
            batch = self.make_batch(k, ctrl.episodes)
            stats = ppo_update(self.agents[k], self.opts[k], batch, cfg, lr, ent, self.gen)
            row[f"{k}_samples"] = len(batch["act"])
            row[f"{k}_reward_std"] = math.sqrt(self.rvar[k].var)
            row.update({f"{k}_{s}": v for s, v in stats.items()})
            counts = kind_counts[k]
            for j, name in enumerate(KIND_NAMES):
                row[f"{k}_rate_{name}"] = counts[j] / max(1, counts.sum())
            ctrl.episodes = []
        self.update += 1
        return row

    def make_batch(self, team, episodes):
        rv = self.rvar[team]
        rv.update([r for _, r, _ in episodes])
        scale = rv.scale
        obs, cin, mask, act, logp, value, adv, ret = [], [], [], [], [], [], [], []
        for steps, reward, _ in episodes:
            values = [s["value"] for s in steps]
            a = gae(values, reward * scale, self.cfg["gae_lambda"])
            for s, adv_t, v in zip(steps, a, values):
                obs.append(s["obs"])
                if s["cin"] is not None:
                    cin.append(s["cin"])
                mask.append(s["mask"])
                act.append(s["act"])
                logp.append(s["logp"])
                value.append(v)
                adv.append(adv_t)
                ret.append(adv_t + v)
        obs_t = torch.from_numpy(np.stack(obs))
        return {"obs": obs_t, "cin": torch.from_numpy(np.stack(cin)) if cin else obs_t,
                "mask": torch.from_numpy(np.stack(mask)), "act": torch.tensor(act),
                "logp": torch.tensor(logp, dtype=torch.float32), "value": torch.tensor(value, dtype=torch.float32),
                "adv": torch.tensor(np.array(adv), dtype=torch.float32), "ret": torch.tensor(np.array(ret), dtype=torch.float32)}

    def save_snapshots(self):
        for k, a in self.agents.items():
            fname = f"{k}_{self.update:05d}.pt"
            torch.save(a.actor.state_dict(), self.out / "pool" / fname)
            self.pool[k] = (self.pool[k] + [fname])[-self.cfg["pool_size"]:]

    # --- evaluation (own RNG streams; never touches the training RNGs) ---
    def evaluate(self, deals):
        frozen = {k: NetController(a, f"{k}_eval") for k, a in self.agents.items()}
        n_tables = min(256, deals)
        deal_seed = 10_000_000 + self.cfg["seed"]
        out = {}
        v = duplicate_match(frozen["I"], frozen["C"], deals, n_tables, deal_seed, [self.cfg["seed"], 0])
        out["I_vs_C_bb100"], out["I_vs_C_ci95"] = bb100(v)
        for n, (k, ctrl) in enumerate(frozen.items()):
            for m, (b, bot) in enumerate(self.bots.items()):
                v = duplicate_match(ctrl, bot, deals, n_tables, deal_seed, [self.cfg["seed"], 1 + n, m])
                out[f"{k}_vs_{b}_bb100"], out[f"{k}_vs_{b}_ci95"] = bb100(v)
        return out


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--critic", choices=list(CRITICS), required=True,
                   help="local = IPPO, team = MAPPO with teammates' hands, global = MAPPO with all hands")
    p.add_argument("--out", type=Path, help="run folder (default runs/<ippo|mappo_team|mappo>_s<seed>)")
    for k, v in DEFAULTS.items():
        p.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    p.add_argument("--overwrite", action="store_true", help="delete this run folder and start over")
    p.add_argument("--stop-after-updates", type=int, default=0, help=argparse.SUPPRESS)  # tests: simulate a stop
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def no_power_throttling():
    """Windows 11 throttles background processes without a window (EcoQoS: efficiency cores, low clock),
    which halves training speed under pythonw. Opt this process out. No-op elsewhere."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        from ctypes import wintypes

        class State(ctypes.Structure):
            _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]
        k = ctypes.WinDLL("kernel32")
        k.GetCurrentProcess.restype = wintypes.HANDLE
        s = State(1, 0x1, 0)  # control EXECUTION_SPEED, state 0 = never throttle
        k.SetProcessInformation(k.GetCurrentProcess(), 4, ctypes.byref(s), ctypes.sizeof(s))  # 4 = ProcessPowerThrottling
    except Exception:
        pass


def main(argv=None):
    args = parse(argv)
    torch.set_num_threads(1)
    no_power_throttling()
    cfg = {"seed": args.seed, "critic": args.critic, **{k: getattr(args, k) for k in DEFAULTS}}
    out = args.out or Path("runs") / f"{CRITICS[args.critic][2]}_s{args.seed}"
    if args.overwrite and (out / "config.json").exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    lock = RunLock(out / "run.lock")  # noqa: F841 (held for the life of the process)
    if (out / "done.json").exists():
        print(f"{out} already complete; skipping.")
        return 0

    cfg_path = out / "config.json"
    if cfg_path.exists():
        saved = json.loads(cfg_path.read_text(encoding="utf8"))
        diff = {k: (saved.get(k), v) for k, v in cfg.items() if saved.get(k) != v}
        if diff:
            raise SystemExit(f"{out} was started with different settings {diff}. "
                             "Use the same settings, another --out, or --overwrite.")
    else:
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf8")

    run = Run(cfg, out)
    ckpt = out / "checkpoint.pt"
    for path in (ckpt, out / "checkpoint_prev.pt"):
        if path.exists():
            try:
                run.load(torch.load(path, weights_only=False))
                print(f"[{run.tag}] resumed from {path.name}: update {run.update}/{run.total_updates}", flush=True)
                break
            except Exception as e:  # corrupted file: fall back to the previous checkpoint
                print(f"[{run.tag}] could not read {path.name} ({e}); trying older checkpoint", flush=True)
    train_log = CsvLog(out / "train_log.csv", run.update)
    eval_log = CsvLog(out / "eval_log.csv", run.update)

    try:
        while run.update < run.total_updates:
            t0 = time.perf_counter()
            row = run.train_step()
            if run.update % cfg["snapshot_every"] == 0:
                run.save_snapshots()
            dt = time.perf_counter() - t0
            run.elapsed += dt
            row["seconds"] = dt
            row["hands_per_sec"] = run.per_update / dt
            train_log.append(row)
            if run.update % run.eval_every == 0 and run.update < run.total_updates:
                ev = run.evaluate(cfg["eval_deals"])
                eval_log.append({"update": run.update, "hands": row["hands"], **ev})
            atomic_save(run.state(), ckpt)
            if not args.quiet:
                left = (run.total_updates - run.update) * run.elapsed / max(1, run.update)
                print(f"[{run.tag}] update {run.update}/{run.total_updates} | {row['hands']:,} hands | "
                      f"{row['hands_per_sec']:.0f} hands/s | I vs C now {row['I_bb100_vs_current']:+.1f} BB/100 | "
                      f"ent I {row['I_entropy']:.2f} C {row['C_entropy']:.2f} | ETA {fmt_time(left)}", flush=True)
            if args.stop_after_updates and run.update >= args.stop_after_updates:
                print(f"[{run.tag}] stopped after update {run.update} (--stop-after-updates)", flush=True)
                return 0
    except KeyboardInterrupt:
        print(f"\n[{run.tag}] interrupted. Run the same command to resume from update {run.update}.", flush=True)
        return 130

    final = run.evaluate(cfg["final_eval_deals"])
    eval_log.append({"update": run.update, "hands": run.update * run.per_update, **final})
    torch.save({"config": cfg, "obs_dim": OBS_DIM, "critic_dim": run.critic_dim,
                "agents": {k: a.state_dict() for k, a in run.agents.items()}}, out / "final_policies.pt")
    (out / "done.json").write_text(json.dumps({"update": run.update, "hands": run.update * run.per_update,
                                               "train_seconds": run.elapsed, "final_eval": final}, indent=2),
                                   encoding="utf8")
    print(f"[{run.tag}] done. I vs C {final['I_vs_C_bb100']:+.2f} +/- {final['I_vs_C_ci95']:.2f} BB/100", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
