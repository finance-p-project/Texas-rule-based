"""Train one type (A-F) on the common engine with MAPPO: actors see only what the type allows,
the critic also sees every hole card during training.

    python -m holdem_mappo.train --type C --seed 42

The team trains against itself (current policy on both sides), against its own past snapshots and
against the fixed bots. Every table has the learning team on at least one side, so every hand counts
towards the training budget.

Resumable: a checkpoint is written after every PPO update. Running the same command again continues
from the last completed update and gives the same result as an uninterrupted run.
"""
import argparse
import csv
import json
import math
import os
import platform
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

from holdem_common import ACTION_NAMES, BOTS, VERSION as ENGINE_VERSION
from .features import ACTOR_DIM, CRITIC_DIM
from .ppo import TYPES, RunningVar, gae, make_nets, ppo_update
from .rollout import BotController, NetController, bb100, duplicate_match, play

DEFAULTS = dict(
    total_hands=1_000_000, n_tables=256, hands_per_table=16, hidden=256,
    epochs=4, minibatches=16, lr=3e-4, lr_end_frac=0.1, clip=0.2, vf_coef=0.5,
    ent_start=0.01, ent_end=0.001, gae_lambda=0.95, max_grad_norm=0.5,
    warmup_frac=0.05, p_self=0.5, pool_snapshot_frac=0.6, snapshot_every=20, pool_size=20,
    eval_every_hands=100_000, eval_deals=2000, final_eval_deals=10_000,
    max_hours=12.0,           # rule: one run must finish within 12 hours; stop and keep the policy if it does not
)
BOT_NAMES = tuple(BOTS)
OPP_KINDS = ("snapshot", "bot")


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


def hardware():
    """Machine record that the rules ask every entry to report."""
    info = {"cpu": platform.processor() or platform.machine(), "logical_cpus": os.cpu_count(),
            "torch_threads": torch.get_num_threads(), "platform": platform.platform(),
            "python": platform.python_version(), "torch": torch.__version__, "ram_gb": None,
            "concurrent_runs": int(os.environ.get("HOLDEM_MAPPO_WORKERS", "1"))}
    try:
        if sys.platform == "win32":
            import ctypes

            class Mem(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (n, ctypes.c_ulonglong) for n in ("total", "avail", "tp", "ap", "tv", "av", "aev")]
            m = Mem()
            m.length = ctypes.sizeof(m)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            info["ram_gb"] = round(m.total / 2 ** 30, 1)
        else:
            info["ram_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30, 1)
    except Exception:
        pass
    return info


def no_power_throttling():
    """Windows 11 throttles background processes without a window (EcoQoS), which halves training
    speed under pythonw. Opt this process out. No-op elsewhere."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        from ctypes import wintypes

        class State(ctypes.Structure):
            _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]
        k = ctypes.WinDLL("kernel32")
        k.GetCurrentProcess.restype = wintypes.HANDLE
        s = State(1, 0x1, 0)
        k.SetProcessInformation(k.GetCurrentProcess(), 4, ctypes.byref(s), ctypes.sizeof(s))
    except Exception:
        pass


class Run:
    def __init__(self, cfg, out):
        self.cfg, self.out = cfg, out
        seed, kind = cfg["seed"], cfg["type"]
        self.kind = kind
        self.tag = f"{kind} s{seed}"
        self.per_update = cfg["n_tables"] * cfg["hands_per_table"]
        # round down: a run never trains on more hands than total_hands (the rules cap a run at 1M hands)
        self.total_updates = max(1, cfg["total_hands"] // self.per_update)
        self.warmup_updates = math.ceil(cfg["warmup_frac"] * self.total_updates)
        self.eval_every = max(1, round(cfg["eval_every_hands"] / self.per_update))

        torch.manual_seed(seed)
        self.nets = make_nets(kind, cfg["hidden"])
        self.opts = [torch.optim.Adam(n.parameters(), lr=cfg["lr"], eps=1e-5) for n in self.nets]
        self.rvar = RunningVar()
        self.deal_rngs = [random.Random(seed * 1_000_003 + i) for i in range(cfg["n_tables"])]
        self.rng = np.random.default_rng(seed)
        self.gen = torch.Generator().manual_seed(seed)
        self.update = 0
        self.elapsed = 0.0
        self.pool = []  # snapshot file names, oldest first
        self._snap_cache = {}
        self.learner = NetController(self.nets, kind, "learner", learn=True)
        self.bots = {b: BotController(b, seed * 7919 + i) for i, b in enumerate(BOT_NAMES)}
        (out / "pool").mkdir(parents=True, exist_ok=True)

    # --- checkpoint ---
    def state(self):
        return {
            "config": self.cfg, "update": self.update, "elapsed": self.elapsed,
            "nets": [n.state_dict() for n in self.nets], "opts": [o.state_dict() for o in self.opts],
            "rvar": self.rvar.state_dict(), "pool": self.pool,
            "deal_rngs": [r.getstate() for r in self.deal_rngs],
            "bot_rngs": {b: c.rng.getstate() for b, c in self.bots.items()},
            "np_rng": self.rng.bit_generator.state, "torch_gen": self.gen.get_state(),
        }

    def load(self, s):
        self.update, self.elapsed = s["update"], s["elapsed"]
        for n, o, ns, os_ in zip(self.nets, self.opts, s["nets"], s["opts"]):
            n.load_state_dict(ns)
            o.load_state_dict(os_)
        self.rvar.load_state_dict(s["rvar"])
        self.pool = s["pool"]
        for r, st in zip(self.deal_rngs, s["deal_rngs"]):
            r.setstate(st)
        for b, st in s["bot_rngs"].items():
            self.bots[b].rng.setstate(st)
        self.rng.bit_generator.state = s["np_rng"]
        self.gen.set_state(s["torch_gen"])

    # --- opponents ---
    def snapshot_ctrl(self, fname):
        ctrl = self._snap_cache.get(fname)
        if ctrl is None:
            nets = make_nets(self.kind, self.cfg["hidden"], critic_dim=1)
            for net, sd in zip(nets, torch.load(self.out / "pool" / fname, weights_only=True)):
                net.actor.load_state_dict(sd)
            ctrl = self._snap_cache[fname] = NetController(nets, self.kind, f"snap:{fname}")
        return ctrl

    def pool_opponent(self):
        if self.pool and self.rng.random() < self.cfg["pool_snapshot_frac"]:
            return self.snapshot_ctrl(self.pool[int(self.rng.integers(len(self.pool)))]), "snapshot"
        return self.bots[BOT_NAMES[int(self.rng.integers(len(BOT_NAMES)))]], "bot"

    def lineups(self):
        me = self.learner
        lineups, kinds = [], []
        warm = self.update < self.warmup_updates
        for i in range(len(self.deal_rngs)):
            if warm:
                opp, kind = self.bots[BOT_NAMES[int(self.rng.integers(len(BOT_NAMES)))]], "bot"
            elif self.rng.random() < self.cfg["p_self"]:
                lineups.append((me, me))
                kinds.append("current")
                continue
            else:
                opp, kind = self.pool_opponent()
            lineups.append((me, opp) if i % 2 == 0 else (opp, me))
            kinds.append(kind)
        return lineups, kinds

    # --- one PPO iteration ---
    def train_step(self):
        cfg = self.cfg
        frac = 1.0 - self.update / self.total_updates
        lr = cfg["lr"] * (cfg["lr_end_frac"] + (1 - cfg["lr_end_frac"]) * frac)
        ent = cfg["ent_end"] + (cfg["ent_start"] - cfg["ent_end"]) * frac
        lineups, kinds = self.lineups()
        me = self.learner
        me.episodes = [[] for _ in self.nets]
        me.counts[:] = 0
        results = play(self.deal_rngs, lineups, cfg["hands_per_table"], self.rng, kinds)

        row = {"update": self.update + 1, "hands": (self.update + 1) * self.per_update,
               "warmup": int(self.update < self.warmup_updates), "lr": lr, "ent_coef": ent}
        profits = {o: [] for o in OPP_KINDS}
        for i, _, profit in results:
            if kinds[i] != "current":
                profits[kinds[i]].append(sum(profit[:3]) if lineups[i][0] is me else sum(profit[3:]))
        for o in OPP_KINDS:
            row[f"bb100_vs_{o}"] = bb100(profits[o])[0] if profits[o] else float("nan")
        self.rvar.update([r for eps in me.episodes for _, r, _ in eps])
        row["reward_std"] = math.sqrt(self.rvar.var)
        row["samples"] = 0
        stats = []
        for net, opt, episodes in zip(self.nets, self.opts, me.episodes):
            if not episodes:
                continue
            batch = self.make_batch(episodes)
            row["samples"] += len(batch["act"])
            stats.append(ppo_update(net, opt, batch, cfg, lr, ent, self.gen))
        for key in stats[0]:
            row[key] = float(np.mean([s[key] for s in stats]))
        for j, name in enumerate(ACTION_NAMES):
            row[f"rate_{name}"] = me.counts[j] / max(1, me.counts.sum())
        me.episodes = [[] for _ in self.nets]
        self.update += 1
        return row

    def make_batch(self, episodes):
        scale = self.rvar.scale
        cin, mask, act, logp, value, adv, ret = [], [], [], [], [], [], []
        for steps, reward, _ in episodes:
            values = [s[4] for s in steps]
            a = gae(values, reward * scale, self.cfg["gae_lambda"])
            for s, adv_t, v in zip(steps, a, values):
                cin.append(s[0])
                mask.append(s[1])
                act.append(s[2])
                logp.append(s[3])
                value.append(v)
                adv.append(adv_t)
                ret.append(adv_t + v)
        return {"cin": torch.from_numpy(np.stack(cin)), "mask": torch.from_numpy(np.stack(mask)),
                "act": torch.tensor(act), "logp": torch.tensor(logp, dtype=torch.float32),
                "value": torch.tensor(value, dtype=torch.float32),
                "adv": torch.tensor(np.array(adv), dtype=torch.float32),
                "ret": torch.tensor(np.array(ret), dtype=torch.float32)}

    def save_snapshot(self):
        fname = f"{self.update:05d}.pt"
        torch.save([n.actor.state_dict() for n in self.nets], self.out / "pool" / fname)
        self.pool = (self.pool + [fname])[-self.cfg["pool_size"]:]

    # --- evaluation (own RNG streams; never touches the training RNGs) ---
    def evaluate(self, deals):
        frozen = NetController(self.nets, self.kind, "eval")
        n_tables = min(256, deals)
        deal_seed = 10_000_000 + self.cfg["seed"]
        out = {}
        for m, b in enumerate(BOT_NAMES):
            v = duplicate_match(frozen, BotController(b, 12345 + m), deals, n_tables, deal_seed, [self.cfg["seed"], m])
            out[f"vs_{b}_bb100"], out[f"vs_{b}_ci95"] = bb100(v)
        out["vs_bots_bb100"] = float(np.mean([out[f"vs_{b}_bb100"] for b in BOT_NAMES]))
        # hands actually played (both seat orientations); evaluation only, not counted as training
        out["eval_hands"] = 2 * n_tables * -(-deals // n_tables) * len(BOT_NAMES)
        return out


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--type", choices=list(TYPES), required=True, help="entry type A-F of the common rules")
    p.add_argument("--seed", type=int, default=42, help="the common rules fix this to 42")
    p.add_argument("--out", type=Path, help="run folder (default runs_nl/<type>_s<seed>)")
    for k, v in DEFAULTS.items():
        p.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    p.add_argument("--overwrite", action="store_true", help="delete this run folder and start over")
    p.add_argument("--stop-after-updates", type=int, default=0, help=argparse.SUPPRESS)  # tests: simulate a stop
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    torch.set_num_threads(1)
    no_power_throttling()
    cfg = {"type": args.type, "seed": args.seed, **{k: getattr(args, k) for k in DEFAULTS}}
    out = args.out or Path("runs_nl") / f"{args.type}_s{args.seed}"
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
    budget = cfg["max_hours"] * 3600
    timed_out = False

    try:
        while run.update < run.total_updates:
            if run.elapsed >= budget:
                timed_out = True
                print(f"[{run.tag}] time limit of {cfg['max_hours']} h reached at update {run.update}; "
                      "keeping the current policy", flush=True)
                break
            t0 = time.perf_counter()
            row = run.train_step()
            if run.update % cfg["snapshot_every"] == 0:
                run.save_snapshot()
            dt = time.perf_counter() - t0
            run.elapsed += dt
            row["seconds"] = dt
            row["hands_per_sec"] = run.per_update / dt
            train_log.append(row)
            if run.update % run.eval_every == 0 and run.update < run.total_updates:
                eval_log.append({"update": run.update, "hands": row["hands"], **run.evaluate(cfg["eval_deals"])})
            atomic_save(run.state(), ckpt)
            if not args.quiet:
                left = (run.total_updates - run.update) * run.elapsed / max(1, run.update)
                print(f"[{run.tag}] update {run.update}/{run.total_updates} | {row['hands']:,} hands | "
                      f"{row['hands_per_sec']:.0f} hands/s | vs bots {row['bb100_vs_bot']:+.0f} BB/100 | "
                      f"ent {row['entropy']:.2f} | EV {row['explained_var']:.2f} | ETA {fmt_time(left)}", flush=True)
            if args.stop_after_updates and run.update >= args.stop_after_updates:
                print(f"[{run.tag}] stopped after update {run.update} (--stop-after-updates)", flush=True)
                return 0
    except KeyboardInterrupt:
        print(f"\n[{run.tag}] interrupted. Run the same command to resume from update {run.update}.", flush=True)
        return 130

    final = run.evaluate(cfg["final_eval_deals"])
    hands = run.update * run.per_update
    eval_log.append({"update": run.update, "hands": hands, **final})
    with (out / "eval_log.csv").open(encoding="utf-8-sig", newline="") as f:
        eval_hands = sum(int(r["eval_hands"]) for r in csv.DictReader(f))
    torch.save({"config": cfg, "type": run.kind, "hidden": cfg["hidden"], "actor_dim": ACTOR_DIM,
                "critic_dim": CRITIC_DIM, "engine_version": ENGINE_VERSION, "trained_hands": hands,
                "actors": [n.actor.state_dict() for n in run.nets]}, out / "final_policy.pt")
    (out / "done.json").write_text(json.dumps({
        "type": run.kind, **TYPES[run.kind], "critic": "all hole cards (MAPPO, training only)",
        "seed": cfg["seed"], "update": run.update, "trained_hands": hands, "eval_hands": eval_hands, "train_seconds": run.elapsed,
        "stopped_by_time_limit": timed_out, "engine_version": ENGINE_VERSION,
        "final_eval": final, "hardware": hardware()}, indent=2), encoding="utf8")
    print(f"[{run.tag}] done: {hands:,} hands in {fmt_time(run.elapsed)}, "
          f"vs bots {final['vs_bots_bb100']:+.1f} BB/100", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
