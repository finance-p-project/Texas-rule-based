"""Tournament entries: one folder per team under tournament/entries/ (folders starting with "_" are ignored).

    python -m tournament.entries --check        # check every entry.json (no policies loaded)
    python -m tournament.entries --pairs        # JSON list of all (pairing, round), for the workflow matrix

Each folder holds
    entry.json   team record (see entries/_template/entry.json and README.md)
    entry.py     def load(entry_dir: pathlib.Path) -> policy with act(obs, legal, rng) and share
    policy files and any code the team's policy needs
"""
import argparse
import hashlib
import importlib.util
import itertools
import json
import sys
from pathlib import Path

from holdem_common import VERSION as ENGINE_VERSION

ROOT = Path(__file__).resolve().parent / "entries"
REPO = Path(__file__).resolve().parent.parent
TYPES = {  # PR 11 rules, "유형 (A~F)": networks, reward, teammates' cards in play
    "A": ("individual", "individual", False), "B": ("individual", "individual", True),
    "C": ("shared", "team", False), "D": ("shared", "team", True),
    "E": ("individual", "team", True), "F": ("individual", "team", False),
}
MAX_RUN_HANDS = 1_000_000
MAX_TOTAL_HANDS = 7_000_000
MAX_RUN_HOURS = 12.0
REQUIRED = ["team", "team_name", "algorithm", "type", "trained_hands", "total_training_hands", "seed",
            "code_commit", "engine_version", "reward", "critic", "central_coordinator", "hardware"]
HARDWARE = ["cpu", "cores", "threads", "concurrent_runs", "ram_gb", "run_hours"]


def folders(root=ROOT):
    return sorted(p for p in Path(root).iterdir() if p.is_dir() and not p.name.startswith(("_", ".")))


def read(folder):
    return json.loads((Path(folder) / "entry.json").read_text(encoding="utf-8"))


def check_record(folder):
    """Rule checks on entry.json alone. Returns a list of problems (empty = fine)."""
    problems = []
    try:
        e = read(folder)
    except (OSError, ValueError) as err:
        return [f"entry.json unreadable: {err}"]
    problems += [f"missing field: {k}" for k in REQUIRED if k not in e]
    problems += [f"missing hardware field: {k}" for k in HARDWARE if k not in e.get("hardware", {})]
    if problems:
        return problems
    if e["type"] not in TYPES:
        problems.append(f"type must be one of A-F, got {e['type']!r}")
    if not isinstance(e["trained_hands"], int) or not 0 < e["trained_hands"] <= MAX_RUN_HANDS:
        problems.append(f"trained_hands must be 1..{MAX_RUN_HANDS:,} (PR 11 rules, '학습 예산')")
    if not isinstance(e["total_training_hands"], int) or not e["trained_hands"] <= e["total_training_hands"] <= MAX_TOTAL_HANDS:
        problems.append(f"total_training_hands must be trained_hands..{MAX_TOTAL_HANDS:,} (PR 11 rules, '학습 예산')")
    if e["seed"] != 42:
        problems.append("seed must be 42 (PR 11 rules, '학습 예산')")
    if e["engine_version"] != ENGINE_VERSION:
        problems.append(f"engine_version {e['engine_version']!r} differs from the common engine {ENGINE_VERSION}")
    if not (isinstance(e["hardware"]["run_hours"], (int, float)) and 0 < e["hardware"]["run_hours"] <= MAX_RUN_HOURS):
        problems.append(f"hardware.run_hours must be 0..{MAX_RUN_HOURS} (PR 11 rules, '학습 예산')")
    if not (Path(folder) / "entry.py").exists():
        problems.append("entry.py missing")
    return problems


def load(folder):
    """Import the team's entry.py and return its policy. Also checks that the declared sharing matches the type."""
    folder = Path(folder).resolve()
    e = read(folder)
    for p in (str(REPO), str(folder)):
        if p not in sys.path:
            sys.path.insert(0, p)
    spec = importlib.util.spec_from_file_location(f"entry_{folder.name}", folder / "entry.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    policy = module.load(folder)
    share = bool(getattr(policy, "share", False))
    if share != TYPES[e["type"]][2]:
        raise ValueError(f"{folder.name}: policy.share={share} but type {e['type']} "
                         f"{'shares' if TYPES[e['type']][2] else 'does not share'} teammates' cards")
    if not callable(getattr(policy, "act", None)):
        raise ValueError(f"{folder.name}: policy has no act(obs, legal, rng)")
    return policy


def fingerprint(folder):
    """sha256 of every file in the entry folder, so results name exactly what was played."""
    out = {}
    for p in sorted(Path(folder).rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            out[p.relative_to(folder).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def pairs(root=ROOT, rounds=1):
    names = [f.name for f in folders(root)]
    return [{"a": a, "b": b, "round": k} for a, b in itertools.combinations(names, 2) for k in range(rounds)]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--check", action="store_true")
    p.add_argument("--pairs", action="store_true")
    args = p.parse_args(argv)
    if args.pairs:
        from .run_pair import ROUNDS
        print(json.dumps(pairs(args.root, ROUNDS)))
        return 0
    bad = 0
    for f in folders(args.root):
        problems = check_record(f)
        bad += bool(problems)
        print(f"{'FAIL' if problems else 'ok  '} {f.name}" + "".join(f"\n     - {x}" for x in problems))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
