"""A trained checkpoint on the small warehouse of Ma et al. (2017), and Token Passing on the same
task sequence (benchmarks/ma2017_learned.py). One JSON row per run, appended to OUT.

    python scripts/ma2017_learned.py RUN_DIR CHECKPOINT --agents 10 --frequency 0.2 --seed 0 \\
        --horizon 10000 --out rows.jsonl [--with-tp] [--map large]
    python scripts/ma2017_learned.py --tp-only --agents 100 --frequency 50 --seed 0 \
        --map large --out tp.jsonl

`--tp-only` plays Token Passing alone, with the same result fields, so on the large map it runs
once per (agents, seed) instead of once per controller.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from slap_mapd_coupling.benchmarks.ma2017_learned import run_learned, run_tp
from slap_mapd_coupling.training.evaluate_run import load_run_spec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path, nargs="?")
    parser.add_argument("checkpoint", type=Path, nargs="?")
    parser.add_argument("--tp-only", action="store_true")
    parser.add_argument("--agents", type=int, required=True)
    parser.add_argument("--frequency", type=float, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--horizon", type=int, default=10_000)
    parser.add_argument("--with-tp", action="store_true")
    parser.add_argument("--map", choices=("small", "large"), default="small")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.tp_only:
        started = time.perf_counter()
        row = {
            "controller": "token_passing",
            "agents": args.agents,
            "frequency": args.frequency,
            "seed": args.seed,
            "horizon": args.horizon,
            "map": args.map,
            **run_tp(args.agents, args.frequency, args.seed, args.horizon, layout=args.map),
            "seconds": time.perf_counter() - started,
        }
        _append(args.out, row)
        return
    if args.run_dir is None or args.checkpoint is None:
        parser.error("RUN_DIR and CHECKPOINT are needed unless --tp-only")

    spec = load_run_spec(args.run_dir)
    started = time.perf_counter()
    row = {
        "controller": spec.controller,
        "communication": spec.communication,
        "run_dir": str(args.run_dir),
        "checkpoint": args.checkpoint.name,
        "agents": args.agents,
        "frequency": args.frequency,
        "seed": args.seed,
        "horizon": args.horizon,
        "map": args.map,
        **run_learned(
            spec, args.checkpoint, args.agents, args.frequency, args.seed, args.horizon,
            layout=args.map,
        ),
    }
    row["seconds"] = time.perf_counter() - started
    if args.with_tp:
        tp_started = time.perf_counter()
        tp = run_tp(args.agents, args.frequency, args.seed, args.horizon, layout=args.map)
        tp["seconds"] = time.perf_counter() - tp_started
        row["tp"] = tp
    _append(args.out, row)


def _append(out: Path, row: dict) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
    print(json.dumps(row))


if __name__ == "__main__":
    main()
