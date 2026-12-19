"""The storage pilot: train a learned put-away rule under Token Passing, then compare it with
the three rules. Not in the thesis. See storage/learned.py and training/storage_ppo.py.

    python scripts/storage_pilot.py train --config configs/pilot_storage/fleet_8.yaml \\
        --out DIR --iterations 500 --workers 8
    python scripts/storage_pilot.py evaluate --config configs/pilot_storage/fleet_8.yaml \\
        --checkpoint DIR/checkpoints/latest.pt --seeds 20 --out DIR/eval --workers 8

`train` writes DIR/settings.json, DIR/progress.jsonl (one line per iteration) and
DIR/checkpoints/. `--resume CHECKPOINT` continues a run.

`evaluate` plays every rule of EVALUATION_RULES (fixed, demand, congestion, random, learned) on
the first `--seeds` test seeds, one row per (rule, seed) in OUT/rows.jsonl, written as each
episode ends, so a run started again skips the rows already there. OUT/summary.md gives the
check and the means over seeds per rule, the paired difference of learned against every other
rule on the seeds where both keep up, with its 95 % t interval, and the diagnostics. The pilot is
read like any run (notes/measures_catalogue.md in thesis-progress): the check, then the pick
service time, then the put-away service time. Nothing is decided here.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
from pathlib import Path
from typing import Any, Sequence

from slap_mapd_coupling.evaluation.comparison import _mean_and_interval
from slap_mapd_coupling.models.storage_policy import StoragePolicyConfig
from slap_mapd_coupling.training.config import split_seeds
from slap_mapd_coupling.training.storage_ppo import (
    EVALUATION_RULES,
    StoragePPOConfig,
    evaluation_job,
    pilot_setup,
    train,
)

ROWS = "rows.jsonl"
SUMMARY = "summary.md"
# The summary's columns, in the order a run is read (notes/measures_catalogue.md in
# thesis-progress): the check, the result, its cost, then where the pick time went.
MEASURES = (
    ("pick service", "mean_service_time"),
    ("put-away service", "mean_putaway_service_time"),
    ("wait for agent", "mean_wait_for_agent"),
    ("travel", "mean_travel_time"),
    ("blocked", "mean_blocked_time"),
)
# Read only when a result needs explaining. loaded_total is the pilot's training signal.
DIAGNOSTICS = (
    ("robot busy share", "robot_busy_share"),
    ("pick wait, shelf taken", "mean_pick_wait_pickup_taken"),
    ("pick wait, delivery taken", "mean_pick_wait_delivery_taken"),
    ("put-away wait, receiving taken", "mean_putaway_wait_pickup_taken"),
    ("put-away wait, shelf taken", "mean_putaway_wait_delivery_taken"),
    ("SKUs split", "mean_split_skus"),
    ("loaded total", "loaded_total"),
)
# Learned against each rule, paired by seed, on the result and its cost.
PAIRED = ("mean_service_time", "mean_putaway_service_time")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    trainer = commands.add_parser("train")
    trainer.add_argument("--config", type=Path, required=True)
    trainer.add_argument("--out", type=Path, required=True)
    trainer.add_argument("--iterations", type=int, required=True)
    trainer.add_argument("--workers", type=int, default=1)
    trainer.add_argument("--checkpoint-every", type=int, default=25)
    trainer.add_argument("--resume", type=Path, default=None)
    trainer.add_argument("--max-hours", type=float, default=None, help="wall-clock limit")
    trainer.add_argument(
        "--router",
        type=Path,
        default=None,
        help="the folder of a checkpoint of a trained controller (PPO_x/checkpoint_000027), which "
        "then routes every episode, frozen, instead of Token Passing. --config is not read.",
    )
    trainer.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="a StoragePPOConfig or StoragePolicyConfig field, e.g. --set gamma=0.5",
    )
    evaluator = commands.add_parser("evaluate")
    evaluator.add_argument("--config", type=Path, required=True)
    evaluator.add_argument("--checkpoint", type=Path, default=None)
    evaluator.add_argument("--seeds", type=int, required=True)
    evaluator.add_argument("--out", type=Path, required=True)
    evaluator.add_argument("--workers", type=int, default=1)
    evaluator.add_argument("--rules", nargs="+", default=list(EVALUATION_RULES))
    evaluator.add_argument("--router", type=Path, default=None, help="as for train")
    for sub in (trainer, evaluator):
        sub.add_argument(
            "--horizon", type=int, default=None, help="episode length, the spec's when not given"
        )
    args = parser.parse_args(argv)

    if args.command == "train":
        ppo_config, policy_config = _settings(args.set)
        last = train(
            args.config,
            args.out,
            args.iterations,
            ppo_config=ppo_config,
            policy_config=policy_config,
            num_workers=args.workers,
            checkpoint_every=args.checkpoint_every,
            resume=args.resume,
            max_hours=args.max_hours,
            router=args.router,
            horizon=args.horizon,
        )
        print(f"last checkpoint: {last}")
        return 0

    if "learned" in args.rules and args.checkpoint is None:
        parser.error("the learned rule needs --checkpoint")
    router = None if args.router is None else str(args.router)
    setup = pilot_setup(str(args.config), router, args.horizon)
    seeds = split_seeds(setup.study.seed_split).test[: args.seeds]
    args.out.mkdir(parents=True, exist_ok=True)
    rows_path = args.out / ROWS
    rows = _read_rows(rows_path)
    done = {(row["rule"], row["seed"]) for row in rows}
    checkpoint = None if args.checkpoint is None else str(args.checkpoint)
    jobs = [
        (str(args.config), rule, seed, checkpoint, router, args.horizon)
        for rule in args.rules
        for seed in seeds
        if (rule, seed) not in done
    ]
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        for row in pool.imap_unordered(evaluation_job, jobs):
            with rows_path.open("a", encoding="utf-8") as sink:
                sink.write(json.dumps(row) + "\n")
            rows.append(row)
            print(f"{row['rule']} seed {row['seed']}: keeps up {row['keeps_up']}", flush=True)
    meta = {"config": str(args.config), "checkpoint": checkpoint, "seeds": list(seeds)}
    (args.out / SUMMARY).write_text(summary(rows, meta), encoding="utf-8")
    print(f"summary: {args.out / SUMMARY}")
    return 0


def _settings(pairs: Sequence[str]) -> tuple[StoragePPOConfig, StoragePolicyConfig]:
    """StoragePPOConfig and StoragePolicyConfig with the --set KEY=VALUE overrides. A key that
    is in neither is an error."""
    ppo: dict[str, str] = {}
    policy: dict[str, str] = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep:
            raise SystemExit(f"--set needs KEY=VALUE, got {pair!r}")
        if key in StoragePPOConfig.model_fields:
            ppo[key] = value
        elif key in StoragePolicyConfig.model_fields:
            policy[key] = value
        else:
            raise SystemExit(f"--set {key}: not a StoragePPOConfig or StoragePolicyConfig field")
    return StoragePPOConfig.model_validate(ppo), StoragePolicyConfig.model_validate(policy)


def _read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def _means(runs: list[dict[str, Any]], columns: Sequence[tuple[str, str]]) -> list[str]:
    cells = []
    for _, name in columns:
        values = [run[name] for run in runs if run.get(name) is not None]
        cells.append(_fmt(sum(values) / len(values)) if values else "n/a")
    return cells


def summary(rows: list[dict[str, Any]], meta: dict[str, Any]) -> str:
    """The check and the means per rule, then learned against every other rule on the seeds
    where both keep up, paired, then the diagnostics."""
    by_rule: dict[str, dict[int, dict[str, Any]]] = {}
    for row in rows:
        by_rule.setdefault(row["rule"], {})[row["seed"]] = row
    rules = [rule for rule in EVALUATION_RULES if rule in by_rule]
    lines = [
        "# Storage pilot evaluation",
        "",
        f"Config `{meta['config']}`, checkpoint `{meta['checkpoint']}`, "
        f"{len(meta['seeds'])} test seeds, Token Passing. A run keeps up when its picks and its "
        "put-aways each pass the check ([A59]). Service times are means over all seeds, but only "
        "a rule that keeps up on every seed is compared on them.",
        "",
        "## Check and result",
        "",
        "| rule | seeds | keeps up | picks keep up | put-aways keep up | "
        + " | ".join(label for label, _ in MEASURES)
        + " |",
        "|---|---|---|---|---|" + "---|" * len(MEASURES),
    ]
    for rule in rules:
        runs = list(by_rule[rule].values())
        checks = ("keeps_up", "keeps_up_picks", "keeps_up_putaways")
        counts = [sum(1 for run in runs if run.get(key)) for key in checks]
        lines.append(
            f"| {rule} | {len(runs)} | "
            + " | ".join(str(c) for c in counts)
            + " | "
            + " | ".join(_means(runs, MEASURES))
            + " |"
        )
    if "learned" in by_rule:
        lines += [
            "",
            "## Learned minus each rule, paired by seed (95 % t interval)",
            "",
            "Over the seeds on which both keep up. Negative is better for the learned rule.",
            "",
            "| against | measure | seeds | mean | low | high |",
            "|---|---|---|---|---|---|",
        ]
        learned = by_rule["learned"]
        for rule in rules:
            if rule == "learned":
                continue
            for name in PAIRED:
                pairs = [
                    learned[seed][name] - other[name]
                    for seed, other in by_rule[rule].items()
                    if seed in learned
                    and learned[seed].get("keeps_up")
                    and other.get("keeps_up")
                    and learned[seed][name] is not None
                    and other[name] is not None
                ]
                if len(pairs) < 2:
                    lines.append(f"| {rule} | {name} | {len(pairs)} | n/a | n/a | n/a |")
                    continue
                mean, low, high = _mean_and_interval(pairs, 0.95)
                lines.append(
                    f"| {rule} | {name} | {len(pairs)} | {mean:.2f} | {low:.2f} | {high:.2f} |"
                )
    lines += [
        "",
        "## Diagnostics",
        "",
        "| rule | " + " | ".join(label for label, _ in DIAGNOSTICS) + " |",
        "|---|" + "---|" * len(DIAGNOSTICS),
    ]
    for rule in rules:
        runs = list(by_rule[rule].values())
        lines.append(f"| {rule} | " + " | ".join(_means(runs, DIAGNOSTICS)) + " |")
    return "\n".join(lines) + "\n"

if __name__ == "__main__":
    sys.exit(main())
