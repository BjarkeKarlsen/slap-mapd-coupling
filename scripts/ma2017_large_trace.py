"""A trace of one run on Ma et al.'s map (investigation of the large-map result, task A in
bench_large_tasks.md). Same run as scripts/ma2017_learned.py (same setup, same result fields),
plus a JSON line file with how the run goes over time. Changes nothing in the run.

    python scripts/ma2017_large_trace.py RUN_DIR CHECKPOINT --agents 100 --frequency 50 --seed 0 \\
        --horizon 3000 --map large --out DIR
    python scripts/ma2017_large_trace.py --tp --agents 100 --frequency 50 --seed 0 --map large --out DIR

DIR/trace_<controller>_<agents>_<seed>.jsonl holds, every --every steps, a "step" line:
  t, tasks released, finished, open (released, not finished), waiting (not yet assigned),
  moved / still_task / free (agents at this step), blocked_chosen / blocked_overridden (task steps
  added in the last interval), still_ge50 (agents standing still with a task for 50 steps or more),
  pairs_ge50 (neighbouring pairs both so), longest_still, longest_pair (the longest ever).
Every --pos-every steps a "pos" line holds each agent's [row, col], whether it holds a task, and its
stand-still run. The last line is "final", the result row.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from slap_mapd_coupling.benchmarks.ma2017 import MAPS
from slap_mapd_coupling.benchmarks.ma2017_learned import run_learned, run_tp
from slap_mapd_coupling.instances.grid import cell_of, parse_map
from slap_mapd_coupling.training.evaluate_run import load_run_spec


class Tracer:
    def __init__(self, out, width: int, every: int, pos_every: int) -> None:
        self.out, self.width, self.every, self.pos_every = out, width, every, pos_every
        self.prev: dict = {}
        self.run: dict = {}  # agent -> steps standing still while holding a task
        self.moved = self.still_task = self.free = 0
        self.longest_pair = 0
        self.last_chosen = self.last_over = 0

    def _write(self, kind: str, **fields) -> None:
        self.out.write(json.dumps({"kind": kind, **fields}) + "\n")
        self.out.flush()

    def __call__(self, core) -> None:
        t = core.t
        loc = core.fleet.locations()
        holding = {x.assigned_agent for x in core.tasks
                   if x.assigned_agent is not None and x.finish_time is None}
        moved = still_task = free = 0
        for agent, v in loc.items():
            if agent in holding:
                if self.prev.get(agent) == v:
                    self.run[agent] = self.run.get(agent, 0) + 1
                    still_task += 1
                else:
                    self.run[agent] = 0
            else:
                self.run[agent] = 0
                free += 1
            if self.prev.get(agent) is not None and self.prev[agent] != v:
                moved += 1
        self.prev = dict(loc)
        at = {v: a for a, v in loc.items()}
        pairs = 0
        for agent, v in loc.items():
            ra = self.run.get(agent, 0)
            if ra < 20:
                continue
            for w in core.graph.out_neighbours(v):
                other = at.get(w)
                if other is not None and other > agent:
                    joint = min(ra, self.run.get(other, 0))
                    self.longest_pair = max(self.longest_pair, joint)
                    pairs += joint >= 50
        self.moved += moved
        self.still_task += still_task
        self.free += free
        if t % self.every == 0:
            log = core.log
            chosen_total = sum(log.blocked_ticks_by_task.values())
            over_total = sum(log.overridden_blocked_ticks_by_task.values())
            tasks = core.tasks
            finished = sum(x.finish_time is not None for x in tasks)
            self._write(
                "step", t=t, released=len(tasks), finished=finished, open=len(tasks) - finished,
                waiting=sum(x.assigned_agent is None and x.finish_time is None for x in tasks),
                moved=self.moved / self.every, still_task=self.still_task / self.every,
                free=self.free / self.every,
                blocked_chosen=chosen_total - over_total - self.last_chosen,
                blocked_overridden=over_total - self.last_over,
                still_ge50=sum(r >= 50 for r in self.run.values()), pairs_ge50=pairs,
                longest_still=max(self.run.values(), default=0), longest_pair=self.longest_pair,
            )
            self.last_chosen, self.last_over = chosen_total - over_total, over_total
            self.moved = self.still_task = self.free = 0
        if t % self.pos_every == 0:
            self._write(
                "pos", t=t,
                agents={str(a): [*cell_of(v, self.width), a in holding, self.run.get(a, 0)]
                        for a, v in loc.items()},
            )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("run_dir", type=Path, nargs="?")
    p.add_argument("checkpoint", type=Path, nargs="?")
    p.add_argument("--tp", action="store_true")
    p.add_argument("--agents", type=int, required=True)
    p.add_argument("--frequency", type=float, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--horizon", type=int, default=3000)
    p.add_argument("--map", choices=("small", "large"), default="large")
    p.add_argument("--every", type=int, default=10)
    p.add_argument("--pos-every", type=int, default=100)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    width = len(parse_map(MAPS[a.map])[0])
    a.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    if a.tp:
        name, meta = "token_passing", {"controller": "token_passing"}
    else:
        if a.run_dir is None or a.checkpoint is None:
            p.error("RUN_DIR and CHECKPOINT are needed unless --tp")
        spec = load_run_spec(a.run_dir)
        name = spec.controller + ("_comm" if spec.communication else "")
        meta = {"controller": spec.controller, "communication": spec.communication,
                "run_dir": str(a.run_dir), "checkpoint": a.checkpoint.name}
    path = a.out / f"trace_{name}_{a.agents}_{a.seed}.jsonl"
    with path.open("w", encoding="utf-8") as out:
        tracer = Tracer(out, width, a.every, a.pos_every)
        if a.tp:
            result = run_tp(a.agents, a.frequency, a.seed, a.horizon, layout=a.map, on_step=tracer)
        else:
            result = run_learned(spec, a.checkpoint, a.agents, a.frequency, a.seed, a.horizon,
                                 layout=a.map, on_step=tracer)
        row = {**meta, "agents": a.agents, "frequency": a.frequency, "seed": a.seed,
               "horizon": a.horizon, "map": a.map, **result,
               "seconds": time.perf_counter() - started}
        tracer._write("final", **row)
    print(json.dumps(row))


if __name__ == "__main__":
    main()
