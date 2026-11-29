"""Debug trace of a learned controller on Ma et al.'s map: every PRINT steps, the tasks released,
assigned, picked up and finished, and how many agents moved, stood still while holding a task,
were overridden, or were free. Ends with each agent's position, task and distance to its target.

    python scripts/ma2017_trace.py RUN_DIR CHECKPOINT --agents 10 --frequency 0.2 --steps 400
"""

from __future__ import annotations

import argparse
from pathlib import Path

from slap_mapd_coupling.benchmarks.ma2017_learned import (
    GridPool,
    TaskListAdapter,
    episode_graph,
    grid_config,
    sequence_of,
)
from slap_mapd_coupling.training.arm import POOLING
from slap_mapd_coupling.training.evaluate_run import load_run_spec
from slap_mapd_coupling.training.policy import ModulePolicy
from slap_mapd_coupling.training.trainer import load_module


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--agents", type=int, default=10)
    p.add_argument("--frequency", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--print-every", type=int, default=25)
    p.add_argument("--follow", default=None, help="print this agent's cell every step of the last 40")
    a = p.parse_args()

    spec = load_run_spec(a.run_dir)
    graph = episode_graph(a.agents, a.seed)
    sequence = sequence_of(a.frequency, a.seed)
    pool = GridPool(spec, graph, a.seed)
    config = grid_config(spec, a.agents, a.frequency, a.seed, a.steps)
    print("config:", {k: getattr(config, k) for k in (
        "controller", "storage_mode", "stock_model", "idle_parking", "communication",
        "observation_depth", "congestion_sensitive", "planner")})
    print("encoding:", pool.encoding(), "manifest:", pool.manifest(),
          "zones:", None if pool.warehouse(0).zones is None else [len(z) for z in pool.warehouse(0).zones])
    module = load_module(a.checkpoint)
    lookup = module.encoder.lookup
    lookup._pool = pool
    lookup._tables.clear()
    lookup._joined.clear()
    built = pool.warehouse(a.seed)
    adapter = TaskListAdapter(
        graph, built.skus, built.counts, built.capacities, config, pool.encoding(), (a.seed,),
        pooling=POOLING[spec.controller], zones=built.zones, pool=pool, sequence=sequence,
    )
    obs, _ = adapter.reset(seed=a.seed)
    print("core:", type(adapter.core).__name__, "assigner:", adapter.core._assigner)
    policy = ModulePolicy(module, None)
    policy.reset(a.seed, record_runtime=adapter.core.log.record_routing_runtime)
    moved = still_task = overridden = free = 0
    turns = 0
    while adapter.core.t < a.steps:
        before = dict(adapter.core.fleet.locations())
        while True:
            obs = adapter.step(policy(obs, adapter.core.t))[0]
            turns += 1
            if adapter.timestep_completed:
                break
        core = adapter.core
        after = core.fleet.locations()
        if a.follow is not None and core.t > a.steps - 40:
            ag = next(x for x in after if str(x) == a.follow)
            task = next((t for t in core.tasks if t.assigned_agent == ag and t.finish_time is None), None)
            w = 35
            tgt = None if task is None else (task.delivery_vertex if task.pickup_time is not None else task.pickup_vertex)
            print(f"  t={core.t} agent {ag} cell {divmod(after[ag], w)} target {None if tgt is None else divmod(tgt, w)}")
        holding = {t.assigned_agent for t in core.tasks
                   if t.assigned_agent is not None and t.finish_time is None}
        for agent, loc in after.items():
            if loc != before[agent]:
                moved += 1
            elif agent in holding:
                still_task += 1
            if agent not in holding:
                free += 1
        overridden += len(getattr(core, "last_overridden", ()) or ())
        if core.t % a.print_every == 0:
            ts = core.tasks
            print(f"t={core.t:5d} released {len(ts):4d} assigned-open "
                  f"{sum(t.assigned_agent is not None and t.finish_time is None for t in ts):3d} "
                  f"picked-open {sum(t.pickup_time is not None and t.finish_time is None for t in ts):3d} "
                  f"finished {sum(t.finish_time is not None for t in ts):4d} | per step: moved "
                  f"{moved / a.print_every:5.2f} still-with-task {still_task / a.print_every:5.2f} "
                  f"free {free / a.print_every:5.2f} overridden {overridden / a.print_every:5.2f} "
                  f"turns {turns / a.print_every:5.1f}")
            moved = still_task = overridden = free = turns = 0
    print("agents at the end:")
    for agent, loc in sorted(adapter.core.fleet.locations().items()):
        task = next((t for t in adapter.core.tasks
                     if t.assigned_agent == agent and t.finish_time is None), None)
        target = None if task is None else (task.delivery_vertex if task.pickup_time is not None
                                            else task.pickup_vertex)
        print(f"  agent {agent} at {loc}, task {None if task is None else task.task_id}, "
              f"target {target}")


if __name__ == "__main__":
    main()
