"""Check of benchmarks/ma2017_learned.py: one episode of a run's own test warehouse, played twice
from the same checkpoint and seed. Once through the study's evaluation (evaluate_run.play), once
through the benchmark's pieces (a pool built like GridPool, the adapter loop of run_learned) with
the study's own core. The two results must be the same.

    python scripts/ma2017_equivalence.py RUN_DIR CHECKPOINT --seed 200000 --steps 300
"""

from __future__ import annotations

import argparse
from pathlib import Path

from slap_mapd_coupling.evaluation.evaluator import _to_run_metrics
from slap_mapd_coupling.models.window_tables import pad_tables
from slap_mapd_coupling.training.arm import POOLING, build_arm
from slap_mapd_coupling.training.env import WarehouseMAPDMultiAgentEnv, arm_window_tables
from slap_mapd_coupling.training.evaluate_run import _studies, play
from slap_mapd_coupling.training.policy import ModulePolicy
from slap_mapd_coupling.training.spec import build_experiment_config
from slap_mapd_coupling.training.trainer import load_module
from slap_mapd_coupling.training.warehouses import Warehouse, _pooling


class OwnPool:
    """GridPool's logic on a built warehouse of the study: the arm and tables at its own cap."""

    def __init__(self, spec, built) -> None:
        max_messages = spec.arm.max_messages or max(spec.experiment.num_agents - 1, 1)
        arm = build_arm(built.instance, spec.controller, spec.experiment.observation_depth,
                        num_zones=spec.arm.num_zones, max_messages=max_messages)
        self._w = Warehouse(built.seed, built.instance, built.skus, built.capacities, built.counts,
                            arm.zones, arm.encoding)
        self._tables = arm_window_tables(built.instance.graph, spec.controller,
                                         spec.experiment.observation_depth, arm.encoding,
                                         arm.zones, _pooling(spec))
        self._d_max = int(self._tables.move_target_index.shape[1])
        self._cap = arm.encoding.max_local_nodes

    def warehouse(self, seed):
        return self._w

    def tables(self, seed, padded=True):
        return pad_tables(self._tables, self._cap, self._d_max) if padded else self._tables

    def manifest(self):
        return {"max_local_nodes": self._cap, "d_max": self._d_max, "seeds": [self._w.seed]}

    def encoding(self):
        return self._w.encoding


KEYS = ("throughput", "served_share", "mean_service_time", "mean_travel_time",
        "mean_blocked_time", "backlog", "longest_stand_still")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--seed", type=int, default=200000)
    p.add_argument("--steps", type=int, default=300)
    a = p.parse_args()

    _, _, test_spec, test_study = _studies(a.run_dir, 20, 5, None, a.steps, 0)
    standard = play(test_study, test_spec, a.checkpoint, a.seed)

    built = test_study.pool.warehouse(a.seed)
    pool = OwnPool(test_spec, built)
    module = load_module(a.checkpoint)
    lookup = module.encoder.lookup
    lookup._pool = pool
    lookup._tables.clear()
    lookup._joined.clear()
    config = build_experiment_config(test_spec, a.seed)
    adapter = WarehouseMAPDMultiAgentEnv(
        built.instance.graph, built.skus, built.counts, built.capacities, config,
        pool.encoding(), (a.seed,), pooling=POOLING[test_spec.controller],
        zones=pool.warehouse(a.seed).zones, pool=pool,
    )
    obs, _ = adapter.reset(seed=a.seed)
    policy = ModulePolicy(module, None)
    policy.reset(a.seed, record_runtime=adapter.core.log.record_routing_runtime)
    while adapter.core.t < config.horizon:
        while True:
            obs = adapter.step(policy(obs, adapter.core.t))[0]
            if adapter.timestep_completed:
                break
    ours = _to_run_metrics(adapter.core, config)
    same = True
    for k in KEYS:
        x, y = getattr(standard, k, None), getattr(ours, k, None)
        flag = "same" if x == y else "DIFFERENT"
        same &= x == y
        print(f"{k:22s} standard {x}  benchmark path {y}  {flag}")
    print("ALL SAME" if same else "MISMATCH")


if __name__ == "__main__":
    main()
