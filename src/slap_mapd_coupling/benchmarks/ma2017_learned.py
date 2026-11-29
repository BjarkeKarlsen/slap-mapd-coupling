"""A trained controller on the small warehouse of Ma et al. (2017), next to Token Passing on the
same task sequence (benchmarks/ma2017.py). An extra check, not part of the study: it plays a
policy trained in the study's warehouses on a plain lifelong MAPD problem, a four-neighbour grid
whose task cells lie in corridors, with no stock and no orders.

What is the same as the study: the trained module, its arm (windows, pooling, messages), the
observation, the conflict resolution and the assignment rule (oldest task to the nearest free
agent). What differs: the map, the task stream (Ma et al.'s sequence) and the fleet size. The
section arm takes its zones from the map's columns, three bands. The policy never saw a grid, so
a result mixes the layout with how far the policy carries over, as in the test of scale.

The map has no docks or workstations. Every task cell is a shelf (see episode_graph). The episode ends when every task is finished or at the horizon.

`layout` picks the map: "small" (Figure 4, 500 tasks) or "large" (Figure 6, 1,000 tasks).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from slap_mapd_coupling.benchmarks.ma2017 import (
    _SKU,
    MAPS,
    PlannedTask,
    TaskListEnv,
    instance,
    task_sequence,
)
from slap_mapd_coupling.core.experiment_config import ExperimentConfig
from slap_mapd_coupling.core.graph import VertexId, WarehouseGraph
from slap_mapd_coupling.core.storage_state import SkuType
from slap_mapd_coupling.instances.grid import cell_of, parse_map
from slap_mapd_coupling.training.arm import build_arm
from slap_mapd_coupling.training.env import WarehouseMAPDMultiAgentEnv, arm_window_tables
from slap_mapd_coupling.training.spec import TrainingSpec, build_experiment_config
from slap_mapd_coupling.training.warehouses import Warehouse, _pooling
from slap_mapd_coupling.models.window_tables import pad_tables

NUM_ZONES = 3  # the section arm's zones, as in training


@dataclass(frozen=True)
class GridInstance:
    """The parts of a GeneratedInstance the arm and the episode read."""

    graph: WarehouseGraph
    positions: Mapping[VertexId, tuple[float, float]]
    aisle_index: Mapping[VertexId, int]


class GridPool:
    """A stand-in for training/warehouses.py's WarehousePool that holds one grid warehouse in
    memory, so the module's StoredWindowLookup and the adapter read the grid's window tables."""

    def __init__(
        self, spec: TrainingSpec, graph: WarehouseGraph, seed: int, layout: str = "small"
    ) -> None:
        width = len(parse_map(MAPS[layout])[0])
        positions = {}
        for v in graph.vertices:
            r, c = cell_of(v, width)
            positions[v] = (float(c), float(-r))
        grid = GridInstance(graph, positions, {v: cell_of(v, width)[1] for v in graph.vertices})
        max_messages = spec.arm.max_messages or max(spec.experiment.num_agents - 1, 1)
        arm = build_arm(
            grid,  # type: ignore[arg-type]
            spec.controller,
            spec.experiment.observation_depth,
            num_zones=NUM_ZONES,
            max_messages=max_messages,
        )
        # One unit on one shelf, which the core needs to start, as in TaskListEnv. No task takes
        # it. Stock on every shelf was tried and changed nothing (2026-11-26).
        shelves = sorted(v for v, vertex in graph.vertices.items() if vertex.role.storage)[:1]
        self.seed = seed
        self._warehouse = Warehouse(
            seed,
            grid,  # type: ignore[arg-type]
            {_SKU: SkuType(sku_id=_SKU, unit_capacity=1.0)},
            {v: 1.0 for v in shelves},
            {_SKU: {v: 1 for v in shelves}},
            arm.zones,
            arm.encoding,
        )
        self._tables = arm_window_tables(
            graph,
            spec.controller,
            spec.experiment.observation_depth,
            arm.encoding,
            arm.zones,
            _pooling(spec),
        )
        self._d_max = int(self._tables.move_target_index.shape[1])
        self._cap = arm.encoding.max_local_nodes

    def warehouse(self, seed: int) -> Warehouse:
        return self._warehouse

    def tables(self, seed: int, padded: bool = True) -> Any:
        if not padded:
            return self._tables
        return pad_tables(self._tables, self._cap, self._d_max)

    def manifest(self) -> dict[str, Any]:
        return {"max_local_nodes": self._cap, "d_max": self._d_max, "seeds": [self.seed]}

    def encoding(self) -> Any:
        return self._warehouse.encoding


class TaskListAdapter(WarehouseMAPDMultiAgentEnv):
    """The training adapter with its core replaced by the task-list core, with the study's own
    assignment rule (no assigner given)."""

    def __init__(self, *args: Any, sequence: Sequence[PlannedTask], **kwargs: Any) -> None:
        self._sequence = list(sequence)
        super().__init__(*args, **kwargs)

    def _play_warehouse(self, seed: int) -> None:
        super()._play_warehouse(seed)
        built = self._pool.warehouse(seed)
        self.core = _TaskListCore(
            self.graph, self._sequence, self._config, built.skus, built.counts, built.capacities
        )


class _TaskListCore(TaskListEnv):
    """TaskListEnv with the pool's start stock, and the study's assignment rule."""

    def __init__(self, graph, sequence, config, skus, counts, capacities) -> None:  # type: ignore[no-untyped-def]
        from slap_mapd_coupling.environment.multi_agent_env import WarehouseMAPDEnv

        self._sequence = list(sequence)
        WarehouseMAPDEnv.__init__(self, graph, skus, counts, capacities, config)


# What the trained run keeps on the grid: the controller, what it sees and its reward. The
# storage, stock and demand settings are left at their defaults, since the grid has neither.
KEPT = (
    "controller", "congestion_sensitive", "idle_parking", "communication", "wait_cost",
    "reassignment_cap", "observation_depth", "keep_up_threshold", "stall_length", "discount",
    "deliver_reward", "override_penalty", "move_cost", "congestion_reward_weight",
    "fleet_reward_weight",
)


def grid_config(spec: TrainingSpec, num_agents: int, frequency: float, seed: int, horizon: int) -> ExperimentConfig:
    """The trained run's controller settings with the grid's size and stream, fixed storage in
    the template model, no warm-up."""
    trained = build_experiment_config(spec, seed)
    return ExperimentConfig(
        storage_mode="fixed",
        num_agents=num_agents,
        arrival_rate=frequency,
        seed=seed,
        horizon=horizon,
        **{name: getattr(trained, name) for name in KEPT},
    )


def episode_graph(num_agents: int, seed: int, layout: str = "small") -> WarehouseGraph:
    """Ma et al.'s graph with every task cell a shelf only. The Token Passing check marks a task
    cell as a shelf and a workstation at once, a double role no trained policy has seen, and the
    centralised policy then never steps onto its target (traced 2026-11-26). In the study a pick
    starts at a shelf and a put-away ends at one, so a task from shelf to shelf is in the model.
    Token Passing reads no roles, so its runs are unchanged."""
    from slap_mapd_coupling.core.graph import Vertex, VertexRole

    graph = instance(num_agents, seed, layout)
    vertices = {
        v: (Vertex(id=v, role=VertexRole(storage=True)) if x.role.storage else x)
        for v, x in graph.vertices.items()
    }
    return graph.model_copy(update={"vertices": vertices})


def sequence_of(frequency: float, seed: int, layout: str = "small") -> list[PlannedTask]:
    return task_sequence(frequency, seed, layout=layout)


def bench_row_key(prefix: int, episode: int, t: int, agent_id: int) -> int:
    """training/env.py's row key with room for 4,096 agents instead of 256, for the large map
    (up to 500 agents). The module only matches keys, never decodes them, so any layout that is
    unique per (episode, step, agent) and stays within MAX_ROW_KEY serves. Here 12 agent bits,
    20 step bits, 16 episode bits and 14 prefix bits, 62 in all, as the original."""
    if not 0 <= agent_id < 1 << 12 or not 0 <= t < 1 << 20:
        raise ValueError(f"row key out of range: robot {agent_id}, step {t}.")
    if not 0 <= prefix < 1 << 14:
        raise ValueError(f"row key prefix {prefix} is out of range.")
    key = (prefix << 16) | (episode % (1 << 16))
    return (((key << 20) | t) << 12) | agent_id


SPLIT = (
    "mean_wait_for_agent", "mean_travel_time", "mean_blocked_time",
    "mean_blocked_overridden_time", "mean_blocked_chosen_time",
)


def result_of(core: Any, sequence: Sequence[PlannedTask]) -> dict[str, Any]:
    """Makespan and service time as Ma et al. count them, and where a task's time goes as the
    study counts it (wait for an agent, travel, blocked), over every task released."""
    from slap_mapd_coupling.evaluation.evaluator import _to_run_metrics

    finished = [task for task in core.tasks if task.finish_time is not None]
    metrics = _to_run_metrics(core, core.config.model_copy(update={"horizon": core.t}))
    return {
        **{name: getattr(metrics, name) for name in SPLIT},
        "finished": len(finished),
        "makespan": (
            max(task.finish_time for task in finished) if len(finished) == len(sequence) else None
        ),
        "service_time": (
            sum(task.finish_time - task.release_time for task in finished) / len(finished)
            if finished
            else None
        ),
        "steps": core.t,
    }


def run_learned(
    spec: TrainingSpec,
    checkpoint: Path,
    num_agents: int,
    frequency: float,
    seed: int,
    horizon: int = 10_000,
    device: str | None = None,
    layout: str = "small",
    on_step: Callable[[Any], None] | None = None,
) -> dict[str, Any]:
    """One sampled episode of `checkpoint` on Ma et al.'s map. `on_step`, if given, is called
    with the core after every finished timestep (a trace; it changes nothing)."""
    from slap_mapd_coupling.training.arm import POOLING
    from slap_mapd_coupling.training.policy import ModulePolicy
    from slap_mapd_coupling.training.trainer import load_module

    graph = episode_graph(num_agents, seed, layout)
    sequence = sequence_of(frequency, seed, layout)
    pool = GridPool(spec, graph, seed, layout)
    config = grid_config(spec, num_agents, frequency, seed, horizon)
    module = load_module(checkpoint)
    lookup = module.encoder.lookup
    if lookup is None or not hasattr(lookup, "_pool"):
        raise ValueError(f"{checkpoint} does not read its tables from a pool")
    lookup._pool = pool
    lookup._tables.clear()
    lookup._joined.clear()
    built = pool.warehouse(seed)
    adapter = TaskListAdapter(
        graph,
        built.skus,
        built.counts,
        built.capacities,
        config,
        pool.encoding(),
        (seed,),
        pooling=POOLING[spec.controller],
        zones=built.zones,
        pool=pool,
        sequence=sequence,
    )
    # The adapter keys message rows with training/env.py's row_key, which holds 256 agents.
    # Swapped for this episode only, so the large map's fleets fit.
    import slap_mapd_coupling.training.env as env_module

    original_row_key = env_module.row_key
    env_module.row_key = bench_row_key
    try:
        observations, _ = adapter.reset(seed=seed)
        policy = ModulePolicy(module, device)
        policy.reset(seed, record_runtime=adapter.core.log.record_routing_runtime)
        while adapter.core.t < horizon:
            while True:
                observations = adapter.step(policy(observations, adapter.core.t))[0]
                if adapter.timestep_completed:
                    break
            core = adapter.core
            if on_step is not None:
                on_step(core)
            if len(core.tasks) == len(sequence) and all(
                t.finish_time is not None for t in core.tasks
            ):
                break
    finally:
        env_module.row_key = original_row_key
    return result_of(adapter.core, sequence)


def run_tp(
    num_agents: int,
    frequency: float,
    seed: int,
    horizon: int = 10_000,
    layout: str = "small",
    on_step: Callable[[Any], None] | None = None,
) -> dict[str, Any]:
    """Token Passing on the same map and sequence, as benchmarks/ma2017.py runs it, with the same
    result fields as `run_learned`."""
    from slap_mapd_coupling.benchmarks.ma2017 import config_for
    from slap_mapd_coupling.planners.driver import step_with_planner
    from slap_mapd_coupling.planners.token_passing import TokenPassingPlanner

    graph = episode_graph(num_agents, seed, layout)
    sequence = sequence_of(frequency, seed, layout)
    planner = TokenPassingPlanner()
    env = TaskListEnv(graph, sequence, config_for(num_agents, frequency, seed, horizon), planner)
    while env.t < horizon:
        step_with_planner(env, planner)
        if on_step is not None:
            on_step(env)
        if len(env.tasks) == len(sequence) and all(t.finish_time is not None for t in env.tasks):
            break
    return result_of(env, sequence)
