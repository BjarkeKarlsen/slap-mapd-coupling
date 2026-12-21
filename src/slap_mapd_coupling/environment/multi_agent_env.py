"""WarehouseMAPDEnv: the six-stage step loop (sec:method:overview).

At each timestep: (1) orders drawn from P_ord become new tasks, entering
Q_t; (2) task assignment (shared across all controllers) matches free
agents to tasks in Q_t; (3) routing produces one intended action u_i(t)
per agent, using whichever information the active architecture permits;
(4) the conflict-resolution operator revises the joint intended action
into one satisfying the vertex rule and the swap rule, flagging
overridden agents; (5) the environment applies the resolved joint action,
advancing l_i(t), the lifecycle sets (the task stages), and the log; (6) if
t is a storage epoch, the storage rule additionally applies
the storage update. A controller swap touches only stage 3 (routing) and a
storage-rule swap touches only stage 6 -- both go through their
respective registries (docs/controller_integration.md,
docs/storage_rule_integration.md), so this loop never changes when either
is added to.

Stages 1 and 2 run at the end of reset() (for t = 0) and at the end of
every step() that does not end the episode (for the new t). A robot
therefore sees the task it was assigned in the observation it acts on, and
the next step starts at stage 3. The order draws and the backlog values
are the same as when stages 1 and 2 opened the step.

Not a subclass of ray.rllib.MultiAgentEnv or gymnasium.Env: the
dict-keyed-by-agent-id obs/reward/terminated/truncated/info shape follows
those conventions (sec:impl:simulator says so explicitly), but importing
ray here would pull a heavy RL dependency into every run, including
baseline ones that train nothing. Wiring this to RLlib's actual
MultiAgentEnv base class is M5 scope (training/), same as the
action-masking connector (environment/spaces.py).

Two design choices flagged rather than guessed, since the thesis is
silent on both:
- Initial agent positions (l_i(0)): distinct vertices drawn from V_ep,
  the non-task endpoints the well-formedness condition (sec:pf:env)
  already designates as safe places for an agent to sit without blocking
  anyone -- the natural, already-motivated choice, not an arbitrary one.
- The order generator's random stream is seeded from config.seed offset
  by a fixed constant (_ORDER_SEED_OFFSET), not a fresh ExperimentConfig
  field: sec:impl:instances requires it "seeded separately from the
  policy and the environment," and a fixed deterministic offset already
  gives an independent, reproducible stream without growing the config
  surface for a property that only needs to hold internally.

Observations returned by reset/step are a placeholder for M2: each
agent's own current vertex. The full o_i(t) feature vector
(the decentralised observation and the vertex features) is environment/observation.py, M5 -- not
needed by the reference planner this milestone wires up, since it
plans from full state directly, not from o_i(t).

Under the arrival stock model (config.stock_model == "arrival", thesis wording pending) stage 1
works on order lines, not tasks. An order is lines of distinct SKUs, each asking for some units,
and its lines are queued when it is released. The queue is served in release order by the pickup
rule: a line takes its units from the storage vertices holding its SKU, nearest its delivery
vertex first (ties by vertex id), as many from each as it still misses or the vertex holds, and
every vertex it takes from gives one task carrying those units, with the order's release time
kept. A line with units still missing waits in the queue and counts in the backlog. The
lines of an order are drawn without looking at stock, so the orders of a seed do not depend on
the storage rule or the controller. Stage 6 is then the arrival of new stock every Delta steps,
under every storage rule, F_fix included: the amount of each SKU is the same under every rule,
and the put-away rule of the storage mode decides which shelves it goes to, without moving stock
already on a shelf (storage/arrival.py). An order waiting for stock is served by stage 1 of the
next step, after the arrival.

Under the refill rule (config.stock_rule == "refill") each SKU counts the units ordered since its
last refill, picked, promised and waited for alike, from the moment its line is released. At an
arrival a SKU gets one refill of Q units for every Q counted, and the remainder carries over.
Every refill is one put-away of Q units to one shelf. Stock on a shelf or on its way, less the
units lines still wait for, then stays within (S_k - Q, S_k] right after each arrival, S_k being
the starting stock.

A pick task promises its units when it is created and takes them at pickup. Until then they are
reserved, r_t: they stay on the shelf and take up its room, but no other line can take them. So
the pickup rule serves lines from x_t - r_t, and the shelf room frees only when the robot picks
the units up. The arrival amounts count x_t - r_t, the units still free to promise.

When robots carry the put-away (config.stock_putaway == "robots", sec:pf:storage) the arriving
units do not reach the shelf at the arrival. Every (SKU, shelf) the rule put units on gives one
put-away task, or under the refill rule every refill does, released at the arrival, from the receiving vertex nearest the shelf (ties by
vertex id) to the shelf, in SKU id then vertex id order. Until it is delivered its units are on
their way, x^in_t: they take up room on the shelf, so the rule sees shelf stock plus stock on
its way, but no line can take them. On delivery they move onto the shelf. Free agents take picks
and put-aways from one queue.

step(actions) takes one action slot per robot (the action mask), decoded by
environment/spaces.py::action_for_slot, so the simulator has one step mode.
Whoever produces the slots, a learned policy or a planner driven from
planners/driver.py, times itself and records the time on the log.
The shared assignment rule of stage 2 can be replaced by an `Assigner`
(controllers/assignment.py), which a planner that picks its own tasks is.
"""

from __future__ import annotations

import bisect
import random
import statistics
import time
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Collection, Mapping, NamedTuple, Sequence

import numpy as np

from slap_mapd_coupling.controllers.assignment import Assigner, assign_tasks
from slap_mapd_coupling.core.agents import AgentId, AgentState, FleetState
from slap_mapd_coupling.core.experiment_config import ExperimentConfig
from slap_mapd_coupling.core.graph import Action, VertexId, WarehouseGraph
from slap_mapd_coupling.core.storage_state import SkuId, SkuType, StorageState
from slap_mapd_coupling.core.tasks import Task, TaskId, active_tasks_by_agent
from slap_mapd_coupling.environment.observation import local_subgraph, occupancy_fraction
from slap_mapd_coupling.environment.reward_function import RewardTerms, reward_terms
from slap_mapd_coupling.environment.spaces import action_for_slot
from slap_mapd_coupling.environment.storage_estimates import ShelfStandingStill, WindowEstimator
from slap_mapd_coupling.resolution.conflict_resolution import (
    priority_permutation,
    resolve_conflicts,
)
from slap_mapd_coupling.storage.arrival import (
    DrawnDocks,
    PutAwayRule,
    arrival_amounts,
    get_putaway_rule,
    nearest_receiving_point,
    pick_distance,
    refill_amounts,
)
from slap_mapd_coupling.storage.base import EdgeKey
from slap_mapd_coupling.storage.registry import get_storage_rule

# sec:impl:instances: the order generator is seeded separately from the
# policy and the environment. A large odd constant, offset from
# config.seed, gives an independent-enough reproducible stream without a
# dedicated ExperimentConfig field (see module docstring).
_ORDER_SEED_OFFSET = 1_000_000_007
# The put-away stream of the "random" rule, seeded from the episode seed in the same way, so a
# seed always gives the same draws and they never share the order stream.
_PUTAWAY_SEED_OFFSET = 2_000_000_011
# The dock draws of dock_choice "random" (step 12, D21), seeded the same way on their own stream.
_DOCK_SEED_OFFSET = 3_000_000_019


class OrderLine(NamedTuple):
    """A line of an order of the arrival stock model, waiting for `missing` units of its SKU.
    Every shelf it takes units from gives a task with the order's release time."""

    release_time: int
    sku: SkuId
    delivery_vertex: VertexId
    order_id: int = 0
    line_index: int = 0
    missing: int = 1


def popularity_ranking(
    sku_ids: list[SkuId], t: int, period: int | None, shift: int | None
) -> list[SkuId]:
    """The SKUs from most to least popular at step t, for the order distribution with a skew.

    Rank 0 is the most popular. The ranking starts as `sku_ids` in the order given, the order of
    the SKU list, and rotates left by `shift` places every `period` steps, so at step t the SKU
    in position ((t // period) * shift) mod |K| of that order is the most popular. Without a
    period the ranking never rotates.
    """
    ranked = list(sku_ids)
    if period is None or not ranked:
        return ranked
    assert shift is not None  # ExperimentConfig requires a shift with a period
    offset = ((t // period) * shift) % len(ranked)
    return ranked[offset:] + ranked[:offset]


def zipf_weights(count: int, skew: float) -> list[float]:
    """The popularity of ranks 0 to count - 1, the rank r weighing 1 / (r + 1)^skew, normalised
    to sum to 1. A skew of 0 gives every rank the same weight."""
    raw = [1.0 / (rank + 1) ** skew for rank in range(count)]
    total = sum(raw)
    return [w / total for w in raw]


def _running_sum(values: list[float]):
    """The running sums of `values`, the cumulative popularity over every SKU of the arrival
    stock model's order draw."""
    total = 0.0
    for value in values:
        total += value
        yield total


def popularity_cumulative(
    ranked: list[SkuId], skew: float, vertices_by_sku: Mapping[SkuId, list[VertexId]]
) -> tuple[list[SkuId], list[float]]:
    """The SKUs in stock, in rank order, and their cumulative popularity.

    Every SKU of `ranked` gets its Zipf weight from its rank. A SKU out of stock keeps its rank
    but loses its weight, as the stock condition requires, and the weights of the rest are
    renormalised. An order's SKU number u then picks the first SKU whose cumulative weight
    exceeds u.
    """
    weights = zipf_weights(len(ranked), skew)
    in_stock = [(sku_id, w) for sku_id, w in zip(ranked, weights) if vertices_by_sku[sku_id]]
    total = sum(w for _, w in in_stock)
    cumulative: list[float] = []
    running = 0.0
    for _, w in in_stock:
        running += w / total
        cumulative.append(running)
    return [sku_id for sku_id, _ in in_stock], cumulative


@dataclass
class EpisodeLog:
    """Everything sec:impl:logging/sec:impl:cost require accumulated
    online, during the step loop -- not recomputed at the horizon.
    evaluation/evaluator.py (#16) reads this off at the end of an
    episode to build one RunMetrics row; this class only accumulates,
    it does not itself compute throughput/service time/etc.

    edge_traversals is not part of the score (sec:pf:measures no longer
    reports traffic concentration or movement cost). It stays logged
    because the replay-determinism invariant compares it. The traversal
    estimate of the storage update is counted separately, over the last
    storage period only (environment/storage_estimates.py).
    """

    edge_traversals: dict[EdgeKey, int] = field(default_factory=dict)
    backlog_by_t: list[int] = field(default_factory=list)  # B_t, every timestep
    blocked_ticks_by_task: dict[TaskId, int] = field(default_factory=dict)  # omega_j(t) summed
    # The part of blocked_ticks_by_task in which conflict resolution turned the agent's move
    # into a wait. The rest are waits the agent chose. Only the split is new, the sum is as
    # before.
    overridden_blocked_ticks_by_task: dict[TaskId, int] = field(default_factory=dict)
    # The blocked ticks in a row of each task so far, and the longest such run, for the stall
    # count. A tick in which the task's agent moves ends the run.
    blocked_run_by_task: dict[TaskId, int] = field(default_factory=dict)
    longest_blocked_run_by_task: dict[TaskId, int] = field(default_factory=dict)
    # Entry t is for the step from t to t + 1: the longest time two agents on neighbouring
    # vertices have both stood still in a row, each holding the same task throughout, the lock
    # measure. 0 when no such pair stood still at that step.
    pair_stand_still_by_t: list[int] = field(default_factory=list)
    assignment_runtime_seconds: list[float] = field(default_factory=list)  # sec:impl:cost
    routing_runtime_seconds: list[float] = field(default_factory=list)  # set by whoever acts
    # sum_i delta_i(t) at every timestep t = 0..T-1 (the mean crowding), for
    # every controller and planner (observation_depth is required for all of them).
    crowding_sum_by_t: list[float] = field(default_factory=list)
    # nu_t, units relocated at each storage update (relocations per update).
    relocated_units_by_update: list[int] = field(default_factory=list)
    # The relocation measure of each storage update: the travel the moved units would
    # cost, in units x d_G. Relocation itself stays instant and free in the simulator.
    relocation_distance_by_update: list[float] = field(default_factory=list)
    # Arrival stock model only: the steps each task's order waited for a unit of its SKU,
    # from its release until a unit was taken for it. 0 for an order served at once.
    stock_wait_by_task: dict[TaskId, int] = field(default_factory=dict)
    # Arrival stock model only: the order and the line of the order each task was made from,
    # and the lines that waited for stock, as (order id, line index).
    order_line_by_task: dict[TaskId, tuple[int, int]] = field(default_factory=dict)
    lines_waited: set[tuple[int, int]] = field(default_factory=set)
    # Arrival stock model only: the units that arrived at each arrival, placed or not.
    arrived_units_by_update: list[int] = field(default_factory=list)
    # Refill rule only: the refills of each arrival, placed or not, and every SKU that got one.
    refills_by_update: list[int] = field(default_factory=list)
    refilled_skus: set[SkuId] = field(default_factory=set)
    # Arrival stock model only: the arriving units that fit on no shelf at each arrival.
    unplaced_units_by_update: list[int] = field(default_factory=list)
    # Arrival stock model only: the units F_fix placed off their SKU's home shelf at each
    # arrival. Always 0 under the adaptive rules, which have no home shelf.
    overflow_units_by_update: list[int] = field(default_factory=list)
    # Arrival stock model only: the SKUs held at more than one storage vertex after each arrival.
    split_skus_by_update: list[int] = field(default_factory=list)
    # Arrival stock model only: where the units of each pick came from, as (put-away task id,
    # units) per lot it took from, oldest first. Put-away id 0 is a lot no put-away task
    # delivered, the starting stock or an instant put-away. Read by the learned put-away rule's
    # credit (storage/learned.py), never by the simulation.
    pick_sources: dict[TaskId, list[tuple[TaskId, int]]] = field(default_factory=dict)
    # Arrival stock model only: after each arrival, the used capacity of the fullest shelf over
    # its capacity, and the mean of that share over the shelves, stock on its way counted.
    shelf_fill_peak_by_update: list[float] = field(default_factory=list)
    shelf_fill_mean_by_update: list[float] = field(default_factory=list)
    # The timing log: seconds and calls per part of the step (STAGES), engineering only.
    stage_seconds: dict[str, float] = field(default_factory=dict)
    stage_calls: dict[str, int] = field(default_factory=dict)
    # Arrival stock model with cold_stock_top_k only: after each arrival, the share of the prime
    # shelves' capacity that holds units of SKUs outside the top k of the ranking at that step.
    cold_prime_share_by_update: list[float] = field(default_factory=list)
    # Arrival stock model only: the age of every unit taken for a task, summed, and the number
    # of such units. A shelf gives up its oldest units first. Starting stock arrived at t = 0.
    picked_unit_age_sum: int = 0
    picked_units: int = 0
    # What each agent's episode return is made of, one running sum per term of the
    # reward (environment/reward_function.py::RewardTerms, each already signed, so the
    # six sums of an agent add up to its summed reward). overrides_by_agent counts the
    # steps in which the agent was overridden. All stay empty for a planner run, which
    # has no reward weights, and an agent missing from a dict has a sum of zero.
    return_shaping_by_agent: dict[AgentId, float] = field(default_factory=dict)
    return_delivery_by_agent: dict[AgentId, float] = field(default_factory=dict)
    return_override_by_agent: dict[AgentId, float] = field(default_factory=dict)
    return_move_by_agent: dict[AgentId, float] = field(default_factory=dict)
    return_wait_by_agent: dict[AgentId, float] = field(default_factory=dict)
    return_congestion_by_agent: dict[AgentId, float] = field(default_factory=dict)
    overrides_by_agent: dict[AgentId, int] = field(default_factory=dict)

    def record_reward_terms(self, agent_id: AgentId, terms: RewardTerms, overridden: bool) -> None:
        """Adds one step's reward terms of one agent to its running sums."""
        for sums, term in (
            (self.return_shaping_by_agent, terms.shaping),
            (self.return_delivery_by_agent, terms.delivery),
            (self.return_override_by_agent, terms.override),
            (self.return_move_by_agent, terms.move),
            (self.return_wait_by_agent, terms.wait),
            (self.return_congestion_by_agent, terms.congestion),
        ):
            sums[agent_id] = sums.get(agent_id, 0.0) + term
        self.overrides_by_agent[agent_id] = self.overrides_by_agent.get(agent_id, 0) + int(
            overridden
        )

    def record_edge(self, edge: EdgeKey) -> None:
        self.edge_traversals[edge] = self.edge_traversals.get(edge, 0) + 1

    def record_blocked_tick(self, task_id: TaskId, overridden: bool = False) -> None:
        """One blocked tick of the task, `overridden` when conflict resolution turned its
        agent's move into the wait, and a chosen wait otherwise."""
        self.blocked_ticks_by_task[task_id] = self.blocked_ticks_by_task.get(task_id, 0) + 1
        if overridden:
            self.overridden_blocked_ticks_by_task[task_id] = (
                self.overridden_blocked_ticks_by_task.get(task_id, 0) + 1
            )
        run = self.blocked_run_by_task.get(task_id, 0) + 1
        self.blocked_run_by_task[task_id] = run
        if run > self.longest_blocked_run_by_task.get(task_id, 0):
            self.longest_blocked_run_by_task[task_id] = run

    def record_moving_tick(self, task_id: TaskId) -> None:
        """The task's agent moved, which ends its run of blocked ticks."""
        self.blocked_run_by_task.pop(task_id, None)

    def record_stage_time(self, stage: str, seconds: float) -> None:
        """Wall-clock time of one part of a step, for the timing log: conflict resolution,
        applying the moves and the task lifecycle, the storage update, the reward, releasing
        and assigning tasks, the crowding measure, and a learned arm's observations. Engineering
        only: it is not a measure of the thesis and changes no result."""
        self.stage_seconds[stage] = self.stage_seconds.get(stage, 0.0) + seconds
        self.stage_calls[stage] = self.stage_calls.get(stage, 0) + 1

    def record_routing_runtime(self, seconds: float) -> None:
        """Whoever produces the actions times itself and records it here."""
        self.routing_runtime_seconds.append(seconds)


class WarehouseMAPDEnv:
    """One episode of the coupled SLAP/MAPD simulation, per ExperimentConfig."""

    def __init__(
        self,
        graph: WarehouseGraph,
        skus: Mapping[SkuId, SkuType],
        initial_storage_counts: Mapping[SkuId, Mapping[VertexId, int]],
        storage_capacities: Mapping[VertexId, float],
        config: ExperimentConfig,
        assigner: Assigner | None = None,
        putaway_rule: PutAwayRule | None = None,
    ) -> None:
        """`putaway_rule` replaces the put-away rule the storage mode names. The learned rule
        carries a network, so it is passed in rather than looked up, and storage_mode "learned"
        requires it. It only applies under the arrival stock model."""
        self.graph = graph
        self.config = config
        self._skus = dict(skus)
        self._storage_capacities = dict(storage_capacities)
        self._initial_counts = {k: dict(v) for k, v in initial_storage_counts.items()}
        self._assigner = assigner
        # The template model's storage rule. "random" exists only as a put-away rule.
        self._storage_rule = (
            get_storage_rule(config.storage_mode) if config.stock_model == "template" else None
        )
        self._edge_cost = {(edge.source, edge.target): edge.cost for edge in graph.edges}
        # The order draw of the arrival model looks at every SKU, never at stock. The SKUs keep
        # the order of `skus`, which the popularity ranking starts from.
        self._sku_ids = list(self._skus)
        # The places the ranking rotates by each period, from the shift or its share of the SKUs.
        self._rotation_shift = config.rotation_shift(len(self._sku_ids))
        self._delivery_vertices = sorted(
            v for v, vertex in graph.vertices.items() if vertex.role.delivery
        )
        # [A77]: the SKU sections, each named by its first workstation, and the neighbouring
        # workstations that serve it. A workstation without a section serves one of its own.
        self._section_workstations: dict[VertexId, tuple[VertexId, ...]] = {}
        for v in self._delivery_vertices:
            section = graph.vertices[v].section
            key = v if section is None else section
            self._section_workstations[key] = self._section_workstations.get(key, ()) + (v,)
        self._section_names = sorted(self._section_workstations)
        self._section_of = {
            v: section
            for section, workstations in self._section_workstations.items()
            for v in workstations
        }
        # V_rcv when it is the receiving role. None means the delivery vertices.
        self._receiving_vertices: list[VertexId] | None = None
        if config.stock_receiving == "receiving":
            self._receiving_vertices = sorted(
                v for v, vertex in graph.vertices.items() if vertex.role.receiving
            )
            if not self._receiving_vertices:
                raise ValueError("stock_receiving='receiving' needs a receiving vertex.")
        self._all_sku_cumulative = (
            None
            if config.demand_skew is None
            else list(_running_sum(zipf_weights(len(self._sku_ids), config.demand_skew)))
        )
        # The arrival model's put-away rule, and each SKU's home shelf, which F_fix fills.
        if putaway_rule is not None and config.stock_model != "arrival":
            raise ValueError("putaway_rule only applies to stock_model='arrival'.")
        self._putaway_rule: PutAwayRule | None = None
        self._home: dict[SkuId, VertexId] = {}
        if config.stock_model == "arrival":
            if putaway_rule is not None:
                self._putaway_rule = putaway_rule
            elif config.storage_mode == "learned":
                raise ValueError("storage_mode='learned' needs the rule passed as putaway_rule.")
            else:
                self._putaway_rule = get_putaway_rule(config.storage_mode)
            self._home = (
                _popularity_homes(graph, list(self._storage_capacities), self._sku_ids)
                if config.fixed_homes == "popularity"
                else _home_shelves(self._initial_counts)
            )
            if config.storage_mode == "fixed" and set(self._home) != set(self._skus):
                missing = sorted(set(self._skus) - set(self._home))
                raise ValueError(
                    f"SKUs {missing} start with no units, so F_fix has no home shelf for them."
                )
        # D26: the parking leaves, the endpoints that are no slot, workstation or dock, as Token
        # Passing parks on.
        self._parking_leaves = sorted(
            v
            for v, vertex in graph.vertices.items()
            if vertex.role.endpoint
            and not (vertex.role.storage or vertex.role.delivery or vertex.role.receiving)
        )
        # The prime shelves of the cold-stock measure, empty while it is off.
        self._prime_shelves: list[VertexId] = []
        if config.cold_stock_top_k is not None:
            self._prime_shelves = _prime_shelves(
                graph, list(self._storage_capacities), len(self._skus), config.cold_stock_top_k
            )

        self.fleet: FleetState
        self.tasks: list[Task]
        self.storage: StorageState
        self.log: EpisodeLog
        self._t: int
        self._next_task_id: int
        self._priority: tuple[AgentId, ...]
        self._order_rng: np.random.Generator
        self._estimator: WindowEstimator
        self._congestion_by_agent: dict[AgentId, float] = {}
        # What the last step proposed and what conflict resolution overrode,
        # read by the episode trace (evaluation/trace.py). Never fed back in.
        self.last_proposed: dict[AgentId, Action] = {}
        self.last_overridden: frozenset[AgentId] = frozenset()
        self.reset()

    @property
    def assigner(self) -> Assigner | None:
        """The assigner that replaces the shared rule, Token Passing for instance, or None."""
        return self._assigner

    @property
    def congestion_by_agent(self) -> Mapping[AgentId, float]:
        """delta_i(t) of every robot at the current t, the congestion feature read over the
        field of view. Computed once per timestep. After the step that ends the episode it
        still holds the values of the last timestep acted in."""
        return MappingProxyType(self._congestion_by_agent)

    @property
    def parking_targets(self) -> Mapping[AgentId, VertexId]:
        """The parking leaf of every idle robot sent to one (D26), empty while it is off."""
        return self._parking

    @property
    def priority(self) -> tuple[AgentId, ...]:
        """The agent order drawn at reset and held for the episode."""
        return self._priority

    @property
    def t(self) -> int:
        """Current timestep -- exposed read-only for callers building o_i(t)
        (environment/observation.py) alongside self.fleet/self.tasks
        (training/rllib_env.py, #30)."""
        return self._t

    @property
    def ranking(self) -> list[SkuId]:
        """The SKUs from most to least popular at the current t (`popularity_ranking`)."""
        return popularity_ranking(
            self._sku_ids,
            self._t,
            self.config.demand_rotation_period,
            self._rotation_shift,
        )

    @property
    def waiting_orders(self) -> tuple[OrderLine, ...]:
        """The order lines of the arrival stock model still missing units of their SKU, in
        release order. Always empty under the template model."""
        return tuple(self._waiting_orders)

    def reset(
        self, *, seed: int | None = None
    ) -> tuple[dict[AgentId, VertexId], dict[AgentId, dict]]:
        episode_seed = self.config.seed if seed is None else seed
        agent_ids = tuple(range(1, self.config.num_agents + 1))

        start_vertices = self._initial_agent_vertices(agent_ids, episode_seed)
        self.fleet = FleetState(
            agents={
                aid: AgentState(agent_id=aid, location=v)
                for aid, v in zip(agent_ids, start_vertices)
            }
        )
        self.tasks = []
        self._waiting_orders: list[OrderLine] = []
        self._next_order_id = 1
        self.storage = StorageState(
            skus=self._skus,
            capacities=self._storage_capacities,
            counts=self._initial_counts,
        )
        # Arrival stock model only: the units on each shelf as [arrival step, units, put-away task
        # id] lots, oldest first, for the age of a unit when it is picked and where it came from.
        # Id 0 means no put-away task delivered the lot. Never read by the simulation.
        self._lots: dict[tuple[SkuId, VertexId], list[list[int]]] = {
            (sku_id, v): [[0, count, 0]]
            for sku_id, per_vertex in self._initial_counts.items()
            for v, count in per_vertex.items()
            if count > 0
        }
        # Robot put-away only: x^in_t, the units on their way to each shelf.
        self._in_transit: dict[SkuId, dict[VertexId, int]] = {}
        # Refill rule only: the units of each SKU ordered since its last refill.
        self._ordered_since_refill: dict[SkuId, int] = dict.fromkeys(self._sku_ids, 0)
        # Arrival stock model only: r_t, the units on each shelf promised to picks not yet
        # picked up.
        self._reserved: dict[SkuId, dict[VertexId, int]] = {}
        self._t = 0
        self._next_task_id = 1
        self._priority = priority_permutation(episode_seed, agent_ids)
        self._order_rng = np.random.default_rng(episode_seed + _ORDER_SEED_OFFSET)
        self._putaway_rng = random.Random(episode_seed + _PUTAWAY_SEED_OFFSET)
        self._dock_rng = random.Random(episode_seed + _DOCK_SEED_OFFSET)
        # [A76]: each SKU's delivery vertex h(k), a random split of equal size per seed, the
        # lines of each SKU per delivery vertex in the current storage period, and the estimate
        # h_hat_t(k) the demand rules use.
        self._sections: dict[SkuId, VertexId] = {}
        self._section_lines: dict[SkuId, dict[VertexId, int]] = {}
        self._section_estimate: dict[SkuId, VertexId] = {}
        if self.config.sku_sections:
            shuffled = sorted(self._sku_ids)
            random.Random(f"{episode_seed}:sections").shuffle(shuffled)
            self._sections = {
                sku_id: self._section_names[i % len(self._section_names)]
                for i, sku_id in enumerate(shuffled)
            }
            if self.config.fixed_homes == "popularity":
                self._home = _section_homes(
                    self.graph,
                    list(self._storage_capacities),
                    self._sku_ids,
                    {k: self._section_workstations[s] for k, s in self._sections.items()},
                )
        # D26: the parking leaf of every idle robot that was in the way, until it arrives or
        # gets a task.
        self._parking: dict[AgentId, VertexId] = {}
        # Shipping only: every order not yet shipped, as its workstation, the SKU of its first
        # line, its units not yet delivered to the workstation and its units in all.
        self._open_orders: dict[int, list] = {}
        self._estimator = WindowEstimator()
        # [A93]: omega_hat_t(v), the steps picks from each shelf stood still, last five readings.
        self._shelf_still = ShelfStandingStill()
        self.last_proposed = {}
        self.last_overridden = frozenset()
        # An assigner that keeps state (Token Passing's committed paths) must not carry
        # it into the new episode, and must be reset before the assignment of t = 0.
        if self._assigner is not None:
            self._assigner.reset(episode_seed)

        self.log = EpisodeLog()
        self.log.backlog_by_t.append(self._backlog(self._t))
        self._release_and_assign()
        self._record_crowding()

        observations = dict(self.fleet.locations())
        infos: dict[AgentId, dict] = {aid: {} for aid in agent_ids}
        return observations, infos

    def _initial_agent_vertices(self, agent_ids: tuple[AgentId, ...], seed: int) -> list[VertexId]:
        endpoints = sorted(v for v, vertex in self.graph.vertices.items() if vertex.role.endpoint)
        if len(endpoints) < len(agent_ids):
            raise ValueError(
                f"instance has {len(endpoints)} endpoints (V_ep) but {len(agent_ids)} agents; "
                "well-formedness (sec:pf:env) requires at least as many non-task endpoints as "
                "agents to place them on."
            )
        shuffled = endpoints[:]
        random.Random(seed).shuffle(shuffled)
        return shuffled[: len(agent_ids)]

    def step(
        self,
        actions: Mapping[AgentId, int],
    ) -> tuple[
        dict[AgentId, VertexId],
        dict[AgentId, float],
        dict[AgentId | str, bool],
        dict[AgentId | str, bool],
        dict[AgentId | str, dict],
    ]:
        """Advance one timestep: stages 3 to 6, then stages 1 and 2 for the new t
        unless the episode ends, then the reward, so that its potential at t+1 sees the
        tasks and parking leaves of t+1 ([A79]). Returns
        (observations, rewards, terminated, truncated, infos), dict-keyed
        by agent id plus an "__all__" entry (RLlib/PettingZoo convention)
        signalling whether the whole episode is done.

        `actions` maps every agent id to a chosen slot (the action mask), decoded via
        environment/spaces.py::action_for_slot.
        """
        before_fleet = self.fleet
        congestion = self._congestion_by_agent  # delta_i(t), at the step the action is chosen in
        parking_before = dict(self._parking)  # each idle robot's parking leaf at t (D26)

        # Stages 1 and 2 already ran for this t, at the end of reset() or of the
        # previous step. Under the task lifecycle a task assigned at self._t is
        # already active at self._t, so the freshly assigned agent's action this
        # same tick still counts towards omega_j(t) and this timestep's reward.
        active_by_agent = active_tasks_by_agent(self.tasks, self._t)

        # Stage 3: routing (pi_route), the one stage a controller swap touches. The
        # slots come from outside, so this only decodes them.
        locations = self.fleet.locations()
        proposed: dict[AgentId, Action] = {
            agent_id: action_for_slot(self.graph, locations[agent_id], slot)
            for agent_id, slot in actions.items()
        }

        # Stage 4: conflict resolution.
        clock = time.perf_counter()
        result = resolve_conflicts(self.graph, self.fleet, proposed, self._priority)
        clock = self._timed("conflict_resolution", clock)
        self.last_proposed = dict(proposed)
        self.last_overridden = result.overridden

        # Stage 5: apply the resolved joint action; advance positions, log
        # traversals against the REALISED trace (not the proposal, which
        # may have been overridden), then lifecycle sets and backlog.
        realised_locations = result.fleet.locations()
        before_locations = before_fleet.locations()
        for agent_id, action in proposed.items():
            if action.kind != "move":
                continue
            assert action.target is not None
            edge = (before_locations[agent_id], action.target)
            if realised_locations[agent_id] == action.target:
                self.log.record_edge(edge)
                self._estimator.record_traversal(edge)

        self.fleet = result.fleet
        next_t = self._t + 1
        self.tasks = self._advance_task_lifecycle(next_t)

        # A robot serving a task that stood still, by its own choice or overridden, is a
        # blocked tick of its task and one wait on the next edge of its shortest route to
        # its goal (storage_estimates.py). Recorded here, before stage 6 closes the window.
        tasks_by_id = {task.task_id: task for task in self.tasks}
        for agent_id, task in active_by_agent.items():
            if before_locations[agent_id] == realised_locations[agent_id]:
                self.log.record_blocked_tick(  # omega_j(t): realised wait
                    task.task_id, overridden=agent_id in result.overridden
                )
                self._record_wait(realised_locations[agent_id], tasks_by_id[task.task_id])
            else:
                self.log.record_moving_tick(task.task_id)
        self.log.pair_stand_still_by_t.append(
            self._pair_stand_still(active_by_agent, realised_locations)
        )

        self.log.backlog_by_t.append(self._backlog(next_t))
        clock = self._timed("apply_and_lifecycle", clock)

        # Stage 6: storage update, only at a storage epoch (Delta = None
        # means F_fix's Delta = infinity: never triggers, by construction).
        delta = self.config.storage_epoch_length
        if delta is not None and next_t % delta == 0:
            if self.config.stock_model == "arrival":
                self._arrive(delta)
            else:
                self._update_storage(delta)
            clock = self._timed("storage_update", clock)

        self._t = next_t
        episode_done = self._t >= self.config.horizon
        if not episode_done:
            self._release_and_assign()
            clock = self._timed("release_and_assign", clock)
            self._update_parking(proposed, result.overridden)
            self._record_crowding()
            clock = self._timed("crowding", clock)

        # [A79]: the reward reads Phi_i(t+1) as the robot sees it at t+1, after the new
        # tasks and parking leaves are handed out, so a new target is charged once.
        rewards = self._compute_rewards(
            before_locations,
            active_by_agent,
            result.overridden,
            next_t,
            congestion,
            parking_before,
        )
        self._timed("reward", clock)
        observations = dict(self.fleet.locations())
        terminated: dict[AgentId | str, bool] = {aid: False for aid in self.fleet.agents}
        terminated["__all__"] = False
        truncated: dict[AgentId | str, bool] = {aid: episode_done for aid in self.fleet.agents}
        truncated["__all__"] = episode_done
        infos: dict[AgentId | str, dict] = {
            aid: {"overridden": aid in result.overridden} for aid in self.fleet.agents
        }
        infos["__all__"] = {}
        return observations, rewards, terminated, truncated, infos

    def _timed(self, stage: str, since: float) -> float:
        """Log the time since `since` as `stage` and return the clock now."""
        now = time.perf_counter()
        self.log.record_stage_time(stage, now - since)
        return now

    def _update_storage(self, delta: int) -> None:
        """Stage 6 under the template stock model: the storage update relocates stock."""
        # rho_hat_t/mu_hat_t/w_hat_t of the window that ends now, counted per step
        # over the last Delta steps only (environment/storage_estimates.py), then
        # a fresh window. Causal by construction: the order released at next_t
        # itself is only released after this stage.
        assert self._storage_rule is not None
        estimates = self._estimator.close_window(delta)
        before_storage = self.storage
        self.storage = self._storage_rule(
            self.storage,
            self.graph,
            self.config.reassignment_cap,
            self.config.congestion_weight,
            estimates.demand,
            estimates.traversal,
            estimates.waiting,
        )
        self.log.relocated_units_by_update.append(_relocated_units(before_storage, self.storage))
        self.log.relocation_distance_by_update.append(
            _relocation_distance(before_storage, self.storage, self.graph)
        )

    def _arrive(self, delta: int) -> None:
        """Stage 6 under the arrival stock model (module docstring): new stock arrives and the
        put-away rule places it. The estimates are those of the window that ends now, as in the
        template model, and every storage rule closes it, since Delta is the arrival period.
        Orders still waiting are served by stage 1 of the next step, not here."""
        assert self._putaway_rule is not None
        estimates = self._estimator.close_window(delta)
        self._shelf_still.update(estimates.standing_still)
        robots = self.config.stock_putaway == "robots"
        # The arrivals count the stock on its way as stock, so it is not ordered again.
        given = self._shelf_and_transit() if robots else self.storage
        refill_units = self.config.refill_units
        if refill_units is not None:
            # The units waited for are counted already, from when their line was released.
            amounts, self._ordered_since_refill = refill_amounts(
                self._ordered_since_refill, refill_units
            )
        else:
            assert self.config.stock_margin is not None
            assert self.config.stock_floor is not None
            # q^wait_t(k), the units of k that lines still wait for.
            waiting_by_sku: dict[SkuId, int] = {}
            for line in self._waiting_orders:
                waiting_by_sku[line.sku] = waiting_by_sku.get(line.sku, 0) + line.missing
            # Reserved units are already promised, so the amounts count only the free ones. The
            # rule still sees them, because they take up room until they are picked up.
            amounts = arrival_amounts(
                self._unreserved(given),
                estimates.units,
                delta,
                self.config.stock_margin,
                self.config.stock_floor,
                waiting_by_sku,
            )
        # With robot put-away the rule sees shelf stock plus stock on its way, so the room
        # of a put-away not yet delivered stays reserved.
        # Only the options a run sets are passed, so a rule written before them still works.
        options: dict[str, Any] = {}
        if self._receiving_vertices is not None:
            # With random docks the rules weigh every dock alike ([A70]).
            options["receiving"] = (
                DrawnDocks(self._receiving_vertices)
                if self.config.dock_choice == "random"
                else self._receiving_vertices
            )
        if robots:
            options["trip"] = True
        if self.config.storage_mode == "random":
            options["rng"] = self._putaway_rng
        if self.config.storage_mode in ("congestion", "learned"):
            # [A93]: congestion-aware storage reads omega_hat_t, not mu_hat_t and w_hat_t. The
            # learned rule reads the same signal.
            options["shelf_standing_still"] = self._shelf_still.estimate()
        if refill_units is not None:
            options["refill_units"] = refill_units
            options["unit_estimate"] = estimates.units
        if self._sections:
            # F_fix knows h(k) ([A76]). The demand rules use h_hat_t(k), the section most of k's
            # lines went to this period, or the last one seen. A SKU with no line yet has none,
            # and its pick leg stays the mean over the delivery vertices. Either way the rules
            # get the section's workstations ([A77]).
            for sku_id, seen in self._section_lines.items():
                self._section_estimate[sku_id] = max(seen, key=lambda v: (seen[v], -v))
            self._section_lines = {}
            known = (
                self._sections if self.config.storage_mode == "fixed" else self._section_estimate
            )
            options["sku_delivery"] = {
                sku_id: self._section_workstations[section] for sku_id, section in known.items()
            }
        result = self._putaway_rule(
            given,
            self.graph,
            amounts,
            self._home,
            estimates.demand,
            estimates.traversal,
            estimates.waiting,
            self.config.congestion_weight,
            **options,
        )
        arrival_t = self._t + 1  # stage 6 runs before t advances
        placed: list[tuple[SkuId, VertexId, int]] = []
        for sku_id, per_vertex in result.storage.counts.items():
            before = given.counts.get(sku_id, {})
            for v, count in per_vertex.items():
                if count > before.get(v, 0):
                    placed.append((sku_id, v, count - before.get(v, 0)))
        if robots:
            receiving = self._receiving_vertices or self._delivery_vertices
            for sku_id, v, units in sorted(placed, key=lambda p: (p[0], p[1])):
                per_vertex = self._in_transit.setdefault(sku_id, {})
                per_vertex[v] = per_vertex.get(v, 0) + units
                # One put-away per refill, so two refills on one shelf are two trips.
                loads = [units] if refill_units is None else [refill_units] * (units // refill_units)
                for load in loads:
                    self.tasks.append(
                        Task(
                            task_id=self._next_task_id,
                            release_time=arrival_t,
                            pickup_vertex=self._dock_for(v, receiving),
                            delivery_vertex=v,
                            sku=sku_id,
                            quantity=load,
                            kind="putaway",
                        )
                    )
                    self._next_task_id += 1
        else:
            for sku_id, v, units in placed:
                self._lots.setdefault((sku_id, v), []).append([arrival_t, units, 0])
            self.storage = result.storage
        if self.config.cold_stock_top_k is not None:
            self.log.cold_prime_share_by_update.append(self._cold_prime_share(arrival_t))
        self.log.arrived_units_by_update.append(result.arrived_units)
        if refill_units is not None:
            self.log.refills_by_update.append(result.arrived_units // refill_units)
            self.log.refilled_skus.update(k for k, units in amounts.items() if units > 0)
        self.log.unplaced_units_by_update.append(result.unplaced_units)
        self.log.overflow_units_by_update.append(result.overflow_units)
        self.log.split_skus_by_update.append(_split_skus(self.storage))
        # How full the shelves are once the arrival is placed, stock on its way counted, as a
        # share of each shelf's capacity: the fullest shelf and the mean over shelves. Shows how
        # far a rule piles stock onto a few shelves.
        shares = _fill_shares(self._shelf_and_transit() if robots else self.storage)
        if shares:
            self.log.shelf_fill_peak_by_update.append(max(shares))
            self.log.shelf_fill_mean_by_update.append(sum(shares) / len(shares))

    def _update_parking(
        self, proposed: Mapping[AgentId, Action], overridden: Collection[AgentId]
    ) -> None:
        """D26, at the new t after assignment. A robot that got a task or reached its parking
        leaf drops it. A robot with no task that is in the way gets the nearest free parking
        leaf, ties by vertex id: it stands on the pickup or delivery vertex of an unfinished
        task, or another robot was stopped from moving onto its vertex this step. A free leaf
        is one no other robot stands on or is sent to and no unfinished task needs."""
        if not self.config.idle_parking:
            return
        t = self._t
        active = active_tasks_by_agent(self.tasks, t)
        locations = self.fleet.locations()
        self._parking = {
            agent_id: leaf
            for agent_id, leaf in self._parking.items()
            if agent_id not in active and locations[agent_id] != leaf
        }
        needed: set[VertexId] = set()
        for task in self.tasks:
            status = task.status(t)
            if status == "waiting" or (status == "active" and task.pickup_time is None):
                needed.add(task.pickup_vertex)
            if status in ("waiting", "active"):
                needed.add(task.delivery_vertex)
        stopped_onto = {
            proposed[agent_id].target
            for agent_id in overridden
            if agent_id in proposed and proposed[agent_id].kind == "move"
        }
        for agent_id in sorted(locations):
            here = locations[agent_id]
            if agent_id in active or agent_id in self._parking:
                continue
            if here not in needed and here not in stopped_onto:
                continue
            taken = set(locations.values()) | set(self._parking.values()) | needed
            free = [v for v in self._parking_leaves if v not in taken]
            if free:
                self._parking[agent_id] = min(
                    free, key=lambda v: (self.graph.distance(here, v), v)
                )

    def _dock_for(self, slot: VertexId, receiving: list[VertexId]) -> VertexId:
        """The dock a put-away to `slot` starts from: the nearest, or one drawn at random."""
        if self.config.dock_choice == "random":
            return self._dock_rng.choice(receiving)
        return nearest_receiving_point(self.graph, slot, receiving)

    def _ship(self, pick: Task, t: int) -> Task | None:
        """Shipping only: count a pick delivered at t against its order, and once the order's
        last unit is at the workstation, the ship task released at t that carries the whole
        order to a dock (D21). The workstation holds the units meanwhile, with no capacity and
        no processing time."""
        assert pick.order_id is not None
        order = self._open_orders[pick.order_id]
        order[2] -= pick.quantity
        if order[2]:
            return None
        del self._open_orders[pick.order_id]
        station, sku, _, units = order
        assert self._receiving_vertices is not None  # the config requires the docks
        task = Task(
            task_id=self._next_task_id,
            release_time=t,
            pickup_vertex=station,
            delivery_vertex=self._dock_rng.choice(self._receiving_vertices),
            sku=sku,
            quantity=units,
            order_id=pick.order_id,
            kind="ship",
        )
        self._next_task_id += 1
        return task

    def _shelf_and_transit(self) -> StorageState:
        """x_t + x^in_t, the stock on the shelves plus the stock on its way to them."""
        counts = {sku_id: dict(per_vertex) for sku_id, per_vertex in self.storage.counts.items()}
        for sku_id, per_vertex in self._in_transit.items():
            target = counts.setdefault(sku_id, {})
            for v, units in per_vertex.items():
                target[v] = target.get(v, 0) + units
        return StorageState(skus=self._skus, capacities=self._storage_capacities, counts=counts)

    def _unreserved(self, storage: StorageState) -> StorageState:
        """`storage` less r_t, the units promised to picks not yet picked up."""
        counts = {sku_id: dict(per_vertex) for sku_id, per_vertex in storage.counts.items()}
        for sku_id, per_vertex in self._reserved.items():
            target = counts[sku_id]
            for v, units in per_vertex.items():
                target[v] -= units
        return StorageState(skus=self._skus, capacities=self._storage_capacities, counts=counts)

    def _pick_up_units(self, task: Task, t: int) -> None:
        """A pick picked up at t under the arrival stock model: its units leave the shelf and
        their reservation."""
        reserved = self._reserved[task.sku]
        reserved[task.pickup_vertex] -= task.quantity
        if not reserved[task.pickup_vertex]:
            del reserved[task.pickup_vertex]
        counts = {sku_id: dict(units) for sku_id, units in self.storage.counts.items()}
        counts[task.sku][task.pickup_vertex] -= task.quantity
        self.storage = StorageState(
            skus=self._skus, capacities=self._storage_capacities, counts=counts
        )
        self._take_units(task.sku, task.pickup_vertex, task.quantity, t, task.task_id)

    def _shelve(self, task: Task, t: int) -> None:
        """A put-away delivered at t: its units move from x^in_t onto the shelf, as a lot that
        arrived at t."""
        per_vertex = self._in_transit[task.sku]
        per_vertex[task.delivery_vertex] -= task.quantity
        if not per_vertex[task.delivery_vertex]:
            del per_vertex[task.delivery_vertex]
        counts = {sku_id: dict(units) for sku_id, units in self.storage.counts.items()}
        shelf = counts.setdefault(task.sku, {})
        shelf[task.delivery_vertex] = shelf.get(task.delivery_vertex, 0) + task.quantity
        self.storage = StorageState(
            skus=self._skus, capacities=self._storage_capacities, counts=counts
        )
        self._lots.setdefault((task.sku, task.delivery_vertex), []).append(
            [t, task.quantity, task.task_id]
        )

    def _cold_prime_share(self, t: int) -> float:
        """The share of the prime shelves' capacity that holds units of SKUs outside the top
        cold_stock_top_k of the popularity ranking at step t."""
        assert self.config.cold_stock_top_k is not None
        ranked = popularity_ranking(
            self._sku_ids,
            t,
            self.config.demand_rotation_period,
            self._rotation_shift,
        )
        popular = set(ranked[: self.config.cold_stock_top_k])
        prime = set(self._prime_shelves)
        cold = sum(
            count * self._skus[sku_id].unit_capacity
            for sku_id, per_vertex in self.storage.counts.items()
            if sku_id not in popular
            for v, count in per_vertex.items()
            if v in prime
        )
        return cold / sum(self._storage_capacities[v] for v in prime)

    def _take_units(
        self, sku_id: SkuId, vertex: VertexId, units: int, t: int, task_id: TaskId | None = None
    ) -> None:
        """Take `units` from the shelf's lots, oldest first, and log their ages, and with
        `task_id` the lots the pick took them from. Units with no lot, which only a test that
        sets the stock by hand leaves, are not counted."""
        lots = self._lots.get((sku_id, vertex), [])
        while units and lots:
            taken = min(units, lots[0][1])
            if task_id is not None:
                self.log.pick_sources.setdefault(task_id, []).append((lots[0][2], taken))
            self.log.picked_unit_age_sum += taken * (t - lots[0][0])
            self.log.picked_units += taken
            lots[0][1] -= taken
            units -= taken
            if not lots[0][1]:
                lots.pop(0)

    def _release_and_assign(self) -> None:
        """Stage 1 (orders become tasks entering Q_t) and stage 2 (the shared greedy
        assignment, or the assigner's own) for the current t."""
        if self.config.stock_model == "arrival":
            new_tasks = self._release_orders()  # records each order as it is released
        else:
            new_tasks = self._generate_tasks()
            for task in new_tasks:
                self._estimator.record_order(task.sku)
        self.tasks.extend(new_tasks)

        assign_start = time.perf_counter()
        if self._assigner is not None:
            assignments = self._assigner.assign(self.graph, self.fleet, self.tasks, self._t)
        else:
            assignments = assign_tasks(self.graph, self.fleet, self.tasks, self._t, self._priority)
        self.log.assignment_runtime_seconds.append(time.perf_counter() - assign_start)
        if assignments:
            self.tasks = [
                (
                    task.assign(assignments[task.task_id], self._t)
                    if task.task_id in assignments
                    else task
                )
                for task in self.tasks
            ]

    def _release_orders(self) -> list[Task]:
        """Stage 1 under the arrival stock model (module docstring): the orders released now
        join the queue, then the queue is served in release order.

        Every line is recorded in the demand estimate when it is released, whether or not a
        unit is taken for it then.
        """
        t = self._t
        ranked = popularity_ranking(
            self._sku_ids,
            t,
            self.config.demand_rotation_period,
            self._rotation_shift,
        )
        if self.config.lines_per_order is None and self.config.units_per_line is None:
            if self._sections:
                raise ValueError(
                    "sku_sections needs order lines (lines_per_order or units_per_line)."
                )
            lines = self._draw_single_line_orders(t, ranked)
        else:
            lines = self._draw_order_lines(t, ranked)
        counting = self.config.refill_units is not None
        for line in lines:
            if self.config.shipping:
                order = self._open_orders.setdefault(
                    line.order_id, [line.delivery_vertex, line.sku, 0, 0]
                )
                order[2] += line.missing
                order[3] += line.missing
            self._estimator.record_order(line.sku, line.missing)
            if self._sections:
                seen = self._section_lines.setdefault(line.sku, {})
                section = self._section_of[line.delivery_vertex]
                seen[section] = seen.get(section, 0) + 1
            if counting:
                self._ordered_since_refill[line.sku] += line.missing
        self._waiting_orders.extend(lines)

        # The lines are served from the free units, x_t - r_t.
        counts = {
            sku_id: dict(per_vertex)
            for sku_id, per_vertex in self._unreserved(self.storage).counts.items()
        }
        still_waiting: list[OrderLine] = []
        new_tasks: list[Task] = []
        # [A93]: under congestion-aware storage a line ranks the holders by distance plus the
        # steps picks from them have stood still. The other rules keep the nearest holder first.
        still = (
            self._shelf_still.estimate() if self.config.storage_mode == "congestion" else {}
        )
        for line in self._waiting_orders:
            # The pickup rule: the holders nearest the delivery vertex first, ties by vertex id,
            # each giving one task for min(units still missing, units it holds).
            per_vertex = counts.get(line.sku, {})
            holders = sorted(
                (v for v, count in per_vertex.items() if count > 0),
                key=lambda v: (
                    self.graph.distance(v, line.delivery_vertex) + still.get(v, 0.0),
                    v,
                ),
            )
            missing = line.missing
            for pickup in holders:
                if not missing:
                    break
                quantity = min(missing, per_vertex[pickup])
                per_vertex[pickup] -= quantity
                missing -= quantity
                reserved = self._reserved.setdefault(line.sku, {})
                reserved[pickup] = reserved.get(pickup, 0) + quantity
                task = Task(
                    task_id=self._next_task_id,
                    release_time=line.release_time,
                    pickup_vertex=pickup,
                    delivery_vertex=line.delivery_vertex,
                    sku=line.sku,
                    quantity=quantity,
                    order_id=line.order_id,
                    line_index=line.line_index,
                )
                self._next_task_id += 1
                self.log.stock_wait_by_task[task.task_id] = t - line.release_time
                self.log.order_line_by_task[task.task_id] = (line.order_id, line.line_index)
                new_tasks.append(task)
            if missing:
                still_waiting.append(line._replace(missing=missing))
                self.log.lines_waited.add((line.order_id, line.line_index))
        self._waiting_orders = still_waiting
        return new_tasks

    def _draw_single_line_orders(self, t: int, ranked: list[SkuId]) -> list[OrderLine]:
        """The orders released at t when an order is one line of one unit. The draw is the one
        of `_generate_tasks`, the arrival count and then three uniform numbers per order, with
        the SKU mapped over every SKU instead of the SKUs in stock. The number for the pickup
        vertex is drawn and not used, because the pickup is the nearest holder, so the stream
        stays the template model's."""
        num_new = int(self._order_rng.poisson(self.config.arrival_rate))
        if not num_new:
            return []
        lines: list[OrderLine] = []
        for u_sku, _u_pickup, u_delivery in self._order_rng.random((num_new, 3)):
            if self._all_sku_cumulative is None:
                sku_id = ranked[int(u_sku * len(ranked))]
            else:
                index = bisect.bisect_right(self._all_sku_cumulative, u_sku)
                sku_id = ranked[min(index, len(ranked) - 1)]
            delivery = self._delivery_vertices[int(u_delivery * len(self._delivery_vertices))]
            lines.append(OrderLine(t, sku_id, delivery, order_id=self._next_order_id))
            self._next_order_id += 1
        return lines

    def _draw_order_lines(self, t: int, ranked: list[SkuId]) -> list[OrderLine]:
        """The orders released at t, as order lines. The number of orders is Poisson with mean
        arrival_rate / mean lines per order, so arrival_rate lines arrive per timestep. Each
        order then draws its line count, that many distinct SKUs by popularity without
        replacement, one delivery vertex uniformly, and a quantity per line uniformly from
        units_per_line. Everything comes from the order stream, never from stock."""
        lines_config = self.config.lines_per_order
        mean_lines = 1.0 if lines_config is None else lines_config.mean
        num_new = int(self._order_rng.poisson(self.config.arrival_rate / mean_lines))
        if self.config.demand_skew is None:
            weights = None
        else:
            weights = np.asarray(zipf_weights(len(ranked), self.config.demand_skew))
        low, high = self.config.units_per_line or (1, 1)
        lines: list[OrderLine] = []
        for _ in range(num_new):
            num_lines = 1
            if lines_config is not None:
                num_lines = 1 + int(self._order_rng.poisson(lines_config.mean - 1.0))
            if self._sections:
                # [A76]: the workstation first, then lines from its section's SKUs only, by
                # their popularity renormalised over the section ([A77]).
                delivery = self._delivery_vertices[
                    int(self._order_rng.integers(len(self._delivery_vertices)))
                ]
                section = self._section_of[delivery]
                own = [r for r, sku_id in enumerate(ranked) if self._sections[sku_id] == section]
                p = None
                if weights is not None:
                    p = weights[own] / weights[own].sum()
                num_lines = min(num_lines, len(own))
                picked = self._order_rng.choice(len(own), size=num_lines, replace=False, p=p)
                ranks = [own[int(i)] for i in picked]
            else:
                num_lines = min(num_lines, len(ranked))
                ranks = self._order_rng.choice(
                    len(ranked), size=num_lines, replace=False, p=weights
                )
                delivery = self._delivery_vertices[
                    int(self._order_rng.integers(len(self._delivery_vertices)))
                ]
            quantities = self._order_rng.integers(low, high + 1, size=num_lines)
            for index, (rank, quantity) in enumerate(zip(ranks, quantities)):
                lines.append(
                    OrderLine(
                        t,
                        ranked[int(rank)],
                        delivery,
                        order_id=self._next_order_id,
                        line_index=index,
                        missing=int(quantity),
                    )
                )
            self._next_order_id += 1
        return lines

    def _generate_tasks(self) -> list[Task]:
        """Stage 1: P_ord -> new tasks (the task definition), entering Q_t.

        Flagged design choice (module docstring covers the seeding half):
        the thesis fixes only "expected tasks per timestep = lambda_task"
        and the stock condition. Implemented as Poisson(lambda)
        arrivals -- the standard queueing/MAPD convention that matches
        "expected number per timestep" exactly -- with the SKU drawn
        uniformly among the SKUs in stock, the pickup vertex uniformly among
        the vertices holding that SKU (which satisfies the stock condition by
        construction) and the delivery vertex uniformly from V_del.

        What the generator consumes does not depend on the storage
        configuration (sec:impl:instances: the same order stream replays
        under every controller and storage rule). Every step draws the
        arrival count and then three uniform numbers in [0, 1) per task, one
        each for the SKU, the pickup vertex and the delivery vertex, whatever
        is in stock. The numbers are mapped onto the current stock
        afterwards, so the stock only decides where an order points, never
        how many numbers are drawn. Choosing the SKU first, rather than a
        (SKU, vertex) pair, also keeps the demand for a SKU the same under
        every placement. A pair draw would favour a SKU that is spread over
        more vertices.

        With config.demand_skew set, the SKU is drawn by popularity instead
        (popularity_ranking, popularity_cumulative). The same numbers are
        drawn, and only the mapping of the SKU number changes, so the order
        stream of a seed still does not depend on the storage rule. Without a
        skew the uniform mapping above runs unchanged.
        """
        num_new = int(self._order_rng.poisson(self.config.arrival_rate))
        if num_new == 0:
            return []
        draws = self._order_rng.random((num_new, 3))

        vertices_by_sku = {
            sku_id: sorted(vertex for vertex, count in per_vertex.items() if count > 0)
            for sku_id, per_vertex in sorted(self.storage.counts.items())
        }
        cumulative: list[float] | None = None
        if self.config.demand_skew is None:
            in_stock = [sku_id for sku_id, vertices in vertices_by_sku.items() if vertices]
        else:
            ranked = popularity_ranking(
                [sku_id for sku_id in self._sku_ids if sku_id in vertices_by_sku],
                self._t,
                self.config.demand_rotation_period,
                self._rotation_shift,
            )
            in_stock, cumulative = popularity_cumulative(
                ranked, self.config.demand_skew, vertices_by_sku
            )
        delivery_vertices = sorted(
            v for v, vertex in self.graph.vertices.items() if vertex.role.delivery
        )
        if not in_stock or not delivery_vertices:
            return []

        new_tasks: list[Task] = []
        for u_sku, u_pickup, u_delivery in draws:
            if cumulative is None:
                sku_id = in_stock[int(u_sku * len(in_stock))]
            else:
                index = min(bisect.bisect_right(cumulative, u_sku), len(in_stock) - 1)
                sku_id = in_stock[index]
            pickup_candidates = vertices_by_sku[sku_id]
            pickup_vertex = pickup_candidates[int(u_pickup * len(pickup_candidates))]
            delivery_vertex = delivery_vertices[int(u_delivery * len(delivery_vertices))]
            new_tasks.append(
                Task(
                    task_id=self._next_task_id,
                    release_time=self._t,
                    pickup_vertex=pickup_vertex,
                    delivery_vertex=delivery_vertex,
                    sku=sku_id,
                )
            )
            self._next_task_id += 1
        return new_tasks

    def _pair_stand_still(
        self, active_by_agent: Mapping[AgentId, Task], locations: Mapping[AgentId, VertexId]
    ) -> int:
        """The longest time two agents on neighbouring vertices have both stood still in a row
        at this step, each holding its task. Both stood still the whole time, so they stood on
        the same two vertices throughout, and the shorter of the two runs is how long the pair
        has been stuck side by side. 0 when no such pair stands still now."""
        runs = self.log.blocked_run_by_task
        still: dict[VertexId, int] = {}
        for agent_id, task in active_by_agent.items():
            run = runs.get(task.task_id, 0)
            if run:
                still[locations[agent_id]] = run
        longest = 0
        for v, run in still.items():
            for w in self.graph.out_neighbours(v):
                other = still.get(w)
                if other is not None:
                    longest = max(longest, min(run, other))
        return longest

    def _record_wait(self, at: VertexId, task: Task) -> None:
        """Charges one wait of the robot standing at `at` while serving `task` to the edge
        (at, w*) it is waiting to enter, the next edge of its shortest route to its goal.

        `task` is read after the lifecycle update, so the goal is the delivery vertex once
        the task is picked up and its pickup vertex before. w* is the out-neighbour w of
        `at` with the least c(at, w) + d_G(w, goal), ties broken by the lower vertex id. A
        robot already at its goal waits for no edge, so nothing is charged.
        """
        goal = task.current_goal
        if at == goal:
            return
        next_vertex = min(
            self.graph.out_neighbours(at),
            key=lambda w: (self._edge_cost[(at, w)] + self.graph.distance(w, goal), w),
        )
        self._estimator.record_wait((at, next_vertex))

    def _advance_task_lifecycle(self, next_t: int) -> list[Task]:
        """Marks pickup_time/finish_time (t_j^pickup/t_j^finish) against
        the REALISED (post-resolution) locations at next_t. The task
        stages' Q_t/B_t/C_t themselves are untouched by t_j^pickup
        (core/tasks.py's own invariant) -- only current_goal (q_i(t))
        depends on it."""
        locations = self.fleet.locations()
        updated: list[Task] = []
        shipped: list[Task] = []
        for task in self.tasks:
            if task.status(next_t) != "active":
                updated.append(task)
                continue
            assert task.assigned_agent is not None
            location = locations[task.assigned_agent]
            if task.pickup_time is None and location == task.pickup_vertex:
                task = task.pick_up(next_t)
                if task.kind == "pick" and self.config.stock_model == "arrival":
                    self._pick_up_units(task, next_t)
            if task.pickup_time is not None and location == task.delivery_vertex:
                task = task.complete(next_t)
                if task.kind == "pick":
                    # [A93]: the steps this pick stood still, noted on the shelf it came from.
                    self._estimator.record_pick_standing_still(
                        task.pickup_vertex, self.log.blocked_ticks_by_task.get(task.task_id, 0)
                    )
                if task.kind == "putaway":
                    self._shelve(task, next_t)
                elif task.kind == "pick" and self.config.shipping:
                    ship = self._ship(task, next_t)
                    if ship is not None:
                        shipped.append(ship)
            updated.append(task)
        return updated + shipped

    def _record_crowding(self) -> None:
        """delta_i(t) of every robot for the current t, the congestion feature: the other
        robots inside a_i's field of view over the vertices available to hold them. Read
        over d_obs (config.observation_depth), required for every controller, so this runs
        every timestep. Stores the mapping and logs its sum, the mean crowding."""
        depth = self.config.observation_depth
        self._congestion_by_agent = {
            agent_id: occupancy_fraction(
                self.fleet, local_subgraph(self.graph, state.location, depth), excl={agent_id}
            )
            for agent_id, state in self.fleet.agents.items()
        }
        self.log.crowding_sum_by_t.append(sum(self._congestion_by_agent.values()))

    def _backlog(self, t: int) -> int:
        """B_t = |Q_t| + |B_t|, the backlog that the keep-up check plots. Under the arrival
        stock model an order still waiting for stock is released and unfinished, so it counts
        too."""
        unfinished = sum(1 for task in self.tasks if task.status(t) in ("waiting", "active"))
        return unfinished + len(self._waiting_orders)

    def _compute_rewards(
        self,
        before_locations: Mapping[AgentId, VertexId],
        active_by_agent: Mapping[AgentId, Task],
        overridden: frozenset[AgentId],
        next_t: int,
        congestion: Mapping[AgentId, float],
        parking_before: Mapping[AgentId, VertexId],
    ) -> dict[AgentId, float]:
        """R_i(t), the reward, for every robot. `congestion` holds delta_i(t) at the
        step the action was chosen in, and `parking_before` each idle robot's parking leaf at t.
        It runs after the assignment and the parking update of t+1, so the tasks and the
        parking leaves of t+1 are those the robots see then ([A79]). A planner run has no reward weights and gets zero. Every
        other run also adds each robot's terms to the episode log."""
        if self.config.controller is None:
            return {aid: 0.0 for aid in self.fleet.agents}

        assert self.config.discount is not None
        assert self.config.deliver_reward is not None
        assert self.config.override_penalty is not None
        assert self.config.move_cost is not None
        assert self.config.congestion_reward_weight is not None

        after_locations = self.fleet.locations()
        after_tasks_by_agent = active_tasks_by_agent(self.tasks, next_t)
        rewards: dict[AgentId, float] = {}
        num_completed = 0
        for agent_id in self.fleet.agents:
            task_now = active_by_agent.get(agent_id)
            task_next = after_tasks_by_agent.get(agent_id)
            completed = (
                task_now is not None
                and task_now.assigned_agent == agent_id
                and any(
                    t.task_id == task_now.task_id and t.finish_time == next_t for t in self.tasks
                )
            )
            was_overridden = agent_id in overridden
            moved = before_locations[agent_id] != after_locations[agent_id]
            # omega_i(t): serving a task and standing still, chosen or overridden.
            stood_still = task_now is not None and not moved
            terms = reward_terms(
                self.graph,
                location_now=before_locations[agent_id],
                task_now=task_now,
                location_next=after_locations[agent_id],
                task_next=task_next,
                completed_task=completed,
                overridden=was_overridden,
                moved=moved,
                stood_still=stood_still,
                congestion=congestion[agent_id],
                discount=self.config.discount,
                deliver_reward=self.config.deliver_reward,
                override_penalty=self.config.override_penalty,
                move_cost=self.config.move_cost,
                wait_cost=self.config.wait_cost,
                congestion_reward_weight=self.config.congestion_reward_weight,
                parking_now=parking_before.get(agent_id),
                parking_next=self._parking.get(agent_id),
            )
            self.log.record_reward_terms(agent_id, terms, was_overridden)
            rewards[agent_id] = terms.total
            num_completed += completed
        if self.config.fleet_reward_weight > 0:
            # eq:fleetreward: every robot gets the mean over the fleet of the delivery bonuses of
            # this step, weighted by n_fleet, so on average a robot earns as much from the
            # fleet's deliveries as from its own (the fleet reward test).
            bonus = (
                self.config.fleet_reward_weight
                * self.config.deliver_reward
                * num_completed
                / len(self.fleet.agents)
            )
            rewards = {agent_id: value + bonus for agent_id, value in rewards.items()}
        return rewards


def _home_shelves(counts: Mapping[SkuId, Mapping[VertexId, int]]) -> dict[SkuId, VertexId]:
    """Each SKU's home shelf under the arrival stock model: the storage vertex holding most of
    its starting units, ties by vertex id. A SKU with no starting units has none."""
    home: dict[SkuId, VertexId] = {}
    for sku_id, per_vertex in counts.items():
        held = [(-count, v) for v, count in per_vertex.items() if count > 0]
        if held:
            home[sku_id] = min(held)[1]
    return home


def _popularity_homes(
    graph: WarehouseGraph, storage_vertices: list[VertexId], sku_ids: list[SkuId]
) -> dict[SkuId, VertexId]:
    """F_fix's home shelves under fixed_homes "popularity" ([A69]): the class-based placement at
    t = 0. The storage vertices are ordered by their mean distance to the delivery vertices, ties
    by vertex id, and the SKUs in their order at t = 0, the popularity ranking before any
    rotation, fill them in blocks of ceil(|K| / |V_str|), so with more shelves than SKUs each
    SKU gets its own shelf, the most popular the nearest."""
    delivery = [v for v, vertex in graph.vertices.items() if vertex.role.delivery]
    nearest_first = sorted(
        storage_vertices,
        key=lambda v: (statistics.mean(graph.distance(v, g) for g in delivery), v),
    )
    block = -(-len(sku_ids) // len(nearest_first))  # the ceiling, in integers
    return {sku_id: nearest_first[rank // block] for rank, sku_id in enumerate(sku_ids)}


def _section_homes(
    graph: WarehouseGraph,
    storage_vertices: list[VertexId],
    sku_ids: list[SkuId],
    sections: Mapping[SkuId, Sequence[VertexId]],
) -> dict[SkuId, VertexId]:
    """F_fix's home shelves with SKU sections ([A76]): the SKUs in their order at t = 0, the
    most popular first, each on the free shelf nearest the workstations of its own section
    h(k) on average ([A77]), ties by vertex id. With more shelves than SKUs each SKU gets its
    own shelf."""
    free = list(storage_vertices)
    homes: dict[SkuId, VertexId] = {}
    for sku_id in sku_ids:
        if not free:
            free = list(storage_vertices)
        home = min(free, key=lambda v: (pick_distance(graph, v, list(sections[sku_id])), v))
        homes[sku_id] = home
        free.remove(home)
    return homes


def _prime_shelves(
    graph: WarehouseGraph, storage_vertices: list[VertexId], num_skus: int, top_k: int
) -> list[VertexId]:
    """The prime shelves of the cold-stock measure: the storage vertices nearest the delivery
    vertices on average, ties by vertex id, the order the starting placement fills them in. As
    many as hold the top_k SKUs when each holds ceil(|K| / |V_str|) of them."""
    delivery = [v for v, vertex in graph.vertices.items() if vertex.role.delivery]
    nearest_first = sorted(
        storage_vertices,
        key=lambda v: (sum(graph.distance(v, g) for g in delivery), v),  # the mean, times |D|
    )
    block = -(-num_skus // len(nearest_first))  # SKUs per vertex, the ceiling in integers
    return nearest_first[: min(len(nearest_first), -(-top_k // block))]


def _fill_shares(storage: StorageState) -> list[float]:
    """The used capacity of every storage vertex over its capacity, units times unit size."""
    used = dict.fromkeys(storage.capacities, 0.0)
    for sku_id, per_vertex in storage.counts.items():
        size = storage.skus[sku_id].unit_capacity
        for v, units in per_vertex.items():
            used[v] = used.get(v, 0.0) + units * size
    return [used[v] / cap for v, cap in storage.capacities.items() if cap > 0]


def _split_skus(storage: StorageState) -> int:
    """The SKUs held at more than one storage vertex."""
    return sum(
        1
        for per_vertex in storage.counts.values()
        if sum(1 for count in per_vertex.values() if count > 0) > 1
    )


def _relocated_units(before: StorageState, after: StorageState) -> int:
    """nu_t (relocations per update): units that arrive at a (SKU, vertex) cell they
    were not at before. Counted the same way storage/relocation.py's cap
    counts a relocation, so nu_t <= nu by construction."""
    moved = 0
    for sku_id, per_vertex in after.counts.items():
        previous = before.counts.get(sku_id, {})
        for vertex, count in per_vertex.items():
            moved += max(0, count - previous.get(vertex, 0))
    return moved


def _relocation_distance(before: StorageState, after: StorageState, graph: WarehouseGraph) -> float:
    """The relocation measure of one storage update: the travel it would cost.

    Per SKU, the units that left a vertex are matched to the units that arrived at
    another, cheapest pair first by d_G(from, to) and ties by (from id, to id). The
    cost is the sum over matched units of units x d_G(from, to). Under fixed storage,
    or when nothing moved, it is 0.0.
    """
    total = 0.0
    for sku_id in before.counts.keys() | after.counts.keys():
        old = before.counts.get(sku_id, {})
        new = after.counts.get(sku_id, {})
        left = {v: old[v] - new.get(v, 0) for v in old if old[v] > new.get(v, 0)}
        arrived = {v: new[v] - old.get(v, 0) for v in new if new[v] > old.get(v, 0)}
        pairs = sorted((graph.distance(v, w), v, w) for v in left for w in arrived)
        for distance, v, w in pairs:
            units = min(left[v], arrived[w])
            if units > 0:
                total += units * distance
                left[v] -= units
                arrived[w] -= units
    return total
