"""The learned put-away rule: a policy that decides where arriving stock goes.

A storage rule can learn where arriving stock goes. Like F_dem it takes the SKUs in order of
rho_hat_t(k), highest first, ties by id. For each draw a policy picks one shelf among the shelves
with room. Under the refill rule ([A80]) a draw places one refill of Q units whole on one shelf,
as the demand and congestion-aware rules do, and a remainder below Q is not placed. Under the
top-up rule a draw places as many units as fit and a SKU draws again for what is left. Every draw
stays within capacity, moves nothing and adds only arriving units, so the result meets the three
conditions of the storage update.

The rule only runs when robots carry the put-away (config.stock_putaway == "robots"), because its
credit follows the put-away tasks. It is not in the put-away registry, since it carries a network.
The environment takes it as `putaway_rule` under storage_mode "learned".

The traffic input is the shelf's standing still, omega_hat_t(v) of [A93], the one the
congestion-aware rule reads, so the learned rule sees the same signal.

Credit (`credit_choices`). A choice settles the put-away of its units, from the receiving side to
the shelf, and each pick that takes them, from the shelf to its delivery vertex. By the loaded
measure the time a robot carries the units on those legs, moving or blocked, is t_finish -
t_pickup. The wait before assignment and the empty run to the pickup depend on where the fleet
happens to be, so they are left out. By the service measure it is the whole time from release to
finish, which holds that wait. A choice is credited with the time of its put-away and of each pick
that took its units, split by units when a pick takes from two lots (the env's `pick_sources`).

Flagged, not fixed anywhere yet:
- At the horizon, a task picked up and not delivered is credited the time it has been carried so
  far, T - t_pickup, and a task not yet picked up nothing.
- The vertex and SKU features below, and their scales.
- A choice is drawn from the policy at evaluation too, as the routers' actions are. `greedy` takes
  the most likely shelf instead.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Literal, Mapping, Sequence

import numpy as np
import torch

from slap_mapd_coupling.core.graph import VertexId, WarehouseGraph
from slap_mapd_coupling.core.storage_state import SkuId, StorageState
from slap_mapd_coupling.core.tasks import Task, TaskId
from slap_mapd_coupling.models.storage_policy import StoragePolicy
from slap_mapd_coupling.storage.arrival import (
    DrawnDocks,
    PutAwayResult,
    _by_demand,
    trip_distance,
)
from slap_mapd_coupling.storage.base import DemandEstimate, TrafficEstimate
from slap_mapd_coupling.storage.demand import delivery_vertices, storage_vertices

# The features of a vertex, in this order. The role flags, then for a storage vertex the share of
# its capacity still free, the share the SKU being placed takes there (on the shelf or on its way),
# and its trip distance over the largest. Then for every vertex the steps the picks from it stood
# still, omega_hat_t(v), over the mean trip distance of the warehouse.
VERTEX_FEATURES = (
    "storage",
    "delivery",
    "receiving",
    "endpoint",
    "free_share",
    "sku_share",
    "trip",
    "standing_still",
)
# The features of the SKU being placed: rho_hat_t(k), rho_hat_t(k) over the largest, b_k, and
# the room its units still to place would take, over the mean shelf capacity.
SKU_FEATURES = ("demand", "relative_demand", "unit_size", "units_left")

_FREE, _SKU_SHARE, _TRIP, _STILL = 4, 5, 6, 7


def _fit(free: float, unit_capacity: float) -> int:
    """Units of size `unit_capacity` that fit in `free`, the rule of storage/arrival.py."""
    return int(free // unit_capacity + 1e-9)


class StorageGraph:
    """What the learned rule needs of one instance and never changes: the vertex rows, the
    edges as row pairs, the storage vertices, the role flags and the trip distances."""

    def __init__(self, graph: WarehouseGraph, receiving: Sequence[VertexId]) -> None:
        self.vertices = sorted(v for v, item in graph.vertices.items() if item.role.movable)
        self.row = {v: i for i, v in enumerate(self.vertices)}
        pairs = sorted(
            {tuple(sorted((self.row[e.source], self.row[e.target]))) for e in graph.edges}
        )
        self.edge_index = torch.tensor(pairs, dtype=torch.long).reshape(-1, 2)
        self.storage = sorted(storage_vertices(graph))
        self.storage_rows = np.array([self.row[v] for v in self.storage])
        self.storage_index = torch.tensor(self.storage_rows, dtype=torch.long)
        delivery = delivery_vertices(graph)
        self.trip = {v: trip_distance(graph, v, list(receiving), delivery) for v in self.storage}
        self.mean_trip = float(np.mean(list(self.trip.values())))
        largest_trip = max(self.trip.values())
        base = np.zeros((len(self.vertices), len(VERTEX_FEATURES)), dtype=np.float32)
        for v, i in self.row.items():
            role = graph.vertices[v].role
            base[i, :4] = [role.storage, role.delivery, role.receiving, role.endpoint]
        for v in self.storage:
            base[self.row[v], _TRIP] = self.trip[v] / largest_trip
        self.base = base

    def still_column(self, standing_still: Mapping[VertexId, float]) -> np.ndarray:
        """omega_hat_t(v) at each vertex row over the mean trip distance, which puts it on the
        scale of a trip. A shelf with no reading yet reads zero."""
        column = np.zeros(len(self.vertices), dtype=np.float32)
        for v, value in standing_still.items():
            if v in self.row:
                column[self.row[v]] = value / self.mean_trip
        return column


@dataclass
class Choice:
    """One draw of the rule: its inputs, the shelf it drew, and what the policy said."""

    arrival_time: int
    sku: SkuId
    shelf: VertexId
    units: int
    node_features: np.ndarray  # [N, len(VERTEX_FEATURES)]
    sku_features: np.ndarray  # [len(SKU_FEATURES)]
    mask: np.ndarray  # [S], True where the shelf has room
    action: int  # the shelf's position in StorageGraph.storage
    log_prob: float
    value: float


@dataclass
class LearnedPutAway:
    """The learned put-away rule, a PutAwayRule. `policy` None draws uniformly among the
    shelves with room, the random baseline. Call `start_episode` before every episode, which
    clears the recorded choices and seeds the draws."""

    storage_graph: StorageGraph
    policy: StoragePolicy | None
    epoch_length: int
    greedy: bool = False
    choices: list[Choice] = field(default_factory=list)
    _calls: int = 0
    _generator: torch.Generator = field(default_factory=torch.Generator)

    def start_episode(self, seed: int) -> None:
        self.choices = []
        self._calls = 0
        self._generator = torch.Generator().manual_seed(seed)

    def __call__(
        self,
        x_prev: StorageState,
        graph: WarehouseGraph,
        amounts: dict[SkuId, int],
        home: dict[SkuId, VertexId],
        demand_estimate: DemandEstimate,
        traversal_estimate: TrafficEstimate,
        waiting_estimate: TrafficEstimate,
        congestion_weight: float | None,
        *,
        receiving: list[VertexId] | None = None,
        trip: bool = False,
        rng: random.Random | None = None,
        refill_units: int | None = None,
        unit_estimate: DemandEstimate | None = None,
        sku_delivery: dict[SkuId, tuple[VertexId, ...]] | None = None,
        shelf_standing_still: dict[VertexId, float] | None = None,
    ) -> PutAwayResult:
        """The put-away rule protocol (storage/arrival.py::PutAwayRule). The edge estimates, the
        weight beta, `home`, `rng` and the SKU sections are not read. The rule reads the demand
        estimate, the shelf standing still and the stock."""
        if not trip:
            raise ValueError("the learned put-away rule needs robots to carry the put-away.")
        sg = self.storage_graph
        # The env calls the rule at every arrival, t = Delta, 2 Delta, ..., so the call count
        # gives the arrival time, which the credit matches put-away tasks by.
        self._calls += 1
        arrival_time = self._calls * self.epoch_length
        free = {v: cap - x_prev.used_capacity(v) for v, cap in x_prev.capacities.items()}
        counts = {sku_id: dict(per_vertex) for sku_id, per_vertex in x_prev.counts.items()}
        mean_cap = float(np.mean(list(x_prev.capacities.values())))
        largest_demand = max(demand_estimate.values(), default=0.0)
        features = sg.base.copy()
        features[:, _STILL] = sg.still_column(shelf_standing_still or {})
        whole = refill_units
        unplaced = 0
        for sku_id in _by_demand(x_prev, demand_estimate):
            units = amounts.get(sku_id, 0)
            unit_capacity = x_prev.skus[sku_id].unit_capacity
            rho = demand_estimate.get(sku_id, 0.0)
            # A draw places a whole refill, or under the top-up rule as many units as fit.
            need = 1 if whole is None else whole
            while units >= need:
                mask = np.array([_fit(free[v], unit_capacity) >= need for v in sg.storage])
                if not mask.any():
                    break
                for v in sg.storage:
                    row = sg.row[v]
                    cap = x_prev.capacities[v]
                    features[row, _FREE] = free[v] / cap
                    features[row, _SKU_SHARE] = counts.get(sku_id, {}).get(v, 0) * (
                        unit_capacity / cap
                    )
                sku_features = np.array(
                    [
                        rho,
                        rho / largest_demand if largest_demand > 0 else 0.0,
                        unit_capacity,
                        units * unit_capacity / mean_cap,
                    ],
                    dtype=np.float32,
                )
                action, log_prob, value = self._draw(features, sku_features, mask)
                shelf = sg.storage[action]
                placed = whole if whole is not None else min(units, _fit(free[shelf], unit_capacity))
                per_vertex = counts.setdefault(sku_id, {})
                per_vertex[shelf] = per_vertex.get(shelf, 0) + placed
                free[shelf] -= placed * unit_capacity
                units -= placed
                self.choices.append(
                    Choice(
                        arrival_time=arrival_time,
                        sku=sku_id,
                        shelf=shelf,
                        units=placed,
                        node_features=features.copy(),
                        sku_features=sku_features,
                        mask=mask,
                        action=action,
                        log_prob=log_prob,
                        value=value,
                    )
                )
            unplaced += units
        return PutAwayResult(
            storage=StorageState(skus=x_prev.skus, capacities=x_prev.capacities, counts=counts),
            arrived_units=sum(amounts.values()),
            unplaced_units=unplaced,
            overflow_units=0,
        )

    def _draw(
        self, features: np.ndarray, sku_features: np.ndarray, mask: np.ndarray
    ) -> tuple[int, float, float]:
        """The shelf's position, its log probability and the value, from the policy or, with
        no policy, uniformly among the shelves with room."""
        mask_t = torch.from_numpy(mask).unsqueeze(0)
        if self.policy is None:
            logits = torch.zeros(1, len(mask)).masked_fill(~mask_t, float("-inf"))
            value = 0.0
        else:
            with torch.no_grad():
                logits, value_t = self.policy(
                    torch.from_numpy(features).unsqueeze(0),
                    torch.from_numpy(sku_features).unsqueeze(0),
                    mask_t,
                )
            value = float(value_t[0])
        log_probs = torch.log_softmax(logits[0], dim=-1)
        if self.greedy:
            action = int(torch.argmax(log_probs))
        else:
            action = int(torch.multinomial(log_probs.exp(), 1, generator=self._generator))
        return action, float(log_probs[action]), value


def loaded_time(task: Task, horizon: int) -> int:
    """t_finish - t_pickup, the time the task's units are carried. A task picked up and not
    delivered by the horizon counts the time so far, and one not picked up counts 0."""
    if task.pickup_time is None:
        return 0
    end = horizon if task.finish_time is None else task.finish_time
    return end - task.pickup_time


def service_time_to(task: Task, horizon: int) -> int:
    """min(t_finish, T) - t_released, the task's service time with a task still open at the
    horizon counted up to it. Unlike the loaded time it holds the wait for a robot, so a
    put-away left waiting at a taken shelf counts its whole wait."""
    end = horizon if task.finish_time is None else min(task.finish_time, horizon)
    return max(end - task.release_time, 0)


def credit_choices(
    choices: Sequence[Choice],
    tasks: Sequence[Task],
    pick_sources: Mapping[TaskId, Sequence[tuple[TaskId, int]]],
    horizon: int,
    *,
    picks: bool = True,
    measure: Literal["loaded", "service"] = "loaded",
) -> list[float]:
    """The time each choice is credited with (module docstring), in choice order. `measure`
    is the loaded time of each task, or its whole service time (`service_time_to`). `picks`
    False credits the put-away alone, a check whose best answer is known: the shelf nearest
    the receiving side with room. Raises if the choices of a shelf do not match its put-away
    tasks, which would mean the env and the rule disagree on where the units went."""
    time_of = service_time_to if measure == "service" else loaded_time
    tasks_by_key: dict[tuple[int, SkuId, VertexId], list[Task]] = {}
    for task in sorted(tasks, key=lambda t: t.task_id):
        if task.kind == "putaway":
            key = (task.release_time, task.sku, task.delivery_vertex)
            tasks_by_key.setdefault(key, []).append(task)
    choices_by_key: dict[tuple[int, SkuId, VertexId], list[int]] = {}
    for n, choice in enumerate(choices):
        choices_by_key.setdefault((choice.arrival_time, choice.sku, choice.shelf), []).append(n)

    credit = [0.0] * len(choices)
    # Each put-away task and the choices that placed its units, with the share of the task each
    # holds. Under the refill rule a refill is a choice and a task, in the order they were made.
    # Under the top-up rule two draws of one shelf are one task, shared by their units.
    owners: dict[TaskId, list[tuple[int, float]]] = {}
    for key, ns in choices_by_key.items():
        found = tasks_by_key.get(key, [])
        if len(found) == len(ns) and all(
            task.quantity == choices[n].units for task, n in zip(found, ns)
        ):
            pairs = [(task, [(n, 1.0)]) for task, n in zip(found, ns)]
        elif len(found) == 1 and found[0].quantity == sum(choices[n].units for n in ns):
            pairs = [(found[0], [(n, choices[n].units / found[0].quantity) for n in ns])]
        else:
            raise ValueError(
                f"choices {ns} ({key[1]!r} to {key[2]}) do not match the put-aways of the env, "
                f"which are {[task.quantity for task in found]}"
            )
        for task, shares in pairs:
            owners[task.task_id] = shares
            for n, share in shares:
                credit[n] += share * time_of(task, horizon)
    if not picks:
        return credit
    for task in tasks:
        if task.kind != "pick" or task.pickup_time is None:
            continue
        spent = time_of(task, horizon)
        for putaway_id, units in pick_sources.get(task.task_id, ()):
            for n, share in owners.get(putaway_id, ()):
                credit[n] += spent * units / task.quantity * share
    return credit


@dataclass(frozen=True)
class LoadedSummary:
    """The loaded time of a run under any rule: the mean over completed picks and put-aways,
    and the total over every put-away and pick, which is what the learned rule is trained to
    lower and the same under every rule."""

    mean_pick: float | None
    mean_putaway: float | None
    total: float


def loaded_summary(tasks: Sequence[Task], horizon: int) -> LoadedSummary:
    def mean(kind: str) -> float | None:
        values = [
            task.finish_time - task.pickup_time
            for task in tasks
            if task.kind == kind and task.finish_time is not None and task.pickup_time is not None
        ]
        return float(np.mean(values)) if values else None

    total = float(sum(loaded_time(task, horizon) for task in tasks))
    return LoadedSummary(mean("pick"), mean("putaway"), total)
