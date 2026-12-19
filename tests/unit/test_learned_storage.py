"""The learned put-away rule (storage/learned.py) and its network (models/storage_policy.py).

The rule must meet the three conditions of the storage update, like every rule: shelves stay
within capacity, nothing already placed moves, and only arriving units are added. Under the refill
rule a draw places one refill whole on one shelf. Its credit must follow the units, each choice
owning one put-away task and the picks that take its units.
"""

from pathlib import Path

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from slap_mapd_coupling.core.experiment_config import ExperimentConfig
from slap_mapd_coupling.core.storage_state import StorageState
from slap_mapd_coupling.core.tasks import Task
from slap_mapd_coupling.environment.multi_agent_env import WarehouseMAPDEnv
from slap_mapd_coupling.models.gnn_encoder import NODE_FEATURE_DIM, GNNEncoderConfig
from slap_mapd_coupling.models.storage_policy import StoragePolicy, StoragePolicyConfig
from slap_mapd_coupling.planners.driver import step_with_planner
from slap_mapd_coupling.planners.registry import get_planner
from slap_mapd_coupling.storage.demand import delivery_vertices
from slap_mapd_coupling.storage.learned import (
    SKU_FEATURES,
    VERTEX_FEATURES,
    Choice,
    LearnedPutAway,
    StorageGraph,
    credit_choices,
    loaded_summary,
    loaded_time,
    service_time_to,
)
from slap_mapd_coupling.training.spec import build_experiment_config, build_study, load_spec

ROOT = Path(__file__).resolve().parents[2]
DELTA = 100
SEED = 200_000


@pytest.fixture(scope="module")
def study():
    spec = load_spec(ROOT / "configs" / "fleet_16" / "decentralised.yaml")
    return spec, build_study(spec)


@pytest.fixture(scope="module")
def storage_graph(study):
    _, built = study
    graph = built.instance.graph
    return StorageGraph(graph, delivery_vertices(graph))


@pytest.fixture(scope="module")
def policy(storage_graph):
    torch.manual_seed(0)
    return StoragePolicy(
        StoragePolicyConfig(),
        len(VERTEX_FEATURES),
        len(SKU_FEATURES),
        storage_graph.edge_index,
        storage_graph.storage_index,
    )


def _rule(storage_graph, policy=None, seed=0):
    rule = LearnedPutAway(storage_graph, policy, epoch_length=DELTA)
    rule.start_episode(seed)
    return rule


def _x_prev(built):
    return StorageState(skus=built.skus, capacities=built.capacities, counts=built.counts)


def _call(rule, built, amounts, **options):
    graph = built.instance.graph
    demand = {k: 1.0 / (i + 1) for i, k in enumerate(sorted(amounts))}
    return rule(_x_prev(built), graph, amounts, {}, demand, {}, {}, None, trip=True, **options)


def test_the_learned_mode_needs_the_arrival_model(study):
    spec, _ = study
    config = build_experiment_config(spec, 0, "demand")
    data = {
        **config.model_dump(),
        "storage_mode": "learned",
        "stock_model": "template",
        "stock_margin": None,
        "stock_floor": None,
        "stock_receiving": None,
        "stock_putaway": "instant",
        "lines_per_order": None,
        "units_per_line": None,
        "cold_stock_top_k": None,
        "reassignment_cap": 1,
    }
    with pytest.raises(ValidationError, match="learned"):
        ExperimentConfig.model_validate(data)


def test_the_env_needs_the_rule_passed_in_under_the_learned_mode(study):
    spec, built = study
    config = build_experiment_config(spec, 0, "learned")
    with pytest.raises(ValueError, match="putaway_rule"):
        WarehouseMAPDEnv(
            built.instance.graph, built.skus, built.counts, built.capacities, config
        )


def test_the_router_encoder_keeps_its_own_features():
    config = GNNEncoderConfig(num_rounds=2, hidden_width=32, communication=False, pooling="none")
    assert config.node_feature_dim == NODE_FEATURE_DIM


def test_the_policy_gives_one_logit_per_shelf_and_masks_the_full_ones(storage_graph, policy):
    batch = 3
    nodes = len(storage_graph.vertices)
    features = torch.rand(batch, nodes, len(VERTEX_FEATURES))
    sku = torch.rand(batch, len(SKU_FEATURES))
    mask = torch.ones(batch, len(storage_graph.storage), dtype=torch.bool)
    mask[:, 0] = False
    logits, value = policy(features, sku, mask)
    assert logits.shape == (batch, len(storage_graph.storage)) and value.shape == (batch,)
    assert torch.isinf(logits[:, 0]).all() and torch.isfinite(logits[:, 1:]).all()


@pytest.mark.parametrize("with_policy", [False, True])
@pytest.mark.parametrize("refill", [None, 10])
def test_the_rule_meets_the_three_conditions_of_the_storage_update(
    study, storage_graph, policy, with_policy, refill
):
    _, built = study
    x_prev = _x_prev(built)
    skus = sorted(built.skus)[:6]
    amounts = {k: 40 for k in skus}
    options = {} if refill is None else {"refill_units": refill}
    rule = _rule(storage_graph, policy if with_policy else None)
    result = _call(rule, built, amounts, **options)
    after = result.storage  # within capacity, since StorageState checks it on construction
    for k, per_vertex in x_prev.counts.items():
        for v, count in per_vertex.items():
            assert after.counts.get(k, {}).get(v, 0) >= count  # nothing moves or leaves
    added = sum(sum(per.values()) for per in after.counts.values()) - sum(
        sum(per.values()) for per in x_prev.counts.values()
    )
    assert added == result.arrived_units - result.unplaced_units  # only arriving units
    assert result.arrived_units == sum(amounts.values())


def test_a_refill_goes_whole_onto_one_shelf(study, storage_graph, policy):
    _, built = study
    amounts = {k: 30 for k in sorted(built.skus)[:4]}
    rule = _rule(storage_graph, policy)
    _call(rule, built, amounts, refill_units=10)
    assert rule.choices
    assert all(choice.units == 10 for choice in rule.choices)
    assert sum(choice.units for choice in rule.choices) <= sum(amounts.values())


def test_a_remainder_below_a_refill_is_not_placed(study, storage_graph, policy):
    _, built = study
    sku = sorted(built.skus)[0]
    rule = _rule(storage_graph, policy)
    result = _call(rule, built, {sku: 25}, refill_units=10)
    assert [choice.units for choice in rule.choices] == [10, 10]
    assert result.unplaced_units == 5


def test_the_same_seed_gives_the_same_draws(study, storage_graph, policy):
    _, built = study
    amounts = {k: 30 for k in sorted(built.skus)[:4]}
    first = _rule(storage_graph, policy, seed=7)
    second = _rule(storage_graph, policy, seed=7)
    _call(first, built, amounts, refill_units=10)
    _call(second, built, amounts, refill_units=10)
    assert [c.shelf for c in first.choices] == [c.shelf for c in second.choices]


def test_the_shelf_standing_still_reaches_the_features(study, storage_graph, policy):
    _, built = study
    sku = sorted(built.skus)[0]
    shelf = storage_graph.storage[0]
    rule = _rule(storage_graph, policy)
    _call(rule, built, {sku: 10}, refill_units=10, shelf_standing_still={shelf: 12.0})
    column = rule.choices[0].node_features[:, VERTEX_FEATURES.index("standing_still")]
    assert column[storage_graph.row[shelf]] == pytest.approx(12.0 / storage_graph.mean_trip)
    assert np.count_nonzero(column) == 1


def test_the_rule_refuses_instant_put_away(study, storage_graph):
    _, built = study
    rule = _rule(storage_graph)
    with pytest.raises(ValueError, match="robots"):
        rule(
            _x_prev(built), built.instance.graph, {}, {}, {}, {}, {}, None, trip=False
        )


# An episode under Token Passing with the rule in the env, and the credit of its choices.


def _episode(study, storage_graph, horizon):
    spec, built = study
    config = build_experiment_config(spec, SEED, "learned")
    config = ExperimentConfig.model_validate(
        {**config.model_dump(), "controller": None, "planner": "token_passing", "horizon": horizon}
    )
    rule = _rule(storage_graph, None, seed=SEED)
    planner = get_planner("token_passing")
    env = WarehouseMAPDEnv(
        built.instance.graph,
        built.skus,
        built.counts,
        built.capacities,
        config,
        assigner=planner,
        putaway_rule=rule,
    )
    for _ in range(horizon):
        step_with_planner(env, planner)
    return env, rule, config


@pytest.fixture(scope="module")
def episode(study, storage_graph):
    return _episode(study, storage_graph, 3 * DELTA + 200)


def test_every_choice_owns_its_put_away_task(episode):
    env, rule, _ = episode
    assert rule.choices
    credit = credit_choices(rule.choices, env.tasks, env.log.pick_sources, env.t, picks=False)
    putaways = [t for t in env.tasks if t.kind == "putaway"]
    assert len(putaways) == len(rule.choices)
    assert all(value >= 0 for value in credit)
    assert any(value > 0 for value in credit)


def _choice(units, shelf=7, sku="a", arrival=100):
    return Choice(
        arrival_time=arrival,
        sku=sku,
        shelf=shelf,
        units=units,
        node_features=np.zeros((1, len(VERTEX_FEATURES)), dtype=np.float32),
        sku_features=np.zeros(len(SKU_FEATURES), dtype=np.float32),
        mask=np.ones(1, dtype=bool),
        action=0,
        log_prob=0.0,
        value=0.0,
    )


def _task(task_id, kind, quantity, release, pickup, finish, shelf=7):
    return Task(
        task_id=task_id,
        release_time=release,
        pickup_vertex=1,
        delivery_vertex=shelf,
        sku="a",
        quantity=quantity,
        kind=kind,
        assigned_agent=0,
        assignment_time=release,
        pickup_time=pickup,
        finish_time=finish,
    )


def test_the_credit_of_a_pick_is_split_by_the_units_each_choice_placed():
    # Two refills of 10 units went to shelf 7, two put-aways, one choice each in order. One pick
    # of 10 units took 4 from the first lot and 6 from the second.
    choices = [_choice(10), _choice(10)]
    tasks = [
        _task(1, "putaway", 10, 100, 110, 140),  # loaded 30, service 40
        _task(2, "putaway", 10, 100, 120, 160),  # loaded 40, service 60
        _task(3, "pick", 10, 150, 200, 230),  # loaded 30, service 80
    ]
    sources = {3: [(1, 4), (2, 6)]}
    assert credit_choices(choices, tasks, sources, 300, picks=False) == [30, 40]
    assert credit_choices(choices, tasks, sources, 300) == pytest.approx([30 + 12, 40 + 18])
    service = credit_choices(choices, tasks, sources, 300, measure="service")
    assert service == pytest.approx([40 + 32, 60 + 48])


def test_two_draws_of_one_shelf_under_top_up_share_their_put_away():
    choices = [_choice(5), _choice(15)]
    tasks = [_task(1, "putaway", 20, 100, 110, 150)]  # one put-away of 20 units, loaded 40
    assert credit_choices(choices, tasks, {}, 300) == pytest.approx([10, 30])


def test_a_choice_that_matches_no_put_away_raises():
    with pytest.raises(ValueError, match="do not match"):
        credit_choices([_choice(10)], [], {}, 300)
    with pytest.raises(ValueError, match="do not match"):
        credit_choices([_choice(10)], [_task(1, "putaway", 20, 100, 110, 150)], {}, 300)


def test_units_from_the_starting_stock_credit_no_choice(episode):
    env, rule, _ = episode
    with_picks = credit_choices(rule.choices, env.tasks, env.log.pick_sources, env.t)
    alone = credit_choices(rule.choices, env.tasks, env.log.pick_sources, env.t, picks=False)
    assert all(a >= b for a, b in zip(with_picks, alone))
    assert env.log.pick_sources  # every pick that took units says where they came from


@pytest.mark.parametrize("measure", ["loaded", "service"])
def test_both_credit_measures_run_and_the_service_time_holds_the_wait(episode, measure):
    env, rule, _ = episode
    credit = credit_choices(
        rule.choices, env.tasks, env.log.pick_sources, env.t, measure=measure
    )
    assert len(credit) == len(rule.choices)
    loaded = sum(credit_choices(rule.choices, env.tasks, env.log.pick_sources, env.t))
    service = sum(
        credit_choices(rule.choices, env.tasks, env.log.pick_sources, env.t, measure="service")
    )
    assert service >= loaded


def test_task_times(episode):
    env, _, _ = episode
    done = [t for t in env.tasks if t.finish_time is not None and t.pickup_time is not None]
    assert done
    task = done[0]
    assert loaded_time(task, env.t) == task.finish_time - task.pickup_time
    assert service_time_to(task, env.t) == task.finish_time - task.release_time
    summary = loaded_summary(env.tasks, env.t)
    assert summary.total >= summary.mean_pick  # the total is a sum, the mean one task
