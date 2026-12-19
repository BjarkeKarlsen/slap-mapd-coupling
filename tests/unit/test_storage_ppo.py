"""The training loop of the learned put-away rule (training/storage_ppo.py), under Token Passing."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from slap_mapd_coupling.storage.learned import credit_choices, loaded_summary, loaded_time
from slap_mapd_coupling.training.spec import override_spec
from slap_mapd_coupling.training.storage_ppo import (
    EpisodeBatch,
    StoragePPOConfig,
    build_policy,
    gae,
    pilot_setup,
    play,
    ppo_update,
    training_episode,
)

ROOT = Path(__file__).resolve().parents[2]
SPEC = str(ROOT / "configs" / "fleet_16" / "decentralised.yaml")
HORIZON = 800
SEED = 200_000


@pytest.fixture(scope="module")
def setup():
    base = pilot_setup(SPEC)
    return replace(base, spec=override_spec(base.spec, horizon=HORIZON))


@pytest.fixture(scope="module")
def policy(setup):
    from slap_mapd_coupling.models.storage_policy import StoragePolicyConfig

    torch.manual_seed(0)
    return build_policy(setup, StoragePolicyConfig())


@pytest.fixture(scope="module")
def random_episode(setup):
    return play(setup, SEED, "learned", random_rule=True)


def test_a_random_episode_gives_every_choice_its_put_away(random_episode):
    env, _, rule = random_episode
    assert rule is not None and rule.choices
    credit = credit_choices(rule.choices, env.tasks, env.log.pick_sources, HORIZON)
    assert len(credit) == len(rule.choices) and any(value > 0 for value in credit)
    assert sum(credit) <= loaded_summary(env.tasks, HORIZON).total + 1e-9


def test_the_put_away_credit_is_the_put_away_leg_alone(random_episode):
    env, _, rule = random_episode
    full = credit_choices(rule.choices, env.tasks, env.log.pick_sources, HORIZON)
    alone = credit_choices(rule.choices, env.tasks, env.log.pick_sources, HORIZON, picks=False)
    putaways = [t for t in env.tasks if t.kind == "putaway"]
    assert sorted(alone) == sorted(float(loaded_time(task, HORIZON)) for task in putaways)
    assert all(a <= f for a, f in zip(alone, full))


def test_the_service_credit_holds_the_wait_so_it_is_never_shorter(random_episode):
    env, _, rule = random_episode
    loaded = credit_choices(rule.choices, env.tasks, env.log.pick_sources, HORIZON)
    service = credit_choices(
        rule.choices, env.tasks, env.log.pick_sources, HORIZON, measure="service"
    )
    assert all(s >= l for s, l in zip(service, loaded))


def test_the_same_seed_and_weights_replay_the_same_episode(setup, policy):
    runs = [play(setup, SEED, "learned", policy=policy) for _ in range(2)]
    (env_a, metrics_a, rule_a), (env_b, metrics_b, rule_b) = runs
    assert [c.action for c in rule_a.choices] == [c.action for c in rule_b.choices]
    assert [c.log_prob for c in rule_a.choices] == [c.log_prob for c in rule_b.choices]
    assert env_a.tasks == env_b.tasks
    timing = {"mean_decision_runtime_seconds"}  # the wall-clock runtime is the one thing that varies
    assert metrics_a.model_dump(exclude=timing) == metrics_b.model_dump(exclude=timing)


def test_gae_on_a_known_sequence():
    rewards = np.array([1.0, 0.0, 2.0], dtype=np.float32)
    values = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    advantages, returns = gae(rewards, values, gamma=1.0, lam=1.0)
    assert advantages == pytest.approx([2.5, 1.5, 1.5])
    assert returns == pytest.approx([3.0, 2.0, 2.0])


def test_one_ppo_update_changes_the_weights_and_stays_finite(setup, policy):
    state = {k: v.clone() for k, v in policy.state_dict().items()}
    batch: EpisodeBatch = training_episode(
        (SPEC, policy.config.model_dump(), state, SEED, 0, "loaded")
    )
    assert len(batch.actions) == len(batch.rewards) > 0
    assert (batch.rewards <= 0).all()
    trained = build_policy(setup, policy.config)
    trained.load_state_dict(state)
    optimizer = torch.optim.Adam(trained.parameters(), lr=1e-3)
    generator = torch.Generator().manual_seed(0)
    losses = ppo_update(trained, optimizer, [batch], StoragePPOConfig(num_epochs=1), generator)
    assert all(np.isfinite(value) for value in losses.values())
    assert any(not torch.equal(a, b) for a, b in zip(state.values(), trained.state_dict().values()))
