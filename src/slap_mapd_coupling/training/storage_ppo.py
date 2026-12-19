"""PPO for the learned put-away rule of the storage pilot (storage/learned.py). Not in the thesis.

Token Passing routes, so no router learns, and the storage policy is the only learner. It acts
on the slow clock, a varying number of times per arrival, and its reward is known only when the
units it placed are picked, often after its last choice of the episode. So it does not go
through RLlib, whose env steps would have to carry rewards back to their choice. A short PPO
loop over whole episodes does it instead, and needs no Ray:

1. A pool of processes plays `episodes_per_iteration` episodes with the current weights, each
   on a training seed, drawing every shelf from the policy.
2. When an episode ends, each choice's reward is minus the loaded time it is credited with
   (storage/learned.py::credit_choices), over the mean trip distance of the warehouse, so the
   reward is about one choice's trip in size on a warehouse of any size.
3. Advantages are GAE over the choices of an episode in the order they were made, the last
   followed by nothing, and normalised over the batch. A choice's credit already holds what it
   caused, so gamma 0 scores each choice by its own credit alone. A larger gamma also adds the
   rewards of the choices after it, which the first run (gamma 0.99) showed to be mostly noise.
4. The clipped PPO loss, a value loss and an entropy bonus, over minibatches, for a few epochs.

The scenario seeds cycle through the training seeds of the spec's seed split, and the draws are
seeded by the episode's count, so a scenario met twice is played with fresh draws.

StoragePPOConfig's defaults are the second run's (2026-10-22), not tuned. The first run used
the routers' values (gamma 0.99, entropy 0.02, 8 episodes per iteration). Its policy learned a
little, then went back to uniform, the entropy bonus outweighing advantages that were mostly
the noise of later choices. So gamma is 0, the entropy weight 0.005, and 16 episodes per
iteration. lr, clip, minibatch, epochs and the value weight stay the routers'.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from typing import Literal

from pydantic import BaseModel, ConfigDict, NonNegativeFloat, PositiveFloat, PositiveInt

from slap_mapd_coupling.core.experiment_config import ExperimentConfig, StorageMode
from slap_mapd_coupling.environment.multi_agent_env import WarehouseMAPDEnv
from slap_mapd_coupling.evaluation.evaluator import run_controller_episode, run_planner_episode
from slap_mapd_coupling.evaluation.metrics import RunMetrics
from slap_mapd_coupling.models.storage_policy import StoragePolicy, StoragePolicyConfig
from slap_mapd_coupling.storage.learned import (
    SKU_FEATURES,
    VERTEX_FEATURES,
    LearnedPutAway,
    LoadedSummary,
    StorageGraph,
    credit_choices,
    loaded_summary,
)
from slap_mapd_coupling.training.config import split_seeds
from slap_mapd_coupling.training.evaluate_run import load_run_spec
from slap_mapd_coupling.training.policy import ModulePolicy
from slap_mapd_coupling.training.trainer import load_module
from slap_mapd_coupling.training.spec import (
    Study,
    TrainingSpec,
    build_experiment_config,
    build_study,
    load_spec,
    override_spec,
)


class StoragePPOConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    lr: PositiveFloat = 3e-4
    clip_param: PositiveFloat = 0.2
    gamma: NonNegativeFloat = 0.0
    gae_lambda: NonNegativeFloat = 0.95
    minibatch_size: PositiveInt = 128
    num_epochs: PositiveInt = 5
    entropy_coeff: NonNegativeFloat = 0.005
    vf_loss_coeff: NonNegativeFloat = 1.0
    episodes_per_iteration: PositiveInt = 16
    # "loaded" credits a choice with the loaded time of its put-away and of the picks of its
    # units (the first pilot's reward). "service" credits the same tasks with their whole
    # service time, release to finish, so a put-away waiting for a taken shelf counts its wait
    # (chosen 2026-10-23, option A in thesis-progress's learned_storage_pilot_plan.md).
    # "putaway" credits the put-away's loaded time alone, the check with a known best answer.
    credit: Literal["loaded", "service", "putaway"] = "loaded"


@dataclass(frozen=True)
class Scenario:
    """The warehouse of one episode seed (training/warehouses.py), with the storage graph of
    the learned rule on it. Every seed plays its own warehouse, as in the thesis."""

    seed: int
    graph: Any
    skus: Any
    counts: Any
    capacities: Any
    zones: Any
    storage_graph: StorageGraph


@dataclass(frozen=True)
class PilotSetup:
    """What every episode of the pilot on one spec shares. With `router`, the checkpoint of a
    trained controller, the episodes are played by that controller, frozen, and not by Token
    Passing. Then `spec` is the spec of the controller's run."""

    spec: TrainingSpec
    study: Study
    router: Path | None = None
    scenarios: dict = field(default_factory=dict, compare=False, repr=False)

    def scenario(self, seed: int) -> Scenario:
        """The scenario of `seed`, built once per process."""
        if seed not in self.scenarios:
            study = self.study
            if study.pool is not None:
                built = study.pool.warehouse(seed)
                instance, skus, counts = built.instance, built.skus, built.counts
                capacities, zones = built.capacities, built.zones
            else:
                instance, skus, counts = study.instance, study.skus, study.counts
                capacities, zones = study.capacities, study.arm.zones
            graph = instance.graph
            role = "receiving" if self.spec.arrival.receiving == "receiving" else "delivery"
            receiving = sorted(v for v, vertex in graph.vertices.items() if getattr(vertex.role, role))
            self.scenarios[seed] = Scenario(
                seed, graph, skus, counts, capacities, zones, StorageGraph(graph, receiving)
            )
        return self.scenarios[seed]


@lru_cache(maxsize=4)
def pilot_setup(
    spec_path: str, router: str | None = None, horizon: int | None = None
) -> PilotSetup:
    """The setup of the spec at `spec_path`, built once per process. `router` is the folder of a
    checkpoint of a trained controller, such as .../PPO_x/checkpoint_000027, whose own spec
    is then the spec. `horizon` plays episodes of that many steps instead of the spec's, which
    for a long-run controller (16 000 steps) keeps an episode short enough to train on."""
    if router is None:
        spec, checkpoint = load_spec(Path(spec_path)), None
    else:
        checkpoint = Path(router)
        spec = load_run_spec(checkpoint.parents[2])
    if spec.arrival is None or spec.arrival.putaway != "robots":
        raise ValueError("the learned rule needs the arrival model with robots carrying put-away.")
    if horizon is not None:
        spec = override_spec(spec, horizon=horizon)
    return PilotSetup(spec, build_study(spec), checkpoint)


def planner_config(spec: TrainingSpec, seed: int, mode: StorageMode) -> ExperimentConfig:
    """The spec's configuration under `mode`, routed by Token Passing."""
    config = build_experiment_config(spec, seed, mode)
    return ExperimentConfig.model_validate(
        {**config.model_dump(), "controller": None, "planner": "token_passing"}
    )


def build_policy(setup: PilotSetup, config: StoragePolicyConfig) -> StoragePolicy:
    """A policy bound to the warehouse of the first training seed. `play` binds it to the
    warehouse of each episode, which changes no weight."""
    sg = setup.scenario(split_seeds(setup.study.seed_split).train[0]).storage_graph
    return StoragePolicy(
        config, len(VERTEX_FEATURES), len(SKU_FEATURES), sg.edge_index, sg.storage_index
    )


_ROUTERS: dict[str, ModulePolicy] = {}


def _router_policy(checkpoint: Path) -> ModulePolicy:
    """The frozen controller of a checkpoint, loaded once per process."""
    key = str(checkpoint)
    if key not in _ROUTERS:
        # SLAP_ROUTER_DEVICE=cuda runs the controller's forward pass on the GPU. The episode it
        # plays is the same, to the last task and the last return (2026-12-19). It is not
        # faster everywhere: on the 8-core PC, four workers at one torch thread each took 23 to
        # 28 s an iteration of 4 episodes of 2 000 steps on the CPU and 34 to 37 s sharing the
        # GPU. A single process on 8 torch threads is slower still (46 s for 1 000 steps).
        device = os.environ.get("SLAP_ROUTER_DEVICE") or None
        _ROUTERS[key] = ModulePolicy(load_module(checkpoint), device)
    return _ROUTERS[key]


def play(
    setup: PilotSetup,
    seed: int,
    mode: StorageMode,
    *,
    policy: StoragePolicy | None = None,
    random_rule: bool = False,
    draw_seed: int | None = None,
    greedy: bool = False,
) -> tuple[WarehouseMAPDEnv, RunMetrics, LearnedPutAway | None]:
    """One episode on the warehouse of scenario `seed`, routed by Token Passing or, when the
    setup has a router, by that controller, frozen. Under "learned" the rule draws from
    `policy`, or uniformly with `random_rule`, seeded by `draw_seed` (the scenario seed if
    None). The other modes run their registered rule."""
    scenario = setup.scenario(seed)
    rule = None
    if mode == "learned":
        if (policy is None) != random_rule:
            raise ValueError("'learned' needs exactly one of a policy and random_rule.")
        if policy is not None:
            policy.bind(scenario.storage_graph.edge_index, scenario.storage_graph.storage_index)
        config = build_experiment_config(setup.spec, seed, mode)
        rule = LearnedPutAway(scenario.storage_graph, policy, config.storage_epoch_length or 0)
        rule.greedy = greedy
        rule.start_episode(seed if draw_seed is None else draw_seed)
    if setup.router is None:
        config = planner_config(setup.spec, seed, mode)
        env, metrics = run_planner_episode(
            scenario.graph,
            scenario.skus,
            scenario.counts,
            scenario.capacities,
            config,
            putaway_rule=rule,
        )
    else:
        config = build_experiment_config(setup.spec, seed, mode)
        study = setup.study
        env, metrics = run_controller_episode(
            scenario.graph,
            scenario.skus,
            scenario.counts,
            scenario.capacities,
            config,
            policy=_router_policy(setup.router),
            encoding_config=study.arm.encoding,
            pooling=study.arm.pooling,
            zones=scenario.zones,
            pool=study.pool,
            putaway_rule=rule,
        )
    return env, metrics, rule


@dataclass
class EpisodeBatch:
    """The choices of one training episode, ready for the update."""

    node_features: np.ndarray  # [n, N, F]
    sku_features: np.ndarray  # [n, len(SKU_FEATURES)]
    masks: np.ndarray  # [n, S]
    edge_index: np.ndarray  # [E, 2], the graph of the warehouse the episode played
    storage_index: np.ndarray  # [S]
    actions: np.ndarray  # [n]
    log_probs: np.ndarray  # [n]
    values: np.ndarray  # [n]
    rewards: np.ndarray  # [n]
    mean_service_time: float | None  # the result, eq:meanservice
    mean_putaway_service_time: float | None  # its reported cost
    keeps_up: bool | None  # the keep-up check, picks and put-aways separately ([A59])
    loaded: LoadedSummary  # the credit's own measure, not a thesis measure


def training_episode(job: tuple) -> EpisodeBatch:
    """A pool job: (spec path, policy config, state dict, scenario seed, draw seed, credit) and
    optionally the folder of the router's checkpoint."""
    spec_path, policy_config, state_dict, seed, draw_seed, credit_mode, *rest = job
    router = rest[0] if rest else None
    horizon = rest[1] if len(rest) > 1 else None
    torch.set_num_threads(1)
    setup = pilot_setup(spec_path, router, horizon)
    policy = build_policy(setup, StoragePolicyConfig(**policy_config))
    policy.load_state_dict(state_dict)
    policy.eval()
    env, metrics, rule = play(setup, seed, "learned", policy=policy, draw_seed=draw_seed)
    assert rule is not None
    horizon = env.config.horizon
    credit = credit_choices(
        rule.choices,
        env.tasks,
        env.log.pick_sources,
        horizon,
        picks=credit_mode != "putaway",
        measure="service" if credit_mode == "service" else "loaded",
    )
    scenario = setup.scenario(seed)
    scale = scenario.storage_graph.mean_trip
    choices = rule.choices
    return EpisodeBatch(
        node_features=np.stack([c.node_features for c in choices]),
        sku_features=np.stack([c.sku_features for c in choices]),
        masks=np.stack([c.mask for c in choices]),
        edge_index=scenario.storage_graph.edge_index.numpy(),
        storage_index=scenario.storage_graph.storage_index.numpy(),
        actions=np.array([c.action for c in choices]),
        log_probs=np.array([c.log_prob for c in choices], dtype=np.float32),
        values=np.array([c.value for c in choices], dtype=np.float32),
        rewards=-np.array(credit, dtype=np.float32) / scale,
        mean_service_time=metrics.mean_service_time,
        mean_putaway_service_time=metrics.mean_putaway_service_time,
        keeps_up=metrics.keeps_up,
        loaded=loaded_summary(env.tasks, horizon),
    )


def gae(
    rewards: np.ndarray, values: np.ndarray, gamma: float, lam: float
) -> tuple[np.ndarray, np.ndarray]:
    """Advantages and returns over one episode's choices in order, the last followed by
    nothing."""
    advantages = np.zeros_like(rewards)
    running = 0.0
    for n in reversed(range(len(rewards))):
        next_value = values[n + 1] if n + 1 < len(rewards) else 0.0
        delta = rewards[n] + gamma * next_value - values[n]
        running = delta + gamma * lam * running
        advantages[n] = running
    return advantages, advantages + values


def ppo_update(
    policy: StoragePolicy,
    optimizer: torch.optim.Optimizer,
    episodes: Sequence[EpisodeBatch],
    config: StoragePPOConfig,
    generator: torch.Generator,
) -> dict[str, float]:
    """The clipped PPO update over the choices of `episodes`. Returns the mean losses."""
    advantages, returns = zip(
        *(gae(e.rewards, e.values, config.gamma, config.gae_lambda) for e in episodes)
    )
    adv = torch.from_numpy(np.concatenate(advantages))
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    ret = torch.from_numpy(np.concatenate(returns))
    nodes = torch.from_numpy(np.concatenate([e.node_features for e in episodes]))
    skus = torch.from_numpy(np.concatenate([e.sku_features for e in episodes]))
    masks = torch.from_numpy(np.concatenate([e.masks for e in episodes]))
    # Each choice carries the graph of the warehouse it was made on, since the episodes of a
    # batch play different seeds.
    # The warehouses have the same vertices and shelves but not the same number of edges, so the
    # edges are padded to the longest and masked.
    longest = max(len(e.edge_index) for e in episodes)
    padded = [
        np.pad(e.edge_index, ((0, longest - len(e.edge_index)), (0, 0))) for e in episodes
    ]
    real = [np.arange(longest) < len(e.edge_index) for e in episodes]
    edges = torch.from_numpy(
        np.concatenate([np.repeat(p[None], len(e.actions), axis=0) for p, e in zip(padded, episodes)])
    )
    edge_masks = torch.from_numpy(
        np.concatenate(
            [np.repeat(r[None], len(e.actions), axis=0) for r, e in zip(real, episodes)]
        )
    ).float()
    shelves = torch.from_numpy(
        np.concatenate([np.repeat(e.storage_index[None], len(e.actions), axis=0) for e in episodes])
    )
    actions = torch.from_numpy(np.concatenate([e.actions for e in episodes]))
    old_log_probs = torch.from_numpy(np.concatenate([e.log_probs for e in episodes]))

    policy.train()
    sums = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "clip_fraction": 0.0}
    steps = 0
    for _ in range(config.num_epochs):
        order = torch.randperm(len(actions), generator=generator)
        for start in range(0, len(order), config.minibatch_size):
            idx = order[start : start + config.minibatch_size]
            logits, value = policy(
                nodes[idx], skus[idx], masks[idx], edges[idx], shelves[idx], edge_masks[idx]
            )
            log_probs = torch.log_softmax(logits, dim=-1)
            chosen = log_probs.gather(1, actions[idx].unsqueeze(1)).squeeze(1)
            probs = log_probs.exp()
            # Masked shelves have probability 0, so leave them out of the entropy.
            entropy = -(probs * log_probs.masked_fill(~masks[idx], 0.0)).sum(-1).mean()
            ratio = (chosen - old_log_probs[idx]).exp()
            clipped = ratio.clamp(1 - config.clip_param, 1 + config.clip_param)
            policy_loss = -torch.min(ratio * adv[idx], clipped * adv[idx]).mean()
            value_loss = ((value - ret[idx]) ** 2).mean()
            loss = policy_loss + config.vf_loss_coeff * value_loss - config.entropy_coeff * entropy
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            sums["policy_loss"] += policy_loss.item()
            sums["value_loss"] += value_loss.item()
            sums["entropy"] += entropy.item()
            sums["clip_fraction"] += ((ratio - 1).abs() > config.clip_param).float().mean().item()
            steps += 1
    policy.eval()
    return {name: total / steps for name, total in sums.items()}


def save_checkpoint(
    path: Path,
    policy: StoragePolicy,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    episodes_played: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "policy_config": policy.config.model_dump(),
            "state_dict": policy.state_dict(),
            "optimizer": optimizer.state_dict(),
            "iteration": iteration,
            "episodes_played": episodes_played,
        },
        path,
    )


def load_policy(setup: PilotSetup, path: Path) -> StoragePolicy:
    checkpoint = torch.load(path, weights_only=False)
    policy = build_policy(setup, StoragePolicyConfig(**checkpoint["policy_config"]))
    policy.load_state_dict(checkpoint["state_dict"])
    policy.eval()
    return policy


def train(
    spec_path: Path,
    out: Path,
    iterations: int,
    *,
    ppo_config: StoragePPOConfig | None = None,
    policy_config: StoragePolicyConfig | None = None,
    num_workers: int = 1,
    checkpoint_every: int = 25,
    resume: Path | None = None,
    max_hours: float | None = None,
    update_threads: int = 2,
    router: Path | None = None,
    horizon: int | None = None,
) -> Path:
    """Trains the storage policy for `iterations` iterations and returns the last checkpoint.
    Writes `settings.json`, one line per iteration to `progress.jsonl`, and checkpoints under
    `checkpoints/`. With `resume` it continues from that checkpoint. With `max_hours` it stops
    after the first iteration that ends past that wall-clock time, and saves a checkpoint.
    The update runs on `update_threads` torch threads. Torch's default, one per core, made the
    update ten times slower beside the episode processes (2026-10-22, 8 cores)."""
    torch.set_num_threads(update_threads)
    ppo_config = ppo_config or StoragePPOConfig()
    policy_config = policy_config or StoragePolicyConfig()
    router_arg = None if router is None else str(router)
    setup = pilot_setup(str(spec_path), router_arg, horizon)
    seed_split = setup.study.seed_split
    train_seeds = split_seeds(seed_split).train
    torch.manual_seed(seed_split.training_seed)
    policy = build_policy(setup, policy_config)
    optimizer = torch.optim.Adam(policy.parameters(), lr=ppo_config.lr)
    first_iteration, episodes_played = 1, 0
    if resume is not None:
        checkpoint = torch.load(resume, weights_only=False)
        policy = build_policy(setup, StoragePolicyConfig(**checkpoint["policy_config"]))
        policy.load_state_dict(checkpoint["state_dict"])
        optimizer = torch.optim.Adam(policy.parameters(), lr=ppo_config.lr)
        optimizer.load_state_dict(checkpoint["optimizer"])
        first_iteration = checkpoint["iteration"] + 1
        episodes_played = checkpoint["episodes_played"]
    generator = torch.Generator().manual_seed(seed_split.training_seed + first_iteration)

    out.mkdir(parents=True, exist_ok=True)
    (out / "settings.json").write_text(
        json.dumps(
            {
                "spec": str(spec_path),
                "ppo": ppo_config.model_dump(),
                "policy": policy.config.model_dump(),
                "vertex_features": VERTEX_FEATURES,
                "sku_features": SKU_FEATURES,
                "router": router_arg,
                "horizon": setup.spec.horizon,
                "reward_scale_mean_trip_first_seed": setup.scenario(train_seeds[0]).storage_graph.mean_trip,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    last = out / "checkpoints" / "latest.pt"
    deadline = None if max_hours is None else time.monotonic() + max_hours * 3600
    context = multiprocessing.get_context("spawn")
    with context.Pool(num_workers) as pool:
        for iteration in range(first_iteration, iterations + 1):
            start = time.perf_counter()
            state = {k: v.detach().clone() for k, v in policy.state_dict().items()}
            jobs = []
            for _ in range(ppo_config.episodes_per_iteration):
                seed = train_seeds[episodes_played % len(train_seeds)]
                jobs.append(
                    (
                        str(spec_path),
                        policy.config.model_dump(),
                        state,
                        seed,
                        episodes_played,
                        ppo_config.credit,
                        router_arg,
                        horizon,
                    )
                )
                episodes_played += 1
            episodes = pool.map(training_episode, jobs)
            played = time.perf_counter()
            losses = ppo_update(policy, optimizer, episodes, ppo_config, generator)
            services = [e.mean_service_time for e in episodes if e.mean_service_time is not None]
            putaway_services = [
                e.mean_putaway_service_time
                for e in episodes
                if e.mean_putaway_service_time is not None
            ]
            checked = [e.keeps_up for e in episodes if e.keeps_up is not None]
            row = {
                "iteration": iteration,
                "episodes_played": episodes_played,
                "choices": int(sum(len(e.actions) for e in episodes)),
                "mean_return": float(np.mean([e.rewards.sum() for e in episodes])),
                "mean_loaded_total": float(np.mean([e.loaded.total for e in episodes])),
                "mean_loaded_pick": float(
                    np.mean(
                        [e.loaded.mean_pick for e in episodes if e.loaded.mean_pick is not None]
                    )
                ),
                # The thesis measures of the training episodes, read like any run: the share
                # that keeps up, then the result and its cost (notes/measures_catalogue.md).
                "keep_up_share": float(np.mean(checked)) if checked else None,
                "mean_service_time": float(np.mean(services)) if services else None,
                "mean_putaway_service_time": (
                    float(np.mean(putaway_services)) if putaway_services else None
                ),
                "seconds": round(time.perf_counter() - start, 2),
                "play_seconds": round(played - start, 2),
                **losses,
            }
            with (out / "progress.jsonl").open("a", encoding="utf-8") as sink:
                sink.write(json.dumps(row) + "\n")
            print(
                f"iteration {iteration}: return {row['mean_return']:.2f}, "
                f"keep up {row['keep_up_share']}, pick service {row['mean_service_time']}, "
                f"entropy {row['entropy']:.3f}, "
                f"{row['seconds']} s ({row['play_seconds']} s playing)",
                flush=True,
            )
            out_of_time = deadline is not None and time.monotonic() > deadline
            if iteration % checkpoint_every == 0 or iteration == iterations or out_of_time:
                save_checkpoint(
                    out / "checkpoints" / f"iter_{iteration:05d}.pt",
                    policy,
                    optimizer,
                    iteration,
                    episodes_played,
                )
                save_checkpoint(last, policy, optimizer, iteration, episodes_played)
            if out_of_time:
                print(f"stopped after iteration {iteration}: past {max_hours} hours", flush=True)
                break
    return last


# The rules the pilot compares, in the order they are reported. "random" draws uniformly among
# the shelves with room, the floor a learned rule must clear.
EVALUATION_RULES = ("fixed", "demand", "congestion", "random", "learned")


def evaluation_job(job: tuple) -> dict[str, Any]:
    """A pool job: (spec path, rule, scenario seed, checkpoint path) and optionally the folder of
    the router's checkpoint. One RunMetrics row of the rule on the seed, with the rule's name
    under "rule" and its loaded time added."""
    spec_path, rule, seed, checkpoint, *rest = job
    torch.set_num_threads(1)
    setup = pilot_setup(
        spec_path, rest[0] if rest else None, rest[1] if len(rest) > 1 else None
    )
    if rule == "learned":
        if checkpoint is None:
            raise ValueError("the learned rule needs a checkpoint.")
        env, metrics, _ = play(setup, seed, "learned", policy=load_policy(setup, Path(checkpoint)))
    elif rule == "random":
        env, metrics, _ = play(setup, seed, "learned", random_rule=True)
    else:
        env, metrics, _ = play(setup, seed, rule)  # type: ignore[arg-type]
    loaded = loaded_summary(env.tasks, env.config.horizon)
    return {
        "rule": rule,
        **metrics.model_dump(mode="json"),
        "mean_loaded_pick": loaded.mean_pick,
        "mean_loaded_putaway": loaded.mean_putaway,
        "loaded_total": loaded.total,
    }
