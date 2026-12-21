"""Unit tests for the memory of the learned policy (models/memory.py and its use in
models/rl_module.py)."""

import numpy as np
import pytest
import torch
from ray.rllib.core.columns import Columns
from ray.rllib.core.models.base import ACTOR, CRITIC, ENCODER_OUT
from ray.rllib.core.rl_module.rl_module import RLModuleSpec

from slap_mapd_coupling.core.agents import AgentState, FleetState
from slap_mapd_coupling.core.experiment_config import ExperimentConfig
from slap_mapd_coupling.core.graph import Edge, Vertex, WarehouseGraph
from slap_mapd_coupling.environment.action_masking import masked_observation_space
from slap_mapd_coupling.environment.spaces import action_space, max_out_degree
from slap_mapd_coupling.models.local_subgraph_encoding import (
    LocalSubgraphEncodingConfig,
    encode_all_observations,
    encoded_observation_space,
)
from slap_mapd_coupling.models.memory import RecurrentMemory
from slap_mapd_coupling.models.rl_module import GNNActionMaskingRLModule, _fill_padding

SIZE = 6
STEPS = 5


def _line_graph(n: int) -> WarehouseGraph:
    vertices = {i: Vertex(id=i) for i in range(n)}
    edges = tuple(
        Edge(source=a, target=b, cost=1.0)
        for i in range(n - 1)
        for a, b in ((i, i + 1), (i + 1, i))
    )
    return WarehouseGraph(vertices=vertices, edges=edges, wait_cost=0.0)


def _config(communication: bool = False) -> ExperimentConfig:
    return ExperimentConfig(
        storage_mode="fixed",
        controller="decentralised",
        congestion_sensitive=False,
        communication=communication,
        num_agents=2,
        arrival_rate=1.0,
        seed=0,
        horizon=10,
        wait_cost=0.0,
        observation_depth=3,
        discount=0.99,
        deliver_reward=1.0,
        override_penalty=0.5,
        move_cost=0.0,
        congestion_reward_weight=0.1,
    )


def _module(memory: bool, communication: bool = False):
    graph = _line_graph(6)
    enc_config = LocalSubgraphEncodingConfig(max_local_nodes=8, max_messages=2)
    d_max = max_out_degree(graph)
    base_space = encoded_observation_space(enc_config, d_max, communication, pooling="none")
    model_config = {
        "gnn_encoder_config": {
            "num_rounds": 2,
            "hidden_width": 8,
            "communication": communication,
            "pooling": "none",
        },
        "policy_value_head_config": {"hidden_width": 8},
    }
    if memory:
        model_config["memory"] = {"size": SIZE}
        model_config["max_seq_len"] = STEPS
    spec = RLModuleSpec(
        module_class=GNNActionMaskingRLModule,
        observation_space=masked_observation_space(base_space, d_max + 1),
        action_space=action_space(graph),
        model_config=model_config,
    )
    return spec.build(), graph, enc_config, d_max


def _stack(rows):
    if isinstance(rows[0], dict):
        return {key: _stack([row[key] for row in rows]) for key in rows[0]}
    return torch.as_tensor(np.stack(rows))


def _sequences(graph, enc_config, d_max):
    """Two robots walking along the line for STEPS steps, observations [B=2, T, ...]."""
    config = _config()
    per_step = []
    for t in range(STEPS):
        fleet = FleetState(
            agents={
                1: AgentState(agent_id=1, location=min(t, 5)),
                2: AgentState(agent_id=2, location=max(5 - t, 0)),
            }
        )
        encoded = encode_all_observations(graph, fleet, [], t, config, enc_config, d_max)
        per_step.append([encoded[1].as_rllib_dict(), encoded[2].as_rllib_dict()])
    rows = [_stack([per_step[t][agent] for t in range(STEPS)]) for agent in range(2)]
    return _stack(rows)


def _fresh(obs):
    """A copy the masking wrapper may pop keys from, since it empties the dict it is given."""
    return {key: (dict(value) if isinstance(value, dict) else value) for key, value in obs.items()}


def _zero_state(module, batch_size):
    return {k: torch.zeros(batch_size, SIZE) for k in module.get_initial_state()}


def test_a_module_without_memory_is_not_stateful():
    module, *_ = _module(memory=False)
    assert module.get_initial_state() == {}
    assert not module.is_stateful()


def test_a_module_with_memory_is_stateful_and_starts_from_zeros():
    module, *_ = _module(memory=True)
    assert module.is_stateful()
    state = module.get_initial_state()
    assert set(state) == {"h", "c"}
    assert all(value.shape == (SIZE,) and not value.any() for value in state.values())


def test_the_memory_is_refused_with_messages_until_they_are_taken_over():
    with pytest.raises(NotImplementedError):
        _module(memory=True, communication=True)


def test_a_whole_sequence_gives_the_same_logits_as_one_step_at_a_time():
    module, graph, enc_config, d_max = _module(memory=True)
    obs = _sequences(graph, enc_config, d_max)
    with torch.no_grad():
        whole = module.forward_inference(
            {Columns.OBS: _fresh(obs), Columns.STATE_IN: _zero_state(module, 2)}
        )[Columns.ACTION_DIST_INPUTS]
        state = _zero_state(module, 2)
        steps = []
        for t in range(STEPS):
            one = {k: v[:, t : t + 1] for k, v in _slice_obs(obs)}
            out = module.forward_inference({Columns.OBS: _rebuild(one, obs), Columns.STATE_IN: state})
            steps.append(out[Columns.ACTION_DIST_INPUTS])
            state = out[Columns.STATE_OUT]
    stepwise = torch.cat(steps, dim=1)
    assert whole.shape == stepwise.shape == (2, STEPS, d_max + 1)
    legal = whole > -1e30
    assert torch.equal(legal, stepwise > -1e30)
    assert torch.allclose(whole[legal], stepwise[legal], atol=1e-5)


def _slice_obs(obs):
    """(path, tensor) pairs of a nested observation, for slicing the time axis."""
    for key, value in obs.items():
        if isinstance(value, dict):
            yield from ((f"{key}/{k}", v) for k, v in _slice_obs(value))
        else:
            yield key, value


def _rebuild(flat, template):
    out = {}
    for path, value in flat.items():
        node = out
        *parents, leaf = path.split("/")
        for name in parents:
            node = node.setdefault(name, {})
        node[leaf] = value
    return out


def test_the_state_carries_what_an_agent_saw_earlier():
    module, graph, enc_config, d_max = _module(memory=True)
    obs = _sequences(graph, enc_config, d_max)
    with torch.no_grad():
        first = module.forward_inference(
            {Columns.OBS: _fresh(obs), Columns.STATE_IN: _zero_state(module, 2)}
        )[Columns.ACTION_DIST_INPUTS]
        other = {k: torch.ones(2, SIZE) for k in ("h", "c")}
        later = module.forward_inference({Columns.OBS: _fresh(obs), Columns.STATE_IN: other})[
            Columns.ACTION_DIST_INPUTS
        ]
    legal = first > -1e30
    assert not torch.allclose(first[legal], later[legal])


def test_padded_steps_take_a_real_row_and_real_steps_stay():
    obs = {"vertex": torch.tensor([7, 8, 0, 0]), "eta": torch.tensor([[1.0], [2.0], [0.0], [0.0]])}
    real = torch.tensor([True, True, False, False])
    filled = _fill_padding(obs, real)
    assert filled["vertex"].tolist() == [7, 8, 7, 7]
    assert filled["eta"][:2].tolist() == [[1.0], [2.0]]
    assert filled["eta"][2:].tolist() == [[1.0], [1.0]]


def test_the_value_is_the_same_in_chunks_for_a_module_with_memory():
    module, graph, enc_config, d_max = _module(memory=True)
    obs = _sequences(graph, enc_config, d_max)
    batch = lambda: {Columns.OBS: _fresh(obs), Columns.STATE_IN: _zero_state(module, 2)}  # noqa: E731
    with torch.no_grad():
        whole = module.compute_values(batch())
        module.model_config["value_chunk_rows"] = STEPS  # one sequence a chunk
        chunked = module.compute_values(batch())
    assert whole.shape == (2, STEPS)
    assert torch.allclose(whole, chunked, atol=1e-6)


def test_a_cell_alone_keeps_its_state_over_a_split_sequence():
    torch.manual_seed(0)
    memory = RecurrentMemory(4, SIZE)
    z = torch.randn(3, 8, 4)
    zero = torch.zeros(3, SIZE)
    whole, h_all, c_all = memory(z, zero, zero)
    head, h, c = memory(z[:, :3], zero, zero)
    tail, h_end, c_end = memory(z[:, 3:], h, c)
    assert torch.allclose(whole, torch.cat([head, tail], dim=1), atol=1e-6)
    assert torch.allclose(h_all, h_end, atol=1e-6)


def _turn(graph, enc_config, d_max, t, positions):
    """What the adapter returns for one turn, a {"action_mask", "observations"} per robot."""
    fleet = FleetState(
        agents={a: AgentState(agent_id=a, location=v) for a, v in positions.items()}
    )
    encoded = encode_all_observations(graph, fleet, [], t, _config(), enc_config, d_max)
    return {str(a): encoded[a].as_rllib_dict() for a in positions}


def test_the_evaluation_policy_keeps_each_robots_state_and_clears_it_at_reset():
    from slap_mapd_coupling.training.policy import ModulePolicy

    module, graph, enc_config, d_max = _module(memory=True)
    policy = ModulePolicy(module)
    policy.reset(episode_seed=3)
    assert policy._stateful

    first = policy(_turn(graph, enc_config, d_max, 0, {1: 0, 2: 5}), 0)
    assert set(first) == {"1", "2"}
    assert set(policy._state) == {"1", "2"}
    kept = {a: {k: v.clone() for k, v in s.items()} for a, s in policy._state.items()}
    assert any(bool(s["h"].any()) for s in kept.values())

    # A turn of one robot changes its state only.
    policy(_turn(graph, enc_config, d_max, 1, {1: 1}), 1)
    assert torch.equal(policy._state["2"]["h"], kept["2"]["h"])
    assert not torch.equal(policy._state["1"]["h"], kept["1"]["h"])

    policy.reset(episode_seed=4)
    assert policy._state == {}


def test_the_evaluation_policy_gives_the_same_slots_as_the_sequence_forward():
    """The slots drawn turn by turn come from the logits of one pass over the whole walk."""
    from slap_mapd_coupling.training.policy import ModulePolicy

    module, graph, enc_config, d_max = _module(memory=True)
    obs = _sequences(graph, enc_config, d_max)
    with torch.no_grad():
        whole = module.forward_inference(
            {Columns.OBS: _fresh(obs), Columns.STATE_IN: _zero_state(module, 2)}
        )[Columns.ACTION_DIST_INPUTS]

    policy = ModulePolicy(module)
    policy.reset(episode_seed=0)
    seen = []
    original = module._forward_inference

    def spy(batch, **kwargs):
        out = original(batch, **kwargs)
        seen.append(out[Columns.ACTION_DIST_INPUTS][:, 0].clone())
        return out

    module._forward_inference = spy
    for t in range(STEPS):
        policy(_turn(graph, enc_config, d_max, t, {1: min(t, 5), 2: max(5 - t, 0)}), t)
    stepwise = torch.stack(seen, dim=1)
    legal = whole > -1e30
    assert torch.allclose(whole[legal], stepwise[legal], atol=1e-5)


def test_a_run_with_memory_trains_and_its_checkpoint_loads_as_stateful(tmp_path):
    from pathlib import Path

    from slap_mapd_coupling.training.spec import (
        build_study,
        build_study_ppo_config,
        load_spec,
        override_spec,
    )
    from slap_mapd_coupling.training.trainer import load_module, train

    config = Path(__file__).resolve().parents[2] / "configs" / "decentralised.yaml"
    spec = override_spec(
        load_spec(config), horizon=130, budget_env_steps=260, checkpoint_every=1, keep_checkpoints=1
    )
    model = spec.model.model_copy(update={"memory_size": 16, "max_seq_len": 32})
    spec = spec.model_copy(update={"model": model})
    run = train(
        build_study_ppo_config(spec, build_study(spec)),
        spec.ppo.training_budget_env_steps,
        "memory",
        settings=spec.checkpoint,
        storage_path=tmp_path / "ray",
        progress_path=tmp_path / "progress.jsonl",
    )
    assert run.env_steps_sampled == 260
    module = load_module(run.checkpoint)
    assert module.is_stateful()
    assert module.model_config["memory"] == {"size": 16}
