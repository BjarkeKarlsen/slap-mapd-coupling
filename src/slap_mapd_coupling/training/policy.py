"""The policy function of a learned arm (sec:method:rl, sec:method:model).

`ModulePolicy` turns the observations the RLlib adapter returns into one
slot per robot with a trained or untrained RLModule. Evaluation of a learned
arm runs through the same adapter that trained it (evaluation/evaluator.py),
so the policy sees exactly the observations it saw in training. The policy
does not know how the module was loaded.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
import torch
from ray.rllib.core.columns import Columns
from ray.rllib.core.rl_module.rl_module import RLModule

# sec:impl:instances: every independent random stream is seeded separately,
# offset by a fixed constant from the episode seed, as the order generator and
# the priority order are. This is the action-sampling stream's offset.
_ACTION_SAMPLING_SEED_OFFSET = 2_000_000_011


class ModulePolicy:
    """pi_theta as a function from the adapter's observations to slots.

    One module call per turn, for the robots that choose in that turn. The
    decentralised arm has one turn, so all robots go through together, which a
    message needs because it is the sender's embedding in the same timestep (the
    message of sec:method:model). The centralised and section arms call once per
    turn, and each robot's row holds its own window and the earlier choices.

    A slot is sampled from the action mask's categorical distribution over the
    legal slots only, the softmax of the raw logits with illegal slots zeroed
    and the result renormalised. An illegal slot can never be drawn, even in
    principle. Whether evaluation samples or takes the most likely slot is
    still open, so this keeps sampling, which is what PPO trains.

    Each robot's draw comes from its own stream, seeded with
    (episode_seed + offset, t, agent_id), so a replay under a fixed seed is
    bit for bit, however often or in what order the policy is called. The
    episode seed comes from `reset`, which must be called before the first
    call of an episode. Otherwise `__call__` raises.

    With `record_runtime` given to `reset`, every call (one per turn) records its time, the
    batch building, the forward pass and the sampling, through that function,
    which is the routing runtime of the episode log.
    """

    def __init__(self, module: RLModule, device: Optional[str] = None) -> None:
        """`device`, such as "cuda", runs the forward pass there. None keeps the module where it
        is, the CPU for a module loaded from a checkpoint."""
        self._device = device
        self._module = module if device is None else module.to(device)
        # Evaluation mode once, here. RLlib's forward_inference sets it on every call and puts
        # the old mode back after, which walks every layer of the network twice a call (about
        # 5 % of a centralised step on the CPU). This policy only ever infers, so __call__ runs
        # the same _forward_inference directly.
        self._module.eval()  # type: ignore[union-attr]  # a TorchRLModule at run time
        self._episode_seed: Optional[int] = None
        self._record_runtime: Optional[Callable[[float], None]] = None
        # A module with a memory keeps the state of each robot from turn to turn, cleared at
        # every reset. A robot that has not chosen yet starts from the module's initial state.
        self._stateful = bool(self._module.is_stateful())
        self._state: dict[str, dict[str, torch.Tensor]] = {}

    def reset(
        self, episode_seed: int, record_runtime: Optional[Callable[[float], None]] = None
    ) -> None:
        """Primes the sampling stream for a new episode and sets where the
        call times go. None stops recording."""
        self._episode_seed = episode_seed
        self._record_runtime = record_runtime
        self._state = {}

    def __call__(self, observations: Mapping[str, Mapping[str, Any]], t: int) -> dict[str, int]:
        """One legal slot for every robot in `observations`, keyed like it. The
        observations are what the adapter returns for one turn, any subset of the robots."""
        if self._episode_seed is None:
            raise RuntimeError("ModulePolicy was called before reset(episode_seed).")
        start = time.perf_counter()
        agent_ids = list(observations)
        if not agent_ids:
            return {}
        # A fresh batch per call, since forward_inference can change it in place.
        batch = _batch([observations[a] for a in agent_ids], self._device)
        if self._stateful:
            batch = self._with_state(batch, agent_ids)
        with torch.no_grad():
            out = self._module._forward_inference(batch)
        logits = out[Columns.ACTION_DIST_INPUTS].detach().cpu().numpy()
        if self._stateful:
            # One step is a sequence of one: drop the time axis, and keep the state out.
            logits = logits[:, 0]
            for row, agent_id in enumerate(agent_ids):
                self._state[agent_id] = {
                    key: value[row].detach() for key, value in out[Columns.STATE_OUT].items()
                }

        slots: dict[str, int] = {}
        for row, agent_id in enumerate(agent_ids):
            rng = np.random.default_rng(
                (self._episode_seed + _ACTION_SAMPLING_SEED_OFFSET, t, int(agent_id))
            )
            slots[agent_id] = _sample_legal_slot(
                logits[row], np.asarray(observations[agent_id]["action_mask"]), rng
            )
        if self._record_runtime is not None:
            self._record_runtime(time.perf_counter() - start)
        return slots

    def _with_state(self, batch: dict, agent_ids: Sequence[str]) -> dict:
        """`batch` with a time axis of one step and the state each robot ended its last turn
        with, or the initial state for a robot that has not chosen yet."""
        initial = self._module.get_initial_state()
        states = [self._state.get(agent_id, initial) for agent_id in agent_ids]
        stacked = {
            key: torch.stack([state[key] for state in states]).to(self._device or "cpu")
            for key in initial
        }
        return {Columns.OBS: _with_time_axis(batch[Columns.OBS]), Columns.STATE_IN: stacked}


def _with_time_axis(value: Any) -> Any:
    """A batch of one step as RLlib gives it to a stateful module, [B, 1, ...]."""
    if isinstance(value, dict):
        return {key: _with_time_axis(item) for key, item in value.items()}
    return value.unsqueeze(1)


def _batch(rows: Sequence[Mapping[str, Any]], device: Optional[str] = None) -> dict:
    """One batch with a row per robot, in the order given, on `device` (None: the CPU). Each
    row is the {"action_mask", "observations"} dict the adapter returns."""

    def stack(key: str, nested: bool) -> torch.Tensor:
        source = [row["observations"][key] if nested else row[key] for row in rows]
        return torch.as_tensor(np.stack(source), device=device)

    return {
        Columns.OBS: {
            "action_mask": stack("action_mask", nested=False),
            "observations": {key: stack(key, nested=True) for key in rows[0]["observations"]},
        }
    }


def _sample_legal_slot(
    logits: np.ndarray, action_mask: np.ndarray, rng: np.random.Generator
) -> int:
    """A categorical sample over the legal slots. The softmax of the raw
    logits has illegal slots zeroed and is renormalised, so legality holds down
    to floating point and does not rely on the masked logits alone."""
    shifted = logits - logits.max()
    probabilities = np.exp(shifted) * action_mask
    total = probabilities.sum()
    if total <= 0.0:
        raise RuntimeError(
            "No legal action has positive probability. The action mask always leaves slot 0 "
            "(wait) legal, so this is a bug."
        )
    probabilities = probabilities / total
    return int(rng.choice(len(probabilities), p=probabilities))
