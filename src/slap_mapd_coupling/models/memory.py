"""A memory for the learned policy: one recurrent cell after the readout.

PRIMAL (Sartoretti et al. 2019) feeds the features of its window into an LSTM cell, and the
policy, the value and the blocking output read that cell's output. Each agent thus carries a
hidden state from one step to the next and can act on what it saw earlier. The graph policy of
this package has no state, so an agent sees the current window only.

`RecurrentMemory` is the same step on the readout z of the graph encoder. It reads z of
every step of a sequence and returns the cell's output in its place, so the heads read the
output and not z. The window, its embeddings and the messages are untouched. A message is
the sender's embedding at the same step, which never depends on the history, so the memory
belongs to the receiver alone.

The sequence axis is the one RLlib adds for a stateful module: z has shape [B, T, D], the
state is the pair (h, c) of shape [B, H] at the start of each sequence, and a step during
sampling is a sequence of length one. Padding at the end of a sequence cannot change an
earlier output, since the cell only looks back.
"""

from __future__ import annotations

import torch
from torch import nn


class RecurrentMemory(nn.Module):
    """An LSTM over the steps of each sequence, `input_dim` in and `size` out."""

    def __init__(self, input_dim: int, size: int) -> None:
        super().__init__()
        if size < 1:
            raise ValueError(f"the memory size must be positive, got {size}.")
        self.input_dim = input_dim
        self.size = size
        self.cell = nn.LSTM(input_dim, size, batch_first=True)

    def initial_state(self) -> dict[str, torch.Tensor]:
        """The state of an agent that has seen nothing yet, one row's worth."""
        return {"h": torch.zeros(self.size), "c": torch.zeros(self.size)}

    def forward(
        self, z: torch.Tensor, h: torch.Tensor, c: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(output [B, T, size], h [B, size], c [B, size]) for z [B, T, input_dim] and the
        state each sequence starts from. h and c are the state after the last step."""
        output, (h_last, c_last) = self.cell(z, (h.unsqueeze(0).contiguous(), c.unsqueeze(0).contiguous()))
        return output, h_last.squeeze(0), c_last.squeeze(0)
