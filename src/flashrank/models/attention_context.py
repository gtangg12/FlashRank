"""Attention shared by the drafter and the learned arbitrator."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class DraftContext:
    """Encoded prefix g(c): the most recent positions followed by the anchor token.

    Attributes:
        hidden_states: Encoded positions with shape (num_prefixes, context_length, width).
        mask: True where a position is real, with shape (num_prefixes, context_length); None if
            all are.
    """

    hidden_states: torch.Tensor
    mask: torch.Tensor | None = None


class ContextAttention(nn.Module):
    """Attention from the drafted block to the prefix context and to itself.

    Keys and values are the context followed by the block. Every block position attends to all
    of them except masked context positions, with no causal mask inside the block. Example with
    three earlier positions, the first of them masked, then the anchor (c = earlier position,
    a = anchor, x = block position):

                       keys
                c c c a | x x x
              +---------+-------
            x | 0 1 1 1 | 1 1 1
    queries x | 0 1 1 1 | 1 1 1
            x | 0 1 1 1 | 1 1 1
    """

    def __init__(self, width: int, num_heads: int, context_width: int | None = None):
        super().__init__()
        if width % num_heads:
            raise ValueError(f"width {width} is not divisible by {num_heads} heads")
        context_width = context_width or width
        self.head_width = width // num_heads
        self.query = nn.Linear(width, width, bias=False)
        self.block_key_value = nn.Linear(width, 2 * width, bias=False)
        self.context_key_value = nn.Linear(context_width, 2 * width, bias=False)
        self.query_norm = nn.LayerNorm(self.head_width)
        self.key_norm = nn.LayerNorm(self.head_width)
        self.output = nn.Linear(width, width, bias=False)

    def _split_heads(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states.unflatten(-1, (-1, self.head_width)).transpose(1, 2)

    def forward(self, hidden_states: torch.Tensor, context: DraftContext) -> torch.Tensor:
        """Updates the hidden states of the drafted block.

        Args:
            hidden_states: Block hidden states with shape (B, block_length, width), where B is
                a multiple of the number of prefixes and candidates of one prefix are adjacent.
                Context keys and values are computed once per prefix.
            context: Encoded prefixes.

        Returns:
            Attention output with shape (B, block_length, width).
        """
        num_candidates = hidden_states.shape[0] // context.hidden_states.shape[0]
        block_key, block_value = self.block_key_value(hidden_states).chunk(2, dim=-1)
        context_key, context_value = self.context_key_value(context.hidden_states).chunk(2, dim=-1)
        if num_candidates > 1:
            context_key = context_key.repeat_interleave(num_candidates, dim=0)
            context_value = context_value.repeat_interleave(num_candidates, dim=0)
        query = self.query_norm(self._split_heads(self.query(hidden_states)))
        key = self.key_norm(self._split_heads(torch.cat([context_key, block_key], dim=1)))
        value = self._split_heads(torch.cat([context_value, block_value], dim=1))

        mask = None
        if context.mask is not None:
            mask = F.pad(context.mask, (0, hidden_states.shape[1]), value=True)
            mask = mask.repeat_interleave(num_candidates, dim=0)[:, None, None, :]
        attended = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
        return self.output(attended.transpose(1, 2).flatten(2))
