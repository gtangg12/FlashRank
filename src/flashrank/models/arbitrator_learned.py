"""Learned prediction of the accepted draft length (Section 3.2)."""

from pathlib import Path

import torch
from torch import nn

from flashrank.decoding.decoder_speculative_verifier import expected_accepted_length
from flashrank.models.arbitrator import Arbitrator, ProposalPool
from flashrank.models.attention_context import ContextAttention, DraftContext


class ArbitratorLayer(nn.Module):
    """Pre-norm transformer layer over the drafted block."""

    def __init__(self, width: int, num_heads: int, context_width: int):
        super().__init__()
        self.attention_norm = nn.LayerNorm(width)
        self.attention = ContextAttention(width, num_heads, context_width)
        self.feedforward = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )

    def forward(self, hidden_states: torch.Tensor, context: DraftContext) -> torch.Tensor:
        hidden_states = hidden_states + self.attention(self.attention_norm(hidden_states), context)
        return hidden_states + self.feedforward(hidden_states)


class LearnedArbitrator(nn.Module, Arbitrator):
    """Scores proposals from their final features and the encoded prefix.

    The network outputs one acceptance probability per block position and combines them as in
    Eq. 11, so the score is an accepted length between 0 and `block_length`.
    """

    def __init__(
        self,
        hidden_size: int,
        context_width: int,
        block_length: int,
        width: int,
        depth: int,
        num_heads: int,
    ):
        super().__init__()
        self.hyperparameters = {
            "hidden_size": hidden_size,
            "context_width": context_width,
            "block_length": block_length,
            "width": width,
            "depth": depth,
            "num_heads": num_heads,
        }
        self.final_features_projection = nn.Linear(hidden_size, width)
        self.block_position_embeddings = nn.Parameter(0.02 * torch.randn(block_length, width))
        self.layers = nn.ModuleList(
            ArbitratorLayer(width, num_heads, context_width) for _ in range(depth)
        )
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))

    def forward(self, context: DraftContext, final_features: torch.Tensor) -> torch.Tensor:
        """Predicts accepted draft lengths.

        Args:
            context: Prefixes encoded by the frozen drafter.
            final_features: Standardized proposal final features with shape
                (num_prefixes, num_candidates, block_length, D).

        Returns:
            Predicted lengths with shape (num_prefixes, num_candidates).
        """
        hidden_states = self.final_features_projection(final_features.flatten(0, 1))
        hidden_states = hidden_states + self.block_position_embeddings
        for layer in self.layers:
            hidden_states = layer(hidden_states, context)
        acceptance = self.output(hidden_states).squeeze(-1).sigmoid()
        return expected_accepted_length(acceptance).unflatten(0, final_features.shape[:2])

    def score(self, pool: ProposalPool) -> torch.Tensor:
        return self(pool.context, pool.final_features)

    def save(self, path: Path, drafter_sha256: str) -> None:
        """Writes weights together with the digest of the drafter they were trained for."""
        torch.save(
            {
                "hyperparameters": self.hyperparameters,
                "weights": self.state_dict(),
                "drafter_sha256": drafter_sha256,
            },
            path,
        )

    @classmethod
    def load(
        cls, path: Path, drafter_sha256: str, device: str | torch.device = "cpu"
    ) -> "LearnedArbitrator":
        """Loads an arbitrator, refusing one trained against a different drafter."""
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        if checkpoint["drafter_sha256"] != drafter_sha256:
            raise ValueError(f"{path} was trained for a different drafter; refresh its labels")
        arbitrator = cls(**checkpoint["hyperparameters"]).to(device)
        arbitrator.load_state_dict(checkpoint["weights"])
        return arbitrator.eval().requires_grad_(False)
