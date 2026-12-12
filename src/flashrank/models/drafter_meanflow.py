"""One-step continuous drafter that maps noise to target final features (Section 3.1)."""

import math
from pathlib import Path

import torch
from torch import nn

from flashrank.models.attention_context import ContextAttention, DraftContext


class FlowTimeEmbedding(nn.Module):
    """Embeds the end time t and the interval length t - r of a flow jump.

    Frequencies stay low because the MeanFlow target contains du/dt: the usual diffusion
    embedding of 1000 t would scale that derivative by up to 1000 and destabilize training.
    """

    def __init__(self, width: int, num_frequencies: int = 32, max_frequency: float = 16.0):
        super().__init__()
        frequencies = torch.logspace(-1, math.log10(max_frequency), num_frequencies)
        self.register_buffer("frequencies", frequencies, persistent=False)
        self.network = nn.Sequential(
            nn.Linear(4 * num_frequencies, width), nn.SiLU(), nn.Linear(width, width)
        )

    def forward(self, start_time: torch.Tensor, end_time: torch.Tensor) -> torch.Tensor:
        """Returns conditioning vectors with shape (B, width) for times with shape (B,)."""
        angles = torch.cat(
            [
                end_time[:, None] * self.frequencies,
                (end_time - start_time)[:, None] * self.frequencies,
            ],
            dim=-1,
        )
        return self.network(torch.cat([angles.sin(), angles.cos()], dim=-1))


class MeanFlowLayer(nn.Module):
    """Transformer layer whose normalization is modulated by the flow times."""

    def __init__(self, width: int, num_heads: int):
        super().__init__()
        self.attention_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.attention = ContextAttention(width, num_heads)
        self.feedforward_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.feedforward = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(approximate="tanh"), nn.Linear(4 * width, width)
        )
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(
        self, hidden_states: torch.Tensor, context: DraftContext, condition: torch.Tensor
    ) -> torch.Tensor:
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = self.modulation(condition)[
            :, None
        ].chunk(6, dim=-1)
        modulated = self.attention_norm(hidden_states) * (1 + scale_a) + shift_a
        hidden_states = hidden_states + gate_a * self.attention(modulated, context)
        modulated = self.feedforward_norm(hidden_states) * (1 + scale_f) + shift_f
        return hidden_states + gate_f * self.feedforward(modulated)


class MeanFlowDrafter(nn.Module):
    """Predicts the average velocity u(A, r, t; g(c)) over standardized final features.

    Time 0 is clean and time 1 is noise. Final features are standardized per channel so that
    unit Gaussian noise matches their scale.

    The network output F enters as u = (2t - 1) / s^2 * A - F / s with s^2 = (1 - t)^2 + t^2.
    At t = 1 this makes the generated block equal to F, so the trunk does not have to
    reproduce the full-rank noise through its narrower width.
    """

    def __init__(
        self,
        hidden_size: int,
        input_features_size: int,
        block_length: int,
        context_window: int,
        width: int,
        depth: int,
        num_heads: int,
    ):
        super().__init__()
        self.hyperparameters = {
            "hidden_size": hidden_size,
            "input_features_size": input_features_size,
            "block_length": block_length,
            "context_window": context_window,
            "width": width,
            "depth": depth,
            "num_heads": num_heads,
        }
        self.hidden_size = hidden_size
        self.block_length = block_length
        self.context_window = context_window
        self.width = width

        self.register_buffer("final_features_mean", torch.zeros(hidden_size))
        self.register_buffer("final_features_std", torch.ones(hidden_size))
        self.register_buffer("input_features_mean", torch.zeros(input_features_size))
        self.register_buffer("input_features_std", torch.ones(input_features_size))

        self.input_features_projection = nn.Linear(input_features_size, width)
        self.anchor_projection = nn.Linear(hidden_size, width)
        self.context_norm = nn.LayerNorm(width)
        # Index -1 is the anchor, -2 the position before it, and so on.
        self.context_position_embeddings = nn.Parameter(
            0.02 * torch.randn(context_window + 1, width)
        )

        self.time_embedding = FlowTimeEmbedding(width)
        self.final_features_projection = nn.Linear(hidden_size, width)
        self.block_position_embeddings = nn.Parameter(0.02 * torch.randn(block_length, width))
        self.layers = nn.ModuleList(MeanFlowLayer(width, num_heads) for _ in range(depth))
        self.output_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.output_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))
        self.output_projection = nn.Linear(width, hidden_size)
        for layer in (self.output_modulation[-1], self.output_projection):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def standardize(self, final_features: torch.Tensor) -> torch.Tensor:
        """Maps target final features to the space in which the flow operates."""
        return (final_features.float() - self.final_features_mean) / self.final_features_std

    def unstandardize(self, final_features: torch.Tensor) -> torch.Tensor:
        """Maps generated final features back to inputs of the vocabulary head."""
        return final_features * self.final_features_std + self.final_features_mean

    def encode_input_features(self, input_features: torch.Tensor) -> torch.Tensor:
        """Encodes target input features position by position, so windows can share the result.

        Args:
            input_features: Input features with shape (..., input_features_size).

        Returns:
            Encoded input features with shape (..., width).
        """
        standardized = (input_features.float() - self.input_features_mean) / self.input_features_std
        return self.context_norm(self.input_features_projection(standardized))

    def build_context(
        self,
        encoded_input_features: torch.Tensor,
        anchor_embeddings: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> DraftContext:
        """Assembles the prefix encoding g(c).

        The target has not run on the anchor yet, so the anchor enters through its token
        embedding and every earlier position through its encoded input features:

            position   a-n  ...  a-1  |  a
            content    encoded input  |  anchor token
                       features       |  embedding

        Args:
            encoded_input_features: Output of `encode_input_features` for the n positions
                before the anchor, with shape (B, n, width) and n at most `context_window`.
            anchor_embeddings: Token embedding of the anchor, with shape (B, D).
            mask: True for real positions, with shape (B, n).

        Returns:
            The encoded prefix, which every candidate of a round shares.
        """
        anchor = self.context_norm(self.anchor_projection(anchor_embeddings))
        hidden_states = torch.cat([encoded_input_features, anchor[:, None]], dim=1)
        hidden_states = hidden_states + self.context_position_embeddings[-hidden_states.shape[1] :]
        if mask is not None:
            mask = nn.functional.pad(mask, (0, 1), value=True)
        return DraftContext(hidden_states, mask)

    def forward(
        self,
        noisy_final_features: torch.Tensor,
        start_time: torch.Tensor,
        end_time: torch.Tensor,
        context: DraftContext,
    ) -> torch.Tensor:
        """Predicts the average velocity between two flow times.

        Args:
            noisy_final_features: Interpolant A_t with shape (B, block_length, D).
            start_time: Times r with shape (B,).
            end_time: Times t >= r with shape (B,).
            context: Encoded prefixes.

        Returns:
            Average velocity with shape (B, block_length, D).
        """
        condition = self.time_embedding(start_time, end_time)
        hidden_states = (
            self.final_features_projection(noisy_final_features) + self.block_position_embeddings
        )
        for layer in self.layers:
            hidden_states = layer(hidden_states, context, condition)
        shift, scale = self.output_modulation(condition)[:, None].chunk(2, dim=-1)
        prediction = self.output_projection(self.output_norm(hidden_states) * (1 + scale) + shift)
        time = end_time[:, None, None]
        variance = (1 - time) ** 2 + time**2
        return (2 * time - 1) / variance * noisy_final_features - prediction / variance.sqrt()

    def generate(self, noise: torch.Tensor, context: DraftContext) -> torch.Tensor:
        """Generates standardized proposal final features in one step, Eq. 9.

        Args:
            noise: Latents z with shape (B, block_length, D).
            context: Encoded prefixes.

        Returns:
            Standardized final features with shape (B, block_length, D).
        """
        start_time = noise.new_zeros(noise.shape[0])
        return noise - self(noise, start_time, torch.ones_like(start_time), context)

    def save(self, path: Path) -> None:
        """Writes hyperparameters and weights."""
        torch.save({"hyperparameters": self.hyperparameters, "weights": self.state_dict()}, path)

    @classmethod
    def load(cls, path: Path, device: str | torch.device = "cpu") -> "MeanFlowDrafter":
        """Loads a drafter written by `save`, frozen for inference."""
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        drafter = cls(**checkpoint["hyperparameters"]).to(device)
        drafter.load_state_dict(checkpoint["weights"])
        return drafter.eval().requires_grad_(False)
