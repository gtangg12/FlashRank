"""Temperature and filter handling shared by the target and the proposals."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SamplingSettings:
    """Requested sampling law.

    Attributes:
        temperature: Softmax temperature; 0 selects the argmax token.
        top_k: Number of most likely tokens to keep; 0 keeps all.
        top_p: Nucleus mass to keep; 1 keeps all.
    """

    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0

    def __post_init__(self):
        if self.temperature < 0 or self.top_k < 0 or not 0 < self.top_p <= 1:
            raise ValueError(f"Invalid sampling settings: {self}")


def sampling_probabilities(logits: torch.Tensor, settings: SamplingSettings) -> torch.Tensor:
    """Converts logits to the distribution that tokens are actually drawn from.

    Temperature 0 gives a one-hot distribution, so greedy decoding needs no separate
    verification rule.

    Args:
        logits: Unnormalized scores with shape (..., V).
        settings: Temperature and filters.

    Returns:
        Float32 probabilities with shape (..., V).
    """
    if settings.temperature == 0:
        return torch.zeros_like(logits, dtype=torch.float32).scatter_(
            -1, logits.argmax(dim=-1, keepdim=True), 1.0
        )
    scores = logits.float() / settings.temperature
    if 0 < settings.top_k < scores.shape[-1]:
        threshold = scores.topk(settings.top_k, dim=-1).values[..., -1:]
        scores = scores.masked_fill(scores < threshold, float("-inf"))
    probabilities = scores.softmax(dim=-1)
    if settings.top_p < 1:
        ordered, order = probabilities.sort(dim=-1, descending=True)
        outside_nucleus = ordered.cumsum(dim=-1) - ordered >= settings.top_p
        ordered = ordered.masked_fill(outside_nucleus, 0.0)
        probabilities = torch.zeros_like(probabilities).scatter_(-1, order, ordered)
        probabilities = probabilities / probabilities.sum(dim=-1, keepdim=True)
    return probabilities


def sample_tokens(
    probabilities: torch.Tensor, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Draws one token per distribution.

    Args:
        probabilities: Distributions with shape (..., V).
        generator: Source of randomness on the same device.

    Returns:
        Token ids with shape (...).
    """
    flat = probabilities.reshape(-1, probabilities.shape[-1])
    return torch.multinomial(flat, 1, generator=generator).reshape(probabilities.shape[:-1])
