"""Conditional MeanFlow objective (Appendix B)."""

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from flashrank.models.attention_context import DraftContext
from flashrank.models.drafter_meanflow import MeanFlowDrafter


def sample_flow_times(
    num_examples: int,
    interval_fraction: float,
    logit_mean: float,
    logit_std: float,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draws ordered flow times from a logit-normal law.

    Args:
        num_examples: Number of time pairs.
        interval_fraction: Share of pairs with r < t; the rest have r = t.
        logit_mean: Mean of the underlying normal.
        logit_std: Standard deviation of the underlying normal.
        device: Device of the returned tensors.
        generator: Source of randomness.

    Returns:
        Start times r and end times t, each with shape (num_examples,) and 0 <= r <= t <= 1.
    """
    normal = torch.randn(num_examples, 2, device=device, generator=generator)
    times = torch.sigmoid(logit_mean + logit_std * normal)
    end_time = times.amax(dim=1)
    has_interval = torch.rand(num_examples, device=device, generator=generator) < interval_fraction
    start_time = torch.where(has_interval, times.amin(dim=1), end_time)
    return start_time, end_time


def meanflow_loss(
    drafter: MeanFlowDrafter,
    final_features: torch.Tensor,
    noise: torch.Tensor,
    start_time: torch.Tensor,
    end_time: torch.Tensor,
    context: DraftContext,
    adaptive_weight_power: float = 0.0,
) -> torch.Tensor:
    """Regresses the average velocity onto its MeanFlow target, Eq. 25.

    Args:
        drafter: Model that predicts the average velocity.
        final_features: Standardized target final features A* with shape (B, block_length, D).
        noise: Gaussian noise with the same shape.
        start_time: Times r with shape (B,).
        end_time: Times t with shape (B,).
        context: Encoded prefixes, held fixed along the flow.
        adaptive_weight_power: Exponent p of MeanFlow's weight 1 / (error + c)^p; 0 is Eq. 25.

    Returns:
        Scalar loss, averaged over elements rather than summed as in Eq. 25.
    """
    time = end_time[:, None, None]
    noisy_final_features = (1 - time) * final_features + time * noise
    velocity = noise - final_features
    # Only the math attention kernel supports the forward-mode derivative.
    with sdpa_kernel(SDPBackend.MATH):
        prediction, derivative = torch.func.jvp(
            lambda noisy, start, end: drafter(noisy, start, end, context),
            (noisy_final_features, start_time, end_time),
            (velocity, torch.zeros_like(start_time), torch.ones_like(end_time)),
        )
    interval = (end_time - start_time)[:, None, None]
    target = (velocity - interval * derivative).detach()
    error = (prediction - target).square().mean(dim=(1, 2))
    weight = (error.detach() + 1e-3) ** -adaptive_weight_power
    return (weight * error).mean()
