"""Standard speculative sampling verifier (Section 2.1)."""

from dataclasses import dataclass

import torch

from flashrank.decoding.sampling import sample_tokens


@dataclass(frozen=True)
class Verification:
    """Outcome of verifying one draft block.

    Attributes:
        accepted_length: Number L of accepted draft tokens.
        next_token: Replacement after a rejection, or the bonus token when all pass.
    """

    accepted_length: int
    next_token: int


def acceptance_probabilities(
    draft_tokens: torch.Tensor, target_probs: torch.Tensor, draft_probs: torch.Tensor
) -> torch.Tensor:
    """Per-token acceptance probability min(1, p_i(x_i) / q_i(x_i)), Eq. 3.

    Args:
        draft_tokens: Tokens drawn from `draft_probs`, with shape (..., block_length).
        target_probs: Target distributions p_i with shape (..., block_length, V).
        draft_probs: Proposal distributions q_i with shape (..., block_length, V).

    Returns:
        Acceptance probabilities with shape (..., block_length).
    """
    index = draft_tokens.unsqueeze(-1)
    target = target_probs.gather(-1, index).squeeze(-1)
    draft = draft_probs.gather(-1, index).squeeze(-1)
    return (target / draft).clamp(max=1.0)


def expected_accepted_length(acceptance: torch.Tensor) -> torch.Tensor:
    """Expected accepted length of a realized block, Eq. 11.

    Args:
        acceptance: Acceptance probabilities with shape (..., block_length).

    Returns:
        Sum over l of the product of the first l probabilities, with shape (...).
    """
    return acceptance.cumprod(dim=-1).sum(dim=-1)


def replacement_probabilities(
    target_probs: torch.Tensor, draft_probs: torch.Tensor
) -> torch.Tensor:
    """Correction distribution after a rejection, Eq. 4.

    Args:
        target_probs: Target distribution p_i with shape (..., V).
        draft_probs: Proposal distribution q_i with shape (..., V).

    Returns:
        Normalized positive part of p_i - q_i, with shape (..., V).
    """
    residual = (target_probs - draft_probs).clamp(min=0.0)
    total = residual.sum(dim=-1, keepdim=True)
    # Rounding can reject a token although p equals q; the correct law is then p itself.
    return torch.where(total > 0, residual / total, target_probs)


def verify_block(
    draft_tokens: torch.Tensor,
    target_probs: torch.Tensor,
    draft_probs: torch.Tensor,
    generator: torch.Generator | None = None,
) -> Verification:
    """Accepts a prefix of the block, then emits a replacement or bonus token.

    Args:
        draft_tokens: Tokens drawn from `draft_probs`, with shape (block_length,).
        target_probs: Target distributions with shape (block_length + 1, V); the last is the
            bonus distribution.
        draft_probs: Proposal distributions with shape (block_length, V).
        generator: Source of randomness that did not influence proposal selection.

    Returns:
        The accepted length and the token that follows the accepted prefix.
    """
    block_length = draft_tokens.shape[0]
    acceptance = acceptance_probabilities(draft_tokens, target_probs[:-1], draft_probs)
    draws = torch.rand(block_length, device=acceptance.device, generator=generator)
    accepted_length = int((draws < acceptance).long().cumprod(dim=0).sum())
    if accepted_length == block_length:
        next_probs = target_probs[-1]
    else:
        next_probs = replacement_probabilities(
            target_probs[accepted_length], draft_probs[accepted_length]
        )
    return Verification(accepted_length, int(sample_tokens(next_probs, generator)))
