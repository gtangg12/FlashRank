"""Interface for choosing a proposal distribution before sampling tokens (Eq. 2)."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

import torch

from flashrank.models.attention_context import DraftContext


@dataclass(frozen=True)
class ProposalPool:
    """Everything an arbitrator may look at. It never contains sampled draft tokens.

    Attributes:
        context: Encoded prefixes.
        final_features: Standardized proposal final features with shape
            (num_prefixes, num_candidates, block_length, D).
        project: Maps standardized final features (..., D) to proposal probabilities (..., V).
            Calling it costs a vocabulary projection.
        generator: Source of randomness for stochastic choices.
    """

    context: DraftContext
    final_features: torch.Tensor
    project: Callable[[torch.Tensor], torch.Tensor]
    generator: torch.Generator | None = None


class Arbitrator(ABC):
    """Scores candidate proposals; the highest score is drafted from."""

    @abstractmethod
    def score(self, pool: ProposalPool) -> torch.Tensor:
        """Returns one score per candidate, with shape (num_prefixes, num_candidates)."""

    def select(self, pool: ProposalPool) -> torch.Tensor:
        """Returns the chosen candidate per prefix, with shape (num_prefixes,).

        Ties go to the first candidate.
        """
        return self.score(pool).argmax(dim=-1)
