"""Heuristic choice of the most confident proposal."""

import torch

from flashrank.models.arbitrator import Arbitrator, ProposalPool


class EntropyArbitrator(Arbitrator):
    """Prefers the proposal with the smallest summed token entropy.

    Unlike the learned arbitrator, it projects every candidate onto the vocabulary.
    """

    def score(self, pool: ProposalPool) -> torch.Tensor:
        return -torch.special.entr(pool.project(pool.final_features)).sum(dim=(-2, -1))
