"""Uniformly random proposal choice."""

import torch

from flashrank.models.arbitrator import Arbitrator, ProposalPool


class RandomArbitrator(Arbitrator):
    """Ablation that pays for several candidates but ignores them."""

    def score(self, pool: ProposalPool) -> torch.Tensor:
        shape, device = pool.final_features.shape[:2], pool.final_features.device
        return torch.rand(shape, device=device, generator=pool.generator)
