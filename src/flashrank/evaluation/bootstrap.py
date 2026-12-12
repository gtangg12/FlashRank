"""Uncertainty over prompts."""

import numpy as np


def clustered_interval(
    numerators: np.ndarray,
    denominators: np.ndarray,
    clusters: np.ndarray,
    num_resamples: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Bootstraps a ratio of sums by resampling whole clusters.

    Rounds from one prompt are correlated, so prompts are the resampling unit.

    Args:
        numerators: One value per observation, with shape (num_observations,).
        denominators: One value per observation, with shape (num_observations,).
        clusters: Cluster id of each observation, with shape (num_observations,).
        num_resamples: Number of bootstrap draws.
        seed: Seed of the draws.

    Returns:
        The ratio and the ends of its 95% interval.
    """
    _, membership = np.unique(clusters, return_inverse=True)
    num_clusters = membership.max() + 1
    top = np.bincount(membership, weights=numerators, minlength=num_clusters)
    bottom = np.bincount(membership, weights=denominators, minlength=num_clusters)
    draws = np.random.default_rng(seed).integers(num_clusters, size=(num_resamples, num_clusters))
    ratios = top[draws].sum(axis=1) / bottom[draws].sum(axis=1)
    low, high = np.quantile(ratios, [0.025, 0.975])
    return float(top.sum() / bottom.sum()), float(low), float(high)
