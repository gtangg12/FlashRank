import numpy as np

from flashrank.evaluation.bootstrap import clustered_interval


def test_ratio_weights_observations_by_denominator():
    ratio, low, high = clustered_interval(np.array([1.0, 9]), np.array([1.0, 3]), np.array([0, 1]))
    assert ratio == 2.5 and low == 1.0 and high == 3.0


def test_repeating_observations_within_clusters_adds_no_confidence():
    values, clusters = np.random.default_rng(0).normal(size=20), np.arange(20)
    once = clustered_interval(values, np.ones(20), clusters)
    repeated = clustered_interval(np.repeat(values, 50), np.ones(1000), np.repeat(clusters, 50))
    np.testing.assert_allclose(once, repeated)
