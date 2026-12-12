import pytest
import torch

from flashrank.decoding.sampling import SamplingSettings, sampling_probabilities

LOGITS = torch.tensor([0.5, 0.25, 0.15, 0.1]).log()


def test_zero_temperature_is_one_hot():
    probabilities = sampling_probabilities(LOGITS, SamplingSettings(temperature=0))
    assert probabilities.tolist() == [1, 0, 0, 0]


def test_top_k_renormalizes_kept_tokens():
    probabilities = sampling_probabilities(LOGITS, SamplingSettings(top_k=2))
    torch.testing.assert_close(probabilities, torch.tensor([2 / 3, 1 / 3, 0, 0]))


def test_top_p_keeps_token_that_crosses_threshold():
    probabilities = sampling_probabilities(LOGITS, SamplingSettings(top_p=0.6))
    torch.testing.assert_close(probabilities, torch.tensor([2 / 3, 1 / 3, 0, 0]))


def test_invalid_settings_are_rejected():
    with pytest.raises(ValueError):
        SamplingSettings(top_p=0)
