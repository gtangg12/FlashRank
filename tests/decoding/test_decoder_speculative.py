"""End-to-end checks of the decoding loop with a tiny transformer target."""

import itertools

import pytest
import torch

from flashrank.decoding.decoder_autoregressive import AutoregressiveDecoder
from flashrank.decoding.decoder_speculative import SpeculativeDecoder
from flashrank.decoding.sampling import SamplingSettings, sampling_probabilities
from flashrank.models.arbitrator import Arbitrator
from flashrank.models.arbitrator_entropy import EntropyArbitrator

PROMPT = torch.tensor([1, 3, 2])
NUM_TOKENS = 3


class FavorTokenArbitrator(Arbitrator):
    """Adversarial choice: the proposal that most favors token 0."""

    def score(self, pool):
        return pool.project(pool.final_features)[..., 0].sum(dim=-1)


def enumerate_target_law(target, sampling, vocabulary_size: int) -> torch.Tensor:
    law = torch.ones((vocabulary_size,) * NUM_TOKENS)
    for tokens in itertools.product(range(vocabulary_size), repeat=NUM_TOKENS):
        sequence = torch.cat([PROMPT, torch.tensor(tokens)])[None, :-1]
        logits = target.logits(target.run(sequence).final_features[0, len(PROMPT) - 1 :])
        probabilities = sampling_probabilities(logits, sampling)
        law[tokens] = probabilities[torch.arange(NUM_TOKENS), list(tokens)].prod()
    return law


@pytest.mark.parametrize("sampling", [SamplingSettings(), SamplingSettings(0.8, top_k=3)])
def test_output_law_matches_target_under_adversarial_selection(target, drafter, sampling):
    vocabulary_size = target.model.config.vocab_size
    decoder = SpeculativeDecoder(target, drafter, sampling, 3, FavorTokenArbitrator())
    generator = torch.Generator().manual_seed(0)
    num_samples = 2000
    counts = torch.zeros((vocabulary_size,) * NUM_TOKENS)
    for _ in range(num_samples):
        counts[tuple(decoder.decode(PROMPT, NUM_TOKENS, [], generator).token_ids)] += 1

    expected = num_samples * enumerate_target_law(target, sampling, vocabulary_size)
    assert counts[expected == 0].sum() == 0
    # Pool rare outcomes so that the chi-square approximation holds.
    common = expected >= 5
    observed = torch.cat([counts[common], counts[~common].sum()[None]])
    expected = torch.cat([expected[common], expected[~common].sum()[None]]).clamp(min=1e-6)
    statistic = ((observed - expected).square() / expected).sum().item()
    degrees = len(expected) - 1
    assert statistic < degrees + 4 * (2 * degrees) ** 0.5


def test_greedy_output_equals_autoregressive(target, drafter):
    sampling = SamplingSettings(temperature=0)
    reference = AutoregressiveDecoder(target, sampling).decode(PROMPT, 24, [])
    result = SpeculativeDecoder(target, drafter, sampling, 4, EntropyArbitrator()).decode(
        PROMPT, 24, [], torch.Generator().manual_seed(0)
    )
    assert result.token_ids == reference.token_ids
    assert result.num_target_passes <= reference.num_target_passes


def test_stop_token_ends_generation(target, drafter):
    sampling = SamplingSettings(temperature=0)
    decoder = SpeculativeDecoder(target, drafter, sampling)
    unlimited = decoder.decode(PROMPT, 10, []).token_ids
    stop = unlimited[2]
    result = decoder.decode(PROMPT, 10, [stop])
    assert result.token_ids == unlimited[: unlimited.index(stop) + 1]


def test_one_token_prompt_matches_autoregressive(target, drafter):
    sampling = SamplingSettings(temperature=0)
    prompt = PROMPT[:1]
    reference = AutoregressiveDecoder(target, sampling).decode(prompt, 12, [])
    result = SpeculativeDecoder(target, drafter, sampling).decode(prompt, 12, [])
    assert result.token_ids == reference.token_ids
