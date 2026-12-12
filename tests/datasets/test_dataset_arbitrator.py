import itertools

import torch

from flashrank.datasets.dataset_arbitrator import estimate_accepted_lengths
from flashrank.decoding.decoder_speculative_verifier import (
    acceptance_probabilities,
    expected_accepted_length,
)
from flashrank.decoding.sampling import SamplingSettings, sampling_probabilities

PREFIX = torch.tensor([1, 3, 2, 0])


def test_estimate_converges_to_enumerated_value(target):
    sampling = SamplingSettings()
    vocabulary_size = target.model.config.vocab_size
    generator = torch.Generator().manual_seed(0)
    draft_probs = torch.randn(2, 2, vocabulary_size, generator=generator).softmax(dim=-1)

    exact = torch.zeros(2)
    for block in itertools.product(range(vocabulary_size), repeat=2):
        block = torch.tensor(block)
        final_features = target.run(torch.cat([PREFIX, block[:1]])[None]).final_features[0, -2:]
        logits = target.logits(final_features)
        target_probs = sampling_probabilities(logits, sampling).expand(2, -1, -1)
        drafts = block.expand(2, -1)
        acceptance = acceptance_probabilities(drafts, target_probs, draft_probs)
        block_law = draft_probs.gather(-1, drafts[..., None]).squeeze(-1).prod(dim=-1)
        exact += block_law * expected_accepted_length(acceptance)

    # The cache covers more than the prefix, as it does when labelling a whole sequence.
    cache = target.new_cache()
    target.run(torch.cat([PREFIX, torch.tensor([4, 4])])[None], cache)
    estimates = estimate_accepted_lengths(
        target, sampling, cache, 3, PREFIX[-1:], draft_probs, 4000, generator
    )
    assert estimates.shape == (2, 4000)
    torch.testing.assert_close(estimates.mean(dim=1), exact, atol=0.03, rtol=0)
