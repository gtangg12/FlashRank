"""Exact checks of the verifier and Proposition 1 on enumerable toy targets."""

import itertools

import pytest
import torch

from flashrank.decoding.decoder_speculative_verifier import (
    acceptance_probabilities,
    expected_accepted_length,
    replacement_probabilities,
    verify_block,
)

VOCABULARY_SIZE = 4
BLOCK_LENGTH = 2
NUM_CANDIDATES = 3


def random_distributions(*shape: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    logits = 2 * torch.randn(*shape, dtype=torch.float64, generator=generator)
    return logits.softmax(dim=-1)


def toy_target(prefix: tuple[int, ...]) -> torch.Tensor:
    """Next-token law that depends on the whole prefix."""
    seed = sum((token + 1) * 11**position for position, token in enumerate(prefix))
    return random_distributions(VOCABULARY_SIZE, seed=seed)


def round_output_law(block_law: torch.Tensor, draft_probs: torch.Tensor) -> torch.Tensor:
    """Enumerates the law of the first block_length + 1 output tokens after one round.

    Positions past the round's last token are filled from the target, as later rounds would.

    Args:
        block_law: Probability of each realized draft block, with shape
            (V,) * block_length.
        draft_probs: Proposal distributions that the verifier is told, with shape
            (block_length, V).
    """
    law = torch.zeros((VOCABULARY_SIZE,) * (BLOCK_LENGTH + 1), dtype=torch.float64)
    for block in itertools.product(range(VOCABULARY_SIZE), repeat=BLOCK_LENGTH):
        target_probs = torch.stack([toy_target(block[:i]) for i in range(BLOCK_LENGTH + 1)])
        acceptance = acceptance_probabilities(torch.tensor(block), target_probs[:-1], draft_probs)
        reach = block_law[block]
        for accepted in range(BLOCK_LENGTH + 1):
            if accepted == BLOCK_LENGTH:
                stop, next_probs = reach, target_probs[-1]
            else:
                stop = reach * (1 - acceptance[accepted])
                next_probs = replacement_probabilities(
                    target_probs[accepted], draft_probs[accepted]
                )
                reach = reach * acceptance[accepted]
            for token in range(VOCABULARY_SIZE):
                emitted = (*block[:accepted], token)
                add_target_continuations(law, emitted, stop * next_probs[token])
    return law


def add_target_continuations(law: torch.Tensor, emitted: tuple, mass: torch.Tensor) -> None:
    if len(emitted) == law.dim():
        law[emitted] += mass
        return
    next_probs = toy_target(emitted)
    for token in range(VOCABULARY_SIZE):
        add_target_continuations(law, (*emitted, token), mass * next_probs[token])


def target_law() -> torch.Tensor:
    law = torch.zeros((VOCABULARY_SIZE,) * (BLOCK_LENGTH + 1), dtype=torch.float64)
    add_target_continuations(law, (), torch.tensor(1.0, dtype=torch.float64))
    return law


def factorized_law(draft_probs: torch.Tensor) -> torch.Tensor:
    return torch.einsum("a,b->ab", *draft_probs)


@pytest.mark.parametrize("seed", range(5))
def test_selecting_before_sampling_preserves_target_law(seed):
    candidates = random_distributions(NUM_CANDIDATES, BLOCK_LENGTH, VOCABULARY_SIZE, seed=seed)
    for draft_probs in candidates:
        law = round_output_law(factorized_law(draft_probs), draft_probs)
        torch.testing.assert_close(law, target_law())


def test_selecting_after_sampling_biases_output():
    """Control: keeping the likeliest of two sampled blocks must break the target law."""
    draft_probs = random_distributions(BLOCK_LENGTH, VOCABULARY_SIZE, seed=0)
    law = factorized_law(draft_probs).flatten()
    values, order = law.sort()
    cumulative = values.cumsum(dim=0)
    best_of_two = torch.zeros_like(law)
    best_of_two[order] = cumulative**2 - (cumulative - values) ** 2
    biased = round_output_law(best_of_two.view(VOCABULARY_SIZE, VOCABULARY_SIZE), draft_probs)
    assert (biased - target_law()).abs().sum() > 0.05


def test_zero_proposal_mass_is_recovered_by_replacement():
    target_probs = torch.tensor([0.5, 0.3, 0.2])
    draft_probs = torch.tensor([1.0, 0.0, 0.0])
    replacement = replacement_probabilities(target_probs, draft_probs)
    torch.testing.assert_close(replacement, torch.tensor([0.0, 0.6, 0.4]))


def test_identical_distributions_always_accept():
    probs = random_distributions(BLOCK_LENGTH + 1, VOCABULARY_SIZE, seed=3)
    for seed in range(20):
        generator = torch.Generator().manual_seed(seed)
        draft = torch.multinomial(probs[:-1], 1, generator=generator)[:, 0]
        assert verify_block(draft, probs, probs[:-1], generator).accepted_length == BLOCK_LENGTH


def test_greedy_accepts_matching_prefix_only():
    identity = torch.eye(VOCABULARY_SIZE)
    target_probs = identity[[1, 2, 3]]
    draft_probs = identity[[1, 0]]
    result = verify_block(torch.tensor([1, 0]), target_probs, draft_probs)
    assert (result.accepted_length, result.next_token) == (1, 2)


def test_expected_accepted_length_matches_enumeration():
    acceptance = torch.tensor([0.9, 0.5, 0.2])
    by_length = 1 * 0.9 * 0.5 + 2 * 0.9 * 0.5 * 0.8 + 3 * 0.9 * 0.5 * 0.2
    assert expected_accepted_length(acceptance).item() == pytest.approx(by_length)
