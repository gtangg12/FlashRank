import pytest
import torch

from flashrank.models.arbitrator import ProposalPool
from flashrank.models.arbitrator_entropy import EntropyArbitrator
from flashrank.models.arbitrator_learned import LearnedArbitrator
from flashrank.models.arbitrator_random import RandomArbitrator
from flashrank.models.attention_context import DraftContext


def make_pool(final_features: torch.Tensor, context_width: int = 8) -> ProposalPool:
    context = DraftContext(torch.zeros(final_features.shape[0], 3, context_width))
    return ProposalPool(context, final_features, lambda features: features.softmax(dim=-1))


def test_entropy_prefers_confident_proposal():
    final_features = torch.zeros(1, 3, 2, 4)
    final_features[0, 1, :, 0] = 10.0
    assert EntropyArbitrator().select(make_pool(final_features)).tolist() == [1]


def test_ties_go_to_first_candidate():
    assert EntropyArbitrator().select(make_pool(torch.zeros(2, 4, 2, 4))).tolist() == [0, 0]


def test_random_choice_covers_all_candidates():
    torch.manual_seed(0)
    choices = RandomArbitrator().select(make_pool(torch.zeros(4000, 4, 1, 1)))
    frequencies = choices.bincount(minlength=4) / 4000
    torch.testing.assert_close(frequencies, torch.full((4,), 0.25), atol=0.03, rtol=0)


def test_learned_scores_are_lengths_and_follow_candidates():
    torch.manual_seed(0)
    arbitrator = LearnedArbitrator(4, 8, 2, width=16, depth=1, num_heads=2).eval()
    final_features = torch.randn(2, 5, 2, 4)
    context = DraftContext(torch.randn(2, 3, 8))
    scores = arbitrator(context, final_features)
    assert scores.shape == (2, 5) and (scores > 0).all() and (scores < 2).all()
    order = torch.tensor([3, 0, 4, 1, 2])
    torch.testing.assert_close(arbitrator(context, final_features[:, order]), scores[:, order])


def test_loading_rejects_other_drafter(tmp_path):
    LearnedArbitrator(4, 8, 2, width=16, depth=1, num_heads=2).save(tmp_path / "a.pt", "abc")
    LearnedArbitrator.load(tmp_path / "a.pt", "abc")
    with pytest.raises(ValueError, match="different drafter"):
        LearnedArbitrator.load(tmp_path / "a.pt", "def")
