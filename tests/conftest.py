"""Small randomly initialized models that run on the CPU."""

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from flashrank.models.drafter_meanflow import MeanFlowDrafter
from flashrank.models.target import FrozenTarget

VOCABULARY_SIZE = 5
BLOCK_LENGTH = 2


@pytest.fixture
def target() -> FrozenTarget:
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=VOCABULARY_SIZE,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=6,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        bos_token_id=None,
        eos_token_id=None,
        pad_token_id=None,
        tie_word_embeddings=False,
    )
    model = Qwen3ForCausalLM(config)
    # The default initialization is nearly uniform, which would hide sampling bias.
    model.lm_head.weight.data.mul_(40)
    return FrozenTarget(model, num_feature_layers=2)


@pytest.fixture
def drafter(target) -> MeanFlowDrafter:
    torch.manual_seed(1)
    drafter = MeanFlowDrafter(
        hidden_size=target.hidden_size,
        input_features_size=target.input_features_size,
        block_length=BLOCK_LENGTH,
        context_window=4,
        width=16,
        depth=2,
        num_heads=2,
    )
    # Zero-initialized layers make every proposal identical; perturb them.
    for parameter in drafter.parameters():
        parameter.data.add_(0.3 * torch.randn_like(parameter))
    return drafter.eval().requires_grad_(False)
