"""Frozen autoregressive target model."""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModelForCausalLM, DynamicCache, PreTrainedModel


@dataclass(frozen=True)
class TargetPass:
    """Hidden states from one target forward pass.

    Attributes:
        final_features: Last-layer hidden states after the final norm, with shape (B, S, D).
            The vocabulary head maps position j to the logits of token j + 1.
        input_features: Hidden states of the feature layers concatenated along the channel
            dimension, with shape (B, S, num_feature_layers * D); None unless requested.
    """

    final_features: torch.Tensor
    input_features: torch.Tensor | None


def select_feature_layers(num_target_layers: int, num_feature_layers: int) -> list[int]:
    """Spreads feature layers evenly, skipping the first and last few target layers.

    Args:
        num_target_layers: Number of decoder layers in the target.
        num_feature_layers: Number of layers to select.

    Returns:
        Zero-based decoder layer indices.
    """
    if num_feature_layers == 1:
        return [num_target_layers // 2]
    first, last = 1, num_target_layers - 3
    if last - first < num_feature_layers - 1:
        raise ValueError(f"{num_target_layers} layers cannot supply {num_feature_layers} features")
    step = (last - first) / (num_feature_layers - 1)
    return [round(first + index * step) for index in range(num_feature_layers)]


class FrozenTarget:
    """Wraps a causal language model with the interfaces that drafting needs."""

    def __init__(self, model: PreTrainedModel, num_feature_layers: int):
        self.model = model.eval().requires_grad_(False)
        self.feature_layers = select_feature_layers(
            model.config.num_hidden_layers, num_feature_layers
        )
        self.hidden_size = model.config.hidden_size
        self.input_features_size = self.hidden_size * num_feature_layers

    @classmethod
    def from_checkpoint(
        cls, path: Path, num_feature_layers: int, dtype: str, device: str = "cuda"
    ) -> "FrozenTarget":
        """Loads a Hugging Face checkpoint folder."""
        model = AutoModelForCausalLM.from_pretrained(path, dtype=getattr(torch, dtype))
        return cls(model.to(device), num_feature_layers)

    @property
    def device(self) -> torch.device:
        return self.model.device

    @property
    def stop_token_ids(self) -> list[int]:
        """End-of-sequence ids from the checkpoint's generation config."""
        token_ids = self.model.generation_config.eos_token_id
        if token_ids is None:
            return []
        return [token_ids] if isinstance(token_ids, int) else list(token_ids)

    @property
    def vocabulary_head(self) -> nn.Module:
        return self.model.get_output_embeddings()

    def new_cache(self) -> DynamicCache:
        return DynamicCache(config=self.model.config)

    def embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Looks up token embeddings as float32."""
        return self.model.get_input_embeddings()(token_ids).float()

    def logits(self, final_features: torch.Tensor) -> torch.Tensor:
        """Applies the vocabulary head to final features of any dtype."""
        return self.vocabulary_head(final_features.to(self.vocabulary_head.weight.dtype))

    def run(
        self,
        token_ids: torch.Tensor,
        cache: DynamicCache | None = None,
        attention_mask: torch.Tensor | None = None,
        collect_features: bool = True,
    ) -> TargetPass:
        """Runs the decoder layers without the vocabulary head.

        Args:
            token_ids: Token ids with shape (B, S).
            cache: Key-value cache that is extended in place.
            attention_mask: Mask with shape (B, S) for right-padded batches.
            collect_features: Whether to return input features.

        Returns:
            Final features and, if requested, input features.
        """
        output = self.model.base_model(
            input_ids=token_ids,
            attention_mask=attention_mask,
            cache=cache,
            use_cache=cache is not None,
            output_hidden_states=collect_features,
        )
        input_features = None
        if collect_features:
            # Entry 0 holds the embeddings, so layer i is entry i + 1.
            input_features = torch.cat(
                [output.hidden_states[layer + 1] for layer in self.feature_layers], dim=-1
            )
        return TargetPass(output.last_hidden_state, input_features)


def truncate_cache(cache: DynamicCache, length: int) -> None:
    """Drops cached positions beyond `length` in place."""
    cache.crop(min(length - cache.get_seq_length(), 0))


def branch_cache(cache: DynamicCache, length: int, num_branches: int) -> DynamicCache:
    """Copies the first `length` positions of a one-sequence cache to several branches.

    Args:
        cache: Cache with batch size 1, left unchanged.
        length: Number of leading positions to keep.
        num_branches: Batch size of the returned cache.

    Returns:
        A cache whose branches can be extended independently.
    """
    return DynamicCache(
        [
            (
                layer.keys[:, :, :length].expand(num_branches, -1, -1, -1),
                layer.values[:, :, :length].expand(num_branches, -1, -1, -1),
            )
            for layer in cache.layers
        ]
    )
