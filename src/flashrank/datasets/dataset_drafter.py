"""Target-generated text with the input and final features the drafter trains on."""

from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch.utils.data import Dataset


@dataclass(frozen=True)
class TargetSequence:
    """One prompt, its sampled response, and the target's features at every position.

    Attributes:
        token_ids: Prompt and response with shape (S,).
        final_features: Last-layer hidden states after the final norm, with shape (S, D). The
            vocabulary head maps position j to the logits of token j + 1.
        input_features: Hidden states of the feature layers (`select_feature_layers`)
            concatenated along the channel dimension, with shape (S, num_feature_layers * D).
            The drafter reads them as its prefix features g(c).
        prompt_length: Number of prompt tokens.
    """

    token_ids: torch.Tensor
    final_features: torch.Tensor
    input_features: torch.Tensor
    prompt_length: int


def save_shard(path: Path, sequences: list[TargetSequence]) -> None:
    """Writes sequences back to back in one safetensors file."""
    save_file(
        {
            "token_ids": torch.cat([item.token_ids for item in sequences]),
            "final_features": torch.cat([item.final_features for item in sequences]),
            "input_features": torch.cat([item.input_features for item in sequences]),
            "lengths": torch.tensor([len(item.token_ids) for item in sequences]),
            "prompt_lengths": torch.tensor([item.prompt_length for item in sequences]),
        },
        path,
    )


def anchor_range(prompt_length: int, length: int, block_length: int) -> range:
    """Anchor positions of one sequence whose whole block lies inside it.

    The first anchor is the last prompt token, where decoding starts. The last one leaves room
    for the `block_length` tokens after it.
    """
    return range(prompt_length - 1, length - block_length)


def gather_blocks(
    tokens: dict[str, torch.Tensor],
    anchors: torch.Tensor,
    sequence_starts: torch.Tensor,
    block_length: int,
    context_window: int,
) -> dict[str, torch.Tensor]:
    """Cuts drafter training examples out of concatenated sequences.

    Positions read for an anchor a, with context_window = 4 and block_length = 3:

        position               a-4  a-3  a-2  a-1   a   a+1  a+2  a+3
        input_features          *    *    *    *
        anchor                                      *
        block_final_features                        *    *    *
        block_tokens                                     *    *    *

    Context positions before the start of the anchor's sequence are masked out.

    Args:
        tokens: Per-token tensors of the concatenated sequences, aligned along dimension 0:
            `token_ids` (S,), `final_features` (S, D), and `input_features`
            (S, input_features_size). Input features may be raw or already encoded by the
            drafter.
        anchors: Position of each example's anchor token, with shape (B,).
        sequence_starts: First position of the sequence that holds each anchor, with shape (B,).
        block_length: Number of drafted tokens per example.
        context_window: Number of positions before the anchor.

    Returns:
        `input_features` (B, context_window, input_features_size), `mask` (B, context_window),
        `anchor` (B,), `block_final_features` (B, block_length, D), and `block_tokens`
        (B, block_length).
    """
    device = anchors.device
    context_positions = anchors[:, None] + torch.arange(-context_window, 0, device=device)
    mask = context_positions >= sequence_starts[:, None]
    block_positions = anchors[:, None] + torch.arange(block_length, device=device)
    return {
        "input_features": tokens["input_features"][context_positions.clamp(min=0)],
        "mask": mask,
        "anchor": tokens["token_ids"][anchors],
        "block_final_features": tokens["final_features"][block_positions],
        "block_tokens": tokens["token_ids"][block_positions + 1],
    }


class DrafterDataset(Dataset):
    """Drafter training examples, indexed by the position of their anchor token.

    The anchor is the newest token of the prefix. When a decoding round starts, the target has
    sampled it but not run on it yet; it is fed together with the draft, so one pass verifies
    the whole block. The drafter therefore sees the input features of earlier positions and
    only the anchor's token embedding. Its target holds the final features at the anchor and
    the `block_length - 1` positions after it, which predict the `block_length` tokens that
    follow the anchor.
    """

    def __init__(self, directory: Path, block_length: int, context_window: int):
        self.block_length = block_length
        self.context_window = context_window
        # Tensors stay memory-mapped, so data-loading workers share the page cache.
        self.shards = [load_file(path) for path in sorted(directory.glob("shard_*.safetensors"))]
        if not self.shards:
            raise FileNotFoundError(f"No drafter dataset in {directory}")
        self.sequences = []
        anchors = []
        for shard_index, shard in enumerate(self.shards):
            start = 0
            lengths = zip(shard["lengths"].tolist(), shard["prompt_lengths"].tolist(), strict=True)
            for length, prompt_length in lengths:
                positions = anchor_range(prompt_length, length, block_length)
                positions = positions.start + torch.arange(len(positions))
                owner = torch.full_like(positions, len(self.sequences))
                anchors.append(torch.stack([owner, positions], dim=1))
                self.sequences.append((shard_index, start, length, prompt_length))
                start += length
        self.anchors = torch.cat(anchors)

    def __len__(self) -> int:
        return len(self.anchors)

    def sequence(self, index: int) -> TargetSequence:
        """Returns one full sequence."""
        shard_index, start, length, prompt_length = self.sequences[index]
        shard = self.shards[shard_index]
        span = slice(start, start + length)
        return TargetSequence(
            shard["token_ids"][span],
            shard["final_features"][span],
            shard["input_features"][span],
            prompt_length,
        )

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Returns one example in the layout of `gather_blocks`, without the batch dimension."""
        sequence_index, anchor = self.anchors[index].tolist()
        sequence = self.sequence(sequence_index)
        blocks = gather_blocks(
            vars(sequence),
            torch.tensor([anchor]),
            torch.tensor([0]),
            self.block_length,
            self.context_window,
        )
        return {name: value[0] for name, value in blocks.items()}

    def channel_statistics(self) -> dict[str, torch.Tensor]:
        """Computes per-channel means and standard deviations of final and input features."""
        statistics = {}
        for name in ("final_features", "input_features"):
            count = sum(len(shard[name]) for shard in self.shards)
            mean = sum(shard[name].double().sum(dim=0) for shard in self.shards) / count
            variance = (
                sum((shard[name].double() - mean).square().sum(dim=0) for shard in self.shards)
                / count
            )
            statistics[f"{name}_mean"] = mean.float()
            statistics[f"{name}_std"] = variance.sqrt().clamp(min=1e-6).float()
        return statistics


class DrafterBatchDataset(Dataset):
    """Random training batches that cut many examples out of a few sequences.

    Neighboring examples share most of their context, so moving whole sequences and calling
    `gather_blocks` on the GPU transfers far less data than moving separate examples. Each
    sequence is trimmed to start `context_window` positions before its first anchor, and the
    trimmed sequences are concatenated:

        concatenated      [ sequence 0          ][ sequence 1     ][ sequence 2       ]
        sequence_starts     0                     s1                s2
        anchors             drawn inside each sequence, carrying that sequence's start

    Anchors are uniform over the dataset, and batch `i` depends only on the seed and `i`.
    """

    def __init__(
        self,
        dataset: DrafterDataset,
        num_batches: int,
        sequences_per_batch: int,
        blocks_per_sequence: int,
        seed: int,
    ):
        self.dataset = dataset
        self.num_batches = num_batches
        self.sequences_per_batch = sequences_per_batch
        self.blocks_per_sequence = blocks_per_sequence
        self.seed = seed

    def __len__(self) -> int:
        return self.num_batches

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Returns concatenated sequences with the `anchors` and `sequence_starts` to gather."""
        if index >= self.num_batches:
            raise IndexError(index)
        generator = torch.Generator().manual_seed((self.seed << 32) + index)
        dataset = self.dataset
        # Drawing a sequence through a random anchor weights it by its number of anchors.
        picks = torch.randint(len(dataset), (self.sequences_per_batch,), generator=generator)
        tokens = {"token_ids": [], "final_features": [], "input_features": []}
        anchors, sequence_starts, offset = [], [], 0
        for sequence_index in dataset.anchors[picks, 0].tolist():
            sequence = dataset.sequence(sequence_index)
            positions = anchor_range(
                sequence.prompt_length, len(sequence.token_ids), dataset.block_length
            )
            first_position = max(positions.start - dataset.context_window, 0)
            for name, parts in tokens.items():
                parts.append(getattr(sequence, name)[first_position:])
            chosen = torch.randint(
                positions.start, positions.stop, (self.blocks_per_sequence,), generator=generator
            )
            anchors.append(offset + chosen - first_position)
            sequence_starts.append(torch.full_like(chosen, offset))
            offset += len(sequence.token_ids) - first_position
        return {
            **{name: torch.cat(parts) for name, parts in tokens.items()},
            "anchors": torch.cat(anchors),
            "sequence_starts": torch.cat(sequence_starts),
        }
