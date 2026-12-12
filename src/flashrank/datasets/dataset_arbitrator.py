"""Monte Carlo accepted lengths of drafter proposals, the arbitrator's labels (Section 3.2)."""

from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tqdm import tqdm
from transformers import DynamicCache

from flashrank.config.experiment import Experiment
from flashrank.datasets.dataset_drafter import DrafterDataset
from flashrank.datasets.download import file_sha256
from flashrank.decoding.decoder_speculative import ProposalProjector
from flashrank.decoding.decoder_speculative_verifier import (
    acceptance_probabilities,
    expected_accepted_length,
)
from flashrank.decoding.sampling import SamplingSettings, sample_tokens, sampling_probabilities
from flashrank.models.drafter_meanflow import MeanFlowDrafter
from flashrank.models.target import FrozenTarget, branch_cache


@dataclass(frozen=True)
class ArbitratorDataset:
    """Proposals of the frozen drafter and the accepted lengths they achieved.

    Attributes:
        sequence_index: Source sequence of each prefix, with shape (num_prefixes,).
        context_hidden_states: Prefixes encoded by the drafter, with shape
            (num_prefixes, context_window + 1, width).
        context_mask: True for real positions, with shape (num_prefixes, context_window + 1).
        proposal_final_features: Standardized final features of each candidate, with shape
            (num_prefixes, num_candidates, block_length, D).
        entropy: Summed token entropy of each candidate, with shape
            (num_prefixes, num_candidates).
        accepted_lengths: Expected accepted length of each sampled block, with shape
            (num_prefixes, num_candidates, blocks_per_candidate).
        drafter_sha256: Digest of the drafter that generated the proposals.
    """

    sequence_index: torch.Tensor
    context_hidden_states: torch.Tensor
    context_mask: torch.Tensor
    proposal_final_features: torch.Tensor
    entropy: torch.Tensor
    accepted_lengths: torch.Tensor
    drafter_sha256: str

    def __len__(self) -> int:
        return len(self.sequence_index)

    def tensors(self) -> dict[str, torch.Tensor]:
        """Returns every tensor field by name."""
        return {name: value for name, value in vars(self).items() if name != "drafter_sha256"}

    def subset(self, selection: torch.Tensor, device: str | torch.device) -> "ArbitratorDataset":
        """Returns the selected prefixes, moved to `device`."""
        tensors = {name: value[selection].to(device) for name, value in self.tensors().items()}
        return ArbitratorDataset(**tensors, drafter_sha256=self.drafter_sha256)

    def save(self, path: Path) -> None:
        save_file(self.tensors(), path, metadata={"drafter_sha256": self.drafter_sha256})

    @classmethod
    def load(cls, path: Path, drafter_sha256: str) -> "ArbitratorDataset":
        """Loads a dataset, refusing one collected with a different drafter."""
        with safe_open(path, framework="pt") as handle:
            if handle.metadata()["drafter_sha256"] != drafter_sha256:
                raise ValueError(f"{path} was collected with a different drafter; collect it again")
            tensors = {name: handle.get_tensor(name) for name in handle.keys()}
        return cls(**tensors, drafter_sha256=drafter_sha256)


@torch.inference_mode()
def estimate_accepted_lengths(
    target: FrozenTarget,
    sampling: SamplingSettings,
    cache: DynamicCache,
    prefix_length: int,
    anchor: torch.Tensor,
    draft_probs: torch.Tensor,
    blocks_per_candidate: int,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Samples blocks from each proposal and scores them with the target, Eq. 12.

    Accept and reject draws are integrated out exactly, so only token sampling adds noise. All
    blocks are scored in one batched pass that shares the prefix cache:

        cache     [ positions 0 .. prefix_length - 1 ]
        block 1     shared prefix   + [ anchor, x_1, ..., x_{block_length - 1} ]
        block 2     shared prefix   + [ anchor, y_1, ..., y_{block_length - 1} ]
        ...

    Args:
        target: Frozen target.
        sampling: Settings used for both distributions.
        cache: Cache of one sequence covering at least `prefix_length` positions.
        prefix_length: Number of positions before the anchor.
        anchor: Newest prefix token, with shape (1,).
        draft_probs: Proposal distributions of each candidate, with shape
            (num_candidates, block_length, V).
        blocks_per_candidate: Number of blocks sampled from each candidate.
        generator: Source of randomness.

    Returns:
        Expected accepted length of every sampled block, with shape
        (num_candidates, blocks_per_candidate). Averaging over blocks estimates R(c, z).
    """
    num_candidates = draft_probs.shape[0]
    num_blocks = num_candidates * blocks_per_candidate
    draft_probs = draft_probs.repeat_interleave(blocks_per_candidate, dim=0)
    drafts = sample_tokens(draft_probs, generator)
    # The last draft token only conditions the bonus distribution, which labels ignore.
    inputs = torch.cat([anchor.expand(num_blocks, 1), drafts[:, :-1]], dim=1)
    branches = branch_cache(cache, prefix_length, num_blocks)
    final_features = target.run(inputs, branches, collect_features=False).final_features
    target_probs = sampling_probabilities(target.logits(final_features), sampling)
    acceptance = acceptance_probabilities(drafts, target_probs, draft_probs)
    return expected_accepted_length(acceptance).view(num_candidates, blocks_per_candidate)


@torch.inference_mode()
def collect_dataset_arbitrator(
    experiment: Experiment,
    target: FrozenTarget,
    drafter: MeanFlowDrafter,
    split: str,
    num_prefixes: int,
    blocks_per_candidate: int,
) -> ArbitratorDataset:
    """Labels the candidates of `num_prefixes` random prefixes from one split.

    Args:
        experiment: Supplies the seed, sampling settings, and dataset folders.
        target: Frozen target that scores the sampled blocks.
        drafter: Frozen drafter that generates the candidates.
        split: Folder of the drafter dataset to draw prefixes from.
        num_prefixes: Number of prefixes to label.
        blocks_per_candidate: Number of blocks sampled from each candidate.

    Returns:
        The labelled candidates.
    """
    config = experiment.config.dataset_arbitrator
    device = target.device
    generator = torch.Generator(device).manual_seed(experiment.config.seed)
    dataset = DrafterDataset(
        experiment.dataset_drafter_dir / split, drafter.block_length, drafter.context_window
    )
    project = ProposalProjector(target, drafter, experiment.sampling)
    order = torch.randperm(
        len(dataset), generator=torch.Generator().manual_seed(experiment.config.seed)
    )
    # Sorting groups prefixes of one sequence, so each sequence is prefilled once.
    chosen = order[:num_prefixes].sort().values.tolist()
    columns = {
        name: []
        for name in (
            "sequence_index",
            "context_hidden_states",
            "context_mask",
            "proposal_final_features",
            "entropy",
            "accepted_lengths",
        )
    }
    cached_sequence, cache = None, None
    for index in tqdm(chosen, desc=f"{split} labels"):
        sequence_index, anchor_position = dataset.anchors[index].tolist()
        if sequence_index != cached_sequence:
            cached_sequence, cache = sequence_index, target.new_cache()
            token_ids = dataset.sequence(sequence_index).token_ids.to(device)
            target.run(token_ids[None], cache, collect_features=False)
        example = dataset[index]
        anchor = token_ids[anchor_position][None]
        context = drafter.build_context(
            drafter.encode_input_features(example["input_features"][None].to(device)),
            target.embed(anchor),
            example["mask"][None].to(device),
        )
        noise = torch.randn(
            config.num_candidates,
            drafter.block_length,
            drafter.hidden_size,
            device=device,
            generator=generator,
        )
        final_features = drafter.generate(noise, context)
        draft_probs = project(final_features)
        accepted_lengths = estimate_accepted_lengths(
            target,
            experiment.sampling,
            cache,
            anchor_position,
            anchor,
            draft_probs,
            blocks_per_candidate,
            generator,
        )
        columns["sequence_index"].append(torch.tensor(sequence_index))
        columns["context_hidden_states"].append(context.hidden_states[0].cpu())
        columns["context_mask"].append(context.mask[0].cpu())
        columns["proposal_final_features"].append(final_features.to(torch.float16).cpu())
        columns["entropy"].append(torch.special.entr(draft_probs).sum(dim=(-2, -1)).cpu())
        columns["accepted_lengths"].append(accepted_lengths.cpu())
    return ArbitratorDataset(
        **{name: torch.stack(values) for name, values in columns.items()},
        drafter_sha256=file_sha256(experiment.drafter_path),
    )
