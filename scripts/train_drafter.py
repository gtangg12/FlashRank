"""Train the one-step MeanFlow drafter on the drafter dataset (Section 3.1)."""

import argparse
import copy
import time

import torch
from torch.utils.data import DataLoader

from flashrank.config.experiment import (
    Experiment,
    add_experiment_arguments,
    append_record,
    open_experiment,
)
from flashrank.datasets.dataset_drafter import DrafterBatchDataset, DrafterDataset, gather_blocks
from flashrank.decoding.decoder_speculative import ProposalProjector
from flashrank.decoding.sampling import sampling_probabilities
from flashrank.models.attention_context import DraftContext
from flashrank.models.drafter_meanflow import MeanFlowDrafter
from flashrank.models.drafter_meanflow_loss import meanflow_loss, sample_flow_times
from flashrank.models.target import FrozenTarget


def prepare_blocks(
    drafter: MeanFlowDrafter, target: FrozenTarget, batch: dict[str, torch.Tensor]
) -> tuple[dict[str, torch.Tensor], DraftContext]:
    """Cuts examples on the GPU and encodes their prefixes.

    Input features are encoded before the windows are cut, so overlapping windows share that
    work.
    """
    tokens = {name: value.to(target.device, non_blocking=True) for name, value in batch.items()}
    anchors, sequence_starts = tokens.pop("anchors"), tokens.pop("sequence_starts")
    tokens["input_features"] = drafter.encode_input_features(tokens["input_features"])
    blocks = gather_blocks(
        tokens, anchors, sequence_starts, drafter.block_length, drafter.context_window
    )
    context = drafter.build_context(
        blocks["input_features"], target.embed(blocks["anchor"]), blocks["mask"]
    )
    return blocks, context


@torch.inference_mode()
def validate(
    drafter: MeanFlowDrafter, target: FrozenTarget, project: ProposalProjector, batches: list[dict]
) -> dict[str, float]:
    """Compares one proposal per prefix with the target along the cached response.

    `overlap_i` is the acceptance probability of block position i given that the earlier
    tokens are the cached ones. Their cumulative product sums to `path_accepted_length`, a
    cheap proxy for E[L] that needs no target pass.
    """
    generator = torch.Generator(target.device).manual_seed(0)
    overlaps = []
    for batch in batches:
        blocks, context = prepare_blocks(drafter, target, batch)
        shape = blocks["block_final_features"].shape
        noise = torch.randn(shape, device=target.device, generator=generator)
        proposals = project(drafter.generate(noise, context))
        target_probs = sampling_probabilities(
            target.logits(blocks["block_final_features"]), project.sampling
        )
        overlaps.append(torch.minimum(proposals, target_probs).sum(dim=-1))
    overlap = torch.cat(overlaps)
    return {
        "path_accepted_length": overlap.cumprod(dim=1).sum(dim=1).mean().item(),
        "overlap_first": overlap[:, 0].mean().item(),
        "overlap_last": overlap[:, -1].mean().item(),
    }


def train(experiment: Experiment) -> None:
    config = experiment.config.drafter_training
    drafter_config = experiment.config.drafter
    target = experiment.load_target()
    device = target.device

    def open_split(split: str) -> DrafterDataset:
        return DrafterDataset(
            experiment.dataset_drafter_dir / split,
            drafter_config.block_length,
            drafter_config.context_window,
        )

    training_set, validation_set = open_split("drafter"), open_split("validation")
    drafter = MeanFlowDrafter(
        hidden_size=target.hidden_size,
        input_features_size=target.input_features_size,
        **drafter_config,
    ).to(device)
    for name, value in training_set.channel_statistics().items():
        getattr(drafter, name).copy_(value)
    average = copy.deepcopy(drafter).eval().requires_grad_(False)
    num_parameters = sum(parameter.numel() for parameter in drafter.parameters())
    print(f"{len(training_set)} training examples, {num_parameters / 1e6:.1f}M drafter parameters")

    loader = DataLoader(
        DrafterBatchDataset(
            training_set,
            config.num_steps,
            config.sequences_per_batch,
            config.blocks_per_sequence,
            experiment.config.seed,
        ),
        batch_size=None,
        num_workers=config.num_workers,
        pin_memory=True,
    )
    # One fixed set of 2048 examples, with few per sequence to cover many prompts.
    validation_batches = list(DrafterBatchDataset(validation_set, 16, 64, 2, seed=0))
    optimizer = torch.optim.AdamW(
        drafter.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay, fused=True
    )
    schedule = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        [
            torch.optim.lr_scheduler.LinearLR(optimizer, 1e-3, total_iters=config.warmup_steps),
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, max(config.num_steps - config.warmup_steps, 1)
            ),
        ],
        milestones=[config.warmup_steps],
    )
    project = ProposalProjector(target, average, experiment.sampling)
    experiment.drafter_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = experiment.drafter_path.parent / "training_log.jsonl"
    log_path.unlink(missing_ok=True)

    running_loss = torch.zeros((), device=device)
    start = time.perf_counter()
    for step, batch in enumerate(loader, start=1):
        blocks, context = prepare_blocks(drafter, target, batch)
        final_features = drafter.standardize(blocks["block_final_features"])
        start_time, end_time = sample_flow_times(
            len(final_features),
            config.interval_fraction,
            config.time_logit_mean,
            config.time_logit_std,
            device,
        )
        # Full precision: autocast does not support the forward-mode derivative in the loss.
        loss = meanflow_loss(
            drafter,
            final_features,
            torch.randn_like(final_features),
            start_time,
            end_time,
            context,
            config.adaptive_weight_power,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(drafter.parameters(), config.gradient_clip)
        optimizer.step()
        schedule.step()
        # A short ramp keeps the random initialization out of the average.
        decay = min(config.ema_decay, (1 + step) / (10 + step))
        with torch.no_grad():
            torch._foreach_lerp_(list(average.parameters()), list(drafter.parameters()), 1 - decay)
        running_loss += loss.detach()
        if step % config.validate_every == 0 or step == config.num_steps:
            record = {
                "step": step,
                "loss": running_loss.item() / ((step - 1) % config.validate_every + 1),
                "seconds": time.perf_counter() - start,
                **validate(average, target, project, validation_batches),
            }
            running_loss.zero_()
            append_record(log_path, record)
            print(record, flush=True)
            average.save(experiment.drafter_path)


def main():
    parser = argparse.ArgumentParser(
        description="Train the one-step MeanFlow drafter on the drafter dataset.",
    )
    add_experiment_arguments(parser)
    args = parser.parse_args()

    train(open_experiment(args))


if __name__ == "__main__":
    main()
