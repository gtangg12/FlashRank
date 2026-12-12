"""Train the arbitrator to predict accepted draft lengths (Eq. 13)."""

import argparse

import torch

from flashrank.config.experiment import (
    Experiment,
    add_experiment_arguments,
    append_record,
    open_experiment,
)
from flashrank.datasets.dataset_arbitrator import ArbitratorDataset
from flashrank.datasets.download import file_sha256
from flashrank.models.arbitrator_learned import LearnedArbitrator
from flashrank.models.attention_context import DraftContext


@torch.inference_mode()
def validate(arbitrator: LearnedArbitrator, dataset: ArbitratorDataset) -> dict[str, float]:
    """Measures regression error and the labelled length of the chosen candidates."""
    context = DraftContext(dataset.context_hidden_states, dataset.context_mask)
    predictions = arbitrator(context, dataset.proposal_final_features.float())
    labels = dataset.accepted_lengths.mean(dim=-1)
    chosen = labels.gather(1, predictions.argmax(dim=1, keepdim=True))
    return {
        "squared_error": (predictions - labels).square().mean().item(),
        "chosen_length": chosen.mean().item(),
        "mean_length": labels.mean().item(),
    }


def train(experiment: Experiment) -> None:
    config = experiment.config.arbitrator_training
    device = "cuda"
    drafter_sha256 = file_sha256(experiment.drafter_path)
    dataset = ArbitratorDataset.load(
        experiment.dataset_arbitrator_dir / "arbitrator.safetensors", drafter_sha256
    )
    # Early stopping uses its own prompts, so the validation split stays untouched.
    sequences = dataset.sequence_index.unique()
    held_out = sequences[
        torch.randperm(len(sequences))[: round(config.early_stopping_fraction * len(sequences))]
    ]
    is_held_out = torch.isin(dataset.sequence_index, held_out)
    training = dataset.subset(~is_held_out, device)
    stopping = dataset.subset(is_held_out, device)
    training_lengths = training.accepted_lengths.mean(dim=-1)

    arbitrator = LearnedArbitrator(
        hidden_size=dataset.proposal_final_features.shape[-1],
        context_width=dataset.context_hidden_states.shape[-1],
        block_length=dataset.proposal_final_features.shape[-2],
        **experiment.config.arbitrator,
    ).to(device)
    num_parameters = sum(parameter.numel() for parameter in arbitrator.parameters())
    print(f"{len(training)} prefixes, {num_parameters / 1e6:.2f}M arbitrator parameters")
    optimizer = torch.optim.AdamW(
        arbitrator.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, 1e-3, total_iters=config.warmup_steps)
    experiment.arbitrator_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = experiment.arbitrator_path.parent / "training_log.jsonl"
    log_path.unlink(missing_ok=True)

    best_error = float("inf")
    for step in range(1, config.num_steps + 1):
        indices = torch.randint(len(training), (config.batch_size,), device=device)
        context = DraftContext(
            training.context_hidden_states[indices], training.context_mask[indices]
        )
        predictions = arbitrator(context, training.proposal_final_features[indices].float())
        loss = (predictions - training_lengths[indices]).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        warmup.step()
        if step % config.validate_every == 0 or step == config.num_steps:
            record = {"step": step, "loss": loss.item(), **validate(arbitrator, stopping)}
            append_record(log_path, record)
            print(record, flush=True)
            if record["squared_error"] < best_error:
                best_error = record["squared_error"]
                arbitrator.save(experiment.arbitrator_path, drafter_sha256)


def main():
    parser = argparse.ArgumentParser(
        description="Train the arbitrator to predict accepted draft lengths.",
    )
    add_experiment_arguments(parser)
    args = parser.parse_args()

    train(open_experiment(args))


if __name__ == "__main__":
    main()
