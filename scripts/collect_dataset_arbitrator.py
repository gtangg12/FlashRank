"""Label frozen-drafter proposals with accepted lengths estimated by the target (Section 3.2)."""

import argparse

from flashrank.config.experiment import Experiment, add_experiment_arguments, open_experiment
from flashrank.datasets.dataset_arbitrator import collect_dataset_arbitrator
from flashrank.models.drafter_meanflow import MeanFlowDrafter


def collect(experiment: Experiment) -> None:
    config = experiment.config.dataset_arbitrator
    target = experiment.load_target()
    drafter = MeanFlowDrafter.load(experiment.drafter_path, target.device)
    experiment.dataset_arbitrator_dir.mkdir(parents=True, exist_ok=True)
    for split, num_prefixes, blocks_per_candidate in (
        ("arbitrator", config.num_prefixes, config.blocks_per_candidate),
        ("validation", config.num_validation_prefixes, config.validation_blocks_per_candidate),
    ):
        dataset = collect_dataset_arbitrator(
            experiment, target, drafter, split, num_prefixes, blocks_per_candidate
        )
        dataset.save(experiment.dataset_arbitrator_dir / f"{split}.safetensors")
        expected = dataset.accepted_lengths.mean(dim=-1)
        print(
            f"{split}: {len(expected)} prefixes, mean accepted length {expected.mean():.3f}, "
            f"spread across candidates {expected.std(dim=1).mean():.3f}"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Label frozen-drafter proposals with accepted lengths from the target.",
    )
    add_experiment_arguments(parser)
    args = parser.parse_args()

    collect(open_experiment(args))


if __name__ == "__main__":
    main()
