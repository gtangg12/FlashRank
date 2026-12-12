"""Sample responses from the target and collect the features the drafter trains on."""

import argparse
import json

from flashrank.config.experiment import Experiment, add_experiment_arguments, open_experiment
from flashrank.datasets.dataset_drafter_utils import collect_dataset_drafter


def collect(experiment: Experiment) -> None:
    if experiment.dataset_drafter_dir.exists():
        raise SystemExit(
            f"{experiment.dataset_drafter_dir} already exists; remove it to collect again"
        )
    print(json.dumps(collect_dataset_drafter(experiment), indent=2))


def main():
    parser = argparse.ArgumentParser(
        description="Sample responses from the target and collect the drafter dataset.",
    )
    add_experiment_arguments(parser, needs_data=True)
    args = parser.parse_args()

    collect(open_experiment(args))


if __name__ == "__main__":
    main()
