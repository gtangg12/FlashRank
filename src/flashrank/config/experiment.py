"""Command-line arguments, output locations, and seeding shared by the experiment scripts."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from omegaconf import DictConfig

from flashrank.config.config import load_config
from flashrank.decoding.sampling import SamplingSettings
from flashrank.models.target import FrozenTarget

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class Experiment:
    """One configuration and the folders it reads from and writes to."""

    config: DictConfig
    output_dir: Path
    data_dir: Path | None
    checkpoint_dir: Path

    @property
    def dataset_drafter_dir(self) -> Path:
        return self.output_dir / "dataset_drafter"

    @property
    def dataset_arbitrator_dir(self) -> Path:
        return self.output_dir / "dataset_arbitrator"

    @property
    def drafter_path(self) -> Path:
        return self.output_dir / "drafter" / "drafter.pt"

    @property
    def arbitrator_path(self) -> Path:
        return self.output_dir / "arbitrator" / "arbitrator.pt"

    @property
    def target_path(self) -> Path:
        return self.checkpoint_dir / self.config.target.checkpoint

    @property
    def sampling(self) -> SamplingSettings:
        return SamplingSettings(**self.config.sampling)

    def load_target(self) -> FrozenTarget:
        target = self.config.target
        return FrozenTarget.from_checkpoint(
            self.target_path, target.num_feature_layers, target.dtype
        )


def add_experiment_arguments(parser: argparse.ArgumentParser, needs_data: bool = False) -> None:
    """Adds the arguments that every experiment script accepts.

    Args:
        parser: Parser of the calling script.
        needs_data: Whether the script reads the downloaded datasets.
    """
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Experiment YAML file, such as configs/qwen3_0.6b.yaml.",
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=Path,
        required=True,
        help="Directory holding the downloaded target checkpoints.",
    )
    if needs_data:
        parser.add_argument(
            "--data_dir",
            type=Path,
            required=True,
            help="Directory holding the downloaded datasets.",
        )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Directory for datasets, models, and results. Defaults to outputs/<config name>.",
    )
    parser.add_argument(
        "--overrides",
        nargs="*",
        default=[],
        help="Configuration overrides such as drafter.depth=6.",
    )


def open_experiment(arguments: argparse.Namespace) -> Experiment:
    """Loads the configuration, seeds PyTorch, and resolves folders."""
    config = load_config(arguments.config, arguments.overrides)
    torch.manual_seed(config.seed)
    torch.set_float32_matmul_precision("high")
    return Experiment(
        config=config,
        output_dir=arguments.output_dir or REPOSITORY_ROOT / "outputs" / arguments.config.stem,
        data_dir=getattr(arguments, "data_dir", None),
        checkpoint_dir=arguments.checkpoint_dir,
    )


def append_record(path: Path, record: dict) -> None:
    """Adds one JSON line to a log."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(record) + "\n")
