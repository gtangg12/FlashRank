"""Download the pinned datasets and checkpoints, or verify copies that are already present."""

import argparse
import shlex
import sys
from pathlib import Path

from flashrank.datasets.download import SOURCES, download


def download_sources(
    data_dir: Path | None, checkpoint_dir: Path | None, names: list[str] | None
) -> None:
    """Downloads datasets into `data_dir` and checkpoints into `checkpoint_dir`.

    Args:
        data_dir: Directory for datasets; without it, datasets are skipped.
        checkpoint_dir: Directory for model checkpoints; without it, checkpoints are skipped.
        names: Sources to download; all of them when None.
    """
    parents = {"dataset": data_dir, "model": checkpoint_dir}
    known = {source.name for source in SOURCES}
    if names and set(names) - known:
        raise SystemExit(
            f"Unknown sources {sorted(set(names) - known)}; choose from {sorted(known)}"
        )
    if names:
        selected = [source for source in SOURCES if source.name in names]
    else:
        selected = [source for source in SOURCES if parents[source.repo_type] is not None]
    for source in selected:
        if parents[source.repo_type] is None:
            flag = "--data_dir" if source.repo_type == "dataset" else "--checkpoint_dir"
            raise SystemExit(f"{source.name} needs {flag}")
    command = shlex.join(["python", *sys.argv])
    for source in selected:
        download(source, parents[source.repo_type].expanduser().resolve(), command)


def main():
    parser = argparse.ArgumentParser(
        description="Download the pinned datasets and checkpoints, or verify existing copies.",
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=None,
        help="Directory for datasets. Datasets are skipped without it.",
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=Path,
        default=None,
        help="Directory for model checkpoints. Checkpoints are skipped without it.",
    )
    parser.add_argument(
        "--names",
        nargs="+",
        default=None,
        help="Download only these sources, such as gsm8k qwen3_0.6b.",
    )
    args = parser.parse_args()
    if args.data_dir is None and args.checkpoint_dir is None:
        parser.error("pass --data_dir, --checkpoint_dir, or both")

    download_sources(**vars(args))


if __name__ == "__main__":
    main()
