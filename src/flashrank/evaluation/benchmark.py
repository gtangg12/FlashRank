"""Shared protocol for timing decoders on the same prompts, seeds, and limits."""

import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from flashrank.config.experiment import Experiment
from flashrank.datasets.prompts import encode_prompt, load_task_prompts
from flashrank.decoding.decoder import DecodeResult
from flashrank.evaluation.bootstrap import clustered_interval

Decode = Callable[[torch.Tensor, torch.Generator], DecodeResult]
REFERENCE_METHOD = "autoregressive"


def run_benchmark(
    experiment: Experiment, tokenizer, methods: dict[str, Decode], path: Path
) -> list[dict]:
    """Decodes every prompt with every method and logs one record per run.

    Methods alternate within a prompt, so slow drift in GPU speed affects all of them.

    Args:
        experiment: Supplies tasks, prompt counts, and seeds.
        tokenizer: Target tokenizer.
        methods: Decoding function per method name.
        path: JSON Lines file that receives the records.

    Returns:
        The records.
    """
    config = experiment.config.evaluation
    path.parent.mkdir(parents=True, exist_ok=True)
    records = []
    warm = False
    with path.open("w") as handle:
        for task in config.tasks:
            prompts = load_task_prompts(
                task, experiment.data_dir, config.num_prompts, experiment.config.seed
            )
            for prompt_index, message in enumerate(tqdm(prompts, desc=task)):
                prompt_ids = torch.tensor(encode_prompt(tokenizer, message), device="cuda")
                if not warm:
                    for decode in methods.values():
                        decode(prompt_ids, torch.Generator("cuda").manual_seed(0))
                    warm = True
                for seed in config.seeds:
                    for method, decode in methods.items():
                        torch.cuda.reset_peak_memory_stats()
                        result = decode(prompt_ids, torch.Generator("cuda").manual_seed(seed))
                        record = {
                            "method": method,
                            "task": task,
                            "prompt": prompt_index,
                            "seed": seed,
                            "num_tokens": len(result.token_ids),
                            "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9,
                            **asdict(result),
                        }
                        records.append(record)
                        handle.write(json.dumps(record) + "\n")
    return records


def summarize(records: list[dict]) -> str:
    """Formats accepted lengths and decoding speed as a Markdown table.

    Args:
        records: Output of `run_benchmark`.

    Returns:
        One row per method. Intervals are 95% bootstrap intervals over prompts.
    """
    methods = list(dict.fromkeys(record["method"] for record in records))
    speeds = {}
    lines = [
        "| Method | E[L] | Tokens/s (95% CI) | Speedup | Peak memory (GB) |",
        "|---|---|---|---|---|",
    ]
    for method in methods:
        rows = [record for record in records if record["method"] == method]
        prompts = np.array([f"{row['task']}/{row['prompt']}" for row in rows])
        tokens = np.array([row["num_tokens"] for row in rows], dtype=float)
        seconds = np.array([row["decode_seconds"] for row in rows])
        speeds[method], low, high = clustered_interval(tokens, seconds, prompts)
        lengths = [length for row in rows for length in row["accepted_lengths"]]
        accepted = f"{np.mean(lengths):.2f}" if lengths else "n/a"
        memory = max(row["peak_memory_gb"] for row in rows)
        speedup = (
            f"{speeds[method] / speeds[REFERENCE_METHOD]:.2f}x"
            if REFERENCE_METHOD in speeds
            else "n/a"
        )
        lines.append(
            f"| {method} | {accepted} | {speeds[method]:.1f} ({low:.1f}, {high:.1f}) "
            f"| {speedup} | {memory:.2f} |"
        )
    return "\n".join(lines)
