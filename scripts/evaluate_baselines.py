"""Rerun the published DFlash and FlashMap drafters under this repository's protocol.

Both run in process from their submodules, on the same prompts, seeds, sampling settings, and
stopping rules as `evaluate_decoding.py`. EAGLE-3 needs its own environment and is not run
here.
"""

import argparse
import sys
import time

import torch
from transformers import AutoTokenizer

from flashrank.config.experiment import (
    REPOSITORY_ROOT,
    Experiment,
    add_experiment_arguments,
    open_experiment,
)
from flashrank.decoding.decoder import DecodeResult
from flashrank.decoding.decoder_autoregressive import AutoregressiveDecoder
from flashrank.evaluation.benchmark import REFERENCE_METHOD, run_benchmark, summarize
from flashrank.models.target import FrozenTarget

for submodule in ("dflash", "flashmap"):
    sys.path.append(str(REPOSITORY_ROOT / "third_party" / submodule))


class DFlashBaseline:
    """Single-pass block drafter."""

    def __init__(self, experiment: Experiment, target: FrozenTarget, checkpoint: str):
        from dflash.model import DFlashDraftModel

        self.target = target
        self.sampling = experiment.sampling
        self.max_new_tokens = experiment.config.evaluation.max_new_tokens
        self.drafter = DFlashDraftModel.from_pretrained(
            experiment.checkpoint_dir / checkpoint, attn_implementation="sdpa", dtype=torch.bfloat16
        )
        self.drafter.to(target.device).eval()

    def decode(self, prompt_ids: torch.Tensor, generator: torch.Generator) -> DecodeResult:
        from dflash.model import dflash_generate

        # DFlash draws from the global generator.
        torch.manual_seed(generator.initial_seed())
        result = dflash_generate(
            self.drafter,
            self.target.model,
            prompt_ids[None],
            self.max_new_tokens,
            self.target.stop_token_ids,
            temperature=self.sampling.temperature,
            top_p=self.sampling.top_p,
            top_k=self.sampling.top_k,
            return_stats=True,
        )
        return DecodeResult(
            token_ids=result.output_ids[0, len(prompt_ids) :].tolist(),
            # DFlash counts the replacement or bonus token as well.
            accepted_lengths=[length - 1 for length in result.acceptance_lengths],
            num_target_passes=len(result.acceptance_lengths),
            prefill_seconds=result.time_to_first_token,
            decode_seconds=result.time_per_output_token * result.num_output_tokens,
        )


class FlashMapBaseline:
    """One- or two-step flow-map drafter."""

    def __init__(
        self, experiment: Experiment, target: FrozenTarget, checkpoint: str, num_steps: int
    ):
        from flashmap import FlashMapDraftModel

        if experiment.sampling.top_k or experiment.sampling.top_p < 1:
            raise ValueError("FlashMap's reference decoder supports temperature only")
        self.target = target
        self.sampling = experiment.sampling
        self.max_new_tokens = experiment.config.evaluation.max_new_tokens
        self.num_steps = num_steps
        self.drafter = FlashMapDraftModel.from_pretrained(
            experiment.checkpoint_dir / checkpoint, dtype=torch.bfloat16
        )
        self.drafter.to(target.device).eval()

    def decode(self, prompt_ids: torch.Tensor, generator: torch.Generator) -> DecodeResult:
        torch.cuda.synchronize()
        start = time.perf_counter()
        # Its reference decoder does not report prefill separately, so time prefill alone.
        self.target.run(prompt_ids[None], self.target.new_cache(), collect_features=False)
        torch.cuda.synchronize()
        prefill_end = time.perf_counter()
        result = self.drafter.spec_generate(
            self.target.model,
            prompt_ids[None],
            max_new_tokens=self.max_new_tokens,
            temperature=self.sampling.temperature,
            num_steps=self.num_steps,
            stop_token_ids=self.target.stop_token_ids,
            generator=generator,
        )
        torch.cuda.synchronize()
        total_seconds = time.perf_counter() - prefill_end
        prefill_seconds = prefill_end - start
        return DecodeResult(
            token_ids=result.sequences[0, len(prompt_ids) :].tolist(),
            accepted_lengths=[length - 1 for length in result.acceptance_lengths],
            num_target_passes=len(result.acceptance_lengths),
            prefill_seconds=prefill_seconds,
            decode_seconds=total_seconds - prefill_seconds,
        )


def evaluate(experiment: Experiment, dflash: str | None, flashmap: str | None) -> None:
    target = experiment.load_target()
    tokenizer = AutoTokenizer.from_pretrained(experiment.target_path)
    reference = AutoregressiveDecoder(target, experiment.sampling)
    methods = {
        REFERENCE_METHOD: lambda prompt_ids, generator: reference.decode(
            prompt_ids,
            experiment.config.evaluation.max_new_tokens,
            target.stop_token_ids,
            generator,
        )
    }
    if dflash:
        methods["dflash"] = DFlashBaseline(experiment, target, dflash).decode
    if flashmap:
        for num_steps in (1, 2):
            methods[f"flashmap ({num_steps} step)"] = FlashMapBaseline(
                experiment, target, flashmap, num_steps
            ).decode
    results_dir = experiment.output_dir / "results"
    table = summarize(
        run_benchmark(experiment, tokenizer, methods, results_dir / "baselines.jsonl")
    )
    (results_dir / "baselines.md").write_text(table + "\n")
    print(table)


def main():
    parser = argparse.ArgumentParser(
        description="Rerun the published DFlash and FlashMap drafters under this protocol.",
    )
    add_experiment_arguments(parser, needs_data=True)
    parser.add_argument(
        "--dflash",
        default=None,
        help="DFlash checkpoint folder under checkpoint_dir, such as dflash_qwen3_8b.",
    )
    parser.add_argument(
        "--flashmap",
        default=None,
        help="FlashMap checkpoint folder under checkpoint_dir, such as flashmap_qwen3_8b.",
    )
    args = parser.parse_args()

    evaluate(open_experiment(args), args.dflash, args.flashmap)


if __name__ == "__main__":
    main()
