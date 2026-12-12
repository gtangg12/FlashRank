"""Measure accepted length and speed of the paper's ablations (the "Ours" rows of Table 2)."""

import argparse
from functools import partial

from transformers import AutoTokenizer

from flashrank.config.experiment import Experiment, add_experiment_arguments, open_experiment
from flashrank.datasets.download import file_sha256
from flashrank.decoding.decoder_autoregressive import AutoregressiveDecoder
from flashrank.decoding.decoder_speculative import SpeculativeDecoder
from flashrank.evaluation.benchmark import REFERENCE_METHOD, run_benchmark, summarize
from flashrank.models.arbitrator_entropy import EntropyArbitrator
from flashrank.models.arbitrator_learned import LearnedArbitrator
from flashrank.models.arbitrator_random import RandomArbitrator
from flashrank.models.drafter_meanflow import MeanFlowDrafter


def evaluate(experiment: Experiment, profile: bool) -> None:
    config = experiment.config.evaluation
    target = experiment.load_target()
    tokenizer = AutoTokenizer.from_pretrained(experiment.target_path)
    drafter = MeanFlowDrafter.load(experiment.drafter_path, target.device)
    arbitrators = {
        "random": RandomArbitrator(),
        "heuristic": EntropyArbitrator(),
        "learned": LearnedArbitrator.load(
            experiment.arbitrator_path, file_sha256(experiment.drafter_path), target.device
        ),
    }
    decoders = {"single": SpeculativeDecoder(target, drafter, experiment.sampling)}
    for name, arbitrator in arbitrators.items():
        for num_candidates in config.candidate_counts:
            decoders[f"{name} (M={num_candidates})"] = SpeculativeDecoder(
                target, drafter, experiment.sampling, num_candidates, arbitrator
            )

    limits = {"max_new_tokens": config.max_new_tokens, "stop_token_ids": target.stop_token_ids}
    methods = {
        REFERENCE_METHOD: lambda prompt_ids, generator: AutoregressiveDecoder(
            target, experiment.sampling
        ).decode(prompt_ids, generator=generator, **limits)
    }
    for name, decoder in decoders.items():
        methods[name] = partial(_decode, decoder, limits, profile)

    name = "decoding_profile" if profile else "decoding"
    results_dir = experiment.output_dir / "results"
    records = run_benchmark(experiment, tokenizer, methods, results_dir / f"{name}.jsonl")
    table = summarize(records)
    if profile:
        table += "\n\n" + summarize_stages(records)
    (results_dir / f"{name}.md").write_text(table + "\n")
    print(table)


def _decode(decoder, limits, profile, prompt_ids, generator):
    return decoder.decode(prompt_ids, generator=generator, profile=profile, **limits)


def summarize_stages(records: list[dict]) -> str:
    """Formats milliseconds per round for each decoding stage."""
    stages = ["draft", "select", "project", "verify"]
    lines = [f"| Method | {' | '.join(stages)} |", "|---" * (len(stages) + 1) + "|"]
    for method in dict.fromkeys(record["method"] for record in records):
        runs = [record for record in records if record["method"] == method]
        if not runs[0]["stage_seconds"]:
            continue
        num_rounds = sum(len(run["accepted_lengths"]) for run in runs)
        costs = (1e3 * sum(run["stage_seconds"][s] for run in runs) / num_rounds for s in stages)
        lines.append(f"| {method} | {' | '.join(f'{cost:.2f} ms' for cost in costs)} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Measure accepted length and speed of the speculative decoding ablations.",
    )
    add_experiment_arguments(parser, needs_data=True)
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Time each decoding stage. The added synchronization slows decoding.",
    )
    args = parser.parse_args()

    evaluate(open_experiment(args), args.profile)


if __name__ == "__main__":
    main()
