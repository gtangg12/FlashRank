"""Compare selection rules on matched candidate pools, including the offline oracle.

Half of each candidate's rollouts choose the oracle and the other half score every method, so
the oracle does not profit from its own sampling noise. No speed is measured here.
"""

import argparse
import json

import torch

from flashrank.config.experiment import Experiment, add_experiment_arguments, open_experiment
from flashrank.datasets.dataset_arbitrator import ArbitratorDataset
from flashrank.datasets.download import file_sha256
from flashrank.evaluation.bootstrap import clustered_interval
from flashrank.models.arbitrator_learned import LearnedArbitrator
from flashrank.models.attention_context import DraftContext


def evaluate(experiment: Experiment) -> None:
    drafter_sha256 = file_sha256(experiment.drafter_path)
    dataset = ArbitratorDataset.load(
        experiment.dataset_arbitrator_dir / "validation.safetensors", drafter_sha256
    )
    arbitrator = LearnedArbitrator.load(experiment.arbitrator_path, drafter_sha256, "cuda")
    half = dataset.accepted_lengths.shape[-1] // 2
    choosing = dataset.accepted_lengths[..., :half].mean(dim=-1)
    scoring = dataset.accepted_lengths[..., half:].mean(dim=-1)
    with torch.inference_mode():
        context = DraftContext(dataset.context_hidden_states.cuda(), dataset.context_mask.cuda())
        predictions = arbitrator(context, dataset.proposal_final_features.cuda().float()).cpu()
    clusters = dataset.sequence_index.numpy()

    results = []
    for num_candidates in experiment.config.evaluation.candidate_counts:
        pool = scoring[:, :num_candidates]

        def chosen_lengths(scores: torch.Tensor, pool=pool) -> torch.Tensor:
            return pool.gather(1, scores[:, : pool.shape[1]].argmax(dim=1, keepdim=True))[:, 0]

        lengths = {
            # The average over the pool is the exact expectation of a uniform choice.
            "random": pool.mean(dim=1),
            "heuristic": chosen_lengths(-dataset.entropy),
            "learned": chosen_lengths(predictions),
            "oracle": chosen_lengths(choosing),
        }
        for method, values in lengths.items():
            ones = torch.ones_like(values).numpy()
            expected, low, high = clustered_interval(values.numpy(), ones, clusters)
            gain, gain_low, gain_high = clustered_interval(
                (values - lengths["random"]).numpy(), ones, clusters
            )
            results.append(
                {
                    "method": method,
                    "num_candidates": num_candidates,
                    "expected_length": expected,
                    "expected_length_interval": [low, high],
                    "gain_over_random": gain,
                    "gain_over_random_interval": [gain_low, gain_high],
                    "regret": (lengths["oracle"] - values).mean().item(),
                }
            )

    path = experiment.output_dir / "results" / "selection.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2))
    print(f"{len(clusters)} prefixes from {len(set(clusters.tolist()))} prompts")
    print("| Method | M | E[L] (95% CI) | Gain over random (95% CI) | Regret |")
    print("|---|---|---|---|---|")
    for result in results:
        low, high = result["expected_length_interval"]
        gain_low, gain_high = result["gain_over_random_interval"]
        print(
            f"| {result['method']} | {result['num_candidates']} "
            f"| {result['expected_length']:.3f} ({low:.3f}, {high:.3f}) "
            f"| {result['gain_over_random']:+.3f} ({gain_low:+.3f}, {gain_high:+.3f}) "
            f"| {result['regret']:.3f} |"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Compare selection rules, including the offline oracle, on matched pools.",
    )
    add_experiment_arguments(parser)
    args = parser.parse_args()

    evaluate(open_experiment(args))


if __name__ == "__main__":
    main()
