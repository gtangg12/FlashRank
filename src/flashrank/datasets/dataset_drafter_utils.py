"""Sampling target responses and collecting the drafter dataset (Section 3.1)."""

import json
import random
from itertools import islice

import torch
from omegaconf import DictConfig
from tqdm import tqdm
from transformers import AutoTokenizer

from flashrank.config.experiment import Experiment
from flashrank.datasets.dataset_drafter import TargetSequence, save_shard
from flashrank.datasets.prompts import encode_prompt, load_training_prompts
from flashrank.models.target import FrozenTarget


def select_prompts(experiment: Experiment, tokenizer) -> list[list[int]]:
    """Encodes the first `num_prompts` shuffled prompts that fit the length limit."""
    config = experiment.config.dataset_drafter
    encoded = (
        encode_prompt(tokenizer, message)
        for message in load_training_prompts(experiment.data_dir, experiment.config.seed)
    )
    fitting = (token_ids for token_ids in encoded if len(token_ids) <= config.max_prompt_tokens)
    return list(islice(fitting, config.num_prompts))


def assign_splits(prompts: list[list[int]], config: DictConfig) -> dict[str, list[list[int]]]:
    """Divides prompts among the drafter, the arbitrator, and validation."""
    num_arbitrator = round(config.dataset_drafter.arbitrator_fraction * len(prompts))
    num_validation = round(config.dataset_drafter.validation_fraction * len(prompts))
    held_out = num_arbitrator + num_validation
    return {
        "validation": prompts[:num_validation],
        "arbitrator": prompts[num_validation:held_out],
        "drafter": prompts[held_out:],
    }


@torch.inference_mode()
def sample_responses(
    target: FrozenTarget, prompts: list[list[int]], pad_token_id: int, experiment: Experiment
) -> list[list[int]]:
    """Continues a batch of prompts with the configured sampling law."""
    longest = max(map(len, prompts))
    padded = [[pad_token_id] * (longest - len(prompt)) + prompt for prompt in prompts]
    mask = [[0] * (longest - len(prompt)) + [1] * len(prompt) for prompt in prompts]
    sampling = experiment.sampling
    if sampling.temperature > 0:
        law = {
            "do_sample": True,
            "temperature": sampling.temperature,
            "top_k": sampling.top_k,
            "top_p": sampling.top_p,
        }
    else:
        law = {"do_sample": False}
    output = target.model.generate(
        input_ids=torch.tensor(padded, device=target.device),
        attention_mask=torch.tensor(mask, device=target.device),
        max_new_tokens=experiment.config.dataset_drafter.max_new_tokens,
        pad_token_id=pad_token_id,
        **law,
    )
    responses = []
    for response in output[:, longest:].tolist():
        stops = [i for i, token in enumerate(response) if token in target.stop_token_ids]
        responses.append(response[: stops[0] + 1] if stops else response)
    return responses


@torch.inference_mode()
def compute_features(
    target: FrozenTarget, prompts: list[list[int]], responses: list[list[int]]
) -> list[TargetSequence]:
    """Runs the target on right-padded full sequences and moves its features to the CPU."""
    sequences = [prompt + response for prompt, response in zip(prompts, responses, strict=True)]
    lengths = torch.tensor([len(sequence) for sequence in sequences])
    token_ids = torch.zeros(len(sequences), int(lengths.max()), dtype=torch.long)
    for padded, sequence in zip(token_ids, sequences, strict=True):
        padded[: len(sequence)] = torch.tensor(sequence)
    mask = torch.arange(token_ids.shape[1]) < lengths[:, None]
    output = target.run(token_ids.to(target.device), attention_mask=mask.to(target.device))
    final_features, input_features = output.final_features.cpu(), output.input_features.cpu()
    return [
        TargetSequence(
            token_ids[index, :length].clone(),
            final_features[index, :length].clone(),
            input_features[index, :length].clone(),
            len(prompts[index]),
        )
        for index, length in enumerate(lengths.tolist())
    ]


def collect_dataset_drafter(experiment: Experiment) -> dict[str, dict[str, int]]:
    """Writes feature shards for the drafter, arbitrator, and validation splits.

    Args:
        experiment: Supplies the target, prompts, sampling law, and output folder.

    Returns:
        Sequence and token counts per split, also written to `summary.json`.
    """
    config = experiment.config.dataset_drafter
    tokenizer = AutoTokenizer.from_pretrained(experiment.target_path)
    target = experiment.load_target()

    summary = {}
    for split, prompts in assign_splits(
        select_prompts(experiment, tokenizer), experiment.config
    ).items():
        directory = experiment.dataset_drafter_dir / split
        directory.mkdir(parents=True)
        prompts.sort(key=len)
        batch_size = config.generation_batch_size
        batches = [prompts[i : i + batch_size] for i in range(0, len(prompts), batch_size)]
        random.Random(experiment.config.seed).shuffle(batches)
        pending: list[TargetSequence] = []
        num_shards = num_tokens = num_response_tokens = 0
        for index, batch in enumerate(tqdm(batches, desc=split)):
            responses = sample_responses(target, batch, tokenizer.pad_token_id, experiment)
            pending += compute_features(target, batch, responses)
            num_tokens += sum(map(len, batch)) + sum(map(len, responses))
            num_response_tokens += sum(map(len, responses))
            if len(pending) >= config.sequences_per_shard or index == len(batches) - 1:
                save_shard(directory / f"shard_{num_shards:05d}.safetensors", pending)
                num_shards += 1
                pending = []
        summary[split] = {
            "sequences": len(prompts),
            "tokens": num_tokens,
            "response_tokens": num_response_tokens,
        }
    (experiment.dataset_drafter_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
