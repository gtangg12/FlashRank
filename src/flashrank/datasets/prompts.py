"""Training prompts and the paper's nine evaluation tasks."""

import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from datasets import load_dataset
from transformers import PreTrainedTokenizerBase

MATH_TEMPLATE = "{}\nPlease reason step by step, and put your final answer within \\boxed{{}}."
CODE_TEMPLATE = (
    "Write a solution to the following problem and make sure that it passes the tests:\n"
    "```python\n{}\n```"
)


@dataclass(frozen=True)
class PromptTask:
    """Location of a task's files and how a row becomes a user message."""

    files: str
    format_row: Callable[[dict], str]


def _format_alpaca(row: dict) -> str:
    return f"{row['instruction']}\n\n{row['input']}" if row["input"] else row["instruction"]


def _format_livecodebench(row: dict) -> str:
    starter = (
        f"\n\nStarter code:\n```python\n{row['starter_code']}\n```" if row["starter_code"] else ""
    )
    return f"Solve this problem in Python.\n\n{row['question_content']}{starter}"


TASKS = {
    "gsm8k": PromptTask(
        files="gsm8k/main/test-*.parquet",
        format_row=lambda row: MATH_TEMPLATE.format(row["question"]),
    ),
    "math500": PromptTask(
        files="math500/test.jsonl",
        format_row=lambda row: MATH_TEMPLATE.format(row["problem"]),
    ),
    "aime25": PromptTask(
        files="aime25/test.jsonl",
        format_row=lambda row: MATH_TEMPLATE.format(row["problem"]),
    ),
    "mbpp": PromptTask(
        files="mbpp/sanitized/test-*.parquet",
        format_row=lambda row: row["prompt"],
    ),
    "humaneval": PromptTask(
        files="humaneval/openai_humaneval/test-*.parquet",
        format_row=lambda row: CODE_TEMPLATE.format(row["prompt"]),
    ),
    "livecodebench": PromptTask(
        files="livecodebench/test6.jsonl",
        format_row=_format_livecodebench,
    ),
    "mt_bench": PromptTask(
        files="mt_bench/raw/question.jsonl",
        format_row=lambda row: row["prompt"][0],
    ),
    "alpaca": PromptTask(
        files="alpaca/data/train-*.parquet",
        format_row=_format_alpaca,
    ),
    "arena_hard": PromptTask(
        files="arena_hard/data/arena-hard-v2.0/question.jsonl",
        format_row=lambda row: row["prompt"],
    ),
}


def load_rows(pattern: Path):
    """Loads local Parquet or JSON Lines files as one dataset."""
    file_format = "parquet" if pattern.suffix == ".parquet" else "json"
    return load_dataset(file_format, data_files=str(pattern), split="train")


def load_task_prompts(task: str, data_dir: Path, num_prompts: int, seed: int) -> list[str]:
    """Draws evaluation prompts without replacement.

    Args:
        task: Key of `TASKS`.
        data_dir: Folder holding the downloaded datasets.
        num_prompts: Number of prompts; smaller tasks return all they have.
        seed: Seed of the draw.

    Returns:
        User messages.
    """
    rows = load_rows(data_dir / TASKS[task].files)
    indices = random.Random(seed).sample(range(len(rows)), min(num_prompts, len(rows)))
    return [TASKS[task].format_row(rows[index]) for index in indices]


def load_training_prompts(data_dir: Path, seed: int):
    """Yields the first user turn of shuffled Open-PerfectBlend conversations."""
    rows = load_rows(data_dir / "open_perfectblend/data/train-*.parquet")
    order = random.Random(seed).sample(range(len(rows)), len(rows))
    for index in order:
        for turn in rows[index]["conversations"]:
            if turn["from"] == "human":
                yield turn["value"]
                break


def encode_prompt(tokenizer: PreTrainedTokenizerBase, message: str) -> list[int]:
    """Applies the chat template with thinking disabled, as the baselines do."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": message}],
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
    )["input_ids"]
