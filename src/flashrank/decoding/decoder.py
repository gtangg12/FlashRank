"""Results and timing shared by the decoders."""

import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch


@dataclass
class DecodeResult:
    """Generated tokens and the cost of generating them.

    Attributes:
        token_ids: New tokens, truncated at the stop token or length limit.
        accepted_lengths: Accepted draft tokens L in each round, before truncation.
        num_target_passes: Target forward passes after the prompt.
        prefill_seconds: Time spent on the prompt.
        decode_seconds: Time spent on everything after the prompt.
        stage_seconds: Time per decoding stage, when profiling.
    """

    token_ids: list[int]
    accepted_lengths: list[int]
    num_target_passes: int
    prefill_seconds: float
    decode_seconds: float
    stage_seconds: dict[str, float] = field(default_factory=dict)


def synchronized_time(device: torch.device) -> float:
    """Reads the clock after pending GPU work has finished."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


class StageTimer:
    """Accumulates time per stage. Synchronizing slows decoding, so it is off by default."""

    def __init__(self, device: torch.device, enabled: bool):
        self.device = device
        self.enabled = enabled
        self.seconds: dict[str, float] = defaultdict(float)

    @contextmanager
    def measure(self, stage: str) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        start = synchronized_time(self.device)
        yield
        self.seconds[stage] += synchronized_time(self.device) - start


def truncate_at_stop(
    token_ids: list[int], max_new_tokens: int, stop_token_ids: list[int]
) -> tuple[list[int], bool]:
    """Cuts generated tokens at the first stop token or the length limit.

    Args:
        token_ids: Tokens generated so far.
        max_new_tokens: Length limit.
        stop_token_ids: Tokens that end generation; the first one is kept.

    Returns:
        The kept tokens and whether generation is finished.
    """
    kept = token_ids[:max_new_tokens]
    for position, token_id in enumerate(kept):
        if token_id in stop_token_ids:
            return kept[: position + 1], True
    return kept, len(kept) == max_new_tokens
