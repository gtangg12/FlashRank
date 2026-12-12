"""Target-only decoding, the reference for every speedup."""

import torch

from flashrank.decoding.decoder import DecodeResult, synchronized_time, truncate_at_stop
from flashrank.decoding.sampling import SamplingSettings, sample_tokens, sampling_probabilities
from flashrank.models.target import FrozenTarget


class AutoregressiveDecoder:
    """Samples one token per target pass."""

    def __init__(self, target: FrozenTarget, sampling: SamplingSettings):
        self.target = target
        self.sampling = sampling

    @torch.inference_mode()
    def decode(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        stop_token_ids: list[int],
        generator: torch.Generator | None = None,
    ) -> DecodeResult:
        """Continues a prompt. See `SpeculativeDecoder.decode` for the arguments."""
        device = self.target.device
        start = synchronized_time(device)
        cache = self.target.new_cache()
        if len(prompt_ids) > 1:
            self.target.run(prompt_ids[None, :-1], cache, collect_features=False)
        prefill_end = synchronized_time(device)

        token_ids: list[int] = []
        newest = prompt_ids[-1:]
        finished = False
        while not finished:
            output = self.target.run(newest[None], cache, collect_features=False)
            logits = self.target.logits(output.final_features[0, -1])
            probabilities = sampling_probabilities(logits, self.sampling)
            newest = sample_tokens(probabilities, generator).view(1)
            token_ids.append(int(newest))
            finished = token_ids[-1] in stop_token_ids or len(token_ids) == max_new_tokens
        token_ids, _ = truncate_at_stop(token_ids, max_new_tokens, stop_token_ids)
        return DecodeResult(
            token_ids=token_ids,
            accepted_lengths=[],
            num_target_passes=len(token_ids),
            prefill_seconds=prefill_end - start,
            decode_seconds=synchronized_time(device) - prefill_end,
        )
