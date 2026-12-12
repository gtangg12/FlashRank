"""Multi-sample speculative decoding with proposal selection (Section 1)."""

import torch

from flashrank.decoding.decoder import DecodeResult, StageTimer, synchronized_time, truncate_at_stop
from flashrank.decoding.decoder_speculative_verifier import verify_block
from flashrank.decoding.sampling import SamplingSettings, sample_tokens, sampling_probabilities
from flashrank.models.arbitrator import Arbitrator, ProposalPool
from flashrank.models.drafter_meanflow import MeanFlowDrafter
from flashrank.models.target import FrozenTarget, truncate_cache


class ProposalProjector:
    """Turns standardized proposal final features into the distributions q_i that are sampled."""

    def __init__(self, target: FrozenTarget, drafter: MeanFlowDrafter, sampling: SamplingSettings):
        self.target = target
        self.drafter = drafter
        self.sampling = sampling

    def __call__(self, final_features: torch.Tensor) -> torch.Tensor:
        logits = self.target.logits(self.drafter.unstandardize(final_features))
        return sampling_probabilities(logits, self.sampling)


class SpeculativeDecoder:
    """Drafts several candidates per round, picks one, then samples and verifies a single block.

    The newest token of every round, the anchor, has been sampled but not yet run through the
    target. It is fed together with the draft, so one target pass scores the whole block. A
    round with block_length = 3 in which the third draft token is rejected:

        target input    anchor   x_1      x_2      x_3
        target output   p_1      p_2      p_3      p_4
        judges          x_1      x_2      x_3      (bonus)
        outcome         accept   accept   reject

    The cache keeps anchor, x_1, and x_2. The next anchor is sampled from max(p_3 - q_3, 0),
    normalized; had all three tokens passed, it would be sampled from p_4.
    """

    def __init__(
        self,
        target: FrozenTarget,
        drafter: MeanFlowDrafter,
        sampling: SamplingSettings,
        num_candidates: int = 1,
        arbitrator: Arbitrator | None = None,
    ):
        if num_candidates > 1 and arbitrator is None:
            raise ValueError("Choosing among several candidates requires an arbitrator")
        self.target = target
        self.drafter = drafter
        self.sampling = sampling
        self.num_candidates = num_candidates
        self.arbitrator = arbitrator
        self.project = ProposalProjector(target, drafter, sampling)

    def propose(
        self,
        encoded_input_features: torch.Tensor,
        anchor: torch.Tensor,
        generator: torch.Generator | None,
        timer: StageTimer,
    ) -> torch.Tensor:
        """Generates candidates and returns the chosen proposal distribution.

        Args:
            encoded_input_features: Encoded input features of the positions before the anchor,
                with shape (n, width) and n at most `context_window`.
            anchor: Newest token, with shape (1,).
            generator: Source of randomness.
            timer: Stage timer.

        Returns:
            Proposal distributions with shape (block_length, V). No draft token has been
            sampled yet.
        """
        with timer.measure("draft"):
            context = self.drafter.build_context(
                encoded_input_features[None], self.target.embed(anchor)
            )
            noise = torch.randn(
                self.num_candidates,
                self.drafter.block_length,
                self.drafter.hidden_size,
                device=anchor.device,
                generator=generator,
            )
            final_features = self.drafter.generate(noise, context)
        with timer.measure("select"):
            chosen = final_features[0]
            if self.num_candidates > 1:
                pool = ProposalPool(context, final_features[None], self.project, generator)
                chosen = final_features[self.arbitrator.select(pool)[0]]
        with timer.measure("project"):
            return self.project(chosen)

    @torch.inference_mode()
    def decode(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        stop_token_ids: list[int],
        generator: torch.Generator | None = None,
        profile: bool = False,
    ) -> DecodeResult:
        """Continues a prompt with the target's sampling distribution.

        Args:
            prompt_ids: Prompt with shape (S,).
            max_new_tokens: Length limit.
            stop_token_ids: Tokens that end generation.
            generator: Source of randomness on the target's device.
            profile: Whether to time each stage, which slows decoding.

        Returns:
            New tokens with accepted lengths and timings.
        """
        device = self.target.device
        window = self.drafter.context_window
        timer = StageTimer(device, profile)
        start = synchronized_time(device)
        cache = self.target.new_cache()
        input_features = torch.zeros(0, self.target.input_features_size, device=device)
        if len(prompt_ids) > 1:
            output = self.target.run(prompt_ids[None, :-1], cache)
            input_features = output.input_features[0, -window:]
        encoded_input_features = self.drafter.encode_input_features(input_features)
        prefill_end = synchronized_time(device)

        anchor = prompt_ids[-1:]
        token_ids: list[int] = []
        accepted_lengths: list[int] = []
        finished = False
        while not finished:
            draft_probs = self.propose(encoded_input_features, anchor, generator, timer)
            with timer.measure("verify"):
                draft = sample_tokens(draft_probs, generator)
                verified_length = cache.get_seq_length()
                output = self.target.run(torch.cat([anchor, draft])[None], cache)
                target_probs = sampling_probabilities(
                    self.target.logits(output.final_features[0]), self.sampling
                )
                verification = verify_block(draft, target_probs, draft_probs, generator)
            accepted = verification.accepted_length
            truncate_cache(cache, verified_length + 1 + accepted)
            newest = self.drafter.encode_input_features(output.input_features[0, : accepted + 1])
            encoded_input_features = torch.cat([encoded_input_features, newest])[-window:]
            anchor = draft.new_tensor([verification.next_token])
            accepted_lengths.append(accepted)
            token_ids += [*draft[:accepted].tolist(), verification.next_token]
            token_ids, finished = truncate_at_stop(token_ids, max_new_tokens, stop_token_ids)
        return DecodeResult(
            token_ids=token_ids,
            accepted_lengths=accepted_lengths,
            num_target_passes=len(accepted_lengths),
            prefill_seconds=prefill_end - start,
            decode_seconds=synchronized_time(device) - prefill_end,
            stage_seconds=dict(timer.seconds),
        )
