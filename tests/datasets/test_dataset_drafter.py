import torch

from flashrank.datasets.dataset_drafter import (
    DrafterBatchDataset,
    DrafterDataset,
    TargetSequence,
    gather_blocks,
    save_shard,
)


def make_sequence(length: int, prompt_length: int, offset: int) -> TargetSequence:
    """Position j of every tensor stores offset + j, which makes alignment visible."""
    values = offset + torch.arange(length)
    return TargetSequence(values, values[:, None].float(), values[:, None].float(), prompt_length)


def make_dataset(tmp_path) -> DrafterDataset:
    save_shard(tmp_path / "shard_00000.safetensors", [make_sequence(8, 3, 0)])
    save_shard(
        tmp_path / "shard_00001.safetensors",
        [make_sequence(4, 4, 100), make_sequence(7, 2, 200)],
    )
    return DrafterDataset(tmp_path, block_length=2, context_window=4)


def test_blocks_align_with_anchor(tmp_path):
    dataset = make_dataset(tmp_path)
    example = dataset[0]
    assert example["anchor"] == 2
    assert example["mask"].tolist() == [False, False, True, True]
    assert example["input_features"][2:, 0].tolist() == [0, 1]
    # Final features at position j predict token j + 1, so the block starts at the anchor.
    assert example["block_final_features"][:, 0].tolist() == [2, 3]
    assert example["block_tokens"].tolist() == [3, 4]


def test_anchors_stay_inside_responses(tmp_path):
    dataset = make_dataset(tmp_path)
    anchors = [dataset[index]["anchor"].item() for index in range(len(dataset))]
    # The response-free sequence in the second shard is too short to hold a block.
    assert anchors == [2, 3, 4, 5, 201, 202, 203, 204]


def test_one_token_prompt_anchors_at_position_zero(tmp_path):
    save_shard(tmp_path / "shard_00000.safetensors", [make_sequence(5, 1, 0)])
    dataset = DrafterDataset(tmp_path, block_length=2, context_window=4)
    assert dataset.anchors[:, 1].tolist() == [0, 1, 2]
    example = dataset[0]
    assert not example["mask"].any()
    assert example["block_tokens"].tolist() == [1, 2]
    batch = DrafterBatchDataset(dataset, 1, 4, 8, seed=0)[0]
    assert 0 in batch["anchors"].tolist()


def test_channel_statistics_span_shards(tmp_path):
    statistics = make_dataset(tmp_path).channel_statistics()
    values = torch.cat([torch.arange(8), 100 + torch.arange(4), 200 + torch.arange(7)]).float()
    torch.testing.assert_close(statistics["final_features_mean"], values.mean()[None])
    torch.testing.assert_close(statistics["input_features_std"], values.std(correction=0)[None])


def test_batches_contain_the_same_blocks_as_the_dataset(tmp_path):
    dataset = make_dataset(tmp_path)
    expected = {int(dataset[index]["anchor"]): dataset[index] for index in range(len(dataset))}
    seen = set()
    for batch in DrafterBatchDataset(dataset, 20, 3, 4, seed=0):
        anchors, starts = batch.pop("anchors"), batch.pop("sequence_starts")
        blocks = gather_blocks(batch, anchors, starts, 2, 4)
        for example, anchor in enumerate(blocks["anchor"].tolist()):
            seen.add(anchor)
            mask = blocks["mask"][example]
            assert mask.tolist() == expected[anchor]["mask"].tolist()
            for name in ("block_final_features", "block_tokens"):
                assert blocks[name][example].tolist() == expected[anchor][name].tolist()
            context = expected[anchor]["input_features"]
            assert blocks["input_features"][example][mask].tolist() == context[mask].tolist()
    assert seen == set(expected)
