import torch


def test_context_padding_does_not_change_proposals(drafter):
    generator = torch.Generator().manual_seed(0)
    input_features = torch.randn(
        1, 2, drafter.hyperparameters["input_features_size"], generator=generator
    )
    anchor = torch.randn(1, drafter.hidden_size, generator=generator)
    noise = torch.randn(3, drafter.block_length, drafter.hidden_size, generator=generator)
    padded = torch.cat([torch.full_like(input_features, 7.0), input_features], dim=1)
    mask = torch.tensor([[False, False, True, True]])
    short = drafter.generate(
        noise, drafter.build_context(drafter.encode_input_features(input_features), anchor)
    )
    long = drafter.generate(
        noise, drafter.build_context(drafter.encode_input_features(padded), anchor, mask)
    )
    torch.testing.assert_close(short, long, atol=1e-5, rtol=1e-4)


def test_candidates_are_independent_of_pool_size(drafter):
    generator = torch.Generator().manual_seed(0)
    input_features = torch.randn(
        1, 4, drafter.hyperparameters["input_features_size"], generator=generator
    )
    context = drafter.build_context(
        drafter.encode_input_features(input_features), torch.zeros(1, drafter.hidden_size)
    )
    noise = torch.randn(4, drafter.block_length, drafter.hidden_size, generator=generator)
    together = drafter.generate(noise, context)
    alone = drafter.generate(noise[2:3], context)
    torch.testing.assert_close(together[2:3], alone, atol=1e-5, rtol=1e-4)


def test_save_and_load_round_trip(drafter, tmp_path):
    drafter.save(tmp_path / "drafter.pt")
    loaded = type(drafter).load(tmp_path / "drafter.pt")
    for name, value in drafter.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], value)


def test_candidates_follow_their_own_prefix(drafter):
    generator = torch.Generator().manual_seed(0)
    input_features = torch.randn(
        2, 3, drafter.hyperparameters["input_features_size"], generator=generator
    )
    anchors = torch.randn(2, drafter.hidden_size, generator=generator)
    noise = torch.randn(4, drafter.block_length, drafter.hidden_size, generator=generator)
    both = drafter.generate(
        noise, drafter.build_context(drafter.encode_input_features(input_features), anchors)
    )
    second = drafter.generate(
        noise[2:],
        drafter.build_context(drafter.encode_input_features(input_features[1:]), anchors[1:]),
    )
    torch.testing.assert_close(both[2:], second, atol=1e-5, rtol=1e-4)
