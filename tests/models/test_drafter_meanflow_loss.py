import torch
from torch import nn

from flashrank.models.drafter_meanflow import MeanFlowDrafter
from flashrank.models.drafter_meanflow_loss import meanflow_loss, sample_flow_times


class PointMassVelocity(nn.Module):
    """Exact average velocity when every clean block equals `center`.

    Trajectories are then straight lines, so the average velocity is (A_t - center) / t.
    """

    def __init__(self, center: torch.Tensor):
        super().__init__()
        self.center = center

    def forward(self, noisy_final_features, start_time, end_time, context):
        return (noisy_final_features - self.center) / end_time[:, None, None]


def test_exact_average_velocity_has_zero_loss():
    generator = torch.Generator().manual_seed(0)
    center = torch.randn(2, 3, generator=generator)
    noise = torch.randn(16, 2, 3, generator=generator)
    start_time, end_time = sample_flow_times(16, 1.0, 0.0, 1.0, torch.device("cpu"), generator)
    model = PointMassVelocity(center)
    loss = meanflow_loss(model, center.expand(16, -1, -1), noise, start_time, end_time, None)
    assert loss.item() < 1e-8


def test_flow_times_are_ordered_with_requested_intervals():
    generator = torch.Generator().manual_seed(0)
    start_time, end_time = sample_flow_times(4000, 0.25, -0.4, 1.0, torch.device("cpu"), generator)
    assert (start_time <= end_time).all() and (start_time >= 0).all() and (end_time <= 1).all()
    assert abs((start_time < end_time).float().mean().item() - 0.25) < 0.03


def test_training_recovers_context_dependent_states():
    """One-step generation must learn which of two blocks the prefix calls for."""
    torch.manual_seed(0)
    drafter = MeanFlowDrafter(4, 4, 2, 2, width=32, depth=1, num_heads=2)
    blocks = torch.tensor([[[1.0, -1, 1, -1]] * 2, [[-1.0, 1, 1, 1]] * 2])
    labels = torch.randint(2, (64,))
    input_features = torch.stack([torch.ones(2, 4), -torch.ones(2, 4)])[labels]
    anchors = torch.zeros(64, 4)
    optimizer = torch.optim.Adam(drafter.parameters(), lr=3e-3)
    for _ in range(300):
        times = sample_flow_times(64, 0.25, 0.0, 1.0, torch.device("cpu"))
        context = drafter.build_context(drafter.encode_input_features(input_features), anchors)
        loss = meanflow_loss(drafter, blocks[labels], torch.randn(64, 2, 4), *times, context)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        context = drafter.build_context(drafter.encode_input_features(input_features), anchors)
        generated = drafter.generate(torch.randn(64, 2, 4), context)
    assert (generated - blocks[labels]).abs().mean().item() < 0.15
