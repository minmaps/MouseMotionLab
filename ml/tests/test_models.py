from __future__ import annotations

import torch

from mousemotion.models.diffusion import GaussianDiffusion1D, project_zero_sum
from mousemotion.models.duration import DurationMixtureNetwork
from mousemotion.models.unet1d import ConditionalUNet1D
from mousemotion.tasks import DURATION_CONDITION_DIM, NUM_TASKS, TRAJECTORY_CONDITION_DIM


def test_projection_is_zero_sum_and_masked() -> None:
    values = torch.randn(2, 2, 16)
    mask = torch.zeros(2, 16)
    mask[0, :8] = 1
    mask[1, :12] = 1

    projected = project_zero_sum(values, mask)

    torch.testing.assert_close(projected[0, :, :8].sum(dim=-1), torch.zeros(2), atol=1e-6, rtol=0)
    torch.testing.assert_close(projected[1, :, :12].sum(dim=-1), torch.zeros(2), atol=1e-6, rtol=0)
    assert torch.count_nonzero(projected[0, :, 8:]) == 0


def test_tiny_diffusion_sampling_is_seeded() -> None:
    model = ConditionalUNet1D(channels=(8, 16, 32), embedding_dim=32)
    diffusion = GaussianDiffusion1D(model, steps=20)
    condition = torch.zeros(1, 4)
    mask = torch.ones(1, 32)
    first_generator = torch.Generator().manual_seed(123)
    second_generator = torch.Generator().manual_seed(123)

    first = diffusion.sample(condition, mask, sampling_steps=4, generator=first_generator)
    second = diffusion.sample(condition, mask, sampling_steps=4, generator=second_generator)

    torch.testing.assert_close(first, second)
    torch.testing.assert_close(first.sum(dim=-1), torch.zeros(1, 2), atol=1e-5, rtol=0)


def test_tiny_diffusion_can_overfit_a_fixed_batch() -> None:
    torch.manual_seed(11)
    model = ConditionalUNet1D(channels=(8, 16, 32), embedding_dim=32)
    diffusion = GaussianDiffusion1D(model, steps=10)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    clean = project_zero_sum(torch.randn(2, 2, 32), torch.ones(2, 32))
    condition = torch.randn(2, 4)
    mask = torch.ones(2, 32)

    def fixed_loss() -> torch.Tensor:
        return diffusion.training_loss(
            clean,
            condition,
            mask,
            generator=torch.Generator().manual_seed(1234),
        )

    initial = float(fixed_loss().detach())
    for _ in range(30):
        optimizer.zero_grad(set_to_none=True)
        loss = fixed_loss()
        loss.backward()
        optimizer.step()
    final = float(fixed_loss().detach())

    assert final < initial * 0.5


def test_v2_deep_unet_attention_kinematic_loss_and_cfg_sampling() -> None:
    torch.manual_seed(7)
    model = ConditionalUNet1D(
        condition_dim=TRAJECTORY_CONDITION_DIM,
        channels=(8, 16, 24, 32),
        embedding_dim=32,
        num_tasks=NUM_TASKS,
        use_attention=True,
        use_phase_channel=True,
        kernel_size=5,
    )
    diffusion = GaussianDiffusion1D(
        model,
        steps=20,
        position_loss_weight=0.25,
        velocity_loss_weight=0.15,
        cfg_dropout=0.15,
        context_dropout=0.25,
    )
    mask = torch.zeros(2, 64)
    mask[0, :40] = 1.0
    mask[1, :52] = 1.0
    clean = project_zero_sum(torch.randn(2, 2, 64), mask)
    condition = torch.randn(2, TRAJECTORY_CONDITION_DIM)
    task_id = torch.tensor([2, 5], dtype=torch.long)

    loss = diffusion.training_loss(
        clean,
        condition,
        mask,
        task_id=task_id,
        generator=torch.Generator().manual_seed(99),
    )
    assert torch.isfinite(loss)
    loss.backward()

    sampled = diffusion.sample(
        condition[:1],
        mask[:1],
        task_id=task_id[:1],
        sampling_steps=5,
        guidance_scale=1.6,
        generator=torch.Generator().manual_seed(55),
    )
    assert sampled.shape == (1, 2, 64)
    torch.testing.assert_close(sampled[0, :, :40].sum(dim=-1), torch.zeros(2), atol=1e-5, rtol=0)
    assert torch.count_nonzero(sampled[0, :, 40:]) == 0


def test_v2_duration_network_supports_task_embeddings() -> None:
    network = DurationMixtureNetwork(
        condition_dim=DURATION_CONDITION_DIM,
        hidden_dim=32,
        components=4,
        num_tasks=NUM_TASKS,
        num_layers=3,
    )
    condition = torch.randn(4, DURATION_CONDITION_DIM)
    task_id = torch.tensor([0, 1, 3, 5], dtype=torch.long)
    log_duration = torch.log(torch.tensor([120.0, 210.0, 310.0, 180.0]))
    loss = network.negative_log_likelihood(condition, log_duration, task_id=task_id)
    assert torch.isfinite(loss)
    samples = network.sample(
        condition[:1], task_id=task_id[:1], generator=torch.Generator().manual_seed(1)
    )
    assert 20.0 <= float(samples.item()) <= 1_000.0
