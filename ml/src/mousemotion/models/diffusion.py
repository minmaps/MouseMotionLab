from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from mousemotion.tasks import OPTIONAL_CONTEXT_INDICES


def cosine_beta_schedule(steps: int, offset: float = 0.008) -> Tensor:
    phase = torch.linspace(0, steps, steps + 1, dtype=torch.float64) / steps
    cumulative = torch.cos(((phase + offset) / (1.0 + offset)) * math.pi * 0.5).square()
    cumulative = cumulative / cumulative[0]
    betas = 1.0 - cumulative[1:] / cumulative[:-1]
    return betas.clamp(0.0001, 0.999).float()


def project_zero_sum(values: Tensor, mask: Tensor) -> Tensor:
    if values.ndim != 3 or values.shape[1] != 2:
        raise ValueError("values must have shape (batch, 2, length).")
    if mask.shape != (values.shape[0], values.shape[2]):
        raise ValueError("mask must have shape (batch, length).")
    active = mask.unsqueeze(1).to(dtype=values.dtype)
    count = active.sum(dim=-1, keepdim=True).clamp_min(1.0)
    correction = (values * active).sum(dim=-1, keepdim=True) / count
    projected = (values - correction) * active
    last_index = (mask.sum(dim=-1, keepdim=True).long() - 1).clamp_min(0)
    last_index = last_index.unsqueeze(1).expand(-1, values.shape[1], -1)
    current_last = projected.gather(dim=-1, index=last_index)
    sum_without_last = projected.sum(dim=-1, keepdim=True) - current_last
    return projected.scatter(dim=-1, index=last_index, src=-sum_without_last)


class GaussianDiffusion1D(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        *,
        steps: int = 1_000,
        position_loss_weight: float = 0.0,
        velocity_loss_weight: float = 0.0,
        cfg_dropout: float = 0.0,
        context_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.model = model
        self.steps = steps
        self.position_loss_weight = float(position_loss_weight)
        self.velocity_loss_weight = float(velocity_loss_weight)
        self.cfg_dropout = float(cfg_dropout)
        self.context_dropout = float(context_dropout)

        betas = cosine_beta_schedule(steps)
        alphas = 1.0 - betas
        cumulative = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumulative", cumulative)
        self.register_buffer("sqrt_alphas_cumulative", torch.sqrt(cumulative))
        self.register_buffer("sqrt_one_minus_alphas_cumulative", torch.sqrt(1.0 - cumulative))

    def _supports_extended_conditioning(self) -> bool:
        return not getattr(self.model, "is_legacy_v1", True)

    def _predict_noise(
        self,
        values: Tensor,
        timesteps: Tensor,
        condition: Tensor,
        mask: Tensor,
        *,
        task_id: Tensor | None = None,
        drop_condition: Tensor | None = None,
    ) -> Tensor:
        if self._supports_extended_conditioning():
            return self.model(
                values,
                timesteps,
                condition,
                mask,
                task_id=task_id,
                drop_condition=drop_condition,
            )
        return self.model(values, timesteps, condition, mask)

    def training_loss(
        self,
        clean: Tensor,
        condition: Tensor,
        mask: Tensor,
        *,
        task_id: Tensor | None = None,
        generator: torch.Generator | None = None,
        apply_dropout: bool = True,
    ) -> Tensor:
        batch = clean.shape[0]
        timesteps = torch.randint(
            0,
            self.steps,
            (batch,),
            device=clean.device,
            generator=generator,
        )
        noise = torch.randn(
            clean.shape,
            dtype=clean.dtype,
            device=clean.device,
            generator=generator,
        )
        clean = project_zero_sum(clean, mask)
        noise = project_zero_sum(noise, mask)
        alpha = self.sqrt_alphas_cumulative[timesteps].view(batch, 1, 1)
        sigma = self.sqrt_one_minus_alphas_cumulative[timesteps].view(batch, 1, 1)
        noisy = project_zero_sum(alpha * clean + sigma * noise, mask)

        cond_input = condition
        task_input = task_id
        drop_condition: Tensor | None = None

        if apply_dropout and self._supports_extended_conditioning():
            if self.context_dropout > 0.0 and condition.shape[-1] > max(OPTIONAL_CONTEXT_INDICES):
                ctx_drop = (
                    torch.rand((batch,), device=clean.device, generator=generator)
                    < self.context_dropout
                )
                if ctx_drop.any():
                    cond_input = condition.clone()
                    for col in OPTIONAL_CONTEXT_INDICES:
                        cond_input[ctx_drop, col] = 0.0
                    if task_input is not None:
                        task_input = task_input.clone()
                        task_input[ctx_drop] = 0

            if self.cfg_dropout > 0.0:
                drop_condition = (
                    torch.rand((batch,), device=clean.device, generator=generator)
                    < self.cfg_dropout
                )

        prediction = self._predict_noise(
            noisy,
            timesteps,
            cond_input,
            mask,
            task_id=task_input,
            drop_condition=drop_condition,
        )
        active = mask.unsqueeze(1).to(dtype=prediction.dtype)
        squared_error = (prediction - noise).square() * active
        denominator = active.sum().clamp_min(1.0) * prediction.shape[1]
        loss = squared_error.sum() / denominator

        if self.position_loss_weight > 0.0 or self.velocity_loss_weight > 0.0:
            # SNR-weighted x0 reconstruction supervises trajectory arc/overshoot
            # and temporal smoothness primarily at low-to-moderate noise levels.
            snr_weight = self.alphas_cumulative[timesteps].view(batch, 1, 1)
            safe_alpha = alpha.clamp_min(0.1)
            x0_pred = (noisy - sigma * prediction) / safe_alpha
            x0_pred = project_zero_sum(x0_pred, mask)

            if self.position_loss_weight > 0.0:
                active_len = active.sum(dim=-1, keepdim=True).clamp_min(1.0)
                pos_clean = torch.cumsum(clean * active, dim=-1) / torch.sqrt(active_len)
                pos_pred = torch.cumsum(x0_pred * active, dim=-1) / torch.sqrt(active_len)
                pos_err = (pos_pred - pos_clean).square() * active * snr_weight
                loss = loss + self.position_loss_weight * (pos_err.sum() / denominator)

            if self.velocity_loss_weight > 0.0 and clean.shape[-1] > 1:
                pair_active = active[:, :, 1:] * active[:, :, :-1]
                pair_denom = pair_active.sum().clamp_min(1.0) * prediction.shape[1]
                diff_clean = clean[:, :, 1:] - clean[:, :, :-1]
                diff_pred = x0_pred[:, :, 1:] - x0_pred[:, :, :-1]
                vel_err = (diff_pred - diff_clean).square() * pair_active * snr_weight
                loss = loss + self.velocity_loss_weight * (vel_err.sum() / pair_denom)

        return loss

    @torch.no_grad()
    def sample(
        self,
        condition: Tensor,
        mask: Tensor,
        *,
        task_id: Tensor | None = None,
        sampling_steps: int = 50,
        guidance_scale: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        if not 1 <= sampling_steps <= self.steps:
            raise ValueError("sampling_steps must be within the diffusion schedule.")
        batch, length = mask.shape
        values = torch.randn(
            (batch, 2, length),
            dtype=condition.dtype,
            device=condition.device,
            generator=generator,
        )
        values = project_zero_sum(values, mask)
        schedule = (
            torch.linspace(
                self.steps - 1,
                0,
                sampling_steps,
                device=condition.device,
            )
            .round()
            .long()
        )
        schedule = torch.unique_consecutive(schedule)
        use_cfg = (
            self._supports_extended_conditioning()
            and abs(guidance_scale - 1.0) > 1e-4
            and getattr(self.model, "null_condition_embedding", None) is not None
        )

        for index, timestep in enumerate(schedule):
            t = int(timestep.item())
            timestep_batch = torch.full((batch,), t, device=condition.device, dtype=torch.long)
            if use_cfg:
                doubled_values = torch.cat((values, values), dim=0)
                doubled_t = torch.cat((timestep_batch, timestep_batch), dim=0)
                doubled_cond = torch.cat((condition, condition), dim=0)
                doubled_mask = torch.cat((mask, mask), dim=0)
                doubled_task = (
                    torch.cat((task_id, task_id), dim=0) if task_id is not None else None
                )
                drop_flags = torch.cat(
                    (
                        torch.zeros(batch, dtype=torch.bool, device=condition.device),
                        torch.ones(batch, dtype=torch.bool, device=condition.device),
                    ),
                    dim=0,
                )
                both = self._predict_noise(
                    doubled_values,
                    doubled_t,
                    doubled_cond,
                    doubled_mask,
                    task_id=doubled_task,
                    drop_condition=drop_flags,
                )
                eps_cond, eps_uncond = both.chunk(2, dim=0)
                predicted_noise = eps_uncond + guidance_scale * (eps_cond - eps_uncond)
            else:
                predicted_noise = self._predict_noise(
                    values, timestep_batch, condition, mask, task_id=task_id
                )

            alpha = self.alphas_cumulative[t]
            clean = (values - torch.sqrt(1.0 - alpha) * predicted_noise) / torch.sqrt(alpha)
            clean = clean.clamp(min=-8.0, max=8.0)
            clean = project_zero_sum(clean, mask)
            if index == len(schedule) - 1:
                values = clean
                break
            previous_timestep = int(schedule[index + 1].item())
            previous_alpha = self.alphas_cumulative[previous_timestep]
            values = (
                torch.sqrt(previous_alpha) * clean
                + torch.sqrt(1.0 - previous_alpha) * predicted_noise
            )
            values = project_zero_sum(values, mask)
        return project_zero_sum(values, mask)
