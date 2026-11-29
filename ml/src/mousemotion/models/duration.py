from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as functional


class _ResidualMlpBlock(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.linear1 = nn.Linear(hidden_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, values: Tensor) -> Tensor:
        hidden = functional.silu(self.linear1(self.norm(values)))
        return values + self.linear2(functional.silu(hidden))


class DurationMixtureNetwork(nn.Module):
    def __init__(
        self,
        condition_dim: int = 3,
        hidden_dim: int = 64,
        components: int = 5,
        *,
        num_tasks: int = 0,
        task_embedding_dim: int = 16,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.condition_dim = condition_dim
        self.components = components
        self.num_tasks = num_tasks
        self.task_embedding_dim = task_embedding_dim if num_tasks > 0 else 0
        self.num_layers = num_layers

        if num_tasks > 0:
            self.task_embedding: nn.Embedding | None = nn.Embedding(num_tasks, task_embedding_dim)
            input_dim = condition_dim + task_embedding_dim
            self.input_projection = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.SiLU(),
            )
            self.blocks = nn.ModuleList(
                [_ResidualMlpBlock(hidden_dim) for _ in range(max(1, num_layers - 1))]
            )
            self.backbone = nn.Identity()
        else:
            # Preserve exact legacy v1 layer keys (backbone, output) so existing
            # schemaVersion=1 safetensors checkpoints load without modification.
            self.task_embedding = None
            self.input_projection = nn.Identity()
            self.blocks = nn.ModuleList()
            self.backbone = nn.Sequential(
                nn.Linear(condition_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
            )
        self.output = nn.Linear(hidden_dim, components * 3)

    def forward(
        self,
        condition: Tensor,
        task_id: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if self.task_embedding is not None:
            if task_id is None:
                task_id = torch.zeros(
                    condition.shape[0], dtype=torch.long, device=condition.device
                )
            embedded_task = self.task_embedding(task_id.long())
            hidden = self.input_projection(torch.cat((condition, embedded_task), dim=-1))
            for block in self.blocks:
                hidden = block(hidden)
            parameters = self.output(hidden)
        else:
            parameters = self.output(self.backbone(condition))
        logits, means, log_scales = parameters.chunk(3, dim=-1)
        return logits, means, log_scales.clamp(min=-5.0, max=2.5)

    def negative_log_likelihood(
        self,
        condition: Tensor,
        log_duration: Tensor,
        task_id: Tensor | None = None,
    ) -> Tensor:
        logits, means, log_scales = self(condition, task_id=task_id)
        target = log_duration.unsqueeze(-1)
        inverse_scale = torch.exp(-log_scales)
        component_log_probability = (
            -0.5 * ((target - means) * inverse_scale).square()
            - log_scales
            - 0.5 * math.log(2.0 * math.pi)
        )
        mixture_log_probability = torch.logsumexp(
            functional.log_softmax(logits, dim=-1) + component_log_probability,
            dim=-1,
        )
        return -mixture_log_probability.mean()

    @torch.no_grad()
    def sample(
        self,
        condition: Tensor,
        *,
        task_id: Tensor | None = None,
        generator: torch.Generator | None = None,
        minimum_ms: float = 20.0,
        maximum_ms: float = 1_000.0,
    ) -> Tensor:
        logits, means, log_scales = self(condition, task_id=task_id)
        component = torch.multinomial(
            functional.softmax(logits, dim=-1),
            num_samples=1,
            generator=generator,
        )
        selected_mean = means.gather(-1, component).squeeze(-1)
        selected_scale = log_scales.exp().gather(-1, component).squeeze(-1)
        noise = torch.randn(
            selected_mean.shape,
            dtype=selected_mean.dtype,
            device=selected_mean.device,
            generator=generator,
        )
        duration = torch.exp(selected_mean + selected_scale * noise)
        return duration.clamp(min=minimum_ms, max=maximum_ms)
