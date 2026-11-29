from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as functional


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dimension: int) -> None:
        super().__init__()
        if dimension < 4 or dimension % 2:
            raise ValueError("Time embedding dimension must be even and at least four.")
        self.dimension = dimension

    def forward(self, timesteps: Tensor) -> Tensor:
        half = self.dimension // 2
        frequency = torch.exp(
            torch.arange(half, device=timesteps.device, dtype=torch.float32)
            * (-math.log(10_000.0) / max(half - 1, 1))
        )
        angles = timesteps.float().unsqueeze(1) * frequency.unsqueeze(0)
        return torch.cat((angles.sin(), angles.cos()), dim=1)


class ResidualBlock1D(nn.Module):
    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        embedding_dim: int,
        *,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.normalization1 = nn.GroupNorm(8, input_channels)
        self.convolution1 = nn.Conv1d(
            input_channels, output_channels, kernel_size=kernel_size, padding=padding
        )
        self.normalization2 = nn.GroupNorm(8, output_channels)
        self.convolution2 = nn.Conv1d(
            output_channels, output_channels, kernel_size=kernel_size, padding=padding
        )
        self.embedding_projection = nn.Linear(embedding_dim, output_channels * 2)
        self.skip = (
            nn.Identity()
            if input_channels == output_channels
            else nn.Conv1d(input_channels, output_channels, kernel_size=1)
        )

    def forward(self, values: Tensor, embedding: Tensor) -> Tensor:
        hidden = self.convolution1(functional.silu(self.normalization1(values)))
        scale, shift = self.embedding_projection(functional.silu(embedding)).chunk(2, dim=1)
        hidden = self.normalization2(hidden)
        hidden = hidden * (1.0 + scale.unsqueeze(-1)) + shift.unsqueeze(-1)
        hidden = self.convolution2(functional.silu(hidden))
        return hidden + self.skip(values)


class TemporalSelfAttention1D(nn.Module):
    """Masked multi-head self-attention along time for full-trajectory context."""

    def __init__(self, channels: int, num_heads: int = 4) -> None:
        super().__init__()
        effective_heads = num_heads
        while effective_heads > 1 and channels % effective_heads != 0:
            effective_heads //= 2
        self.channels = channels
        self.num_heads = effective_heads
        self.head_dim = channels // effective_heads
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv1d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, values: Tensor, mask: Tensor) -> Tensor:
        batch, channels, length = values.shape
        normalized = self.norm(values)
        qkv = self.qkv(normalized).view(batch, 3, self.num_heads, self.head_dim, length)
        query = qkv[:, 0].transpose(-1, -2)  # (B, H, L, D)
        key = qkv[:, 1].transpose(-1, -2)
        value = qkv[:, 2].transpose(-1, -2)

        downsampled_mask = functional.interpolate(
            mask.unsqueeze(1).to(dtype=values.dtype), size=length, mode="nearest"
        ).squeeze(1)
        active = downsampled_mask > 0.5
        # Guard against an all-zero mask slice by ensuring index 0 is active.
        all_masked = ~active.any(dim=-1, keepdim=True)
        active = active | (
            all_masked & (torch.arange(length, device=values.device).unsqueeze(0) == 0)
        )

        # (B, 1, 1, L) additive mask: 0 for active keys, large negative for padded keys.
        key_mask = active.unsqueeze(1).unsqueeze(2)
        attn_bias = torch.zeros(
            (batch, 1, 1, length), dtype=query.dtype, device=query.device
        ).masked_fill(~key_mask, -1e4)

        attended = functional.scaled_dot_product_attention(
            query, key, value, attn_mask=attn_bias
        )
        attended = attended.transpose(-1, -2).contiguous().view(batch, channels, length)
        output = self.proj(attended) * active.unsqueeze(1).to(dtype=values.dtype)
        return values + output


class ConditionalUNet1D(nn.Module):
    def __init__(
        self,
        *,
        condition_dim: int = 4,
        channels: tuple[int, ...] = (64, 128, 256),
        embedding_dim: int = 256,
        num_tasks: int = 0,
        use_attention: bool = False,
        use_phase_channel: bool = False,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        if len(channels) < 3 or len(channels) > 5:
            raise ValueError("U-Net channels must specify between 3 and 5 resolution levels.")
        if any(channel % 8 for channel in channels):
            raise ValueError("All U-Net channels must be divisible by eight.")
        self.channels = tuple(int(c) for c in channels)
        self.condition_dim = condition_dim
        self.embedding_dim = embedding_dim
        self.num_tasks = num_tasks
        self.use_attention = use_attention
        self.use_phase_channel = use_phase_channel
        self.kernel_size = kernel_size
        self.is_legacy_v1 = (
            len(self.channels) == 3
            and num_tasks == 0
            and not use_attention
            and not use_phase_channel
            and kernel_size == 3
        )

        self.time_embedding = nn.Sequential(
            SinusoidalTimeEmbedding(embedding_dim),
            nn.Linear(embedding_dim, embedding_dim),
            nn.SiLU(),
            nn.Linear(embedding_dim, embedding_dim),
        )
        self.condition_embedding = nn.Sequential(
            nn.Linear(condition_dim, embedding_dim),
            nn.SiLU(),
            nn.Linear(embedding_dim, embedding_dim),
        )
        self.task_embedding: nn.Embedding | None = (
            nn.Embedding(num_tasks, embedding_dim) if num_tasks > 0 else None
        )
        self.null_condition_embedding: nn.Parameter | None = (
            nn.Parameter(torch.zeros(embedding_dim)) if not self.is_legacy_v1 else None
        )

        in_channels = 4 if use_phase_channel else 3
        first = self.channels[0]
        self.input_convolution = nn.Conv1d(in_channels, first, kernel_size=3, padding=1)

        if self.is_legacy_v1:
            # Preserve exact parameter names so schemaVersion=1 checkpoints load directly.
            _, second, third = self.channels
            self.down0 = nn.ModuleList(
                [
                    ResidualBlock1D(first, first, embedding_dim),
                    ResidualBlock1D(first, first, embedding_dim),
                ]
            )
            self.downsample0 = nn.Conv1d(first, second, kernel_size=4, stride=2, padding=1)
            self.down1 = nn.ModuleList(
                [
                    ResidualBlock1D(second, second, embedding_dim),
                    ResidualBlock1D(second, second, embedding_dim),
                ]
            )
            self.downsample1 = nn.Conv1d(second, third, kernel_size=4, stride=2, padding=1)
            self.middle = nn.ModuleList(
                [
                    ResidualBlock1D(third, third, embedding_dim),
                    ResidualBlock1D(third, third, embedding_dim),
                ]
            )
            self.upsample1 = nn.ConvTranspose1d(third, second, kernel_size=4, stride=2, padding=1)
            self.up1 = nn.ModuleList(
                [
                    ResidualBlock1D(second * 2, second, embedding_dim),
                    ResidualBlock1D(second, second, embedding_dim),
                ]
            )
            self.upsample0 = nn.ConvTranspose1d(second, first, kernel_size=4, stride=2, padding=1)
            self.up0 = nn.ModuleList(
                [
                    ResidualBlock1D(first * 2, first, embedding_dim),
                    ResidualBlock1D(first, first, embedding_dim),
                ]
            )
        else:
            num_down = len(self.channels) - 1
            self.down_blocks = nn.ModuleList()
            self.downsamples = nn.ModuleList()
            self.down_attentions = nn.ModuleList()
            for level in range(num_down):
                ch = self.channels[level]
                next_ch = self.channels[level + 1]
                self.down_blocks.append(
                    nn.ModuleList(
                        [
                            ResidualBlock1D(ch, ch, embedding_dim, kernel_size=kernel_size),
                            ResidualBlock1D(ch, ch, embedding_dim, kernel_size=kernel_size),
                        ]
                    )
                )
                # Enable attention at the deepest encoder level before bottleneck for global reach
                if use_attention and level == num_down - 1:
                    self.down_attentions.append(TemporalSelfAttention1D(ch, num_heads=4))
                else:
                    self.down_attentions.append(nn.Identity())
                self.downsamples.append(
                    nn.Conv1d(ch, next_ch, kernel_size=4, stride=2, padding=1)
                )

            bottleneck = self.channels[-1]
            self.middle_block1 = ResidualBlock1D(
                bottleneck, bottleneck, embedding_dim, kernel_size=kernel_size
            )
            self.middle_attention: nn.Module = (
                TemporalSelfAttention1D(bottleneck, num_heads=4)
                if use_attention
                else nn.Identity()
            )
            self.middle_block2 = ResidualBlock1D(
                bottleneck, bottleneck, embedding_dim, kernel_size=kernel_size
            )

            self.upsamples = nn.ModuleList()
            self.up_blocks = nn.ModuleList()
            self.up_attentions = nn.ModuleList()
            for level in reversed(range(num_down)):
                in_ch = self.channels[level + 1]
                out_ch = self.channels[level]
                self.upsamples.append(
                    nn.ConvTranspose1d(in_ch, out_ch, kernel_size=4, stride=2, padding=1)
                )
                self.up_blocks.append(
                    nn.ModuleList(
                        [
                            ResidualBlock1D(
                                out_ch * 2, out_ch, embedding_dim, kernel_size=kernel_size
                            ),
                            ResidualBlock1D(
                                out_ch, out_ch, embedding_dim, kernel_size=kernel_size
                            ),
                        ]
                    )
                )
                if use_attention and level == num_down - 1:
                    self.up_attentions.append(TemporalSelfAttention1D(out_ch, num_heads=4))
                else:
                    self.up_attentions.append(nn.Identity())

        self.output = nn.Sequential(
            nn.GroupNorm(8, first),
            nn.SiLU(),
            nn.Conv1d(first, 2, kernel_size=3, padding=1),
        )

    @staticmethod
    def _build_phase_channel(mask: Tensor, dtype: torch.dtype) -> Tensor:
        batch, length = mask.shape
        active = mask.to(dtype=dtype)
        active_lengths = active.sum(dim=-1, keepdim=True).clamp_min(1.0)
        positions = torch.arange(1, length + 1, device=mask.device, dtype=dtype).unsqueeze(0)
        phase = (positions / active_lengths).clamp(0.0, 1.0) * active
        return phase.unsqueeze(1)

    def _compute_embedding(
        self,
        timesteps: Tensor,
        condition: Tensor,
        task_id: Tensor | None,
        drop_condition: Tensor | None,
    ) -> Tensor:
        time_emb = self.time_embedding(timesteps)
        cond_emb = self.condition_embedding(condition)
        if self.task_embedding is not None:
            if task_id is None:
                task_id = torch.zeros(
                    condition.shape[0], dtype=torch.long, device=condition.device
                )
            cond_emb = cond_emb + self.task_embedding(task_id.long())
        if drop_condition is not None and self.null_condition_embedding is not None:
            keep = (~drop_condition).to(dtype=cond_emb.dtype).unsqueeze(-1)
            null_emb = self.null_condition_embedding.unsqueeze(0).expand_as(cond_emb)
            cond_emb = cond_emb * keep + null_emb * (1.0 - keep)
        return time_emb + cond_emb

    def forward(
        self,
        values: Tensor,
        timesteps: Tensor,
        condition: Tensor,
        mask: Tensor,
        *,
        task_id: Tensor | None = None,
        drop_condition: Tensor | None = None,
    ) -> Tensor:
        if values.ndim != 3 or values.shape[1] != 2:
            raise ValueError("values must have shape (batch, 2, length).")
        if mask.ndim != 2 or mask.shape != (values.shape[0], values.shape[2]):
            raise ValueError("mask must have shape (batch, length).")

        embedding = self._compute_embedding(timesteps, condition, task_id, drop_condition)
        mask_channel = mask.unsqueeze(1).to(dtype=values.dtype)
        if self.use_phase_channel:
            phase_channel = self._build_phase_channel(mask, values.dtype)
            model_input = torch.cat((values * mask_channel, mask_channel, phase_channel), dim=1)
        else:
            model_input = torch.cat((values * mask_channel, mask_channel), dim=1)

        hidden = self.input_convolution(model_input)

        if self.is_legacy_v1:
            for block in self.down0:
                hidden = block(hidden, embedding)
            skip0 = hidden
            hidden = self.downsample0(hidden)
            for block in self.down1:
                hidden = block(hidden, embedding)
            skip1 = hidden
            hidden = self.downsample1(hidden)
            for block in self.middle:
                hidden = block(hidden, embedding)
            hidden = self.upsample1(hidden)
            if hidden.shape[-1] != skip1.shape[-1]:
                hidden = functional.interpolate(hidden, size=skip1.shape[-1], mode="nearest")
            hidden = torch.cat((hidden, skip1), dim=1)
            for block in self.up1:
                hidden = block(hidden, embedding)
            hidden = self.upsample0(hidden)
            if hidden.shape[-1] != skip0.shape[-1]:
                hidden = functional.interpolate(hidden, size=skip0.shape[-1], mode="nearest")
            hidden = torch.cat((hidden, skip0), dim=1)
            for block in self.up0:
                hidden = block(hidden, embedding)
            return self.output(hidden) * mask_channel

        skips: list[Tensor] = []
        for blocks, attn, downsample in zip(
            self.down_blocks, self.down_attentions, self.downsamples, strict=True
        ):
            for block in blocks:
                hidden = block(hidden, embedding)
            if isinstance(attn, TemporalSelfAttention1D):
                hidden = attn(hidden, mask)
            skips.append(hidden)
            hidden = downsample(hidden)

        hidden = self.middle_block1(hidden, embedding)
        if isinstance(self.middle_attention, TemporalSelfAttention1D):
            hidden = self.middle_attention(hidden, mask)
        hidden = self.middle_block2(hidden, embedding)

        for upsample, blocks, attn, skip in zip(
            self.upsamples, self.up_blocks, self.up_attentions, reversed(skips), strict=True
        ):
            hidden = upsample(hidden)
            if hidden.shape[-1] != skip.shape[-1]:
                hidden = functional.interpolate(hidden, size=skip.shape[-1], mode="nearest")
            hidden = torch.cat((hidden, skip), dim=1)
            for block in blocks:
                hidden = block(hidden, embedding)
            if isinstance(attn, TemporalSelfAttention1D):
                hidden = attn(hidden, mask)

        return self.output(hidden) * mask_channel
