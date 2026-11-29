from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any

from mousemotion.tasks import TASK_TO_ID

SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class TrajectoryRequest:
    dx_counts: int
    dy_counts: int
    dpi: int
    output_hz: int = 1_000
    seed: int = 0
    mode: str = "diffusion"
    task_type: str | None = None
    target_radius_mm: float | None = None
    target_vel_x_mm_s: float | None = None
    target_vel_y_mm_s: float | None = None
    initial_vel_x_mm_s: float | None = None
    initial_vel_y_mm_s: float | None = None
    start_pitch_deg: float | None = None
    guidance_scale: float | None = None

    def validate(self) -> None:
        if self.dx_counts == 0 and self.dy_counts == 0:
            raise ValueError("The requested endpoint cannot be (0, 0).")
        if not 100 <= self.dpi <= 100_000:
            raise ValueError("dpi must be between 100 and 100000.")
        if not 125 <= self.output_hz <= 8_000:
            raise ValueError("output_hz must be between 125 and 8000.")
        if self.mode not in {"baseline", "diffusion"}:
            raise ValueError("mode must be either 'baseline' or 'diffusion'.")
        if self.task_type is not None and self.task_type not in TASK_TO_ID:
            raise ValueError(f"Unsupported task_type: '{self.task_type}'.")
        if self.target_radius_mm is not None and (
            not math.isfinite(self.target_radius_mm)
            or self.target_radius_mm <= 0.0
            or self.target_radius_mm > 500.0
        ):
            raise ValueError("target_radius_mm must be finite and in (0, 500].")
        for field_name, value in (
            ("target_vel_x_mm_s", self.target_vel_x_mm_s),
            ("target_vel_y_mm_s", self.target_vel_y_mm_s),
            ("initial_vel_x_mm_s", self.initial_vel_x_mm_s),
            ("initial_vel_y_mm_s", self.initial_vel_y_mm_s),
        ):
            if value is not None and not math.isfinite(value):
                raise ValueError(f"{field_name} must be finite.")
        if self.start_pitch_deg is not None and (
            not math.isfinite(self.start_pitch_deg)
            or not -90.0 <= self.start_pitch_deg <= 90.0
        ):
            raise ValueError("start_pitch_deg must be between -90 and 90.")
        if self.guidance_scale is not None and (
            not math.isfinite(self.guidance_scale)
            or not 0.0 <= self.guidance_scale <= 10.0
        ):
            raise ValueError("guidance_scale must be between 0 and 10.")


@dataclass(frozen=True, slots=True)
class TrajectorySample:
    dt_us: int
    dx: int
    dy: int

    def to_wire(self) -> dict[str, int]:
        return {"dtUs": self.dt_us, "dx": self.dx, "dy": self.dy}


@dataclass(frozen=True, slots=True)
class TrajectoryResult:
    samples: tuple[TrajectorySample, ...]
    click_at_us: int
    coverage_score: float
    warnings: tuple[str, ...] = field(default_factory=tuple)
    model_version: str = "baseline-v1"
    seed: int = 0
    schema_version: int = SCHEMA_VERSION

    @property
    def endpoint(self) -> tuple[int, int]:
        return sum(item.dx for item in self.samples), sum(item.dy for item in self.samples)

    def validate_against(self, request: TrajectoryRequest) -> None:
        request.validate()
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported schema version: {self.schema_version}.")
        if not self.samples or any(item.dt_us <= 0 for item in self.samples):
            raise ValueError("A trajectory needs at least one positive-duration sample.")
        if self.endpoint != (request.dx_counts, request.dy_counts):
            raise ValueError(
                f"Endpoint {self.endpoint} does not match "
                f"({request.dx_counts}, {request.dy_counts})."
            )
        if self.click_at_us != sum(item.dt_us for item in self.samples):
            raise ValueError("click_at_us must equal the sum of sample durations.")

    def to_wire(self) -> dict[str, Any]:
        return {
            "schemaVersion": self.schema_version,
            "samples": [item.to_wire() for item in self.samples],
            "clickAtUs": self.click_at_us,
            "coverageScore": self.coverage_score,
            "warnings": list(self.warnings),
            "modelVersion": self.model_version,
            "seed": self.seed,
        }

    def to_json(self, *, indent: int | None = None) -> str:
        return json.dumps(self.to_wire(), indent=indent, separators=None if indent else (",", ":"))
