from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

UNKNOWN_TASK = "unknown"

TASK_TYPES: tuple[str, ...] = (
    UNKNOWN_TASK,
    "free_flick",
    "static_gridshot",
    "static_sixshot",
    "micro_adjust",
    "dynamic_strafe",
    "target_switch",
    "coverage_drill",
)

TASK_TO_ID: dict[str, int] = {name: index for index, name in enumerate(TASK_TYPES)}
NUM_TASKS: int = len(TASK_TYPES)

DURATION_CONDITION_DIM: int = 13
TRAJECTORY_CONDITION_DIM: int = 14

# Binary presence/flag indices inside duration_condition / condition that stay
# in {0.0, 1.0} rather than being mean/std-shifted during normalization.
BINARY_CONDITION_INDICES: tuple[int, ...] = (3, 8, 12)

# Indices of optional contextual features dropped during context-dropout training
# so requests specifying only (dx, dy, dpi) remain strictly in-distribution.
OPTIONAL_CONTEXT_INDICES: tuple[int, ...] = (3, 4, 5, 6, 7, 8, 9, 10, 11, 12)

VELOCITY_SCALE_MM_S: float = 50.0


def normalize_task_type(task_type: str | None) -> str:
    if not task_type:
        return UNKNOWN_TASK
    cleaned = task_type.strip()
    return cleaned if cleaned in TASK_TO_ID else UNKNOWN_TASK


def task_type_to_id(task_type: str | None) -> int:
    return TASK_TO_ID[normalize_task_type(task_type)]


def _rotate_to_target_frame(
    vx: float,
    vy: float,
    angle_radians: float,
) -> tuple[float, float]:
    cosine = math.cos(angle_radians)
    sine = math.sin(angle_radians)
    longitudinal = vx * cosine + vy * sine
    lateral = -vx * sine + vy * cosine
    return longitudinal, lateral


def _compress_velocity(speed_mm_s: float) -> float:
    return math.asinh(speed_mm_s / VELOCITY_SCALE_MM_S)


def build_duration_condition(
    *,
    distance_mm: float,
    angle_radians: float,
    target_radius_mm: float | None = None,
    target_vel_x_mm_s: float | None = None,
    target_vel_y_mm_s: float | None = None,
    initial_vel_x_mm_s: float | None = None,
    initial_vel_y_mm_s: float | None = None,
    start_pitch_deg: float | None = None,
    is_chained: bool = False,
) -> NDArray[np.float32]:
    """Build the 13D physical + contextual conditioning vector for duration and diffusion."""
    log_dist = math.log1p(max(distance_mm, 0.0))
    sin_a = math.sin(angle_radians)
    cos_a = math.cos(angle_radians)

    has_target = 1.0 if (target_radius_mm is not None and target_radius_mm > 0.0) else 0.0
    if has_target > 0.0 and target_radius_mm is not None:
        log_radius = math.log1p(target_radius_mm)
        width_mm = max(2.0 * target_radius_mm, 0.05)
        fitts_id = math.log2(1.0 + max(distance_mm, 0.0) / width_mm)
    else:
        log_radius = 0.0
        fitts_id = 0.0

    if target_vel_x_mm_s is not None or target_vel_y_mm_s is not None:
        tvx = float(target_vel_x_mm_s or 0.0)
        tvy = float(target_vel_y_mm_s or 0.0)
        tv_long, tv_lat = _rotate_to_target_frame(tvx, tvy, angle_radians)
        tv_long_enc = _compress_velocity(tv_long)
        tv_lat_enc = _compress_velocity(tv_lat)
    else:
        tv_long_enc = 0.0
        tv_lat_enc = 0.0

    has_init_vel = (
        1.0
        if (initial_vel_x_mm_s is not None or initial_vel_y_mm_s is not None)
        else 0.0
    )
    if has_init_vel > 0.0:
        ivx = float(initial_vel_x_mm_s or 0.0)
        ivy = float(initial_vel_y_mm_s or 0.0)
        iv_long, iv_lat = _rotate_to_target_frame(ivx, ivy, angle_radians)
        iv_long_enc = _compress_velocity(iv_long)
        iv_lat_enc = _compress_velocity(iv_lat)
    else:
        iv_long_enc = 0.0
        iv_lat_enc = 0.0

    pitch_norm = (
        float(np.clip(start_pitch_deg / 85.0, -1.0, 1.0)) if start_pitch_deg is not None else 0.0
    )
    chained_flag = 1.0 if is_chained else 0.0

    return np.asarray(
        [
            log_dist,
            sin_a,
            cos_a,
            has_target,
            log_radius,
            fitts_id,
            tv_long_enc,
            tv_lat_enc,
            has_init_vel,
            iv_long_enc,
            iv_lat_enc,
            pitch_norm,
            chained_flag,
        ],
        dtype=np.float32,
    )
