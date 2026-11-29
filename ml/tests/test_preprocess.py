from __future__ import annotations

import numpy as np

from mousemotion.database import DatabaseEvent, DatabaseTrial
from mousemotion.preprocess import PreprocessConfig, assign_session_splits, process_trial
from mousemotion.tasks import DURATION_CONDITION_DIM, TRAJECTORY_CONDITION_DIM, task_type_to_id


def make_trial(
    dpi: int,
    multiplier: int = 1,
    *,
    task_type: str = "free_flick",
    target_hit: bool | None = None,
    target_radius_deg: float | None = None,
    target_vel_x_deg_s: float | None = None,
    initial_vel_x_mm_s: float | None = None,
    chain_index: int = 0,
) -> DatabaseTrial:
    events = (
        DatabaseEvent(0, 100_000, 20 * multiplier, -4 * multiplier, 0, 0),
        DatabaseEvent(1, 180_000, 25 * multiplier, 10 * multiplier, 0, 0),
        DatabaseEvent(2, 300_000, 5 * multiplier, -6 * multiplier, 0, 1),
    )
    return DatabaseTrial(
        trial_id=f"trial-{dpi}",
        session_id=f"session-{dpi}",
        profile_id=f"profile-{dpi}",
        dpi=dpi,
        nominal_polling_hz=1_000,
        qpc_frequency=1_000_000,
        armed_qpc=50_000,
        first_motion_qpc=100_000,
        terminal_qpc=300_000,
        target_dx=50 * multiplier,
        target_dy=0,
        status="accepted",
        rejection_reason=None,
        events=events,
        display_degrees_per_mm=1.25,
        task_type=task_type,
        chain_index=chain_index,
        target_hit=target_hit,
        target_radius_deg=target_radius_deg,
        target_vel_x_deg_s=target_vel_x_deg_s,
        initial_vel_x_mm_s=initial_vel_x_mm_s,
    )


def test_dpi_normalization_produces_same_physical_sample() -> None:
    config = PreprocessConfig(min_distance_mm=0.1)
    low, low_reason = process_trial(make_trial(800, 1), config)
    high, high_reason = process_trial(make_trial(1_600, 2), config)

    assert low_reason is None and high_reason is None
    assert low is not None and high is not None
    assert low.distance_mm == high.distance_mm
    np.testing.assert_allclose(low.residual, high.residual, atol=1e-6)
    assert int(low.mask.sum()) == 200
    np.testing.assert_allclose(low.residual[:, low.mask].sum(axis=1), 0.0, atol=1e-5)
    assert low.duration_condition.shape == (DURATION_CONDITION_DIM,)
    assert low.condition.shape == (TRAJECTORY_CONDITION_DIM,)


def test_split_assignment_never_splits_a_session() -> None:
    sessions = ["a", "a", "b", "b", "c", "d"]

    first = assign_session_splits(sessions, 42)
    second = assign_session_splits(sessions, 42)

    assert first == second
    assert set(first) == {"a", "b", "c", "d"}
    assert set(first.values()) == {0, 1, 2}


def test_split_assignment_avoids_one_trial_validation_when_larger_sessions_exist() -> None:
    sessions = (
        ["tiny"] * 1
        + ["s1"] * 60
        + ["s2"] * 65
        + ["s3"] * 70
        + ["s4"] * 120
        + ["s5"] * 200
    )
    splits = assign_session_splits(sessions, 42)
    train_count = sum(1 for s in sessions if splits[s] == 0)
    val_count = sum(1 for s in sessions if splits[s] == 1)
    test_count = sum(1 for s in sessions if splits[s] == 2)

    assert train_count >= 200
    assert val_count >= 1
    assert test_count >= 1


def test_cumulative_position_is_interpolated_on_one_millisecond_grid() -> None:
    trial = DatabaseTrial(
        trial_id="interpolation",
        session_id="session",
        profile_id="profile",
        dpi=800,
        nominal_polling_hz=1_000,
        qpc_frequency=1_000_000,
        armed_qpc=-1_000,
        first_motion_qpc=0,
        terminal_qpc=20_000,
        target_dx=20,
        target_dy=0,
        status="accepted",
        rejection_reason=None,
        events=(
            DatabaseEvent(0, 0, 10, 0, 0, 0),
            DatabaseEvent(1, 20_000, 10, 0, 0, 1),
        ),
    )

    processed, reason = process_trial(
        trial,
        PreprocessConfig(min_distance_mm=0.1, min_duration_ms=20),
    )

    assert reason is None and processed is not None
    active = processed.residual[:, processed.mask]
    assert active.shape[1] == 20
    assert np.count_nonzero(np.abs(active[0]) > 1e-8) > 2
    assert processed.armed_to_motion_ms == 1.0


def test_task_context_fitts_and_miss_filtering() -> None:
    hit_trial = make_trial(
        800,
        task_type="dynamic_strafe",
        target_hit=True,
        target_radius_deg=1.25,
        target_vel_x_deg_s=25.0,
        initial_vel_x_mm_s=80.0,
        chain_index=2,
    )
    miss_trial = make_trial(
        800,
        task_type="static_sixshot",
        target_hit=False,
        target_radius_deg=0.9,
    )

    processed_hit, reason_hit = process_trial(hit_trial, PreprocessConfig(min_distance_mm=0.1))
    assert reason_hit is None and processed_hit is not None
    assert processed_hit.task_id == task_type_to_id("dynamic_strafe")
    assert processed_hit.target_radius_mm == 1.0
    assert processed_hit.fitts_id > 0.0
    assert processed_hit.duration_condition[3] == 1.0  # has_target_context
    assert processed_hit.duration_condition[6] > 0.0  # target longitudinal speed
    assert processed_hit.duration_condition[8] == 1.0  # has_initial_velocity
    assert processed_hit.duration_condition[12] == 1.0  # is_chained

    processed_miss, reason_miss = process_trial(miss_trial, PreprocessConfig(min_distance_mm=0.1))
    assert processed_miss is None
    assert reason_miss == "target_missed"

    included_miss, reason_included = process_trial(
        miss_trial, PreprocessConfig(min_distance_mm=0.1, include_misses=True)
    )
    assert reason_included is None and included_miss is not None
    assert included_miss.target_hit == 0
