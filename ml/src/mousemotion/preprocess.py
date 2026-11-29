from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mousemotion.baseline import (
    counts_to_millimeters,
    minimum_jerk_deltas,
    project_zero_sum_numpy,
)
from mousemotion.database import DatabaseTrial, iter_trials, sha256_file, sqlite_snapshot
from mousemotion.tasks import (
    TASK_TYPES,
    build_duration_condition,
    normalize_task_type,
    task_type_to_id,
)

FloatArray = NDArray[np.float32]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class PreprocessConfig:
    canonical_hz: int = 1_000
    max_length: int = 1_024
    min_duration_ms: float = 20.0
    max_duration_ms: float = 1_000.0
    min_distance_mm: float = 0.5
    split_seed: int = 42
    include_misses: bool = False


@dataclass(frozen=True, slots=True)
class ProcessedTrial:
    trial_id: str
    session_id: str
    residual: FloatArray
    mask: BoolArray
    condition: FloatArray
    duration_condition: FloatArray
    duration_ms: float
    distance_mm: float
    angle_radians: float
    target_counts: NDArray[np.int32]
    dpi: int
    armed_to_motion_ms: float
    task_id: int
    task_type: str
    target_hit: int
    target_radius_mm: float
    fitts_id: float
    reaction_time_ms: float


@dataclass(slots=True)
class PreparedDataset:
    root: Path
    residuals: NDArray[np.float32]
    masks: NDArray[np.bool_]
    conditions: NDArray[np.float32]
    duration_conditions: NDArray[np.float32]
    durations_ms: NDArray[np.float32]
    distances_mm: NDArray[np.float32]
    angles: NDArray[np.float32]
    target_counts: NDArray[np.int32]
    dpis: NDArray[np.int32]
    armed_to_motion_ms: NDArray[np.float32]
    splits: NDArray[np.int8]
    trial_ids: NDArray[np.str_]
    session_ids: NDArray[np.str_]
    metadata: dict[str, Any]
    task_ids: NDArray[np.int32]
    target_hits: NDArray[np.int8]
    target_radius_mm: NDArray[np.float32]
    fitts_ids: NDArray[np.float32]
    reaction_times_ms: NDArray[np.float32]

    @classmethod
    def load(cls, root: str | Path, *, mmap_mode: str | None = "r") -> PreparedDataset:
        directory = Path(root)
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        arrays: dict[str, NDArray[Any]] = {}
        required_names = (
            "residuals",
            "masks",
            "conditions",
            "duration_conditions",
            "durations_ms",
            "distances_mm",
            "angles",
            "target_counts",
            "dpis",
            "armed_to_motion_ms",
            "splits",
            "trial_ids",
            "session_ids",
        )
        for name in required_names:
            arrays[name] = np.load(
                directory / f"{name}.npy", mmap_mode=mmap_mode, allow_pickle=False
            )
        count = len(arrays["durations_ms"])
        optional_defaults: dict[str, NDArray[Any]] = {
            "task_ids": np.full(count, task_type_to_id("free_flick"), dtype=np.int32),
            "target_hits": np.full(count, -1, dtype=np.int8),
            "target_radius_mm": np.zeros(count, dtype=np.float32),
            "fitts_ids": np.zeros(count, dtype=np.float32),
            "reaction_times_ms": np.asarray(arrays["armed_to_motion_ms"], dtype=np.float32),
        }
        for name, fallback in optional_defaults.items():
            file_path = directory / f"{name}.npy"
            if file_path.is_file():
                arrays[name] = np.load(file_path, mmap_mode=mmap_mode, allow_pickle=False)
            else:
                arrays[name] = fallback
        return cls(root=directory, metadata=metadata, **arrays)  # type: ignore[arg-type]

    def indices(self, split: str) -> NDArray[np.int64]:
        split_code = {"train": 0, "validation": 1, "test": 2}[split]
        return np.flatnonzero(self.splits == split_code).astype(np.int64)


def process_trial(
    trial: DatabaseTrial,
    config: PreprocessConfig,
) -> tuple[ProcessedTrial | None, str | None]:
    if trial.qpc_frequency <= 0:
        return None, "invalid_qpc_frequency"
    if not trial.events:
        return None, "no_events"
    if not config.include_misses and trial.target_hit is False:
        return None, "target_missed"
    if any(
        current.qpc_ticks < previous.qpc_ticks
        for previous, current in zip(trial.events, trial.events[1:], strict=False)
    ):
        return None, "non_monotonic_timestamp"

    duration_ms = (trial.terminal_qpc - trial.first_motion_qpc) * 1_000.0 / trial.qpc_frequency
    if duration_ms < config.min_duration_ms:
        return None, "duration_too_short"
    if duration_ms > config.max_duration_ms:
        return None, "duration_too_long"

    actual_target = np.asarray(
        [sum(item.dx for item in trial.events), sum(item.dy for item in trial.events)],
        dtype=np.float64,
    )
    if tuple(actual_target.astype(np.int64).tolist()) != (trial.target_dx, trial.target_dy):
        return None, "endpoint_mismatch"
    target_mm = counts_to_millimeters(actual_target, trial.dpi)
    distance_mm = float(np.linalg.norm(target_mm))
    if distance_mm < config.min_distance_mm:
        return None, "distance_too_short"

    canonical_period_ms = 1_000.0 / config.canonical_hz
    length = max(2, int(math.ceil(duration_ms / canonical_period_ms)))
    if length > config.max_length:
        return None, "sequence_too_long"

    # Reconstruct cumulative native positions and interpolate those positions onto
    # the canonical clock. This preserves the endpoint while avoiding an invented
    # assumption that an idle HID report exists for every missing millisecond.
    event_times_ms: list[float] = []
    event_positions: list[np.ndarray] = []
    cumulative = np.zeros(2, dtype=np.float64)
    for event in trial.events:
        cumulative += (event.dx, event.dy)
        relative_ms = float(
            np.clip(
                (event.qpc_ticks - trial.first_motion_qpc) * 1_000.0 / trial.qpc_frequency,
                0.0,
                duration_ms,
            )
        )
        if event_times_ms and relative_ms == event_times_ms[-1]:
            event_positions[-1] = cumulative.copy()
        else:
            event_times_ms.append(relative_ms)
            event_positions.append(cumulative.copy())

    sample_times_ms = np.minimum(
        np.arange(1, length + 1, dtype=np.float64) * canonical_period_ms,
        duration_ms,
    )
    native_positions = np.stack(event_positions)
    sampled_positions = np.column_stack(
        [np.interp(sample_times_ms, event_times_ms, native_positions[:, axis]) for axis in range(2)]
    )
    grid_counts = np.diff(
        np.vstack((np.zeros((1, 2), dtype=np.float64), sampled_positions)), axis=0
    )
    grid_counts[-1] += actual_target - grid_counts.sum(axis=0)

    deltas_mm = counts_to_millimeters(grid_counts, trial.dpi)
    angle = float(math.atan2(target_mm[1], target_mm[0]))
    cosine = math.cos(angle)
    sine = math.sin(angle)
    aligned = np.column_stack(
        (
            deltas_mm[:, 0] * cosine + deltas_mm[:, 1] * sine,
            -deltas_mm[:, 0] * sine + deltas_mm[:, 1] * cosine,
        )
    )
    baseline = minimum_jerk_deltas(np.asarray([distance_mm, 0.0]), length)
    residual_active = (aligned - baseline) / distance_mm
    residual_active = project_zero_sum_numpy(residual_active)
    residual = np.zeros((2, config.max_length), dtype=np.float32)
    residual[:, :length] = residual_active.T.astype(np.float32)
    mask = np.zeros(config.max_length, dtype=np.bool_)
    mask[:length] = True

    deg_per_mm = max(float(trial.display_degrees_per_mm), 1e-3)
    target_radius_mm = (
        float(trial.target_radius_deg) / deg_per_mm
        if trial.target_radius_deg is not None and trial.target_radius_deg > 0.0
        else None
    )
    target_vel_x_mm_s = (
        float(trial.target_vel_x_deg_s) / deg_per_mm
        if trial.target_vel_x_deg_s is not None
        else None
    )
    target_vel_y_mm_s = (
        float(trial.target_vel_y_deg_s) / deg_per_mm
        if trial.target_vel_y_deg_s is not None
        else None
    )
    duration_condition = build_duration_condition(
        distance_mm=distance_mm,
        angle_radians=angle,
        target_radius_mm=target_radius_mm,
        target_vel_x_mm_s=target_vel_x_mm_s,
        target_vel_y_mm_s=target_vel_y_mm_s,
        initial_vel_x_mm_s=trial.initial_vel_x_mm_s,
        initial_vel_y_mm_s=trial.initial_vel_y_mm_s,
        start_pitch_deg=trial.start_pitch_deg,
        is_chained=trial.chain_index > 0,
    )
    condition = np.asarray([*duration_condition, math.log1p(duration_ms)], dtype=np.float32)
    armed_to_motion_ms = max(
        0.0, (trial.first_motion_qpc - trial.armed_qpc) * 1_000.0 / trial.qpc_frequency
    )
    reaction_time_ms = (
        float(trial.reaction_time_ms)
        if trial.reaction_time_ms is not None and trial.reaction_time_ms >= 0.0
        else armed_to_motion_ms
    )
    normalized_task = normalize_task_type(trial.task_type)
    target_hit_code = -1 if trial.target_hit is None else (1 if trial.target_hit else 0)
    fitts_id = float(duration_condition[5])
    return (
        ProcessedTrial(
            trial_id=trial.trial_id,
            session_id=trial.session_id,
            residual=residual,
            mask=mask,
            condition=condition,
            duration_condition=duration_condition,
            duration_ms=duration_ms,
            distance_mm=distance_mm,
            angle_radians=angle,
            target_counts=actual_target.astype(np.int32),
            dpi=trial.dpi,
            armed_to_motion_ms=armed_to_motion_ms,
            task_id=task_type_to_id(normalized_task),
            task_type=normalized_task,
            target_hit=target_hit_code,
            target_radius_mm=float(target_radius_mm or 0.0),
            fitts_id=fitts_id,
            reaction_time_ms=reaction_time_ms,
        ),
        None,
    )


def assign_session_splits(session_ids: list[str], seed: int) -> dict[str, int]:
    """Assign entire sessions to train (0), validation (1), or test (2).

    A session is never split across partitions. When enough sessions exist,
    validation and test partitions aim for ~10-15% of total trials rather than
    degenerating into a 1-trial session when session sizes are skewed.
    """
    counts = Counter(session_ids)
    unique = np.asarray(sorted(counts.keys()), dtype=np.str_)
    if len(unique) == 0:
        return {}
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    if len(unique) == 1:
        return {str(unique[0]): 0}
    if len(unique) == 2:
        return {str(unique[0]): 0, str(unique[1]): 1}
    if len(unique) == 3:
        return {str(unique[0]): 2, str(unique[1]): 1, str(unique[2]): 0}

    total_trials = sum(counts.values())
    target_holdout = max(1.0, total_trials * 0.12)
    ordered = [str(session) for session in unique]

    # Greedily select whole sessions for test, then validation, keeping at least
    # 60% of trials and at least 1 session for training.
    max_holdout_trials = int(math.floor(total_trials * 0.40))
    test_sessions: set[str] = set()
    val_sessions: set[str] = set()
    test_total = 0
    val_total = 0

    def pick_partition(
        remaining: list[str],
        budget: int,
    ) -> tuple[set[str], int]:
        chosen: set[str] = set()
        acc = 0
        # Prefer a session close to target_holdout if one fits the budget.
        fitting = [s for s in remaining if counts[s] <= budget]
        if not fitting:
            smallest = min(remaining, key=lambda s: counts[s])
            return {smallest}, counts[smallest]
        limit = min(budget, int(math.ceil(target_holdout * 1.35)))
        for session in fitting:
            if acc == 0 or acc + counts[session] <= limit:
                chosen.add(session)
                acc += counts[session]
                if acc >= target_holdout:
                    break
        return chosen, acc

    # Reserve at least 1 session for train and 1 for validation when picking test.
    test_pool = ordered[:-2]
    test_sessions, test_total = pick_partition(test_pool, max(1, max_holdout_trials // 2))
    remaining_for_val = [s for s in ordered if s not in test_sessions][:-1]
    val_budget = max(1, max_holdout_trials - test_total)
    val_sessions, val_total = pick_partition(remaining_for_val, val_budget)

    # Guarantee train has at least one session even on pathological counts.
    if len(test_sessions) + len(val_sessions) >= len(ordered):
        largest = max(ordered, key=lambda s: counts[s])
        test_sessions.discard(largest)
        val_sessions.discard(largest)

    return {
        session: 2 if session in test_sessions else 1 if session in val_sessions else 0
        for session in ordered
    }


def prepare_database(
    database_path: str | Path,
    output_directory: str | Path,
    *,
    config: PreprocessConfig | None = None,
) -> dict[str, Any]:
    selected_config = config or PreprocessConfig()
    database = Path(database_path)
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    processed: list[ProcessedTrial] = []
    rejected: Counter[str] = Counter()
    total = 0
    with sqlite_snapshot(database) as snapshot:
        dataset_hash = sha256_file(snapshot)
        for raw_trial in iter_trials(snapshot, accepted_only=True):
            total += 1
            sample, reason = process_trial(raw_trial, selected_config)
            if sample is None:
                rejected[reason or "unknown"] += 1
            else:
                processed.append(sample)
    if not processed:
        raise ValueError("No accepted trial passed preprocessing.")

    split_by_session = assign_session_splits(
        [item.session_id for item in processed], selected_config.split_seed
    )
    arrays: dict[str, NDArray[Any]] = {
        "residuals": np.stack([item.residual for item in processed]).astype(np.float32),
        "masks": np.stack([item.mask for item in processed]).astype(np.bool_),
        "conditions": np.stack([item.condition for item in processed]).astype(np.float32),
        "duration_conditions": np.stack([item.duration_condition for item in processed]).astype(
            np.float32
        ),
        "durations_ms": np.asarray([item.duration_ms for item in processed], dtype=np.float32),
        "distances_mm": np.asarray([item.distance_mm for item in processed], dtype=np.float32),
        "angles": np.asarray([item.angle_radians for item in processed], dtype=np.float32),
        "target_counts": np.stack([item.target_counts for item in processed]).astype(np.int32),
        "dpis": np.asarray([item.dpi for item in processed], dtype=np.int32),
        "armed_to_motion_ms": np.asarray(
            [item.armed_to_motion_ms for item in processed], dtype=np.float32
        ),
        "splits": np.asarray(
            [split_by_session[item.session_id] for item in processed], dtype=np.int8
        ),
        "trial_ids": np.asarray([item.trial_id for item in processed], dtype=np.str_),
        "session_ids": np.asarray([item.session_id for item in processed], dtype=np.str_),
        "task_ids": np.asarray([item.task_id for item in processed], dtype=np.int32),
        "target_hits": np.asarray([item.target_hit for item in processed], dtype=np.int8),
        "target_radius_mm": np.asarray(
            [item.target_radius_mm for item in processed], dtype=np.float32
        ),
        "fitts_ids": np.asarray([item.fitts_id for item in processed], dtype=np.float32),
        "reaction_times_ms": np.asarray(
            [item.reaction_time_ms for item in processed], dtype=np.float32
        ),
    }
    for name, array in arrays.items():
        np.save(output / f"{name}.npy", array, allow_pickle=False)

    split_counts = {
        "train": int(np.sum(arrays["splits"] == 0)),
        "validation": int(np.sum(arrays["splits"] == 1)),
        "test": int(np.sum(arrays["splits"] == 2)),
    }
    task_counts = dict(sorted(Counter(item.task_type for item in processed).items()))
    metadata: dict[str, Any] = {
        "schemaVersion": 2,
        "databaseSha256": dataset_hash,
        "sourceDatabase": str(database.resolve()),
        "totalAcceptedRows": total,
        "preparedRows": len(processed),
        "rejected": dict(sorted(rejected.items())),
        "splits": split_counts,
        "sessionSplit": split_by_session,
        "taskVocabulary": list(TASK_TYPES),
        "taskCounts": task_counts,
        "conditionDim": int(arrays["conditions"].shape[1]),
        "durationConditionDim": int(arrays["duration_conditions"].shape[1]),
        "config": {
            "canonicalHz": selected_config.canonical_hz,
            "maxLength": selected_config.max_length,
            "minDurationMs": selected_config.min_duration_ms,
            "maxDurationMs": selected_config.max_duration_ms,
            "minDistanceMm": selected_config.min_distance_mm,
            "splitSeed": selected_config.split_seed,
            "includeMisses": selected_config.include_misses,
        },
        "warnings": (["fewer_than_2000_trials"] if len(processed) < 2_000 else []),
    }
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )
    return metadata
