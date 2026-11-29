from __future__ import annotations

import sqlite3

from mousemotion.database import iter_trials


def test_schema_three_reads_windows_cursor_samples(tmp_path) -> None:
    database = tmp_path / "cursor-samples.db"
    connection = sqlite3.connect(database)
    connection.executescript(
        """
        CREATE TABLE schema_info (version INTEGER NOT NULL);
        INSERT INTO schema_info VALUES (3);
        CREATE TABLE profiles (
            id TEXT PRIMARY KEY,
            dpi INTEGER NOT NULL,
            nominal_polling_hz INTEGER NOT NULL
        );
        CREATE TABLE sessions (
            id TEXT PRIMARY KEY,
            profile_id TEXT NOT NULL,
            qpc_frequency INTEGER NOT NULL
        );
        CREATE TABLE trials (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            ordinal INTEGER NOT NULL,
            armed_qpc INTEGER NOT NULL,
            first_motion_qpc INTEGER NOT NULL,
            terminal_qpc INTEGER NOT NULL,
            target_dx INTEGER NOT NULL,
            target_dy INTEGER NOT NULL,
            status TEXT NOT NULL,
            rejection_reason TEXT,
            created_utc TEXT NOT NULL
        );
        CREATE TABLE events (
            trial_id TEXT NOT NULL,
            sequence INTEGER NOT NULL,
            qpc_ticks INTEGER NOT NULL,
            dx INTEGER NOT NULL,
            dy INTEGER NOT NULL,
            wheel_delta INTEGER NOT NULL,
            button_flags INTEGER NOT NULL,
            cursor_dx_pixels INTEGER,
            cursor_dy_pixels INTEGER,
            PRIMARY KEY (trial_id, sequence)
        );
        INSERT INTO profiles VALUES ('profile', 800, 1000);
        INSERT INTO sessions VALUES ('session', 'profile', 1000000);
        INSERT INTO trials VALUES (
            'trial', 'session', 1, 0, 1000, 2000, 5, -2,
            'accepted', NULL, '2026-01-01T00:00:00Z'
        );
        INSERT INTO events VALUES ('trial', 0, 1000, 2, -1, 0, 0, 3, -2);
        INSERT INTO events VALUES ('trial', 1, 2000, 3, -1, 0, 1, 9, -4);
        """
    )
    connection.commit()
    connection.close()

    trial = next(iter_trials(database))

    assert trial.events[0].cursor_dx_pixels == 3
    assert trial.events[0].cursor_dy_pixels == -2
    assert trial.events[1].cursor_dx_pixels == 9
    assert trial.events[1].cursor_dy_pixels == -4
    assert trial.task_type == "free_flick"
    assert trial.target_hit is None


def test_schema_four_reads_task_context_columns(tmp_path) -> None:
    database = tmp_path / "schema-v4.db"
    connection = sqlite3.connect(database)
    connection.executescript(
        """
        CREATE TABLE schema_info (version INTEGER NOT NULL);
        INSERT INTO schema_info VALUES (4);
        CREATE TABLE profiles (
            id TEXT PRIMARY KEY,
            dpi INTEGER NOT NULL,
            nominal_polling_hz INTEGER NOT NULL,
            display_pixels_per_mm REAL NOT NULL
        );
        CREATE TABLE sessions (
            id TEXT PRIMARY KEY,
            profile_id TEXT NOT NULL,
            qpc_frequency INTEGER NOT NULL
        );
        CREATE TABLE trials (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            ordinal INTEGER NOT NULL,
            armed_qpc INTEGER NOT NULL,
            first_motion_qpc INTEGER NOT NULL,
            terminal_qpc INTEGER NOT NULL,
            target_dx INTEGER NOT NULL,
            target_dy INTEGER NOT NULL,
            status TEXT NOT NULL,
            rejection_reason TEXT,
            created_utc TEXT NOT NULL,
            task_type TEXT NOT NULL DEFAULT 'free_flick',
            exercise_run_id TEXT,
            chain_index INTEGER NOT NULL DEFAULT 0,
            target_hit INTEGER,
            target_radius_deg REAL,
            target_distance_world REAL,
            target_angular_error_deg REAL,
            target_ideal_dx_counts REAL,
            target_ideal_dy_counts REAL,
            target_vel_x_deg_s REAL,
            target_vel_y_deg_s REAL,
            initial_vel_x_mm_s REAL,
            initial_vel_y_mm_s REAL,
            start_yaw_deg REAL,
            start_pitch_deg REAL,
            reaction_time_ms REAL
        );
        CREATE TABLE events (
            trial_id TEXT NOT NULL,
            sequence INTEGER NOT NULL,
            qpc_ticks INTEGER NOT NULL,
            dx INTEGER NOT NULL,
            dy INTEGER NOT NULL,
            wheel_delta INTEGER NOT NULL,
            button_flags INTEGER NOT NULL,
            PRIMARY KEY (trial_id, sequence)
        );
        INSERT INTO profiles VALUES ('profile', 800, 1000, 1.5);
        INSERT INTO sessions VALUES ('session', 'profile', 1000000);
        INSERT INTO trials VALUES (
            'trial-1', 'session', 1, 0, 20000, 180000, 120, -40,
            'accepted', NULL, '2026-01-01T00:00:00Z',
            'dynamic_strafe', 'run-1', 3, 1, 1.5, 24.0, 0.42, 122.0, -38.0,
            18.0, -4.5, 65.0, 12.0, 10.0, 15.0, 20.0
        );
        INSERT INTO events VALUES ('trial-1', 0, 20000, 60, -20, 0, 0);
        INSERT INTO events VALUES ('trial-1', 1, 180000, 60, -20, 0, 1);
        """
    )
    connection.commit()
    connection.close()

    trial = next(iter_trials(database))

    assert trial.display_degrees_per_mm == 1.5
    assert trial.task_type == "dynamic_strafe"
    assert trial.chain_index == 3
    assert trial.target_hit is True
    assert trial.target_radius_deg == 1.5
    assert trial.target_vel_x_deg_s == 18.0
    assert trial.initial_vel_x_mm_s == 65.0
    assert trial.start_pitch_deg == 15.0
