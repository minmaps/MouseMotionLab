using MouseMotionLab.Core.Data;
using MouseMotionLab.Core.Domain;

namespace MouseMotionLab.Core.Tests;

public sealed class DatasetRepositoryTests
{
    [Fact]
    public async Task SpeedCurvesReadAllAcceptedTrialsAndRespectQueuedExclusions()
    {
        var directory = Path.Combine(Path.GetTempPath(), $"mousemotionlab-{Guid.NewGuid():N}");
        Directory.CreateDirectory(directory);
        try
        {
            var repository = new DatasetRepository(Path.Combine(directory, "dataset.db"));
            await repository.InitializeAsync();
            Assert.Empty((await repository.GetSpeedCurvesAsync()).Points);
            var profile = new CaptureProfile(Guid.NewGuid(), "device", "Test", 254, 1_000, 1, DateTimeOffset.UtcNow);
            await repository.UpsertProfileAsync(profile);
            var session = new CaptureSession(Guid.NewGuid(), profile.Id, DateTimeOffset.UtcNow, "test", "windows", 1_000);
            await repository.CreateSessionAsync(session);

            TrialCapture CreateTrial(int ordinal, int delta, TrialStatus status) => TrialCapture.Create(
                Guid.NewGuid(), session.Id, ordinal, 0, 10, 30, status, null,
                [
                    new(10, 1, 0, 0, MouseButtonFlags.None, "device"),
                    new(20, delta, 0, 0, MouseButtonFlags.None, "device"),
                    new(30, delta, 0, 0, MouseButtonFlags.LeftDown, "device")
                ], session.QpcFrequency);

            var slower = CreateTrial(1, 10, TrialStatus.Accepted);
            var faster = CreateTrial(2, 30, TrialStatus.Accepted);
            await using var queue = new DatasetWriteQueue(repository);
            Assert.True(queue.TryEnqueue(slower));
            Assert.True(queue.TryEnqueue(faster));
            Assert.True(queue.TryEnqueue(CreateTrial(3, 1_000, TrialStatus.Invalid)));
            Assert.True(queue.TryEnqueue(CreateTrial(4, 1_000, TrialStatus.Cancelled)));
            await queue.FlushAsync();

            var summary = await repository.GetSpeedCurvesAsync();
            Assert.Equal(2, summary.TrialCount);
            Assert.All(summary.Points, point =>
            {
                Assert.Equal(100d, point.MinimumMillimetersPerSecond, 8);
                Assert.Equal(300d, point.MaximumMillimetersPerSecond, 8);
                Assert.Equal(200d, point.MeanMillimetersPerSecond, 8);
            });

            await queue.EnqueueExcludeAsync(faster.Id);
            await queue.FlushAsync();
            summary = await repository.GetSpeedCurvesAsync();
            Assert.Equal(1, summary.TrialCount);
            Assert.All(summary.Points, point => Assert.Equal(100d, point.MaximumMillimetersPerSecond, 8));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public async Task RoundTripPersistsEndpointAndStatus()
    {
        var directory = Path.Combine(Path.GetTempPath(), $"mousemotionlab-{Guid.NewGuid():N}");
        Directory.CreateDirectory(directory);
        var database = Path.Combine(directory, "dataset.db");

        try
        {
            var repository = new DatasetRepository(database);
            await repository.InitializeAsync();
            var profile = new CaptureProfile(
                Guid.NewGuid(),
                "device-1",
                "Test mouse",
                800,
                1_000,
                4,
                DateTimeOffset.UtcNow);
            await repository.UpsertProfileAsync(profile);
            var session = new CaptureSession(
                Guid.NewGuid(),
                profile.Id,
                DateTimeOffset.UtcNow,
                "test",
                "windows",
                10_000_000);
            await repository.CreateSessionAsync(session);
            var events = new[]
            {
                new RawMouseEvent(100, 2, 1, 0, MouseButtonFlags.None, "device-1", 4, 2),
                new RawMouseEvent(200, 3, -1, 0, MouseButtonFlags.LeftDown, "device-1", 11, -3)
            };
            var trial = TrialCapture.Create(
                Guid.NewGuid(),
                session.Id,
                1,
                50,
                100,
                200,
                TrialStatus.Accepted,
                null,
                events,
                session.QpcFrequency);

            await repository.SaveTrialAsync(trial);
            var endpoints = await repository.GetAcceptedEndpointsAsync();
            Assert.Single(endpoints);
            Assert.Equal((5, 0), endpoints[0]);

            await using (var connection = new Microsoft.Data.Sqlite.SqliteConnection(
                             $"Data Source={database};Pooling=False"))
            {
                await connection.OpenAsync();
                await using var command = connection.CreateCommand();
                command.CommandText = "SELECT median_interval_us, max_interval_us, pause_count FROM trials WHERE id = $id;";
                command.Parameters.AddWithValue("$id", trial.Id.ToString("D"));
                await using var reader = await command.ExecuteReaderAsync();
                Assert.True(await reader.ReadAsync());
                Assert.Equal(trial.Metrics.MedianIntervalMicroseconds, reader.GetDouble(0));
                Assert.Equal(trial.Metrics.MaximumIntervalMicroseconds, reader.GetDouble(1));
                Assert.Equal(trial.Metrics.PauseCount, reader.GetInt32(2));

                await reader.DisposeAsync();
                await using var eventCommand = connection.CreateCommand();
                eventCommand.CommandText = """
                    SELECT cursor_dx_pixels, cursor_dy_pixels
                    FROM events
                    WHERE trial_id = $id
                    ORDER BY sequence;
                    """;
                eventCommand.Parameters.AddWithValue("$id", trial.Id.ToString("D"));
                await using var eventReader = await eventCommand.ExecuteReaderAsync();
                Assert.True(await eventReader.ReadAsync());
                Assert.Equal(4, eventReader.GetInt32(0));
                Assert.Equal(2, eventReader.GetInt32(1));
                Assert.True(await eventReader.ReadAsync());
                Assert.Equal(11, eventReader.GetInt32(0));
                Assert.Equal(-3, eventReader.GetInt32(1));
            }

            await repository.SetTrialStatusAsync(trial.Id, TrialStatus.Excluded, "test");
            endpoints = await repository.GetAcceptedEndpointsAsync();
            Assert.Empty(endpoints);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public async Task SchemaInitializationIsIdempotent()
    {
        var directory = Path.Combine(Path.GetTempPath(), $"mousemotionlab-{Guid.NewGuid():N}");
        Directory.CreateDirectory(directory);
        try
        {
            var repository = new DatasetRepository(Path.Combine(directory, "dataset.db"));
            await repository.InitializeAsync();
            await repository.InitializeAsync();
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public async Task SchemaOneIsMigratedWithoutRecreatingTheDatabase()
    {
        var directory = Path.Combine(Path.GetTempPath(), $"mousemotionlab-{Guid.NewGuid():N}");
        Directory.CreateDirectory(directory);
        var database = Path.Combine(directory, "dataset.db");
        try
        {
            var repository = new DatasetRepository(database);
            await repository.InitializeAsync();
            await using (var connection = new Microsoft.Data.Sqlite.SqliteConnection(
                             $"Data Source={database};Pooling=False"))
            {
                await connection.OpenAsync();
                await using var command = connection.CreateCommand();
                command.CommandText = """
                    ALTER TABLE trials DROP COLUMN median_interval_us;
                    ALTER TABLE trials DROP COLUMN max_interval_us;
                    ALTER TABLE trials DROP COLUMN pause_count;
                    ALTER TABLE events DROP COLUMN cursor_dx_pixels;
                    ALTER TABLE events DROP COLUMN cursor_dy_pixels;
                    UPDATE schema_info SET version = 1;
                    """;
                await command.ExecuteNonQueryAsync();
            }

            await repository.InitializeAsync();

            await using var verification = new Microsoft.Data.Sqlite.SqliteConnection(
                $"Data Source={database};Pooling=False");
            await verification.OpenAsync();
            await using var versionCommand = verification.CreateCommand();
            versionCommand.CommandText = "SELECT version FROM schema_info;";
            Assert.Equal(4L, await versionCommand.ExecuteScalarAsync());
            await using var columnsCommand = verification.CreateCommand();
            columnsCommand.CommandText = "PRAGMA table_info(trials);";
            await using var reader = await columnsCommand.ExecuteReaderAsync();
            var columns = new HashSet<string>();
            while (await reader.ReadAsync())
            {
                columns.Add(reader.GetString(1));
            }

            Assert.Contains("median_interval_us", columns);
            Assert.Contains("max_interval_us", columns);
            Assert.Contains("pause_count", columns);
            Assert.Contains("task_type", columns);
            Assert.Contains("target_hit", columns);
            Assert.Contains("target_radius_deg", columns);
            Assert.Contains("target_vel_x_deg_s", columns);
            Assert.Contains("initial_vel_x_mm_s", columns);
            Assert.Contains("reaction_time_ms", columns);

            await using var eventColumnsCommand = verification.CreateCommand();
            eventColumnsCommand.CommandText = "PRAGMA table_info(events);";
            await using var eventReader = await eventColumnsCommand.ExecuteReaderAsync();
            var eventColumns = new HashSet<string>();
            while (await eventReader.ReadAsync())
            {
                eventColumns.Add(eventReader.GetString(1));
            }

            Assert.Contains("cursor_dx_pixels", eventColumns);
            Assert.Contains("cursor_dy_pixels", eventColumns);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public async Task TaskContextPersistsAndMissesAreFilteredFromEndpoints()
    {
        var directory = Path.Combine(Path.GetTempPath(), $"mousemotionlab-{Guid.NewGuid():N}");
        Directory.CreateDirectory(directory);
        var database = Path.Combine(directory, "dataset.db");
        try
        {
            var repository = new DatasetRepository(database);
            await repository.InitializeAsync();
            var profile = new CaptureProfile(Guid.NewGuid(), "dev", "Mouse", 800, 1_000, 1.25, DateTimeOffset.UtcNow);
            await repository.UpsertProfileAsync(profile);
            var session = new CaptureSession(Guid.NewGuid(), profile.Id, DateTimeOffset.UtcNow, "test", "windows", 1_000_000);
            await repository.CreateSessionAsync(session);

            var runId = Guid.NewGuid();
            var hitTrial = TrialCapture.Create(
                Guid.NewGuid(),
                session.Id,
                1,
                0,
                50_000,
                250_000,
                TrialStatus.Accepted,
                null,
                [new(50_000, 100, -20, 0, MouseButtonFlags.LeftDown, "dev")],
                session.QpcFrequency,
                taskContext: new TrialTaskContext(
                    TaskType: TrainingTaskTypes.StaticSixshot,
                    ExerciseRunId: runId,
                    ChainIndex: 2,
                    TargetHit: true,
                    TargetRadiusDeg: 0.95d,
                    TargetDistanceWorld: 28.5d,
                    TargetAngularErrorDeg: 0.31d,
                    TargetIdealDxCounts: 102d,
                    TargetIdealDyCounts: -19d,
                    TargetVelocityXDegPerSec: 12.5d,
                    TargetVelocityYDegPerSec: -3.0d,
                    InitialVelocityXMmPerSec: 45d,
                    InitialVelocityYMmPerSec: -10d,
                    StartYawDeg: 15d,
                    StartPitchDeg: 8d,
                    ReactionTimeMs: 50d));
            var missTrial = TrialCapture.Create(
                Guid.NewGuid(),
                session.Id,
                2,
                250_000,
                300_000,
                450_000,
                TrialStatus.Accepted,
                null,
                [new(300_000, 80, 10, 0, MouseButtonFlags.LeftDown, "dev")],
                session.QpcFrequency,
                taskContext: new TrialTaskContext(
                    TaskType: TrainingTaskTypes.StaticSixshot,
                    ExerciseRunId: runId,
                    ChainIndex: 3,
                    TargetHit: false,
                    TargetRadiusDeg: 0.95d,
                    TargetAngularErrorDeg: 1.8d));

            await repository.SaveTrialAsync(hitTrial);
            await repository.SaveTrialAsync(missTrial);

            var endpoints = await repository.GetAcceptedEndpointsAsync();
            Assert.Single(endpoints);
            Assert.Equal((100, -20), endpoints[0]);

            var summary = await repository.GetDatasetTaskSummaryAsync();
            Assert.Equal(2, summary.TotalAccepted);
            Assert.Equal(1, summary.HitTrials);
            Assert.Equal(1, summary.MissedTrials);
            Assert.Equal(2, summary.AcceptedByTask[TrainingTaskTypes.StaticSixshot]);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public async Task MergeDatabasesCombinesMultipleSourcesPreservesContextAndSkipsDuplicatesAndSelf()
    {
        var directory = Path.Combine(Path.GetTempPath(), $"mousemotionlab-{Guid.NewGuid():N}");
        Directory.CreateDirectory(directory);
        var targetPath = Path.Combine(directory, "mousemotion.db");
        var friendOnePath = Path.Combine(directory, "mousemotion1.db");
        var friendTwoPath = Path.Combine(directory, "friend's mousemotion (2).db");

        try
        {
            var targetRepo = new DatasetRepository(targetPath);
            await targetRepo.InitializeAsync();
            await SeedSampleTrialAsync(
                targetRepo,
                deviceId: "self-mouse",
                dpi: 800,
                dx: 120,
                dy: -30,
                status: TrialStatus.Accepted,
                taskContext: TrialTaskContext.FreeFlick);

            var friendOneRepo = new DatasetRepository(friendOnePath);
            await friendOneRepo.InitializeAsync();
            var friendOneRunId = Guid.NewGuid();
            var friendOneHitId = await SeedSampleTrialAsync(
                friendOneRepo,
                deviceId: "friend-1-mouse",
                dpi: 1_600,
                dx: 240,
                dy: 45,
                status: TrialStatus.Accepted,
                taskContext: new TrialTaskContext(
                    TaskType: TrainingTaskTypes.StaticSixshot,
                    ExerciseRunId: friendOneRunId,
                    ChainIndex: 1,
                    TargetHit: true,
                    TargetRadiusDeg: 0.85d,
                    TargetDistanceWorld: 30d,
                    TargetAngularErrorDeg: 0.22d,
                    TargetIdealDxCounts: 242d,
                    TargetIdealDyCounts: 44d,
                    TargetVelocityXDegPerSec: 0d,
                    TargetVelocityYDegPerSec: 0d,
                    InitialVelocityXMmPerSec: 18d,
                    InitialVelocityYMmPerSec: -4d,
                    StartYawDeg: 10d,
                    StartPitchDeg: -5d,
                    ReactionTimeMs: 42d),
                includeCursorSamples: true);
            await SeedSampleTrialAsync(
                friendOneRepo,
                deviceId: "friend-1-mouse",
                dpi: 1_600,
                dx: 50,
                dy: 50,
                status: TrialStatus.Excluded,
                taskContext: TrialTaskContext.FreeFlick);

            var friendTwoRepo = new DatasetRepository(friendTwoPath);
            await friendTwoRepo.InitializeAsync();
            await SeedSampleTrialAsync(
                friendTwoRepo,
                deviceId: "friend-2-mouse",
                dpi: 1_000,
                dx: -180,
                dy: 60,
                status: TrialStatus.Accepted,
                taskContext: new TrialTaskContext(
                    TaskType: TrainingTaskTypes.StaticGridshot,
                    ExerciseRunId: Guid.NewGuid(),
                    ChainIndex: 0,
                    TargetHit: true,
                    TargetRadiusDeg: 2.1d));
            await SeedSampleTrialAsync(
                friendTwoRepo,
                deviceId: "friend-2-mouse",
                dpi: 1_000,
                dx: -90,
                dy: 10,
                status: TrialStatus.Accepted,
                taskContext: new TrialTaskContext(
                    TaskType: TrainingTaskTypes.StaticGridshot,
                    ExerciseRunId: Guid.NewGuid(),
                    ChainIndex: 1,
                    TargetHit: false,
                    TargetRadiusDeg: 2.1d));

            // Include target itself and a duplicate path to verify filtering and deduplication.
            var firstMerge = await targetRepo.MergeDatabasesAsync(
                [targetPath, friendOnePath, friendTwoPath, friendOnePath]);

            Assert.Equal(2, firstMerge.MergedFileCount);
            Assert.Equal(1, firstMerge.SkippedSelfCount);
            Assert.Equal(4, firstMerge.ProfilesAdded);
            Assert.Equal(4, firstMerge.SessionsAdded);
            Assert.Equal(4, firstMerge.TrialsAdded);
            Assert.Equal(3, firstMerge.AcceptedTrialsAdded);
            Assert.Equal(0, firstMerge.DuplicateTrialsSkipped);
            Assert.Equal(8, firstMerge.EventsAdded);

            var summary = await targetRepo.GetDatasetTaskSummaryAsync();
            Assert.Equal(4, summary.TotalAccepted);
            Assert.Equal(2, summary.HitTrials);
            Assert.Equal(1, summary.MissedTrials);
            Assert.Equal(1, summary.AcceptedByTask[TrainingTaskTypes.FreeFlick]);
            Assert.Equal(1, summary.AcceptedByTask[TrainingTaskTypes.StaticSixshot]);
            Assert.Equal(2, summary.AcceptedByTask[TrainingTaskTypes.StaticGridshot]);

            var endpoints = await targetRepo.GetAcceptedEndpointsAsync();
            Assert.Equal(3, endpoints.Count);
            Assert.Contains((120, -30), endpoints);
            Assert.Contains((240, 45), endpoints);
            Assert.Contains((-180, 60), endpoints);

            // Verify v4 metadata and cursor samples survived intact.
            await using (var verification = new Microsoft.Data.Sqlite.SqliteConnection(
                             $"Data Source={targetPath};Pooling=False"))
            {
                await verification.OpenAsync();
                await using var trialCommand = verification.CreateCommand();
                trialCommand.CommandText = """
                    SELECT task_type, target_hit, target_radius_deg, reaction_time_ms
                    FROM trials
                    WHERE id = $id;
                    """;
                trialCommand.Parameters.AddWithValue("$id", friendOneHitId.ToString("D"));
                await using var reader = await trialCommand.ExecuteReaderAsync();
                Assert.True(await reader.ReadAsync());
                Assert.Equal(TrainingTaskTypes.StaticSixshot, reader.GetString(0));
                Assert.Equal(1, reader.GetInt32(1));
                Assert.Equal(0.85d, reader.GetDouble(2), 6);
                Assert.Equal(42d, reader.GetDouble(3), 6);

                await reader.DisposeAsync();
                await using var eventCommand = verification.CreateCommand();
                eventCommand.CommandText = """
                    SELECT cursor_dx_pixels, cursor_dy_pixels
                    FROM events
                    WHERE trial_id = $id
                    ORDER BY sequence;
                    """;
                eventCommand.Parameters.AddWithValue("$id", friendOneHitId.ToString("D"));
                await using var eventReader = await eventCommand.ExecuteReaderAsync();
                Assert.True(await eventReader.ReadAsync());
                Assert.Equal(5, eventReader.GetInt32(0));
                Assert.Equal(-2, eventReader.GetInt32(1));
            }

            // Re-merging the same files must be idempotent.
            var secondMerge = await targetRepo.MergeDatabasesAsync([friendOnePath, friendTwoPath]);
            Assert.Equal(2, secondMerge.MergedFileCount);
            Assert.Equal(0, secondMerge.TrialsAdded);
            Assert.Equal(0, secondMerge.AcceptedTrialsAdded);
            Assert.Equal(4, secondMerge.DuplicateTrialsSkipped);
            Assert.Equal(0, secondMerge.EventsAdded);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public async Task MergeDatabasesSupportsLegacySchemaOneSources()
    {
        var directory = Path.Combine(Path.GetTempPath(), $"mousemotionlab-{Guid.NewGuid():N}");
        Directory.CreateDirectory(directory);
        var targetPath = Path.Combine(directory, "target.db");
        var legacySourcePath = Path.Combine(directory, "legacy-v1.db");

        try
        {
            var targetRepo = new DatasetRepository(targetPath);
            await targetRepo.InitializeAsync();

            var sourceRepo = new DatasetRepository(legacySourcePath);
            await sourceRepo.InitializeAsync();
            await SeedSampleTrialAsync(
                sourceRepo,
                deviceId: "legacy-mouse",
                dpi: 800,
                dx: 300,
                dy: -100,
                status: TrialStatus.Accepted,
                taskContext: TrialTaskContext.FreeFlick);

            // Downgrade the source DB to schema v1 to simulate an older capture file.
            await using (var connection = new Microsoft.Data.Sqlite.SqliteConnection(
                             $"Data Source={legacySourcePath};Pooling=False"))
            {
                await connection.OpenAsync();
                await using var command = connection.CreateCommand();
                command.CommandText = """
                    DROP INDEX IF EXISTS ix_trials_task_status;
                    ALTER TABLE trials DROP COLUMN median_interval_us;
                    ALTER TABLE trials DROP COLUMN max_interval_us;
                    ALTER TABLE trials DROP COLUMN pause_count;
                    ALTER TABLE trials DROP COLUMN task_type;
                    ALTER TABLE trials DROP COLUMN exercise_run_id;
                    ALTER TABLE trials DROP COLUMN chain_index;
                    ALTER TABLE trials DROP COLUMN target_hit;
                    ALTER TABLE trials DROP COLUMN target_radius_deg;
                    ALTER TABLE trials DROP COLUMN target_distance_world;
                    ALTER TABLE trials DROP COLUMN target_angular_error_deg;
                    ALTER TABLE trials DROP COLUMN target_ideal_dx_counts;
                    ALTER TABLE trials DROP COLUMN target_ideal_dy_counts;
                    ALTER TABLE trials DROP COLUMN target_vel_x_deg_s;
                    ALTER TABLE trials DROP COLUMN target_vel_y_deg_s;
                    ALTER TABLE trials DROP COLUMN initial_vel_x_mm_s;
                    ALTER TABLE trials DROP COLUMN initial_vel_y_mm_s;
                    ALTER TABLE trials DROP COLUMN start_yaw_deg;
                    ALTER TABLE trials DROP COLUMN start_pitch_deg;
                    ALTER TABLE trials DROP COLUMN reaction_time_ms;
                    ALTER TABLE events DROP COLUMN cursor_dx_pixels;
                    ALTER TABLE events DROP COLUMN cursor_dy_pixels;
                    UPDATE schema_info SET version = 1;
                    """;
                await command.ExecuteNonQueryAsync();
            }

            var result = await targetRepo.MergeDatabasesAsync([legacySourcePath]);
            Assert.Equal(1, result.MergedFileCount);
            Assert.Equal(1, result.TrialsAdded);
            Assert.Equal(1, result.AcceptedTrialsAdded);
            Assert.Equal(2, result.EventsAdded);

            var summary = await targetRepo.GetDatasetTaskSummaryAsync();
            Assert.Equal(1, summary.TotalAccepted);
            Assert.Equal(1, summary.AcceptedByTask[TrainingTaskTypes.FreeFlick]);

            var endpoints = await targetRepo.GetAcceptedEndpointsAsync();
            Assert.Single(endpoints);
            Assert.Equal((300, -100), endpoints[0]);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public async Task MergeDatabasesFailsFastOnInvalidFileWithoutModifyingTarget()
    {
        var directory = Path.Combine(Path.GetTempPath(), $"mousemotionlab-{Guid.NewGuid():N}");
        Directory.CreateDirectory(directory);
        var targetPath = Path.Combine(directory, "target.db");
        var validSourcePath = Path.Combine(directory, "valid.db");
        var corruptSourcePath = Path.Combine(directory, "corrupt.db");

        try
        {
            var targetRepo = new DatasetRepository(targetPath);
            await targetRepo.InitializeAsync();

            var validSourceRepo = new DatasetRepository(validSourcePath);
            await validSourceRepo.InitializeAsync();
            await SeedSampleTrialAsync(
                validSourceRepo,
                deviceId: "valid-mouse",
                dpi: 800,
                dx: 100,
                dy: 20,
                status: TrialStatus.Accepted,
                taskContext: TrialTaskContext.FreeFlick);

            await File.WriteAllTextAsync(corruptSourcePath, "not a sqlite database");

            await Assert.ThrowsAsync<InvalidDataException>(
                () => targetRepo.MergeDatabasesAsync([validSourcePath, corruptSourcePath]));

            var summary = await targetRepo.GetDatasetTaskSummaryAsync();
            Assert.Equal(0, summary.TotalAccepted);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public async Task MergeDatabasesReadsReadOnlySourceFile()
    {
        var directory = Path.Combine(Path.GetTempPath(), $"mousemotionlab-{Guid.NewGuid():N}");
        Directory.CreateDirectory(directory);
        var targetPath = Path.Combine(directory, "target.db");
        var readOnlySourcePath = Path.Combine(directory, "readonly.db");

        try
        {
            var targetRepo = new DatasetRepository(targetPath);
            await targetRepo.InitializeAsync();

            var sourceRepo = new DatasetRepository(readOnlySourcePath);
            await sourceRepo.InitializeAsync();
            await SeedSampleTrialAsync(
                sourceRepo,
                deviceId: "ro-mouse",
                dpi: 800,
                dx: 210,
                dy: -40,
                status: TrialStatus.Accepted,
                taskContext: TrialTaskContext.FreeFlick);

            File.SetAttributes(readOnlySourcePath, FileAttributes.ReadOnly);

            var result = await targetRepo.MergeDatabasesAsync([readOnlySourcePath]);
            Assert.Equal(1, result.MergedFileCount);
            Assert.Equal(1, result.AcceptedTrialsAdded);
        }
        finally
        {
            if (File.Exists(readOnlySourcePath))
            {
                File.SetAttributes(readOnlySourcePath, FileAttributes.Normal);
            }

            Directory.Delete(directory, recursive: true);
        }
    }

    private static async Task<Guid> SeedSampleTrialAsync(
        DatasetRepository repository,
        string deviceId,
        int dpi,
        int dx,
        int dy,
        TrialStatus status,
        TrialTaskContext taskContext,
        bool includeCursorSamples = false)
    {
        var profile = new CaptureProfile(
            Guid.NewGuid(),
            deviceId,
            $"Mouse {deviceId}",
            dpi,
            1_000,
            1.25d,
            DateTimeOffset.UtcNow);
        await repository.UpsertProfileAsync(profile);

        var session = new CaptureSession(
            Guid.NewGuid(),
            profile.Id,
            DateTimeOffset.UtcNow,
            "test",
            "windows",
            1_000_000);
        await repository.CreateSessionAsync(session);

        var firstDx = dx / 2;
        var firstDy = dy / 2;
        var events = new[]
        {
            new RawMouseEvent(
                10_000,
                firstDx,
                firstDy,
                0,
                MouseButtonFlags.None,
                deviceId,
                includeCursorSamples ? 5 : null,
                includeCursorSamples ? -2 : null),
            new RawMouseEvent(
                30_000,
                dx - firstDx,
                dy - firstDy,
                0,
                MouseButtonFlags.LeftDown,
                deviceId,
                includeCursorSamples ? 12 : null,
                includeCursorSamples ? -6 : null)
        };

        var trial = TrialCapture.Create(
            Guid.NewGuid(),
            session.Id,
            1,
            0,
            10_000,
            30_000,
            status,
            status == TrialStatus.Excluded ? "excluded_by_user" : null,
            events,
            session.QpcFrequency,
            taskContext: taskContext);
        await repository.SaveTrialAsync(trial);
        return trial.Id;
    }
}

