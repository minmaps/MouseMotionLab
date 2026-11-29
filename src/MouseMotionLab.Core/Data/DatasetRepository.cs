using Microsoft.Data.Sqlite;
using MouseMotionLab.Core.Analysis;
using MouseMotionLab.Core.Domain;

namespace MouseMotionLab.Core.Data;

public sealed record DatasetMergeFileResult(
    string SourcePath,
    int ProfilesAdded,
    int SessionsAdded,
    int TrialsAdded,
    int AcceptedTrialsAdded,
    int DuplicateTrialsSkipped,
    int EventsAdded);

public sealed record DatasetMergeResult(
    IReadOnlyList<DatasetMergeFileResult> Files,
    int SkippedSelfCount)
{
    public int MergedFileCount => Files.Count;

    public int ProfilesAdded => Files.Sum(file => file.ProfilesAdded);

    public int SessionsAdded => Files.Sum(file => file.SessionsAdded);

    public int TrialsAdded => Files.Sum(file => file.TrialsAdded);

    public int AcceptedTrialsAdded => Files.Sum(file => file.AcceptedTrialsAdded);

    public int DuplicateTrialsSkipped => Files.Sum(file => file.DuplicateTrialsSkipped);

    public int EventsAdded => Files.Sum(file => file.EventsAdded);
}

public sealed class DatasetRepository
{
    public const int CurrentSchemaVersion = 4;
    private static readonly StringComparer PathComparer = OperatingSystem.IsWindows()
        ? StringComparer.OrdinalIgnoreCase
        : StringComparer.Ordinal;
    private static readonly string[] RequiredTables = ["schema_info", "profiles", "sessions", "trials", "events"];
    private static readonly string[] RequiredProfileColumns =
        ["id", "device_id", "display_name", "dpi", "nominal_polling_hz", "created_utc"];
    private static readonly string[] RequiredSessionColumns =
        ["id", "profile_id", "started_utc", "app_version", "os_version", "qpc_frequency"];
    private static readonly string[] RequiredTrialColumns =
    [
        "id", "session_id", "ordinal", "armed_qpc", "first_motion_qpc", "terminal_qpc",
        "target_dx", "target_dy", "path_length_counts", "duration_us",
        "effective_packet_hz", "event_count", "status", "rejection_reason", "created_utc"
    ];
    private static readonly string[] RequiredEventColumns =
        ["trial_id", "sequence", "qpc_ticks", "dx", "dy", "wheel_delta", "button_flags"];

    private readonly string _connectionString;
    private readonly SemaphoreSlim _writeGate = new(1, 1);

    public string DatabasePath { get; }

    public DatasetRepository(string databasePath)
    {
        if (string.IsNullOrWhiteSpace(databasePath))
        {
            throw new ArgumentException("Database path is required.", nameof(databasePath));
        }

        var fullPath = Path.GetFullPath(databasePath);
        DatabasePath = fullPath;
        Directory.CreateDirectory(Path.GetDirectoryName(fullPath)!);
        _connectionString = new SqliteConnectionStringBuilder
        {
            DataSource = fullPath,
            Mode = SqliteOpenMode.ReadWriteCreate,
            Cache = SqliteCacheMode.Shared,
            ForeignKeys = true,
            Pooling = false
        }.ToString();
    }

    public async Task InitializeAsync(CancellationToken cancellationToken = default)
    {
        await _writeGate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            await using var connection = await OpenConnectionAsync(cancellationToken).ConfigureAwait(false);
            await using var command = connection.CreateCommand();
            command.CommandText = SchemaSql;
            await command.ExecuteNonQueryAsync(cancellationToken).ConfigureAwait(false);

            await using var versionCommand = connection.CreateCommand();
            versionCommand.CommandText = "SELECT version FROM schema_info LIMIT 1;";
            var version = Convert.ToInt32(
                await versionCommand.ExecuteScalarAsync(cancellationToken).ConfigureAwait(false),
                System.Globalization.CultureInfo.InvariantCulture);
            if (version is < 1 or > CurrentSchemaVersion)
            {
                throw new InvalidDataException(
                    $"Dataset schema version {version} is not supported by this application ({CurrentSchemaVersion}).");
            }

            await EnsureTrialDiagnosticsColumnsAsync(connection, cancellationToken).ConfigureAwait(false);
            await EnsureCursorSampleColumnsAsync(connection, cancellationToken).ConfigureAwait(false);
            await EnsureTaskContextColumnsAsync(connection, cancellationToken).ConfigureAwait(false);
            await EnsureIndexesAsync(connection, cancellationToken).ConfigureAwait(false);

            if (version < CurrentSchemaVersion)
            {
                await using var migrateVersion = connection.CreateCommand();
                migrateVersion.CommandText = "UPDATE schema_info SET version = $version;";
                migrateVersion.Parameters.AddWithValue("$version", CurrentSchemaVersion);
                await migrateVersion.ExecuteNonQueryAsync(cancellationToken).ConfigureAwait(false);
            }
        }
        finally
        {
            _writeGate.Release();
        }
    }

    public async Task UpsertProfileAsync(CaptureProfile profile, CancellationToken cancellationToken = default)
    {
        profile.Validate();
        await _writeGate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            await using var connection = await OpenConnectionAsync(cancellationToken).ConfigureAwait(false);
            await using var command = connection.CreateCommand();
            command.CommandText = """
                INSERT INTO profiles (
                    id, device_id, display_name, dpi, nominal_polling_hz,
                    display_pixels_per_mm, created_utc)
                VALUES (
                    $id, $deviceId, $displayName, $dpi, $pollingHz,
                    $displayScale, $createdUtc)
                ON CONFLICT(id) DO UPDATE SET
                    device_id = excluded.device_id,
                    display_name = excluded.display_name,
                    dpi = excluded.dpi,
                    nominal_polling_hz = excluded.nominal_polling_hz,
                    display_pixels_per_mm = excluded.display_pixels_per_mm;
                """;
            command.Parameters.AddWithValue("$id", profile.Id.ToString("D"));
            command.Parameters.AddWithValue("$deviceId", profile.DeviceId);
            command.Parameters.AddWithValue("$displayName", profile.DisplayName);
            command.Parameters.AddWithValue("$dpi", profile.Dpi);
            command.Parameters.AddWithValue("$pollingHz", profile.NominalPollingHz);
            command.Parameters.AddWithValue("$displayScale", profile.DisplayPixelsPerMillimeter);
            command.Parameters.AddWithValue("$createdUtc", profile.CreatedUtc.ToString("O"));
            await command.ExecuteNonQueryAsync(cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            _writeGate.Release();
        }
    }

    public async Task CreateSessionAsync(CaptureSession session, CancellationToken cancellationToken = default)
    {
        await _writeGate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            await using var connection = await OpenConnectionAsync(cancellationToken).ConfigureAwait(false);
            await using var command = connection.CreateCommand();
            command.CommandText = """
                INSERT INTO sessions (
                    id, profile_id, started_utc, app_version, os_version, qpc_frequency)
                VALUES ($id, $profileId, $startedUtc, $appVersion, $osVersion, $qpcFrequency);
                """;
            command.Parameters.AddWithValue("$id", session.Id.ToString("D"));
            command.Parameters.AddWithValue("$profileId", session.ProfileId.ToString("D"));
            command.Parameters.AddWithValue("$startedUtc", session.StartedUtc.ToString("O"));
            command.Parameters.AddWithValue("$appVersion", session.AppVersion);
            command.Parameters.AddWithValue("$osVersion", session.OsVersion);
            command.Parameters.AddWithValue("$qpcFrequency", session.QpcFrequency);
            await command.ExecuteNonQueryAsync(cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            _writeGate.Release();
        }
    }

    public async Task SaveTrialAsync(TrialCapture trial, CancellationToken cancellationToken = default)
    {
        var context = trial.EffectiveTaskContext;
        await _writeGate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            await using var connection = await OpenConnectionAsync(cancellationToken).ConfigureAwait(false);
            using var transaction = connection.BeginTransaction();

            await using (var trialCommand = connection.CreateCommand())
            {
                trialCommand.Transaction = transaction;
                trialCommand.CommandText = """
                    INSERT INTO trials (
                        id, session_id, ordinal, armed_qpc, first_motion_qpc, terminal_qpc,
                        target_dx, target_dy, path_length_counts, duration_us,
                        effective_packet_hz, event_count, median_interval_us, max_interval_us,
                        pause_count, status, rejection_reason, created_utc,
                        task_type, exercise_run_id, chain_index, target_hit,
                        target_radius_deg, target_distance_world, target_angular_error_deg,
                        target_ideal_dx_counts, target_ideal_dy_counts,
                        target_vel_x_deg_s, target_vel_y_deg_s,
                        initial_vel_x_mm_s, initial_vel_y_mm_s,
                        start_yaw_deg, start_pitch_deg, reaction_time_ms)
                    VALUES (
                        $id, $sessionId, $ordinal, $armedQpc, $firstMotionQpc, $terminalQpc,
                        $targetDx, $targetDy, $pathLength, $durationUs,
                        $effectiveHz, $eventCount, $medianIntervalUs, $maxIntervalUs,
                        $pauseCount, $status, $reason, $createdUtc,
                        $taskType, $exerciseRunId, $chainIndex, $targetHit,
                        $targetRadiusDeg, $targetDistanceWorld, $targetAngularErrorDeg,
                        $targetIdealDx, $targetIdealDy,
                        $targetVelX, $targetVelY,
                        $initialVelX, $initialVelY,
                        $startYawDeg, $startPitchDeg, $reactionTimeMs);
                    """;
                trialCommand.Parameters.AddWithValue("$id", trial.Id.ToString("D"));
                trialCommand.Parameters.AddWithValue("$sessionId", trial.SessionId.ToString("D"));
                trialCommand.Parameters.AddWithValue("$ordinal", trial.Ordinal);
                trialCommand.Parameters.AddWithValue("$armedQpc", trial.ArmedQpc);
                trialCommand.Parameters.AddWithValue("$firstMotionQpc", trial.FirstMotionQpc);
                trialCommand.Parameters.AddWithValue("$terminalQpc", trial.TerminalQpc);
                trialCommand.Parameters.AddWithValue("$targetDx", trial.Metrics.TargetDx);
                trialCommand.Parameters.AddWithValue("$targetDy", trial.Metrics.TargetDy);
                trialCommand.Parameters.AddWithValue("$pathLength", trial.Metrics.PathLengthCounts);
                trialCommand.Parameters.AddWithValue("$durationUs", trial.Metrics.DurationMicroseconds);
                trialCommand.Parameters.AddWithValue("$effectiveHz", trial.Metrics.EffectivePacketHz);
                trialCommand.Parameters.AddWithValue("$eventCount", trial.Metrics.EventCount);
                trialCommand.Parameters.AddWithValue("$medianIntervalUs", trial.Metrics.MedianIntervalMicroseconds);
                trialCommand.Parameters.AddWithValue("$maxIntervalUs", trial.Metrics.MaximumIntervalMicroseconds);
                trialCommand.Parameters.AddWithValue("$pauseCount", trial.Metrics.PauseCount);
                trialCommand.Parameters.AddWithValue("$status", trial.Status.ToString().ToLowerInvariant());
                trialCommand.Parameters.AddWithValue("$reason", (object?)trial.RejectionReason ?? DBNull.Value);
                trialCommand.Parameters.AddWithValue("$createdUtc", trial.CreatedUtc.ToString("O"));
                trialCommand.Parameters.AddWithValue("$taskType", TrainingTaskTypes.Normalize(context.TaskType));
                trialCommand.Parameters.AddWithValue("$exerciseRunId", context.ExerciseRunId is { } runId ? runId.ToString("D") : DBNull.Value);
                trialCommand.Parameters.AddWithValue("$chainIndex", context.ChainIndex);
                trialCommand.Parameters.AddWithValue("$targetHit", context.TargetHit is { } hit ? (hit ? 1 : 0) : DBNull.Value);
                trialCommand.Parameters.AddWithValue("$targetRadiusDeg", DbDouble(context.TargetRadiusDeg));
                trialCommand.Parameters.AddWithValue("$targetDistanceWorld", DbDouble(context.TargetDistanceWorld));
                trialCommand.Parameters.AddWithValue("$targetAngularErrorDeg", DbDouble(context.TargetAngularErrorDeg));
                trialCommand.Parameters.AddWithValue("$targetIdealDx", DbDouble(context.TargetIdealDxCounts));
                trialCommand.Parameters.AddWithValue("$targetIdealDy", DbDouble(context.TargetIdealDyCounts));
                trialCommand.Parameters.AddWithValue("$targetVelX", DbDouble(context.TargetVelocityXDegPerSec));
                trialCommand.Parameters.AddWithValue("$targetVelY", DbDouble(context.TargetVelocityYDegPerSec));
                trialCommand.Parameters.AddWithValue("$initialVelX", DbDouble(context.InitialVelocityXMmPerSec));
                trialCommand.Parameters.AddWithValue("$initialVelY", DbDouble(context.InitialVelocityYMmPerSec));
                trialCommand.Parameters.AddWithValue("$startYawDeg", DbDouble(context.StartYawDeg));
                trialCommand.Parameters.AddWithValue("$startPitchDeg", DbDouble(context.StartPitchDeg));
                trialCommand.Parameters.AddWithValue("$reactionTimeMs", DbDouble(context.ReactionTimeMs));
                await trialCommand.ExecuteNonQueryAsync(cancellationToken).ConfigureAwait(false);
            }

            await using (var eventCommand = connection.CreateCommand())
            {
                eventCommand.Transaction = transaction;
                eventCommand.CommandText = """
                    INSERT INTO events (
                        trial_id, sequence, qpc_ticks, dx, dy, wheel_delta, button_flags,
                        cursor_dx_pixels, cursor_dy_pixels)
                    VALUES (
                        $trialId, $sequence, $qpcTicks, $dx, $dy, $wheelDelta, $buttonFlags,
                        $cursorDxPixels, $cursorDyPixels);
                    """;
                var trialId = eventCommand.Parameters.Add("$trialId", SqliteType.Text);
                var sequence = eventCommand.Parameters.Add("$sequence", SqliteType.Integer);
                var qpcTicks = eventCommand.Parameters.Add("$qpcTicks", SqliteType.Integer);
                var dx = eventCommand.Parameters.Add("$dx", SqliteType.Integer);
                var dy = eventCommand.Parameters.Add("$dy", SqliteType.Integer);
                var wheelDelta = eventCommand.Parameters.Add("$wheelDelta", SqliteType.Integer);
                var buttonFlags = eventCommand.Parameters.Add("$buttonFlags", SqliteType.Integer);
                var cursorDxPixels = eventCommand.Parameters.Add("$cursorDxPixels", SqliteType.Integer);
                var cursorDyPixels = eventCommand.Parameters.Add("$cursorDyPixels", SqliteType.Integer);

                trialId.Value = trial.Id.ToString("D");
                for (var index = 0; index < trial.Events.Count; index++)
                {
                    var item = trial.Events[index];
                    sequence.Value = index;
                    qpcTicks.Value = item.QpcTicks;
                    dx.Value = item.Dx;
                    dy.Value = item.Dy;
                    wheelDelta.Value = item.WheelDelta;
                    buttonFlags.Value = (int)item.ButtonFlags;
                    cursorDxPixels.Value = (object?)item.CursorDxPixels ?? DBNull.Value;
                    cursorDyPixels.Value = (object?)item.CursorDyPixels ?? DBNull.Value;
                    await eventCommand.ExecuteNonQueryAsync(cancellationToken).ConfigureAwait(false);
                }
            }

            transaction.Commit();
        }
        finally
        {
            _writeGate.Release();
        }
    }

    public async Task SetTrialStatusAsync(
        Guid trialId,
        TrialStatus status,
        string? reason,
        CancellationToken cancellationToken = default)
    {
        await _writeGate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            await using var connection = await OpenConnectionAsync(cancellationToken).ConfigureAwait(false);
            await using var command = connection.CreateCommand();
            command.CommandText = """
                UPDATE trials
                SET status = $status, rejection_reason = $reason
                WHERE id = $id;
                """;
            command.Parameters.AddWithValue("$id", trialId.ToString("D"));
            command.Parameters.AddWithValue("$status", status.ToString().ToLowerInvariant());
            command.Parameters.AddWithValue("$reason", (object?)reason ?? DBNull.Value);
            await command.ExecuteNonQueryAsync(cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            _writeGate.Release();
        }
    }

    public async Task<IReadOnlyList<(int Dx, int Dy)>> GetAcceptedEndpointsAsync(
        int limit = 25_000,
        CancellationToken cancellationToken = default)
    {
        await using var connection = await OpenConnectionAsync(cancellationToken).ConfigureAwait(false);
        await using var command = connection.CreateCommand();
        command.CommandText = """
            SELECT target_dx, target_dy
            FROM trials
            WHERE status = 'accepted'
              AND (target_hit IS NULL OR target_hit = 1)
            ORDER BY created_utc DESC
            LIMIT $limit;
            """;
        command.Parameters.AddWithValue("$limit", limit);

        var result = new List<(int Dx, int Dy)>();
        await using var reader = await command.ExecuteReaderAsync(cancellationToken).ConfigureAwait(false);
        while (await reader.ReadAsync(cancellationToken).ConfigureAwait(false))
        {
            result.Add((reader.GetInt32(0), reader.GetInt32(1)));
        }

        return result;
    }

    public async Task<string?> GetLastActiveDeviceIdAsync(CancellationToken cancellationToken = default)
    {
        await using var connection = await OpenConnectionAsync(cancellationToken).ConfigureAwait(false);
        await using var command = connection.CreateCommand();
        command.CommandText = """
            SELECT p.device_id
            FROM trials t
            JOIN sessions s ON s.id = t.session_id
            JOIN profiles p ON p.id = s.profile_id
            WHERE t.status = 'accepted'
            ORDER BY t.created_utc DESC
            LIMIT 1;
            """;
        var scalar = await command.ExecuteScalarAsync(cancellationToken).ConfigureAwait(false);
        return scalar as string;
    }

    public async Task<DatasetTaskSummary> GetDatasetTaskSummaryAsync(
        CancellationToken cancellationToken = default)
    {
        await using var connection = await OpenConnectionAsync(cancellationToken).ConfigureAwait(false);
        await using var command = connection.CreateCommand();
        command.CommandText = """
            SELECT
                COALESCE(task_type, 'free_flick') AS task_type,
                COUNT(*) AS total_count,
                SUM(CASE WHEN target_hit = 1 THEN 1 ELSE 0 END) AS hit_count,
                SUM(CASE WHEN target_hit = 0 THEN 1 ELSE 0 END) AS miss_count
            FROM trials
            WHERE status = 'accepted'
            GROUP BY COALESCE(task_type, 'free_flick');
            """;

        var byTask = new Dictionary<string, int>(StringComparer.Ordinal);
        var totalAccepted = 0;
        var hitTrials = 0;
        var missedTrials = 0;
        await using var reader = await command.ExecuteReaderAsync(cancellationToken).ConfigureAwait(false);
        while (await reader.ReadAsync(cancellationToken).ConfigureAwait(false))
        {
            var taskType = TrainingTaskTypes.Normalize(reader.GetString(0));
            var count = reader.GetInt32(1);
            var hits = reader.IsDBNull(2) ? 0 : reader.GetInt32(2);
            var misses = reader.IsDBNull(3) ? 0 : reader.GetInt32(3);
            byTask[taskType] = byTask.GetValueOrDefault(taskType) + count;
            totalAccepted += count;
            hitTrials += hits;
            missedTrials += misses;
        }

        return new DatasetTaskSummary(totalAccepted, hitTrials, missedTrials, byTask);
    }

    public async Task<SpeedCurveSummary> GetSpeedCurvesAsync(CancellationToken cancellationToken = default)
    {
        await using var connection = await OpenConnectionAsync(cancellationToken).ConfigureAwait(false);
        await using var command = connection.CreateCommand();
        command.CommandText = """
            SELECT t.id, t.first_motion_qpc, t.terminal_qpc, s.qpc_frequency, p.dpi,
                   e.qpc_ticks, e.dx, e.dy
            FROM trials t
            JOIN sessions s ON s.id = t.session_id
            JOIN profiles p ON p.id = s.profile_id
            LEFT JOIN events e ON e.trial_id = t.id
            WHERE t.status = 'accepted'
              AND (t.target_hit IS NULL OR t.target_hit = 1)
            ORDER BY t.id, e.sequence;
            """;

        var accumulator = new SpeedCurveAccumulator();
        var events = new List<SpeedCurveEvent>();
        string? trialId = null;
        long firstMotionQpc = 0;
        long terminalQpc = 0;
        long qpcFrequency = 0;
        var dpi = 0;
        await using var reader = await command.ExecuteReaderAsync(cancellationToken).ConfigureAwait(false);
        while (await reader.ReadAsync(cancellationToken).ConfigureAwait(false))
        {
            cancellationToken.ThrowIfCancellationRequested();
            var nextTrialId = reader.GetString(0);
            if (nextTrialId != trialId)
            {
                if (trialId is not null)
                {
                    accumulator.AddTrial(firstMotionQpc, terminalQpc, qpcFrequency, dpi, events);
                    events.Clear();
                }

                trialId = nextTrialId;
                firstMotionQpc = reader.GetInt64(1);
                terminalQpc = reader.GetInt64(2);
                qpcFrequency = reader.GetInt64(3);
                dpi = reader.GetInt32(4);
            }

            if (!reader.IsDBNull(5))
            {
                events.Add(new SpeedCurveEvent(reader.GetInt64(5), reader.GetInt32(6), reader.GetInt32(7)));
            }
        }

        if (trialId is not null)
        {
            accumulator.AddTrial(firstMotionQpc, terminalQpc, qpcFrequency, dpi, events);
        }

        return accumulator.GetSummary();
    }

    public async Task<DatasetMergeResult> MergeDatabasesAsync(
        IEnumerable<string> sourceDatabasePaths,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(sourceDatabasePaths);

        var resolvedSources = new List<string>();
        var seen = new HashSet<string>(PathComparer);
        var skippedSelfCount = 0;

        foreach (var rawPath in sourceDatabasePaths)
        {
            if (string.IsNullOrWhiteSpace(rawPath))
            {
                continue;
            }

            var fullPath = Path.GetFullPath(rawPath);
            if (PathComparer.Equals(fullPath, DatabasePath))
            {
                skippedSelfCount++;
                continue;
            }

            if (seen.Add(fullPath))
            {
                resolvedSources.Add(fullPath);
            }
        }

        if (resolvedSources.Count == 0)
        {
            return new DatasetMergeResult([], skippedSelfCount);
        }

        foreach (var sourcePath in resolvedSources)
        {
            if (!File.Exists(sourcePath))
            {
                throw new FileNotFoundException($"Base SQLite introuvable : {sourcePath}", sourcePath);
            }
        }

        await _writeGate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            await using var connection = await OpenConnectionAsync(cancellationToken).ConfigureAwait(false);

            // Pre-validate every source database before writing so an invalid file fails fast.
            var inspectedSources = new List<(string Path, SourceSchemaInfo Schema)>(resolvedSources.Count);
            foreach (var sourcePath in resolvedSources)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var schema = await InspectSourceDatabaseAsync(connection, sourcePath, cancellationToken)
                    .ConfigureAwait(false);
                inspectedSources.Add((sourcePath, schema));
            }

            var fileResults = new List<DatasetMergeFileResult>(inspectedSources.Count);
            foreach (var (sourcePath, schema) in inspectedSources)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var fileResult = await MergeSingleSourceAsync(connection, sourcePath, schema, cancellationToken)
                    .ConfigureAwait(false);
                fileResults.Add(fileResult);
            }

            await using (var checkpoint = connection.CreateCommand())
            {
                checkpoint.CommandText = "PRAGMA wal_checkpoint(PASSIVE);";
                await checkpoint.ExecuteNonQueryAsync(cancellationToken).ConfigureAwait(false);
            }

            return new DatasetMergeResult(fileResults, skippedSelfCount);
        }
        finally
        {
            _writeGate.Release();
        }
    }

    private static async Task<SourceSchemaInfo> InspectSourceDatabaseAsync(
        SqliteConnection connection,
        string sourcePath,
        CancellationToken cancellationToken)
    {
        var fileName = Path.GetFileName(sourcePath);
        var attached = false;
        try
        {
            await AttachSourceAsync(connection, sourcePath, cancellationToken).ConfigureAwait(false);
            attached = true;

            var tables = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            await using (var tableCommand = connection.CreateCommand())
            {
                tableCommand.CommandText = "SELECT name FROM src.sqlite_master WHERE type = 'table';";
                await using var reader = await tableCommand.ExecuteReaderAsync(cancellationToken).ConfigureAwait(false);
                while (await reader.ReadAsync(cancellationToken).ConfigureAwait(false))
                {
                    tables.Add(reader.GetString(0));
                }
            }

            foreach (var requiredTable in RequiredTables)
            {
                if (!tables.Contains(requiredTable))
                {
                    throw new InvalidDataException(
                        $"Le fichier « {fileName} » n’est pas une base MouseMotionLab valide (table manquante : {requiredTable}).");
                }
            }

            await using (var versionCommand = connection.CreateCommand())
            {
                versionCommand.CommandText = "SELECT version FROM src.schema_info LIMIT 1;";
                var scalar = await versionCommand.ExecuteScalarAsync(cancellationToken).ConfigureAwait(false);
                if (scalar is null or DBNull)
                {
                    throw new InvalidDataException(
                        $"Le fichier « {fileName} » ne contient aucune version de schéma dans schema_info.");
                }

                var version = Convert.ToInt32(scalar, System.Globalization.CultureInfo.InvariantCulture);
                if (version is < 1 or > CurrentSchemaVersion)
                {
                    throw new InvalidDataException(
                        $"Version de schéma {version} non prise en charge dans « {fileName} » (attendu : 1 à {CurrentSchemaVersion}).");
                }
            }

            var profileColumns = await ReadSourceColumnsAsync(connection, "profiles", cancellationToken).ConfigureAwait(false);
            var sessionColumns = await ReadSourceColumnsAsync(connection, "sessions", cancellationToken).ConfigureAwait(false);
            var trialColumns = await ReadSourceColumnsAsync(connection, "trials", cancellationToken).ConfigureAwait(false);
            var eventColumns = await ReadSourceColumnsAsync(connection, "events", cancellationToken).ConfigureAwait(false);

            ValidateRequiredColumns(fileName, "profiles", profileColumns, RequiredProfileColumns);
            ValidateRequiredColumns(fileName, "sessions", sessionColumns, RequiredSessionColumns);
            ValidateRequiredColumns(fileName, "trials", trialColumns, RequiredTrialColumns);
            ValidateRequiredColumns(fileName, "events", eventColumns, RequiredEventColumns);

            return new SourceSchemaInfo(profileColumns, trialColumns, eventColumns);
        }
        catch (SqliteException exception)
        {
            throw new InvalidDataException(
                $"Impossible de lire la base SQLite « {fileName} » : {exception.Message}",
                exception);
        }
        finally
        {
            if (attached)
            {
                await DetachSourceAsync(connection).ConfigureAwait(false);
            }
        }
    }

    private static async Task<DatasetMergeFileResult> MergeSingleSourceAsync(
        SqliteConnection connection,
        string sourcePath,
        SourceSchemaInfo schema,
        CancellationToken cancellationToken)
    {
        var fileName = Path.GetFileName(sourcePath);
        var attached = false;
        try
        {
            await AttachSourceAsync(connection, sourcePath, cancellationToken).ConfigureAwait(false);
            attached = true;

            using var transaction = connection.BeginTransaction();

            var displayScaleExpr = schema.ProfileColumns.Contains("display_pixels_per_mm")
                ? "COALESCE(display_pixels_per_mm, 1.25)"
                : "1.25";
            var profilesAdded = await ExecuteNonQueryAsync(
                connection,
                transaction,
                $"""
                INSERT OR IGNORE INTO main.profiles (
                    id, device_id, display_name, dpi, nominal_polling_hz,
                    display_pixels_per_mm, created_utc)
                SELECT
                    id, device_id, display_name, dpi, nominal_polling_hz,
                    {displayScaleExpr}, created_utc
                FROM src.profiles;
                """,
                cancellationToken).ConfigureAwait(false);

            var sessionsAdded = await ExecuteNonQueryAsync(
                connection,
                transaction,
                """
                INSERT OR IGNORE INTO main.sessions (
                    id, profile_id, started_utc, app_version, os_version, qpc_frequency)
                SELECT
                    id, profile_id, started_utc, app_version, os_version, qpc_frequency
                FROM src.sessions;
                """,
                cancellationToken).ConfigureAwait(false);

            var sourceTrialCount = await ExecuteCountAsync(
                connection,
                transaction,
                "SELECT COUNT(*) FROM src.trials;",
                cancellationToken).ConfigureAwait(false);
            var acceptedBefore = await ExecuteCountAsync(
                connection,
                transaction,
                "SELECT COUNT(*) FROM main.trials WHERE status = 'accepted';",
                cancellationToken).ConfigureAwait(false);

            var trialsAdded = await ExecuteNonQueryAsync(
                connection,
                transaction,
                $"""
                INSERT OR IGNORE INTO main.trials (
                    id, session_id, ordinal, armed_qpc, first_motion_qpc, terminal_qpc,
                    target_dx, target_dy, path_length_counts, duration_us,
                    effective_packet_hz, event_count, median_interval_us, max_interval_us,
                    pause_count, status, rejection_reason, created_utc,
                    task_type, exercise_run_id, chain_index, target_hit,
                    target_radius_deg, target_distance_world, target_angular_error_deg,
                    target_ideal_dx_counts, target_ideal_dy_counts,
                    target_vel_x_deg_s, target_vel_y_deg_s,
                    initial_vel_x_mm_s, initial_vel_y_mm_s,
                    start_yaw_deg, start_pitch_deg, reaction_time_ms)
                SELECT
                    id, session_id, ordinal, armed_qpc, first_motion_qpc, terminal_qpc,
                    target_dx, target_dy, path_length_counts, duration_us,
                    effective_packet_hz, event_count,
                    {CoalesceColumn(schema.TrialColumns, "median_interval_us", "0")},
                    {CoalesceColumn(schema.TrialColumns, "max_interval_us", "0")},
                    {CoalesceColumn(schema.TrialColumns, "pause_count", "0")},
                    status, rejection_reason, created_utc,
                    {CoalesceColumn(schema.TrialColumns, "task_type", "'free_flick'")},
                    {NullableColumn(schema.TrialColumns, "exercise_run_id")},
                    {CoalesceColumn(schema.TrialColumns, "chain_index", "0")},
                    {NullableColumn(schema.TrialColumns, "target_hit")},
                    {NullableColumn(schema.TrialColumns, "target_radius_deg")},
                    {NullableColumn(schema.TrialColumns, "target_distance_world")},
                    {NullableColumn(schema.TrialColumns, "target_angular_error_deg")},
                    {NullableColumn(schema.TrialColumns, "target_ideal_dx_counts")},
                    {NullableColumn(schema.TrialColumns, "target_ideal_dy_counts")},
                    {NullableColumn(schema.TrialColumns, "target_vel_x_deg_s")},
                    {NullableColumn(schema.TrialColumns, "target_vel_y_deg_s")},
                    {NullableColumn(schema.TrialColumns, "initial_vel_x_mm_s")},
                    {NullableColumn(schema.TrialColumns, "initial_vel_y_mm_s")},
                    {NullableColumn(schema.TrialColumns, "start_yaw_deg")},
                    {NullableColumn(schema.TrialColumns, "start_pitch_deg")},
                    {NullableColumn(schema.TrialColumns, "reaction_time_ms")}
                FROM src.trials;
                """,
                cancellationToken).ConfigureAwait(false);

            var acceptedAfter = await ExecuteCountAsync(
                connection,
                transaction,
                "SELECT COUNT(*) FROM main.trials WHERE status = 'accepted';",
                cancellationToken).ConfigureAwait(false);

            var eventsAdded = await ExecuteNonQueryAsync(
                connection,
                transaction,
                $"""
                INSERT OR IGNORE INTO main.events (
                    trial_id, sequence, qpc_ticks, dx, dy, wheel_delta, button_flags,
                    cursor_dx_pixels, cursor_dy_pixels)
                SELECT
                    trial_id, sequence, qpc_ticks, dx, dy, wheel_delta, button_flags,
                    {NullableColumn(schema.EventColumns, "cursor_dx_pixels")},
                    {NullableColumn(schema.EventColumns, "cursor_dy_pixels")}
                FROM src.events;
                """,
                cancellationToken).ConfigureAwait(false);

            transaction.Commit();

            return new DatasetMergeFileResult(
                sourcePath,
                profilesAdded,
                sessionsAdded,
                trialsAdded,
                Math.Max(0, acceptedAfter - acceptedBefore),
                Math.Max(0, sourceTrialCount - trialsAdded),
                eventsAdded);
        }
        catch (SqliteException exception)
        {
            throw new InvalidDataException(
                $"Échec de la fusion depuis « {fileName} » : {exception.Message}",
                exception);
        }
        finally
        {
            if (attached)
            {
                await DetachSourceAsync(connection).ConfigureAwait(false);
            }
        }
    }

    private static async Task AttachSourceAsync(
        SqliteConnection connection,
        string sourcePath,
        CancellationToken cancellationToken)
    {
        await using var attach = connection.CreateCommand();
        attach.CommandText = "ATTACH DATABASE $path AS src;";
        attach.Parameters.AddWithValue("$path", sourcePath);
        await attach.ExecuteNonQueryAsync(cancellationToken).ConfigureAwait(false);
    }

    private static async Task DetachSourceAsync(SqliteConnection connection)
    {
        try
        {
            await using var detach = connection.CreateCommand();
            detach.CommandText = "DETACH DATABASE src;";
            await detach.ExecuteNonQueryAsync(CancellationToken.None).ConfigureAwait(false);
        }
        catch (SqliteException)
        {
            // Best-effort cleanup; closing the connection also detaches any attached database.
        }
    }

    private static async Task<HashSet<string>> ReadSourceColumnsAsync(
        SqliteConnection connection,
        string tableName,
        CancellationToken cancellationToken)
    {
        var columns = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        await using var command = connection.CreateCommand();
        command.CommandText = $"PRAGMA src.table_info({tableName});";
        await using var reader = await command.ExecuteReaderAsync(cancellationToken).ConfigureAwait(false);
        while (await reader.ReadAsync(cancellationToken).ConfigureAwait(false))
        {
            columns.Add(reader.GetString(1));
        }

        return columns;
    }

    private static void ValidateRequiredColumns(
        string fileName,
        string tableName,
        HashSet<string> actualColumns,
        IReadOnlyList<string> requiredColumns)
    {
        foreach (var column in requiredColumns)
        {
            if (!actualColumns.Contains(column))
            {
                throw new InvalidDataException(
                    $"Le fichier « {fileName} » a un schéma invalide (colonne manquante : {tableName}.{column}).");
            }
        }
    }

    private static string CoalesceColumn(HashSet<string> columns, string name, string defaultLiteral) =>
        columns.Contains(name) ? $"COALESCE({name}, {defaultLiteral})" : defaultLiteral;

    private static string NullableColumn(HashSet<string> columns, string name) =>
        columns.Contains(name) ? name : "NULL";

    private static async Task<int> ExecuteNonQueryAsync(
        SqliteConnection connection,
        SqliteTransaction transaction,
        string sql,
        CancellationToken cancellationToken)
    {
        await using var command = connection.CreateCommand();
        command.Transaction = transaction;
        command.CommandText = sql;
        return await command.ExecuteNonQueryAsync(cancellationToken).ConfigureAwait(false);
    }

    private static async Task<int> ExecuteCountAsync(
        SqliteConnection connection,
        SqliteTransaction transaction,
        string sql,
        CancellationToken cancellationToken)
    {
        await using var command = connection.CreateCommand();
        command.Transaction = transaction;
        command.CommandText = sql;
        var scalar = await command.ExecuteScalarAsync(cancellationToken).ConfigureAwait(false);
        return Convert.ToInt32(scalar, System.Globalization.CultureInfo.InvariantCulture);
    }

    private sealed record SourceSchemaInfo(
        HashSet<string> ProfileColumns,
        HashSet<string> TrialColumns,
        HashSet<string> EventColumns);

    private static object DbDouble(double? value) =>
        value is { } number && double.IsFinite(number) ? number : DBNull.Value;

    private async Task<SqliteConnection> OpenConnectionAsync(CancellationToken cancellationToken)
    {
        var connection = new SqliteConnection(_connectionString);
        await connection.OpenAsync(cancellationToken).ConfigureAwait(false);
        await using var pragma = connection.CreateCommand();
        pragma.CommandText = "PRAGMA foreign_keys=ON; PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;";
        await pragma.ExecuteNonQueryAsync(cancellationToken).ConfigureAwait(false);
        return connection;
    }

    private static async Task EnsureTrialDiagnosticsColumnsAsync(
        SqliteConnection connection,
        CancellationToken cancellationToken)
    {
        await EnsureColumnsAsync(
            connection,
            "trials",
            [
                ("median_interval_us", "ALTER TABLE trials ADD COLUMN median_interval_us REAL NOT NULL DEFAULT 0;"),
                ("max_interval_us", "ALTER TABLE trials ADD COLUMN max_interval_us REAL NOT NULL DEFAULT 0;"),
                ("pause_count", "ALTER TABLE trials ADD COLUMN pause_count INTEGER NOT NULL DEFAULT 0;")
            ],
            cancellationToken).ConfigureAwait(false);
    }

    private static async Task EnsureCursorSampleColumnsAsync(
        SqliteConnection connection,
        CancellationToken cancellationToken)
    {
        await EnsureColumnsAsync(
            connection,
            "events",
            [
                ("cursor_dx_pixels", "ALTER TABLE events ADD COLUMN cursor_dx_pixels INTEGER NULL;"),
                ("cursor_dy_pixels", "ALTER TABLE events ADD COLUMN cursor_dy_pixels INTEGER NULL;")
            ],
            cancellationToken).ConfigureAwait(false);
    }

    private static async Task EnsureTaskContextColumnsAsync(
        SqliteConnection connection,
        CancellationToken cancellationToken)
    {
        await EnsureColumnsAsync(
            connection,
            "trials",
            [
                ("task_type", "ALTER TABLE trials ADD COLUMN task_type TEXT NOT NULL DEFAULT 'free_flick';"),
                ("exercise_run_id", "ALTER TABLE trials ADD COLUMN exercise_run_id TEXT NULL;"),
                ("chain_index", "ALTER TABLE trials ADD COLUMN chain_index INTEGER NOT NULL DEFAULT 0;"),
                ("target_hit", "ALTER TABLE trials ADD COLUMN target_hit INTEGER NULL;"),
                ("target_radius_deg", "ALTER TABLE trials ADD COLUMN target_radius_deg REAL NULL;"),
                ("target_distance_world", "ALTER TABLE trials ADD COLUMN target_distance_world REAL NULL;"),
                ("target_angular_error_deg", "ALTER TABLE trials ADD COLUMN target_angular_error_deg REAL NULL;"),
                ("target_ideal_dx_counts", "ALTER TABLE trials ADD COLUMN target_ideal_dx_counts REAL NULL;"),
                ("target_ideal_dy_counts", "ALTER TABLE trials ADD COLUMN target_ideal_dy_counts REAL NULL;"),
                ("target_vel_x_deg_s", "ALTER TABLE trials ADD COLUMN target_vel_x_deg_s REAL NULL;"),
                ("target_vel_y_deg_s", "ALTER TABLE trials ADD COLUMN target_vel_y_deg_s REAL NULL;"),
                ("initial_vel_x_mm_s", "ALTER TABLE trials ADD COLUMN initial_vel_x_mm_s REAL NULL;"),
                ("initial_vel_y_mm_s", "ALTER TABLE trials ADD COLUMN initial_vel_y_mm_s REAL NULL;"),
                ("start_yaw_deg", "ALTER TABLE trials ADD COLUMN start_yaw_deg REAL NULL;"),
                ("start_pitch_deg", "ALTER TABLE trials ADD COLUMN start_pitch_deg REAL NULL;"),
                ("reaction_time_ms", "ALTER TABLE trials ADD COLUMN reaction_time_ms REAL NULL;")
            ],
            cancellationToken).ConfigureAwait(false);
    }

    private static async Task EnsureIndexesAsync(
        SqliteConnection connection,
        CancellationToken cancellationToken)
    {
        await using var command = connection.CreateCommand();
        command.CommandText = "CREATE INDEX IF NOT EXISTS ix_trials_task_status ON trials(task_type, status);";
        await command.ExecuteNonQueryAsync(cancellationToken).ConfigureAwait(false);
    }

    private static async Task EnsureColumnsAsync(
        SqliteConnection connection,
        string tableName,
        IReadOnlyList<(string Name, string Sql)> additions,
        CancellationToken cancellationToken)
    {
        var columns = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        await using (var command = connection.CreateCommand())
        {
            command.CommandText = $"PRAGMA table_info({tableName});";
            await using var reader = await command.ExecuteReaderAsync(cancellationToken).ConfigureAwait(false);
            while (await reader.ReadAsync(cancellationToken).ConfigureAwait(false))
            {
                columns.Add(reader.GetString(1));
            }
        }

        foreach (var addition in additions)
        {
            if (columns.Contains(addition.Name))
            {
                continue;
            }

            await using var command = connection.CreateCommand();
            command.CommandText = addition.Sql;
            await command.ExecuteNonQueryAsync(cancellationToken).ConfigureAwait(false);
        }
    }

    private const string SchemaSql = """
        CREATE TABLE IF NOT EXISTS schema_info (
            version INTEGER NOT NULL
        );

        INSERT INTO schema_info(version)
        SELECT 4
        WHERE NOT EXISTS (SELECT 1 FROM schema_info);

        CREATE TABLE IF NOT EXISTS profiles (
            id TEXT PRIMARY KEY,
            device_id TEXT NOT NULL,
            display_name TEXT NOT NULL,
            dpi INTEGER NOT NULL CHECK (dpi > 0),
            nominal_polling_hz INTEGER NOT NULL CHECK (nominal_polling_hz > 0),
            display_pixels_per_mm REAL NOT NULL CHECK (display_pixels_per_mm > 0),
            created_utc TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS sessions (
            id TEXT PRIMARY KEY,
            profile_id TEXT NOT NULL REFERENCES profiles(id),
            started_utc TEXT NOT NULL,
            app_version TEXT NOT NULL,
            os_version TEXT NOT NULL,
            qpc_frequency INTEGER NOT NULL CHECK (qpc_frequency > 0)
        );

        CREATE TABLE IF NOT EXISTS trials (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL REFERENCES sessions(id),
            ordinal INTEGER NOT NULL,
            armed_qpc INTEGER NOT NULL,
            first_motion_qpc INTEGER NOT NULL,
            terminal_qpc INTEGER NOT NULL,
            target_dx INTEGER NOT NULL,
            target_dy INTEGER NOT NULL,
            path_length_counts REAL NOT NULL,
            duration_us REAL NOT NULL,
            effective_packet_hz REAL NOT NULL,
            event_count INTEGER NOT NULL,
            median_interval_us REAL NOT NULL DEFAULT 0,
            max_interval_us REAL NOT NULL DEFAULT 0,
            pause_count INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL,
            rejection_reason TEXT NULL,
            created_utc TEXT NOT NULL,
            task_type TEXT NOT NULL DEFAULT 'free_flick',
            exercise_run_id TEXT NULL,
            chain_index INTEGER NOT NULL DEFAULT 0,
            target_hit INTEGER NULL,
            target_radius_deg REAL NULL,
            target_distance_world REAL NULL,
            target_angular_error_deg REAL NULL,
            target_ideal_dx_counts REAL NULL,
            target_ideal_dy_counts REAL NULL,
            target_vel_x_deg_s REAL NULL,
            target_vel_y_deg_s REAL NULL,
            initial_vel_x_mm_s REAL NULL,
            initial_vel_y_mm_s REAL NULL,
            start_yaw_deg REAL NULL,
            start_pitch_deg REAL NULL,
            reaction_time_ms REAL NULL
        );

        CREATE INDEX IF NOT EXISTS ix_trials_session ON trials(session_id, ordinal);
        CREATE INDEX IF NOT EXISTS ix_trials_status ON trials(status);

        CREATE TABLE IF NOT EXISTS events (
            trial_id TEXT NOT NULL REFERENCES trials(id) ON DELETE CASCADE,
            sequence INTEGER NOT NULL,
            qpc_ticks INTEGER NOT NULL,
            dx INTEGER NOT NULL,
            dy INTEGER NOT NULL,
            wheel_delta INTEGER NOT NULL,
            button_flags INTEGER NOT NULL,
            cursor_dx_pixels INTEGER NULL,
            cursor_dy_pixels INTEGER NULL,
            PRIMARY KEY (trial_id, sequence)
        );
        """;
}
