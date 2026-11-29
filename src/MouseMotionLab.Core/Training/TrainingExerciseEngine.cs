using System.Numerics;
using MouseMotionLab.Core.Domain;

namespace MouseMotionLab.Core.Training;

/// <summary>
/// Tracks polar coverage across angular distance rings and direction sectors
/// so the adaptive coverage drill steers spawns into under-represented regions.
/// </summary>
public sealed class CoverageGapPlanner
{
    private static readonly double[] DistanceBinEdgesDeg = [0d, 6d, 14d, 26d, 44d, 72d, 130d];
    private const int AngleSectorCount = 12;
    private readonly int[,] _counts;

    public CoverageGapPlanner()
    {
        _counts = new int[DistanceBinEdgesDeg.Length - 1, AngleSectorCount];
    }

    public int DistanceBinCount => DistanceBinEdgesDeg.Length - 1;

    public int DirectionSectorCount => AngleSectorCount;

    public void Reset() => Array.Clear(_counts);

    public void SeedFromCountEndpoints(IEnumerable<(int Dx, int Dy)> endpoints, double degreesPerCount)
    {
        Reset();
        if (!double.IsFinite(degreesPerCount) || degreesPerCount <= 0d)
        {
            return;
        }

        foreach (var (dx, dy) in endpoints)
        {
            RecordAngularDisplacement(dx * degreesPerCount, -dy * degreesPerCount);
        }
    }

    public void RecordAngularDisplacement(double deltaYawDeg, double deltaPitchDeg)
    {
        var distance = Math.Sqrt(deltaYawDeg * deltaYawDeg + deltaPitchDeg * deltaPitchDeg);
        if (distance < 0.25d)
        {
            return;
        }

        var distanceBin = ResolveDistanceBin(distance);
        var angle = Math.Atan2(deltaPitchDeg, deltaYawDeg);
        var normalized = (angle + Math.PI) / (2d * Math.PI);
        var sector = Math.Clamp((int)Math.Floor(normalized * AngleSectorCount), 0, AngleSectorCount - 1);
        _counts[distanceBin, sector]++;
    }

    public (double DeltaYawDeg, double DeltaPitchDeg) SampleNextGap(
        double currentPitchDeg,
        Random random)
    {
        var minCount = int.MaxValue;
        var candidates = new List<(int DistBin, int Sector)>();
        for (var d = 0; d < DistanceBinCount; d++)
        {
            for (var s = 0; s < AngleSectorCount; s++)
            {
                var count = _counts[d, s];
                if (count < minCount)
                {
                    minCount = count;
                    candidates.Clear();
                    candidates.Add((d, s));
                }
                else if (count == minCount)
                {
                    candidates.Add((d, s));
                }
            }
        }

        // Try to pick a candidate that stays within comfortable pitch bounds [-45, +55].
        for (var attempt = 0; attempt < 8; attempt++)
        {
            var (distBin, sector) = candidates[random.Next(candidates.Count)];
            var minDist = Math.Max(2.2d, DistanceBinEdgesDeg[distBin]);
            var maxDist = DistanceBinEdgesDeg[distBin + 1];
            var distance = minDist + random.NextDouble() * (maxDist - minDist);

            var sectorStart = -Math.PI + sector * (2d * Math.PI / AngleSectorCount);
            var sectorWidth = 2d * Math.PI / AngleSectorCount;
            var angle = sectorStart + (0.15d + random.NextDouble() * 0.7d) * sectorWidth;

            var deltaYaw = distance * Math.Cos(angle);
            var deltaPitch = distance * Math.Sin(angle);
            var targetPitch = currentPitchDeg + deltaPitch;
            if (targetPitch is >= -48d and <= 62d)
            {
                return (deltaYaw, deltaPitch);
            }
        }

        var fallback = candidates[random.Next(candidates.Count)];
        var fallbackDist = Math.Max(3d, DistanceBinEdgesDeg[fallback.DistBin]) +
            random.NextDouble() * (DistanceBinEdgesDeg[fallback.DistBin + 1] - Math.Max(3d, DistanceBinEdgesDeg[fallback.DistBin]));
        var fallbackAngle = -Math.PI + (fallback.Sector + 0.5d) * (2d * Math.PI / AngleSectorCount);
        var dyaw = fallbackDist * Math.Cos(fallbackAngle);
        var dpitch = Math.Clamp(currentPitchDeg + fallbackDist * Math.Sin(fallbackAngle), -45d, 58d) - currentPitchDeg;
        return (dyaw, dpitch);
    }

    public double FillPercent
    {
        get
        {
            var filled = 0;
            var total = DistanceBinCount * AngleSectorCount;
            for (var d = 0; d < DistanceBinCount; d++)
            {
                for (var s = 0; s < AngleSectorCount; s++)
                {
                    if (_counts[d, s] >= 3)
                    {
                        filled++;
                    }
                }
            }

            return total == 0 ? 0d : filled * 100d / total;
        }
    }

    private static int ResolveDistanceBin(double distanceDeg)
    {
        for (var index = 0; index < DistanceBinEdgesDeg.Length - 1; index++)
        {
            if (distanceDeg < DistanceBinEdgesDeg[index + 1])
            {
                return index;
            }
        }

        return DistanceBinEdgesDeg.Length - 2;
    }
}

/// <summary>
/// Pure simulation engine for real-situation FPS training tasks: target spawning,
/// 3D depth/elevation placement, moving strafe physics, ray-sphere hit detection,
/// coverage-guided spawning, and live run telemetry.
/// </summary>
public sealed class TrainingExerciseEngine
{
    public static readonly Vector3 CameraEye = new(0f, 1.7f, 0f);
    private const double BurstDurationSeconds = 0.22d;

    private readonly object _gate = new();
    private readonly Random _random;
    private readonly CoverageGapPlanner _coveragePlanner = new();
    private readonly List<MutableTarget> _targets = new(8);
    private readonly List<MutableBurst> _bursts = new(12);

    private TrainingExerciseDefinition _definition = TrainingExerciseDefinition.Presets[0];
    private ExerciseDifficulty _difficulty = ExerciseDifficulty.Normal;
    private ExerciseGoalMode _goalMode = ExerciseGoalMode.Endless;
    private Guid _runId = Guid.Empty;
    private bool _isActive;
    private bool _isCompleted;
    private double _elapsedSeconds;
    private int _nextTargetId = 1;
    private int _hits;
    private int _misses;
    private int _streak;
    private int _bestStreak;
    private double _sumFlickMs;
    private int _flickCount;
    private double _sumReactionMs;
    private int _reactionCount;
    private double _sumAngularErrorDeg;
    private int _errorCount;
    private string? _lastFeedback;
    private bool? _lastShotWasHit;
    private double _anchorYawDeg;
    private double _anchorPitchDeg;
    private bool _hasSandboxTarget;

    public TrainingExerciseEngine(int? seed = null)
    {
        _random = seed.HasValue ? new Random(seed.Value) : new Random();
    }

    public TrainingExerciseDefinition CurrentDefinition
    {
        get { lock (_gate) { return _definition; } }
    }

    public bool IsActive
    {
        get { lock (_gate) { return _isActive; } }
    }

    public bool IsFreeFlickMode
    {
        get { lock (_gate) { return _definition.TaskType == TrainingTaskTypes.FreeFlick; } }
    }

    public Guid CurrentRunId
    {
        get { lock (_gate) { return _runId; } }
    }

    public void SeedCoverage(IEnumerable<(int Dx, int Dy)> endpoints, double degreesPerCount)
    {
        lock (_gate)
        {
            _coveragePlanner.SeedFromCountEndpoints(endpoints, degreesPerCount);
        }
    }

    public void RecordCoverageEndpoint(int dxCounts, int dyCounts, double degreesPerCount)
    {
        lock (_gate)
        {
            _coveragePlanner.RecordAngularDisplacement(dxCounts * degreesPerCount, -dyCounts * degreesPerCount);
        }
    }

    public void Configure(
        string taskType,
        ExerciseDifficulty difficulty = ExerciseDifficulty.Normal,
        ExerciseGoalMode goalMode = ExerciseGoalMode.Endless)
    {
        lock (_gate)
        {
            _definition = TrainingExerciseDefinition.GetByTaskType(taskType);
            _difficulty = difficulty;
            _goalMode = goalMode;
            if (!_isActive)
            {
                _targets.Clear();
                _bursts.Clear();
                _hasSandboxTarget = false;
                _isCompleted = false;
            }
        }
    }

    public void StartRun(double currentYawDeg, double currentPitchDeg)
    {
        lock (_gate)
        {
            _targets.Clear();
            _bursts.Clear();
            _hasSandboxTarget = false;
            _runId = Guid.NewGuid();
            _elapsedSeconds = 0d;
            _hits = 0;
            _misses = 0;
            _streak = 0;
            _bestStreak = 0;
            _sumFlickMs = 0d;
            _flickCount = 0;
            _sumReactionMs = 0d;
            _reactionCount = 0;
            _sumAngularErrorDeg = 0d;
            _errorCount = 0;
            _lastFeedback = null;
            _lastShotWasHit = null;
            _isCompleted = false;
            _anchorYawDeg = currentYawDeg;
            _anchorPitchDeg = Math.Clamp(currentPitchDeg, -30d, 30d);

            if (_definition.TaskType == TrainingTaskTypes.FreeFlick)
            {
                _isActive = false;
                return;
            }

            _isActive = true;
            for (var index = 0; index < _definition.SimultaneousTargets; index++)
            {
                SpawnTargetUnsafe(currentYawDeg, currentPitchDeg, makePrimary: index == 0);
            }
        }
    }

    public void StopRun()
    {
        lock (_gate)
        {
            _isActive = false;
            _targets.Clear();
            _bursts.Clear();
            _hasSandboxTarget = false;
        }
    }

    /// <summary>
    /// Places a single visible showcase target at the exact relative offset (dx, dy)
    /// from the current camera so users can visually test the trained model on a 3D target.
    /// </summary>
    public SceneTargetSnapshot SpawnSandboxPreviewTarget(
        double currentYawDeg,
        double currentPitchDeg,
        int dxCounts,
        int dyCounts,
        double degreesPerCount,
        double angularRadiusDeg = 1.6d,
        float distanceWorld = 24f)
    {
        lock (_gate)
        {
            _isActive = false;
            _isCompleted = false;
            _targets.Clear();
            _bursts.Clear();
            _hasSandboxTarget = true;

            var targetYaw = WrapAngleDegrees(currentYawDeg + dxCounts * degreesPerCount);
            var targetPitch = Math.Clamp(currentPitchDeg - dyCounts * degreesPerCount, -84d, 84d);
            var clampedRadiusDeg = Math.Clamp(angularRadiusDeg, 0.45d, 5d);
            var direction = CreateDirection(targetYaw, targetPitch);
            var position = CameraEye + direction * distanceWorld;
            var worldRadius = (float)(distanceWorld * Math.Sin(DegreesToRadians(clampedRadiusDeg)));
            var target = new MutableTarget
            {
                Id = _nextTargetId++,
                YawDeg = targetYaw,
                PitchDeg = targetPitch,
                DistanceWorld = distanceWorld,
                Position = position,
                Velocity = Vector3.Zero,
                AngularRadiusDeg = clampedRadiusDeg,
                WorldRadius = worldRadius,
                IsPrimary = true,
                IsMoving = false,
                ColorRgb = new Vector3(0.31f, 0.84f, 0.70f)
            };
            _targets.Add(target);
            return ToSnapshot(target, isHovered: false);
        }
    }

    public void ClearSandboxPreviewTarget()
    {
        lock (_gate)
        {
            if (_hasSandboxTarget && !_isActive)
            {
                _targets.Clear();
                _hasSandboxTarget = false;
            }
        }
    }

    public void Update(double deltaSeconds, double currentYawDeg, double currentPitchDeg)
    {
        if (!double.IsFinite(deltaSeconds) || deltaSeconds <= 0d)
        {
            return;
        }

        var dt = Math.Min(deltaSeconds, 0.05d);
        lock (_gate)
        {
            for (var index = _bursts.Count - 1; index >= 0; index--)
            {
                _bursts[index].AgeSeconds += dt;
                if (_bursts[index].AgeSeconds >= BurstDurationSeconds)
                {
                    _bursts.RemoveAt(index);
                }
            }

            if (!_isActive)
            {
                return;
            }

            _elapsedSeconds += dt;
            if (_goalMode == ExerciseGoalMode.Timed60Seconds && _elapsedSeconds >= 60d)
            {
                _elapsedSeconds = 60d;
                CompleteRunUnsafe();
                return;
            }

            if (_definition.HasMovingTargets)
            {
                UpdateMovingTargetsUnsafe(dt);
            }
        }
    }

    public ShotEvaluation EvaluateClick(
        double startYawDeg,
        double startPitchDeg,
        double clickYawDeg,
        double clickPitchDeg,
        double degreesPerCount,
        double flickDurationMs,
        double reactionTimeMs)
    {
        lock (_gate)
        {
            if (!_isActive || _targets.Count == 0)
            {
                return new ShotEvaluation(false, null, 0d, 0d, 0d, 0d, 0d, 0d, 0d, false);
            }

            var clickDir = CreateDirection(clickYawDeg, clickPitchDeg);
            MutableTarget? hitTarget = null;
            var bestHitError = double.PositiveInfinity;
            MutableTarget? nearestTarget = null;
            var nearestError = double.PositiveInfinity;

            foreach (var target in _targets)
            {
                var errorDeg = ComputeAngularErrorDegrees(clickDir, target.Position);
                if (errorDeg < nearestError)
                {
                    nearestError = errorDeg;
                    nearestTarget = target;
                }

                if (errorDeg <= target.AngularRadiusDeg && errorDeg < bestHitError)
                {
                    bestHitError = errorDeg;
                    hitTarget = target;
                }
            }

            var referenceTarget = hitTarget ?? nearestTarget!;
            var angularError = hitTarget is not null ? bestHitError : nearestError;
            var (idealDx, idealDy) = ComputeIdealCounts(
                startYawDeg,
                startPitchDeg,
                referenceTarget.Position,
                degreesPerCount);
            var (velXDeg, velYDeg) = ComputeAngularVelocityDegPerSec(
                referenceTarget.Position,
                referenceTarget.Velocity);

            var isHit = hitTarget is not null;
            if (flickDurationMs > 0d)
            {
                _sumFlickMs += flickDurationMs;
                _flickCount++;
            }

            if (reactionTimeMs >= 0d && reactionTimeMs < 5_000d)
            {
                _sumReactionMs += reactionTimeMs;
                _reactionCount++;
            }

            _sumAngularErrorDeg += angularError;
            _errorCount++;

            if (isHit)
            {
                _hits++;
                _streak++;
                if (_streak > _bestStreak)
                {
                    _bestStreak = _streak;
                }

                _lastShotWasHit = true;
                _lastFeedback = $"HIT · {flickDurationMs:F0} ms · erreur {angularError:F2}°";
                _bursts.Add(new MutableBurst(hitTarget!.Position, hitTarget.WorldRadius, wasHit: true));

                var wasPrimary = hitTarget.IsPrimary;
                _targets.Remove(hitTarget);

                if (_definition.UsesCoveragePlanner)
                {
                    var movedYaw = WrapAngleDegrees(clickYawDeg - startYawDeg);
                    var movedPitch = clickPitchDeg - startPitchDeg;
                    _coveragePlanner.RecordAngularDisplacement(movedYaw, movedPitch);
                }

                if (_goalMode == ExerciseGoalMode.Quota30Hits && _hits >= 30)
                {
                    CompleteRunUnsafe();
                    return new ShotEvaluation(
                        IsHit: true,
                        TargetId: referenceTarget.Id,
                        AngularErrorDeg: angularError,
                        TargetRadiusDeg: referenceTarget.AngularRadiusDeg,
                        TargetDistanceWorld: referenceTarget.DistanceWorld,
                        IdealDxCounts: idealDx,
                        IdealDyCounts: idealDy,
                        TargetVelocityXDegPerSec: velXDeg,
                        TargetVelocityYDegPerSec: velYDeg,
                        RunCompleted: true);
                }

                if (wasPrimary && _targets.Count > 0)
                {
                    _targets[0].IsPrimary = true;
                    _targets[0].ColorRgb = TargetColorFor(_definition.TaskType, isPrimary: true);
                }

                SpawnTargetUnsafe(
                    clickYawDeg,
                    clickPitchDeg,
                    makePrimary: _targets.All(item => !item.IsPrimary));
            }
            else
            {
                _misses++;
                _streak = 0;
                _lastShotWasHit = false;
                _lastFeedback = $"MISS · décalage {angularError:F2}° (rayon {referenceTarget.AngularRadiusDeg:F2}°)";
                var missPoint = CameraEye + clickDir * referenceTarget.DistanceWorld;
                _bursts.Add(new MutableBurst(missPoint, referenceTarget.WorldRadius * 0.45f, wasHit: false));
            }

            return new ShotEvaluation(
                IsHit: isHit,
                TargetId: referenceTarget.Id,
                AngularErrorDeg: angularError,
                TargetRadiusDeg: referenceTarget.AngularRadiusDeg,
                TargetDistanceWorld: referenceTarget.DistanceWorld,
                IdealDxCounts: idealDx,
                IdealDyCounts: idealDy,
                TargetVelocityXDegPerSec: velXDeg,
                TargetVelocityYDegPerSec: velYDeg,
                RunCompleted: false);
        }
    }

    public void CopyRenderState(
        double currentYawDeg,
        double currentPitchDeg,
        double viewportAspectRatio,
        List<SceneTargetSnapshot> targetsOut,
        List<HitBurstSnapshot> burstsOut,
        out OffscreenIndicatorSnapshot indicator,
        out bool isActive,
        out bool isCompleted,
        out bool hoveringAnyTarget,
        double? verticalFovDegrees = null)
    {
        targetsOut.Clear();
        burstsOut.Clear();
        hoveringAnyTarget = false;

        lock (_gate)
        {
            isActive = _isActive;
            isCompleted = _isCompleted;
            var lookDir = CreateDirection(currentYawDeg, currentPitchDeg);
            MutableTarget? focusTarget = null;
            var bestFocusError = double.PositiveInfinity;

            for (var index = 0; index < _targets.Count; index++)
            {
                var target = _targets[index];
                var errorDeg = ComputeAngularErrorDegrees(lookDir, target.Position);
                var hovered = errorDeg <= target.AngularRadiusDeg;
                if (hovered)
                {
                    hoveringAnyTarget = true;
                }

                targetsOut.Add(ToSnapshot(target, hovered));

                if (target.IsPrimary)
                {
                    focusTarget = target;
                }
                else if (focusTarget is null || (!focusTarget.IsPrimary && errorDeg < bestFocusError))
                {
                    bestFocusError = errorDeg;
                    focusTarget = target;
                }
            }

            for (var index = 0; index < _bursts.Count; index++)
            {
                var item = _bursts[index];
                burstsOut.Add(new HitBurstSnapshot(
                    item.Position,
                    item.InitialRadius,
                    (float)Math.Clamp(item.AgeSeconds / BurstDurationSeconds, 0d, 1d),
                    item.WasHit));
            }

            indicator = focusTarget is not null && (_isActive || _hasSandboxTarget)
                ? ComputeOffscreenIndicator(
                    currentYawDeg,
                    currentPitchDeg,
                    focusTarget.Position,
                    viewportAspectRatio,
                    verticalFovDegrees ?? CameraFov.DefaultVerticalFovDegrees)
                : new OffscreenIndicatorSnapshot(false, 0d, 0d, 0d);
        }
    }

    public ExerciseRenderSnapshot GetRenderSnapshot(
        double currentYawDeg,
        double currentPitchDeg,
        double viewportAspectRatio,
        double? verticalFovDegrees = null)
    {
        lock (_gate)
        {
            var lookDir = CreateDirection(currentYawDeg, currentPitchDeg);
            var targetSnapshots = new List<SceneTargetSnapshot>(_targets.Count);
            MutableTarget? focusTarget = null;
            var bestFocusError = double.PositiveInfinity;

            foreach (var target in _targets)
            {
                var errorDeg = ComputeAngularErrorDegrees(lookDir, target.Position);
                var hovered = errorDeg <= target.AngularRadiusDeg;
                targetSnapshots.Add(ToSnapshot(target, hovered));

                if (target.IsPrimary)
                {
                    focusTarget = target;
                }
                else if (focusTarget is null || (!focusTarget.IsPrimary && errorDeg < bestFocusError))
                {
                    bestFocusError = errorDeg;
                    focusTarget = target;
                }
            }

            var burstSnapshots = _bursts
                .Select(item => new HitBurstSnapshot(
                    item.Position,
                    item.InitialRadius,
                    (float)Math.Clamp(item.AgeSeconds / BurstDurationSeconds, 0d, 1d),
                    item.WasHit))
                .ToArray();

            var indicator = focusTarget is not null && (_isActive || _hasSandboxTarget)
                ? ComputeOffscreenIndicator(
                    currentYawDeg,
                    currentPitchDeg,
                    focusTarget.Position,
                    viewportAspectRatio,
                    verticalFovDegrees ?? CameraFov.DefaultVerticalFovDegrees)
                : new OffscreenIndicatorSnapshot(false, 0d, 0d, 0d);

            var totalShots = _hits + _misses;
            var accuracy = totalShots > 0 ? _hits * 100d / totalShots : 0d;
            var hpm = _elapsedSeconds > 1d ? _hits * 60d / _elapsedSeconds : 0d;
            double? remaining = _goalMode == ExerciseGoalMode.Timed60Seconds
                ? Math.Max(0d, 60d - _elapsedSeconds)
                : null;
            int? quota = _goalMode == ExerciseGoalMode.Quota30Hits ? 30 : null;

            var status = new ExerciseStatusSnapshot(
                _definition.TaskType,
                _definition.DisplayName,
                _runId,
                _isActive,
                _isCompleted,
                _elapsedSeconds,
                remaining,
                quota,
                _hits,
                _misses,
                _streak,
                _bestStreak,
                accuracy,
                hpm,
                _flickCount > 0 ? _sumFlickMs / _flickCount : 0d,
                _reactionCount > 0 ? _sumReactionMs / _reactionCount : 0d,
                _errorCount > 0 ? _sumAngularErrorDeg / _errorCount : 0d,
                _lastFeedback,
                _lastShotWasHit,
                _coveragePlanner.FillPercent);

            return new ExerciseRenderSnapshot(targetSnapshots, burstSnapshots, indicator, status);
        }
    }

    public static Vector3 CreateDirection(double yawDegrees, double pitchDegrees)
    {
        var yaw = (float)DegreesToRadians(yawDegrees);
        var pitch = (float)DegreesToRadians(pitchDegrees);
        var cosPitch = MathF.Cos(pitch);
        return Vector3.Normalize(new Vector3(
            cosPitch * MathF.Sin(yaw),
            MathF.Sin(pitch),
            -cosPitch * MathF.Cos(yaw)));
    }

    public static (double YawDeg, double PitchDeg) DirectionToYawPitch(Vector3 direction)
    {
        var unit = Vector3.Normalize(direction);
        var pitch = Math.Asin(Math.Clamp(unit.Y, -1f, 1f)) * 180d / Math.PI;
        var yaw = Math.Atan2(unit.X, -unit.Z) * 180d / Math.PI;
        return (WrapAngleDegrees(yaw), pitch);
    }

    public static double WrapAngleDegrees(double angleDegrees)
    {
        var normalized = (angleDegrees + 180d) % 360d;
        if (normalized < 0d)
        {
            normalized += 360d;
        }

        return normalized - 180d;
    }

    public static double ComputeAngularErrorDegrees(Vector3 lookDirection, Vector3 targetPosition)
    {
        var toTarget = targetPosition - CameraEye;
        var length = toTarget.Length();
        if (length <= 1e-5f)
        {
            return 0d;
        }

        var dot = Math.Clamp(Vector3.Dot(Vector3.Normalize(lookDirection), toTarget / length), -1f, 1f);
        return Math.Acos(dot) * 180d / Math.PI;
    }

    public static (double IdealDxCounts, double IdealDyCounts) ComputeIdealCounts(
        double startYawDeg,
        double startPitchDeg,
        Vector3 targetPosition,
        double degreesPerCount)
    {
        if (!double.IsFinite(degreesPerCount) || degreesPerCount <= 0d)
        {
            return (0d, 0d);
        }

        var (targetYaw, targetPitch) = DirectionToYawPitch(targetPosition - CameraEye);
        var deltaYaw = WrapAngleDegrees(targetYaw - startYawDeg);
        var deltaPitch = targetPitch - startPitchDeg;
        return (deltaYaw / degreesPerCount, -deltaPitch / degreesPerCount);
    }

    public static (double VelXDegPerSec, double VelYDegPerSec) ComputeAngularVelocityDegPerSec(
        Vector3 targetPosition,
        Vector3 worldVelocity)
    {
        var toTarget = targetPosition - CameraEye;
        var distance = toTarget.Length();
        if (distance <= 1e-4f || worldVelocity.LengthSquared() <= 1e-8f)
        {
            return (0d, 0d);
        }

        var forward = toTarget / distance;
        var right = Vector3.Cross(forward, Vector3.UnitY);
        if (right.LengthSquared() < 1e-6f)
        {
            right = Vector3.UnitX;
        }
        else
        {
            right = Vector3.Normalize(right);
        }

        var up = Vector3.Normalize(Vector3.Cross(right, forward));
        var vRight = Vector3.Dot(worldVelocity, right);
        var vDown = -Vector3.Dot(worldVelocity, up);
        const double radToDeg = 180d / Math.PI;
        return (vRight / distance * radToDeg, vDown / distance * radToDeg);
    }

    private void CompleteRunUnsafe()
    {
        _isActive = false;
        _isCompleted = true;
        _targets.Clear();
    }

    private void UpdateMovingTargetsUnsafe(double dt)
    {
        var speedScale = _difficulty switch
        {
            ExerciseDifficulty.Speed => 1.32d,
            ExerciseDifficulty.Precision => 0.85d,
            _ => 1.0d
        };

        foreach (var target in _targets)
        {
            if (!target.IsMoving)
            {
                continue;
            }

            target.NextTurnSeconds -= dt;
            if (target.NextTurnSeconds <= 0d)
            {
                target.StrafeDirYaw = -target.StrafeDirYaw;
                if (_random.NextDouble() < 0.55d)
                {
                    target.StrafeDirPitch = (_random.NextDouble() * 2d - 1d) * 0.45d;
                }

                target.SpeedDegPerSec = (14d + _random.NextDouble() * 22d) * speedScale;
                target.NextTurnSeconds = 0.42d + _random.NextDouble() * 0.95d;
            }

            var oldPosition = target.Position;
            var nextYawOffset = target.YawOffsetFromAnchor + target.StrafeDirYaw * target.SpeedDegPerSec * dt;
            if (nextYawOffset < target.MinYawOffset || nextYawOffset > target.MaxYawOffset)
            {
                nextYawOffset = Math.Clamp(nextYawOffset, target.MinYawOffset, target.MaxYawOffset);
                target.StrafeDirYaw = -target.StrafeDirYaw;
            }

            var nextPitch = target.PitchDeg + target.StrafeDirPitch * target.SpeedDegPerSec * 0.65d * dt;
            if (nextPitch < target.MinPitch || nextPitch > target.MaxPitch)
            {
                nextPitch = Math.Clamp(nextPitch, target.MinPitch, target.MaxPitch);
                target.StrafeDirPitch = -target.StrafeDirPitch;
            }

            target.YawOffsetFromAnchor = nextYawOffset;
            target.YawDeg = WrapAngleDegrees(_anchorYawDeg + nextYawOffset);
            target.PitchDeg = nextPitch;
            var newDirection = CreateDirection(target.YawDeg, target.PitchDeg);
            target.Position = CameraEye + newDirection * target.DistanceWorld;
            target.Velocity = (target.Position - oldPosition) / (float)dt;
        }
    }

    private void SpawnTargetUnsafe(double currentYawDeg, double currentPitchDeg, bool makePrimary)
    {
        var radiusScale = _difficulty switch
        {
            ExerciseDifficulty.Precision => 0.72d,
            ExerciseDifficulty.Speed => 1.15d,
            _ => 1.0d
        };

        var angularRadiusDeg = (_definition.MinAngularRadiusDeg +
            _random.NextDouble() * (_definition.MaxAngularRadiusDeg - _definition.MinAngularRadiusDeg)) * radiusScale;
        angularRadiusDeg = Math.Clamp(angularRadiusDeg, 0.48d, 4.0d);

        var distance = _definition.MinDepthWorld +
            (float)_random.NextDouble() * (_definition.MaxDepthWorld - _definition.MinDepthWorld);

        double yawDeg = currentYawDeg;
        double pitchDeg = currentPitchDeg;
        double yawOffset = 0d;

        for (var attempt = 0; attempt < 28; attempt++)
        {
            (yawDeg, pitchDeg, yawOffset) = SampleCandidateAnglesUnsafe(currentYawDeg, currentPitchDeg);
            var candidateDir = CreateDirection(yawDeg, pitchDeg);
            var candidatePos = CameraEye + candidateDir * distance;

            // Ensure target stays above the floor (y >= 0.7m).
            if (candidatePos.Y < 0.75f)
            {
                pitchDeg = Math.Max(pitchDeg, -3d);
                candidateDir = CreateDirection(yawDeg, pitchDeg);
                candidatePos = CameraEye + candidateDir * distance;
            }

            var minSeparationFromCrosshair = _definition.TaskType == TrainingTaskTypes.MicroAdjust
                ? angularRadiusDeg * 1.9d
                : angularRadiusDeg * 2.6d;
            var errFromCrosshair = ComputeAngularErrorDegrees(
                CreateDirection(currentYawDeg, currentPitchDeg),
                candidatePos);
            if (errFromCrosshair < minSeparationFromCrosshair)
            {
                continue;
            }

            var overlaps = false;
            foreach (var existing in _targets)
            {
                var sep = ComputeAngularErrorDegrees(candidateDir, existing.Position);
                if (sep < (angularRadiusDeg + existing.AngularRadiusDeg) * 1.9d)
                {
                    overlaps = true;
                    break;
                }
            }

            if (!overlaps)
            {
                break;
            }
        }

        var direction = CreateDirection(yawDeg, pitchDeg);
        var position = CameraEye + direction * distance;
        var worldRadius = (float)(distance * Math.Sin(DegreesToRadians(angularRadiusDeg)));
        var moving = _definition.HasMovingTargets;
        var speedScale = _difficulty switch
        {
            ExerciseDifficulty.Speed => 1.32d,
            ExerciseDifficulty.Precision => 0.85d,
            _ => 1.0d
        };

        var target = new MutableTarget
        {
            Id = _nextTargetId++,
            YawDeg = yawDeg,
            PitchDeg = pitchDeg,
            YawOffsetFromAnchor = yawOffset,
            DistanceWorld = distance,
            Position = position,
            Velocity = Vector3.Zero,
            AngularRadiusDeg = angularRadiusDeg,
            WorldRadius = worldRadius,
            IsPrimary = makePrimary,
            IsMoving = moving,
            ColorRgb = TargetColorFor(_definition.TaskType, makePrimary),
            StrafeDirYaw = _random.Next(2) == 0 ? 1d : -1d,
            StrafeDirPitch = (_random.NextDouble() * 2d - 1d) * 0.35d,
            SpeedDegPerSec = moving ? (15d + _random.NextDouble() * 20d) * speedScale : 0d,
            NextTurnSeconds = 0.5d + _random.NextDouble() * 0.85d,
            MinYawOffset = -42d,
            MaxYawOffset = 42d,
            MinPitch = -12d,
            MaxPitch = 30d
        };
        _targets.Add(target);
    }

    private (double YawDeg, double PitchDeg, double YawOffset) SampleCandidateAnglesUnsafe(
        double currentYawDeg,
        double currentPitchDeg)
    {
        switch (_definition.TaskType)
        {
            case TrainingTaskTypes.StaticGridshot:
            {
                // 4x3 virtual grid spread around anchor for rhythmic flicks
                var col = _random.Next(-2, 3);
                var row = _random.Next(-1, 3);
                var yawOff = col * 10.5d + (_random.NextDouble() - 0.5d) * 4.5d;
                var pitch = Math.Clamp(_anchorPitchDeg + row * 7.5d + (_random.NextDouble() - 0.5d) * 3.5d, -10d, 26d);
                return (WrapAngleDegrees(_anchorYawDeg + yawOff), pitch, yawOff);
            }
            case TrainingTaskTypes.StaticSixshot:
            {
                var yawOff = (_random.NextDouble() * 2d - 1d) * 38d;
                var pitch = Math.Clamp(_anchorPitchDeg + (_random.NextDouble() * 2d - 1d) * 19d + 4d, -12d, 32d);
                return (WrapAngleDegrees(_anchorYawDeg + yawOff), pitch, yawOff);
            }
            case TrainingTaskTypes.MicroAdjust:
            {
                var angle = _random.NextDouble() * Math.Tau;
                var radius = 2.2d + _random.NextDouble() * 8.8d;
                var dYaw = radius * Math.Cos(angle);
                var dPitch = radius * Math.Sin(angle);
                var nextYaw = WrapAngleDegrees(currentYawDeg + dYaw);
                var nextPitch = Math.Clamp(currentPitchDeg + dPitch, -38d, 52d);
                return (nextYaw, nextPitch, WrapAngleDegrees(nextYaw - _anchorYawDeg));
            }
            case TrainingTaskTypes.DynamicStrafe:
            {
                var yawOff = (_random.NextDouble() * 2d - 1d) * 34d;
                var pitch = Math.Clamp(_anchorPitchDeg + (_random.NextDouble() * 2d - 1d) * 16d + 5d, -10d, 28d);
                return (WrapAngleDegrees(_anchorYawDeg + yawOff), pitch, yawOff);
            }
            case TrainingTaskTypes.TargetSwitch:
            {
                // Wide 3D angles (25° to 125°) with significant verticality to exercise large turns
                var sign = _random.Next(2) == 0 ? 1d : -1d;
                var deltaYaw = sign * (25d + _random.NextDouble() * 100d);
                var pitch = -14d + _random.NextDouble() * 58d;
                var nextYaw = WrapAngleDegrees(currentYawDeg + deltaYaw);
                return (nextYaw, pitch, WrapAngleDegrees(nextYaw - _anchorYawDeg));
            }
            case TrainingTaskTypes.CoverageDrill:
            {
                var (dYaw, dPitch) = _coveragePlanner.SampleNextGap(currentPitchDeg, _random);
                var nextYaw = WrapAngleDegrees(currentYawDeg + dYaw);
                var nextPitch = Math.Clamp(currentPitchDeg + dPitch, -45d, 60d);
                return (nextYaw, nextPitch, WrapAngleDegrees(nextYaw - _anchorYawDeg));
            }
            default:
            {
                var yawOff = (_random.NextDouble() * 2d - 1d) * 28d;
                var pitch = Math.Clamp(_anchorPitchDeg + (_random.NextDouble() * 2d - 1d) * 16d, -12d, 30d);
                return (WrapAngleDegrees(_anchorYawDeg + yawOff), pitch, yawOff);
            }
        }
    }

    private static OffscreenIndicatorSnapshot ComputeOffscreenIndicator(
        double currentYawDeg,
        double currentPitchDeg,
        Vector3 targetPosition,
        double aspectRatio,
        double verticalFovDegrees)
    {
        var toTarget = targetPosition - CameraEye;
        var length = toTarget.Length();
        if (length <= 1e-4f)
        {
            return new OffscreenIndicatorSnapshot(false, 0d, 0d, 0d);
        }

        var targetDir = toTarget / length;
        var forward = CreateDirection(currentYawDeg, currentPitchDeg);
        var right = Vector3.Cross(forward, Vector3.UnitY);
        right = right.LengthSquared() < 1e-6f ? Vector3.UnitX : Vector3.Normalize(right);
        var up = Vector3.Normalize(Vector3.Cross(right, forward));

        var z = Vector3.Dot(targetDir, forward);
        var x = Vector3.Dot(targetDir, right);
        var y = Vector3.Dot(targetDir, up);
        var angularDistance = Math.Acos(Math.Clamp(z, -1f, 1f)) * 180d / Math.PI;

        var clampedVerticalFov = double.IsFinite(verticalFovDegrees)
            ? Math.Clamp(verticalFovDegrees, 10d, 170d)
            : CameraFov.DefaultVerticalFovDegrees;
        var tanHalfV = Math.Tan(DegreesToRadians(clampedVerticalFov * 0.5d));
        var tanHalfH = tanHalfV * Math.Max(0.5d, aspectRatio);
        if (z > 0.05f)
        {
            var ndcX = x / (z * tanHalfH);
            var ndcY = y / (z * tanHalfV);
            if (Math.Abs(ndcX) <= 0.94d && Math.Abs(ndcY) <= 0.92d)
            {
                return new OffscreenIndicatorSnapshot(false, 0d, 0d, angularDistance);
            }
        }

        // Screen-space direction: +X right, +Y down
        var dirLen = Math.Sqrt(x * x + y * y);
        var dx = dirLen > 1e-5d ? x / dirLen : 1d;
        var dy = dirLen > 1e-5d ? -y / dirLen : 0d;
        return new OffscreenIndicatorSnapshot(true, dx, dy, angularDistance);
    }

    private static Vector3 TargetColorFor(string taskType, bool isPrimary) => (taskType, isPrimary) switch
    {
        (TrainingTaskTypes.DynamicStrafe, _) => new Vector3(1.0f, 0.58f, 0.28f),
        (TrainingTaskTypes.StaticSixshot, _) => new Vector3(0.32f, 0.90f, 0.78f),
        (TrainingTaskTypes.MicroAdjust, _) => new Vector3(0.98f, 0.80f, 0.34f),
        (TrainingTaskTypes.CoverageDrill, _) => new Vector3(0.68f, 0.52f, 1.0f),
        (TrainingTaskTypes.TargetSwitch, true) => new Vector3(1.0f, 0.36f, 0.44f),
        (TrainingTaskTypes.TargetSwitch, false) => new Vector3(0.35f, 0.56f, 0.78f),
        _ => new Vector3(1.0f, 0.40f, 0.46f)
    };

    private static SceneTargetSnapshot ToSnapshot(MutableTarget target, bool isHovered) => new(
        target.Id,
        target.Position,
        target.Velocity,
        target.WorldRadius,
        target.AngularRadiusDeg,
        target.DistanceWorld,
        target.IsPrimary,
        isHovered,
        target.IsMoving,
        target.ColorRgb);

    private static double DegreesToRadians(double degrees) => degrees * Math.PI / 180d;

    private sealed class MutableTarget
    {
        public int Id { get; init; }
        public double YawDeg { get; set; }
        public double PitchDeg { get; set; }
        public double YawOffsetFromAnchor { get; set; }
        public float DistanceWorld { get; init; }
        public Vector3 Position { get; set; }
        public Vector3 Velocity { get; set; }
        public double AngularRadiusDeg { get; init; }
        public float WorldRadius { get; init; }
        public bool IsPrimary { get; set; }
        public bool IsMoving { get; init; }
        public Vector3 ColorRgb { get; set; }
        public double StrafeDirYaw { get; set; }
        public double StrafeDirPitch { get; set; }
        public double SpeedDegPerSec { get; set; }
        public double NextTurnSeconds { get; set; }
        public double MinYawOffset { get; init; }
        public double MaxYawOffset { get; init; }
        public double MinPitch { get; init; }
        public double MaxPitch { get; init; }
    }

    private sealed class MutableBurst
    {
        public MutableBurst(Vector3 position, float initialRadius, bool wasHit)
        {
            Position = position;
            InitialRadius = initialRadius;
            WasHit = wasHit;
        }

        public Vector3 Position { get; }
        public float InitialRadius { get; }
        public bool WasHit { get; }
        public double AgeSeconds { get; set; }
    }
}
