using System.Numerics;
using MouseMotionLab.Core.Capture;
using MouseMotionLab.Core.Domain;
using MouseMotionLab.Core.Training;

namespace MouseMotionLab.Core.Tests;

public sealed class TrainingExerciseEngineTests
{
    [Fact]
    public void StaticGridshotSpawnsThreeTargetsAndAutoRespawnsOnHit()
    {
        var engine = new TrainingExerciseEngine(seed: 123);
        engine.Configure(TrainingTaskTypes.StaticGridshot, ExerciseDifficulty.Normal, ExerciseGoalMode.Endless);
        engine.StartRun(currentYawDeg: 0d, currentPitchDeg: 0d);

        var initial = engine.GetRenderSnapshot(0d, 0d, 16d / 9d);
        Assert.True(initial.Status.IsActive);
        Assert.Equal(3, initial.Targets.Count);

        var target = initial.Targets[0];
        var (targetYaw, targetPitch) = TrainingExerciseEngine.DirectionToYawPitch(
            target.Position - TrainingExerciseEngine.CameraEye);
        var shot = engine.EvaluateClick(
            startYawDeg: 0d,
            startPitchDeg: 0d,
            clickYawDeg: targetYaw,
            clickPitchDeg: targetPitch,
            degreesPerCount: 0.04d,
            flickDurationMs: 185d,
            reactionTimeMs: 110d);

        Assert.True(shot.IsHit);
        Assert.Equal(target.Id, shot.TargetId);
        Assert.InRange(shot.AngularErrorDeg, 0d, 0.05d);
        Assert.False(shot.RunCompleted);

        var after = engine.GetRenderSnapshot(targetYaw, targetPitch, 16d / 9d);
        Assert.Equal(3, after.Targets.Count);
        Assert.Equal(1, after.Status.Hits);
        Assert.Equal(0, after.Status.Misses);
        Assert.DoesNotContain(after.Targets, item => item.Id == target.Id);
    }

    [Fact]
    public void MissKeepsTargetsIntactAndRecordsAngularError()
    {
        var engine = new TrainingExerciseEngine(seed: 42);
        engine.Configure(TrainingTaskTypes.StaticSixshot, ExerciseDifficulty.Precision, ExerciseGoalMode.Endless);
        engine.StartRun(0d, 0d);

        var before = engine.GetRenderSnapshot(0d, 0d, 16d / 9d);
        Assert.Equal(6, before.Targets.Count);
        var shot = engine.EvaluateClick(0d, 0d, 179d, -60d, 0.04d, 220d, 90d);

        Assert.False(shot.IsHit);
        Assert.True(shot.AngularErrorDeg > shot.TargetRadiusDeg);

        var after = engine.GetRenderSnapshot(179d, -60d, 16d / 9d);
        Assert.Equal(6, after.Targets.Count);
        Assert.Equal(0, after.Status.Hits);
        Assert.Equal(1, after.Status.Misses);
    }

    [Fact]
    public void DynamicStrafeMovesTargetsAndComputesAngularVelocity()
    {
        var engine = new TrainingExerciseEngine(seed: 9);
        engine.Configure(TrainingTaskTypes.DynamicStrafe, ExerciseDifficulty.Normal, ExerciseGoalMode.Endless);
        engine.StartRun(0d, 0d);

        var before = engine.GetRenderSnapshot(0d, 0d, 16d / 9d).Targets[0];
        engine.Update(0.03d, 0d, 0d);
        var after = engine.GetRenderSnapshot(0d, 0d, 16d / 9d).Targets[0];

        Assert.True(after.IsMoving);
        Assert.True(Vector3.Distance(before.Position, after.Position) > 0.01f);
        var (vx, vy) = TrainingExerciseEngine.ComputeAngularVelocityDegPerSec(after.Position, after.Velocity);
        Assert.True(Math.Sqrt(vx * vx + vy * vy) > 1d);
    }

    [Fact]
    public void Quota30HitsCompletesRunExactlyAtThirtyHits()
    {
        var engine = new TrainingExerciseEngine(seed: 7);
        engine.Configure(TrainingTaskTypes.MicroAdjust, ExerciseDifficulty.Normal, ExerciseGoalMode.Quota30Hits);
        engine.StartRun(0d, 0d);

        double yaw = 0d;
        double pitch = 0d;
        ShotEvaluation? finalShot = null;
        for (var hit = 1; hit <= 30; hit++)
        {
            var snap = engine.GetRenderSnapshot(yaw, pitch, 16d / 9d);
            var target = Assert.Single(snap.Targets);
            var (ty, tp) = TrainingExerciseEngine.DirectionToYawPitch(
                target.Position - TrainingExerciseEngine.CameraEye);
            finalShot = engine.EvaluateClick(yaw, pitch, ty, tp, 0.04d, 140d, 80d);
            yaw = ty;
            pitch = tp;
            Assert.True(finalShot.IsHit);
            Assert.Equal(hit == 30, finalShot.RunCompleted);
        }

        Assert.NotNull(finalShot);
        Assert.False(engine.IsActive);
        var endState = engine.GetRenderSnapshot(yaw, pitch, 16d / 9d);
        Assert.True(endState.Status.IsCompleted);
        Assert.Equal(30, endState.Status.Hits);
        Assert.Equal(100d, endState.Status.AccuracyPercent, 4);
    }

    [Fact]
    public void Timed60SecondsCompletesWhenElapsedReachesSixty()
    {
        var engine = new TrainingExerciseEngine(seed: 5);
        engine.Configure(TrainingTaskTypes.TargetSwitch, ExerciseDifficulty.Normal, ExerciseGoalMode.Timed60Seconds);
        engine.StartRun(0d, 0d);

        for (var step = 0; step < 1_300; step++)
        {
            engine.Update(0.05d, 0d, 0d);
            if (!engine.IsActive)
            {
                break;
            }
        }

        var snapshot = engine.GetRenderSnapshot(0d, 0d, 16d / 9d);
        Assert.False(snapshot.Status.IsActive);
        Assert.True(snapshot.Status.IsCompleted);
        Assert.Equal(0d, snapshot.Status.TimeRemainingSeconds ?? -1d, 6);
    }

    [Fact]
    public void CoverageGapPlannerSteersTowardUnpopulatedRegions()
    {
        var planner = new CoverageGapPlanner();
        var populated = new List<(int Dx, int Dy)>();
        for (var index = 0; index < 40; index++)
        {
            // Heavily populate short horizontal rightwards flicks (+10 deg)
            populated.Add((250, 0));
        }

        planner.SeedFromCountEndpoints(populated, degreesPerCount: 0.04d);
        var (dYaw, dPitch) = planner.SampleNextGap(currentPitchDeg: 0d, new Random(17));
        var distance = Math.Sqrt(dYaw * dYaw + dPitch * dPitch);

        Assert.True(distance > 1d);
        Assert.False(dYaw is > 6d and < 14d && Math.Abs(dPitch) < 1.5d);
    }

    [Fact]
    public void SandboxPreviewTargetPlacesTargetAtExactRelativeCounts()
    {
        var engine = new TrainingExerciseEngine(seed: 1);
        const double degPerCount = 25.4d * 1.25d / 800d;
        var target = engine.SpawnSandboxPreviewTarget(
            currentYawDeg: 10d,
            currentPitchDeg: 5d,
            dxCounts: 400,
            dyCounts: -150,
            degreesPerCount: degPerCount,
            angularRadiusDeg: 1.5d);

        var (idealDx, idealDy) = TrainingExerciseEngine.ComputeIdealCounts(
            10d, 5d, target.Position, degPerCount);
        Assert.InRange(idealDx, 399.5d, 400.5d);
        Assert.InRange(idealDy, -150.5d, -149.5d);
    }

    [Fact]
    public void RawVelocityTrackerComputesPhysicalSpeedAndPrunesOldPackets()
    {
        var tracker = new RawVelocityTracker(qpcFrequency: 1_000_000, windowMilliseconds: 20d);
        // 800 DPI -> 25.4 / 800 = 0.03175 mm/count; 100 counts over 20 ms -> 158.75 mm/s
        tracker.Record(0, 100, 0); // old packet outside window once now=50_000
        tracker.Record(35_000, 50, -25);
        tracker.Record(45_000, 50, -25);

        var (vx, vy) = tracker.EstimateMillimetersPerSecond(nowQpc: 50_000, dpi: 800);
        Assert.Equal(100d * 25.4d / 800d / 0.02d, vx, precision: 4);
        Assert.Equal(-50d * 25.4d / 800d / 0.02d, vy, precision: 4);

        var (zeroX, zeroY) = tracker.EstimateMillimetersPerSecond(nowQpc: 100_000, dpi: 800);
        Assert.Equal(0d, zeroX);
        Assert.Equal(0d, zeroY);
    }
}
