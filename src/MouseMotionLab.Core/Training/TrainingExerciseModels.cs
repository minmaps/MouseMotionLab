using System.Numerics;
using MouseMotionLab.Core.Domain;

namespace MouseMotionLab.Core.Training;

public enum ExerciseDifficulty
{
    Normal,
    Precision,
    Speed
}

public enum ExerciseGoalMode
{
    Endless,
    Timed60Seconds,
    Quota30Hits
}

public sealed record TrainingExerciseDefinition(
    string TaskType,
    string DisplayName,
    string ShortDescription,
    int SimultaneousTargets,
    bool HasMovingTargets,
    bool UsesAutoChaining,
    bool UsesCoveragePlanner,
    double MinAngularRadiusDeg,
    double MaxAngularRadiusDeg,
    float MinDepthWorld,
    float MaxDepthWorld)
{
    public static IReadOnlyList<TrainingExerciseDefinition> Presets { get; } =
    [
        new(
            TrainingTaskTypes.FreeFlick,
            "Flick libre (manuel)",
            "Mode libre sans cible imposée : arme avec ton raccourci, flicke librement puis clique gauche.",
            SimultaneousTargets: 0,
            HasMovingTargets: false,
            UsesAutoChaining: false,
            UsesCoveragePlanner: false,
            MinAngularRadiusDeg: 0d,
            MaxAngularRadiusDeg: 0d,
            MinDepthWorld: 24f,
            MaxDepthWorld: 24f),
        new(
            TrainingTaskTypes.StaticGridshot,
            "Gridshot (vitesse & rythme)",
            "3 cibles moyennes enchaînées sans interruption. Entraîne la cadence rapide et la fluidité de transition.",
            SimultaneousTargets: 3,
            HasMovingTargets: false,
            UsesAutoChaining: true,
            UsesCoveragePlanner: false,
            MinAngularRadiusDeg: 2.1d,
            MaxAngularRadiusDeg: 2.8d,
            MinDepthWorld: 15f,
            MaxDepthWorld: 23f),
        new(
            TrainingTaskTypes.StaticSixshot,
            "Sixshot (précision Fitts)",
            "6 petites cibles à profondeurs variées. Force la décélération contrôlée et les micro-ajustements finaux.",
            SimultaneousTargets: 6,
            HasMovingTargets: false,
            UsesAutoChaining: true,
            UsesCoveragePlanner: false,
            MinAngularRadiusDeg: 0.72d,
            MaxAngularRadiusDeg: 1.25d,
            MinDepthWorld: 20f,
            MaxDepthWorld: 40f),
        new(
            TrainingTaskTypes.MicroAdjust,
            "Micro-ajustements",
            "Petites cibles très proches du viseur (2°–11°). Enrichit les micro-corrections fines sous-représentées.",
            SimultaneousTargets: 1,
            HasMovingTargets: false,
            UsesAutoChaining: true,
            UsesCoveragePlanner: false,
            MinAngularRadiusDeg: 0.65d,
            MaxAngularRadiusDeg: 1.05d,
            MinDepthWorld: 16f,
            MaxDepthWorld: 34f),
        new(
            TrainingTaskTypes.DynamicStrafe,
            "Cibles mobiles (interception)",
            "3 cibles en strafe avec changements de direction. Capture l’anticipation et le timing de clic sur cible mobile.",
            SimultaneousTargets: 3,
            HasMovingTargets: true,
            UsesAutoChaining: true,
            UsesCoveragePlanner: false,
            MinAngularRadiusDeg: 1.35d,
            MaxAngularRadiusDeg: 2.05d,
            MinDepthWorld: 14f,
            MaxDepthWorld: 32f),
        new(
            TrainingTaskTypes.TargetSwitch,
            "Target Switching 3D (grands angles)",
            "Cible prioritaire + cibles suivantes sur de grands angles (25°–125°) et élévations variées, avec flèche hors-champ.",
            SimultaneousTargets: 3,
            HasMovingTargets: false,
            UsesAutoChaining: true,
            UsesCoveragePlanner: false,
            MinAngularRadiusDeg: 1.15d,
            MaxAngularRadiusDeg: 2.1d,
            MinDepthWorld: 12f,
            MaxDepthWorld: 42f),
        new(
            TrainingTaskTypes.CoverageDrill,
            "Drill adaptatif (couverture)",
            "Détecte les trous de distance/direction dans ton dataset et place chaque cible exactement là où le modèle manque de données.",
            SimultaneousTargets: 1,
            HasMovingTargets: false,
            UsesAutoChaining: true,
            UsesCoveragePlanner: true,
            MinAngularRadiusDeg: 0.95d,
            MaxAngularRadiusDeg: 2.25d,
            MinDepthWorld: 14f,
            MaxDepthWorld: 38f)
    ];

    public static TrainingExerciseDefinition GetByTaskType(string? taskType)
    {
        var normalized = TrainingTaskTypes.Normalize(taskType);
        return Presets.FirstOrDefault(item => string.Equals(item.TaskType, normalized, StringComparison.Ordinal))
            ?? Presets[0];
    }
}

public sealed record SceneTargetSnapshot(
    int Id,
    Vector3 Position,
    Vector3 Velocity,
    float WorldRadius,
    double AngularRadiusDeg,
    float DistanceWorld,
    bool IsPrimary,
    bool IsHovered,
    bool IsMoving,
    Vector3 ColorRgb);

public sealed record HitBurstSnapshot(
    Vector3 Position,
    float InitialRadius,
    float Progress,
    bool WasHit);

public sealed record OffscreenIndicatorSnapshot(
    bool Visible,
    double DirectionX,
    double DirectionY,
    double AngularDistanceDeg);

public sealed record ShotEvaluation(
    bool IsHit,
    int? TargetId,
    double AngularErrorDeg,
    double TargetRadiusDeg,
    double TargetDistanceWorld,
    double IdealDxCounts,
    double IdealDyCounts,
    double TargetVelocityXDegPerSec,
    double TargetVelocityYDegPerSec,
    bool RunCompleted);

public sealed record ExerciseStatusSnapshot(
    string TaskType,
    string DisplayName,
    Guid RunId,
    bool IsActive,
    bool IsCompleted,
    double ElapsedSeconds,
    double? TimeRemainingSeconds,
    int? TargetQuota,
    int Hits,
    int Misses,
    int CurrentStreak,
    int BestStreak,
    double AccuracyPercent,
    double HitsPerMinute,
    double MeanFlickMs,
    double MeanReactionMs,
    double MeanAngularErrorDeg,
    string? LastFeedback,
    bool? LastShotWasHit,
    double CoverageFillPercent);

public sealed record ExerciseRenderSnapshot(
    IReadOnlyList<SceneTargetSnapshot> Targets,
    IReadOnlyList<HitBurstSnapshot> Bursts,
    OffscreenIndicatorSnapshot OffscreenIndicator,
    ExerciseStatusSnapshot Status);
