using System.Collections.ObjectModel;

namespace MouseMotionLab.Core.Domain;

public static class TrainingTaskTypes
{
    public const string FreeFlick = "free_flick";
    public const string StaticGridshot = "static_gridshot";
    public const string StaticSixshot = "static_sixshot";
    public const string MicroAdjust = "micro_adjust";
    public const string DynamicStrafe = "dynamic_strafe";
    public const string TargetSwitch = "target_switch";
    public const string CoverageDrill = "coverage_drill";

    public static IReadOnlyList<string> All { get; } =
    [
        FreeFlick,
        StaticGridshot,
        StaticSixshot,
        MicroAdjust,
        DynamicStrafe,
        TargetSwitch,
        CoverageDrill
    ];

    public static bool IsValid(string? taskType) =>
        !string.IsNullOrWhiteSpace(taskType) &&
        All.Contains(taskType, StringComparer.Ordinal);

    public static string Normalize(string? taskType) =>
        IsValid(taskType) ? taskType! : FreeFlick;

    public static string DisplayName(string? taskType) => Normalize(taskType) switch
    {
        StaticGridshot => "Gridshot (vitesse)",
        StaticSixshot => "Sixshot (précision)",
        MicroAdjust => "Micro-ajustements",
        DynamicStrafe => "Cibles mobiles",
        TargetSwitch => "Target Switching 3D",
        CoverageDrill => "Drill couverture adaptatif",
        _ => "Flick libre"
    };
}

public enum CaptureLifecycle
{
    Idle,
    Armed,
    Recording
}

public enum TrialStatus
{
    Accepted,
    Excluded,
    Invalid,
    Cancelled
}

[Flags]
public enum MouseButtonFlags : ushort
{
    None = 0x0000,
    LeftDown = 0x0001,
    LeftUp = 0x0002,
    RightDown = 0x0004,
    RightUp = 0x0008,
    MiddleDown = 0x0010,
    MiddleUp = 0x0020,
    Button4Down = 0x0040,
    Button4Up = 0x0080,
    Button5Down = 0x0100,
    Button5Up = 0x0200,
    Wheel = 0x0400,
    HorizontalWheel = 0x0800
}

public sealed record RawMouseEvent(
    long QpcTicks,
    int Dx,
    int Dy,
    short WheelDelta,
    MouseButtonFlags ButtonFlags,
    string DeviceId,
    int? CursorDxPixels = null,
    int? CursorDyPixels = null)
{
    public bool HasMovement => Dx != 0 || Dy != 0;

    public bool HasLeftDown => (ButtonFlags & MouseButtonFlags.LeftDown) != 0;

    public bool HasCursorSample => CursorDxPixels.HasValue && CursorDyPixels.HasValue;
}

public sealed record CaptureProfile(
    Guid Id,
    string DeviceId,
    string DisplayName,
    int Dpi,
    int NominalPollingHz,
    double DisplayPixelsPerMillimeter,
    DateTimeOffset CreatedUtc)
{
    public void Validate()
    {
        if (string.IsNullOrWhiteSpace(DeviceId))
        {
            throw new ArgumentException("A Raw Input device must be selected.", nameof(DeviceId));
        }

        if (Dpi is < 100 or > 100_000)
        {
            throw new ArgumentOutOfRangeException(nameof(Dpi), "DPI must be between 100 and 100000.");
        }

        if (NominalPollingHz is < 125 or > 8_000)
        {
            throw new ArgumentOutOfRangeException(nameof(NominalPollingHz), "Polling rate must be between 125 and 8000 Hz.");
        }

        if (DisplayPixelsPerMillimeter is <= 0 or > 100)
        {
            throw new ArgumentOutOfRangeException(
                nameof(DisplayPixelsPerMillimeter),
                "Display scale must be greater than 0 and at most 100 px/mm.");
        }
    }
}

public sealed record CaptureSession(
    Guid Id,
    Guid ProfileId,
    DateTimeOffset StartedUtc,
    string AppVersion,
    string OsVersion,
    long QpcFrequency);

public sealed record TrialMetrics(
    int TargetDx,
    int TargetDy,
    double PathLengthCounts,
    double DurationMicroseconds,
    double EffectivePacketHz,
    int EventCount,
    double MedianIntervalMicroseconds,
    double MaximumIntervalMicroseconds,
    int PauseCount);

public sealed record TrialTaskContext(
    string TaskType = TrainingTaskTypes.FreeFlick,
    Guid? ExerciseRunId = null,
    int ChainIndex = 0,
    bool? TargetHit = null,
    double? TargetRadiusDeg = null,
    double? TargetDistanceWorld = null,
    double? TargetAngularErrorDeg = null,
    double? TargetIdealDxCounts = null,
    double? TargetIdealDyCounts = null,
    double? TargetVelocityXDegPerSec = null,
    double? TargetVelocityYDegPerSec = null,
    double? InitialVelocityXMmPerSec = null,
    double? InitialVelocityYMmPerSec = null,
    double? StartYawDeg = null,
    double? StartPitchDeg = null,
    double? ReactionTimeMs = null)
{
    public static TrialTaskContext FreeFlick { get; } = new();
}

public sealed record TrialCapture(
    Guid Id,
    Guid SessionId,
    int Ordinal,
    long ArmedQpc,
    long FirstMotionQpc,
    long TerminalQpc,
    TrialStatus Status,
    string? RejectionReason,
    TrialMetrics Metrics,
    IReadOnlyList<RawMouseEvent> Events,
    DateTimeOffset CreatedUtc,
    TrialTaskContext? TaskContext = null)
{
    public TrialTaskContext EffectiveTaskContext => TaskContext ?? TrialTaskContext.FreeFlick;

    public static TrialCapture Create(
        Guid id,
        Guid sessionId,
        int ordinal,
        long armedQpc,
        long firstMotionQpc,
        long terminalQpc,
        TrialStatus status,
        string? rejectionReason,
        IReadOnlyList<RawMouseEvent> events,
        long qpcFrequency,
        DateTimeOffset? createdUtc = null,
        TrialTaskContext? taskContext = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(qpcFrequency);

        var eventCopy = new ReadOnlyCollection<RawMouseEvent>(events.ToArray());
        var targetDx = eventCopy.Sum(item => item.Dx);
        var targetDy = eventCopy.Sum(item => item.Dy);
        var pathLength = eventCopy.Sum(item => Math.Sqrt((double)item.Dx * item.Dx + (double)item.Dy * item.Dy));
        var durationTicks = Math.Max(0, terminalQpc - firstMotionQpc);
        var durationUs = durationTicks * 1_000_000d / qpcFrequency;
        var effectiveHz = durationTicks > 0 && eventCopy.Count > 1
            ? (eventCopy.Count - 1) * (double)qpcFrequency / durationTicks
            : 0d;
        var intervalMicroseconds = eventCopy
            .Zip(eventCopy.Skip(1), (left, right) =>
                Math.Max(0, right.QpcTicks - left.QpcTicks) * 1_000_000d / qpcFrequency)
            .ToArray();
        Array.Sort(intervalMicroseconds);
        var medianIntervalUs = intervalMicroseconds.Length switch
        {
            0 => 0d,
            var length when length % 2 == 1 => intervalMicroseconds[length / 2],
            var length => (intervalMicroseconds[length / 2 - 1] + intervalMicroseconds[length / 2]) / 2d
        };
        var maximumIntervalUs = intervalMicroseconds.Length == 0 ? 0d : intervalMicroseconds[^1];
        var pauseCount = intervalMicroseconds.Count(value => value > 8_000d);

        var metrics = new TrialMetrics(
            targetDx,
            targetDy,
            pathLength,
            durationUs,
            effectiveHz,
            eventCopy.Count,
            medianIntervalUs,
            maximumIntervalUs,
            pauseCount);

        var reactionTimeMs = Math.Max(0d, (firstMotionQpc - armedQpc) * 1_000d / qpcFrequency);
        var resolvedContext = taskContext is null
            ? TrialTaskContext.FreeFlick with { ReactionTimeMs = reactionTimeMs }
            : taskContext with
            {
                TaskType = TrainingTaskTypes.Normalize(taskContext.TaskType),
                ReactionTimeMs = taskContext.ReactionTimeMs ?? reactionTimeMs
            };

        return new TrialCapture(
            id,
            sessionId,
            ordinal,
            armedQpc,
            firstMotionQpc,
            terminalQpc,
            status,
            rejectionReason,
            metrics,
            eventCopy,
            createdUtc ?? DateTimeOffset.UtcNow,
            resolvedContext);
    }
}

public sealed record CaptureSnapshot(
    CaptureLifecycle Lifecycle,
    long ArmedQpc,
    long FirstMotionQpc,
    IReadOnlyList<RawMouseEvent> Events,
    bool Overflowed);

public sealed record DatasetTaskSummary(
    int TotalAccepted,
    int HitTrials,
    int MissedTrials,
    IReadOnlyDictionary<string, int> AcceptedByTask);
