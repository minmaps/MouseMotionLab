using System.Text.Json;
using System.Text.Json.Serialization;
using MouseMotionLab.Core.Domain;

namespace MouseMotionLab.Core.Contracts;

public sealed record TrajectoryRequest(
    [property: JsonPropertyName("dxCounts")] int DxCounts,
    [property: JsonPropertyName("dyCounts")] int DyCounts,
    [property: JsonPropertyName("dpi")] int Dpi,
    [property: JsonPropertyName("outputHz")] int OutputHz = 1_000,
    [property: JsonPropertyName("seed")] long Seed = 0,
    [property: JsonPropertyName("mode")] string Mode = "diffusion",
    [property: JsonPropertyName("taskType"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] string? TaskType = null,
    [property: JsonPropertyName("targetRadiusMm"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] double? TargetRadiusMm = null,
    [property: JsonPropertyName("targetVelocityXMmPerSec"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] double? TargetVelocityXMmPerSec = null,
    [property: JsonPropertyName("targetVelocityYMmPerSec"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] double? TargetVelocityYMmPerSec = null,
    [property: JsonPropertyName("initialVelocityXMmPerSec"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] double? InitialVelocityXMmPerSec = null,
    [property: JsonPropertyName("initialVelocityYMmPerSec"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] double? InitialVelocityYMmPerSec = null,
    [property: JsonPropertyName("startPitchDeg"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] double? StartPitchDeg = null,
    [property: JsonPropertyName("guidanceScale"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] double? GuidanceScale = null)
{
    public void Validate()
    {
        if (DxCounts == 0 && DyCounts == 0)
        {
            throw new ArgumentException("The requested endpoint cannot be (0, 0).");
        }

        if (Dpi is < 100 or > 100_000)
        {
            throw new ArgumentOutOfRangeException(nameof(Dpi));
        }

        if (OutputHz is < 125 or > 8_000)
        {
            throw new ArgumentOutOfRangeException(nameof(OutputHz));
        }

        if (Mode is not ("baseline" or "diffusion"))
        {
            throw new ArgumentException("Mode must be either 'baseline' or 'diffusion'.", nameof(Mode));
        }

        if (TaskType is not null && !TrainingTaskTypes.IsValid(TaskType))
        {
            throw new ArgumentException($"Unsupported task type: '{TaskType}'.", nameof(TaskType));
        }

        if (TargetRadiusMm is { } radius && (!double.IsFinite(radius) || radius <= 0d || radius > 500d))
        {
            throw new ArgumentOutOfRangeException(nameof(TargetRadiusMm), "Target radius must be finite and between 0 and 500 mm.");
        }

        ValidateFiniteOptional(TargetVelocityXMmPerSec, nameof(TargetVelocityXMmPerSec));
        ValidateFiniteOptional(TargetVelocityYMmPerSec, nameof(TargetVelocityYMmPerSec));
        ValidateFiniteOptional(InitialVelocityXMmPerSec, nameof(InitialVelocityXMmPerSec));
        ValidateFiniteOptional(InitialVelocityYMmPerSec, nameof(InitialVelocityYMmPerSec));

        if (StartPitchDeg is { } pitch && (!double.IsFinite(pitch) || pitch is < -90d or > 90d))
        {
            throw new ArgumentOutOfRangeException(nameof(StartPitchDeg), "Start pitch must be between -90 and 90 degrees.");
        }

        if (GuidanceScale is { } guidance && (!double.IsFinite(guidance) || guidance is < 0d or > 10d))
        {
            throw new ArgumentOutOfRangeException(nameof(GuidanceScale), "Guidance scale must be between 0 and 10.");
        }
    }

    private static void ValidateFiniteOptional(double? value, string name)
    {
        if (value is { } number && !double.IsFinite(number))
        {
            throw new ArgumentOutOfRangeException(name, $"{name} must be finite.");
        }
    }
}

public sealed record TrajectorySample(
    [property: JsonPropertyName("dtUs")] int DtUs,
    [property: JsonPropertyName("dx")] int Dx,
    [property: JsonPropertyName("dy")] int Dy);

public sealed record TrajectoryResult(
    [property: JsonPropertyName("schemaVersion")] int SchemaVersion,
    [property: JsonPropertyName("samples")] IReadOnlyList<TrajectorySample> Samples,
    [property: JsonPropertyName("clickAtUs")] long ClickAtUs,
    [property: JsonPropertyName("coverageScore")] double CoverageScore,
    [property: JsonPropertyName("warnings")] IReadOnlyList<string> Warnings,
    [property: JsonPropertyName("modelVersion")] string ModelVersion,
    [property: JsonPropertyName("seed")] long Seed)
{
    public const int CurrentSchemaVersion = 1;

    public (int Dx, int Dy) Endpoint => (Samples.Sum(sample => sample.Dx), Samples.Sum(sample => sample.Dy));

    public void ValidateAgainst(TrajectoryRequest request)
    {
        request.Validate();

        if (SchemaVersion != CurrentSchemaVersion)
        {
            throw new InvalidDataException($"Unsupported trajectory schema version: {SchemaVersion}.");
        }

        if (Samples.Count == 0 || Samples.Any(sample => sample.DtUs <= 0))
        {
            throw new InvalidDataException("A trajectory must contain samples with positive durations.");
        }

        var endpoint = Endpoint;
        if (endpoint.Dx != request.DxCounts || endpoint.Dy != request.DyCounts)
        {
            throw new InvalidDataException(
                $"Generated endpoint ({endpoint.Dx}, {endpoint.Dy}) does not match " +
                $"requested endpoint ({request.DxCounts}, {request.DyCounts}).");
        }

        if (ClickAtUs != Samples.Sum(sample => (long)sample.DtUs))
        {
            throw new InvalidDataException("clickAtUs must equal the sum of sample durations.");
        }
    }

    public static TrajectoryResult FromJson(string json) =>
        JsonSerializer.Deserialize<TrajectoryResult>(json, JsonOptions)
        ?? throw new InvalidDataException("The generator returned an empty trajectory document.");

    public static JsonSerializerOptions JsonOptions { get; } = new(JsonSerializerDefaults.Web)
    {
        WriteIndented = true
    };
}
