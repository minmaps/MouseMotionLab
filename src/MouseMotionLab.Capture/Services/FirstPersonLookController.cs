using System.Windows.Media.Media3D;

namespace MouseMotionLab.Capture.Services;

public sealed class FirstPersonLookController
{
    private const double MaximumPitchDegrees = 85d;
    private readonly object _gate = new();
    private double _yawDegrees;
    private double _pitchDegrees;

    public double YawDegrees
    {
        get
        {
            lock (_gate)
            {
                return _yawDegrees;
            }
        }
    }

    public double PitchDegrees
    {
        get
        {
            lock (_gate)
            {
                return _pitchDegrees;
            }
        }
    }

    public (double YawDegrees, double PitchDegrees) GetOrientation()
    {
        lock (_gate)
        {
            return (_yawDegrees, _pitchDegrees);
        }
    }

    public Vector3D LookDirection
    {
        get
        {
            var (yawDeg, pitchDeg) = GetOrientation();
            var yaw = DegreesToRadians(yawDeg);
            var pitch = DegreesToRadians(pitchDeg);
            var horizontal = Math.Cos(pitch);
            var direction = new Vector3D(
                horizontal * Math.Sin(yaw),
                Math.Sin(pitch),
                -horizontal * Math.Cos(yaw));
            direction.Normalize();
            return direction;
        }
    }

    public static (double YawDegrees, double PitchDegrees) StepOrientation(
        double yawDegrees,
        double pitchDegrees,
        int dx,
        int dy,
        double degreesPerCount)
    {
        if (!double.IsFinite(yawDegrees) || !double.IsFinite(pitchDegrees))
        {
            throw new ArgumentOutOfRangeException(
                nameof(yawDegrees),
                "Camera angles must be finite.");
        }

        if (!double.IsFinite(degreesPerCount) || degreesPerCount <= 0d)
        {
            throw new ArgumentOutOfRangeException(
                nameof(degreesPerCount),
                "Mouse sensitivity must be finite and positive.");
        }

        var nextYaw = NormalizeYaw(yawDegrees + dx * degreesPerCount);
        var nextPitch = Math.Clamp(
            pitchDegrees - dy * degreesPerCount,
            -MaximumPitchDegrees,
            MaximumPitchDegrees);
        return (nextYaw, nextPitch);
    }

    public void ApplyRawDelta(int dx, int dy, double degreesPerCount) =>
        _ = ApplyRawDeltaAndGetOrientation(dx, dy, degreesPerCount);

    public (double YawDegrees, double PitchDegrees) ApplyRawDeltaAndGetOrientation(
        int dx,
        int dy,
        double degreesPerCount)
    {
        if (!double.IsFinite(degreesPerCount) || degreesPerCount <= 0d)
        {
            throw new ArgumentOutOfRangeException(
                nameof(degreesPerCount),
                "Mouse sensitivity must be finite and positive.");
        }

        lock (_gate)
        {
            (_yawDegrees, _pitchDegrees) = StepOrientation(
                _yawDegrees,
                _pitchDegrees,
                dx,
                dy,
                degreesPerCount);
            return (_yawDegrees, _pitchDegrees);
        }
    }

    public void SetOrientation(double yawDegrees, double pitchDegrees)
    {
        if (!double.IsFinite(yawDegrees) || !double.IsFinite(pitchDegrees))
        {
            throw new ArgumentOutOfRangeException(
                nameof(yawDegrees),
                "Camera angles must be finite.");
        }

        lock (_gate)
        {
            _yawDegrees = NormalizeYaw(yawDegrees);
            _pitchDegrees = Math.Clamp(pitchDegrees, -MaximumPitchDegrees, MaximumPitchDegrees);
        }
    }

    private static double NormalizeYaw(double yawDegrees)
    {
        var normalized = (yawDegrees + 180d) % 360d;
        if (normalized < 0d)
        {
            normalized += 360d;
        }

        return normalized - 180d;
    }

    private static double DegreesToRadians(double degrees) => degrees * Math.PI / 180d;
}
