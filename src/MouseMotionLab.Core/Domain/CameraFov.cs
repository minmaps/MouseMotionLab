namespace MouseMotionLab.Core.Domain;

/// <summary>
/// Converts between Valorant-style 16:9 horizontal field of view (default 103° HFOV 16:9)
/// and vertical field of view used by Hor+ perspective projection.
/// </summary>
public static class CameraFov
{
    public const double ReferenceAspectRatio = 16d / 9d;

    /// <summary>
    /// Valorant's native 16:9 horizontal field of view (103° horizontal, ≈ 70.53° vertical).
    /// </summary>
    public const double ValorantHorizontalFovDegrees = 103d;

    public const double DefaultHorizontalFovDegrees = ValorantHorizontalFovDegrees;
    public const double MinHorizontalFovDegrees = 50d;
    public const double MaxHorizontalFovDegrees = 140d;

    public static double DefaultVerticalFovDegrees { get; } =
        Horizontal16By9ToVerticalDegrees(DefaultHorizontalFovDegrees);

    public static double Horizontal16By9ToVerticalDegrees(double horizontalFovDegrees)
    {
        if (!double.IsFinite(horizontalFovDegrees) || horizontalFovDegrees <= 0d || horizontalFovDegrees >= 180d)
        {
            throw new ArgumentOutOfRangeException(
                nameof(horizontalFovDegrees),
                "Horizontal field of view must be finite and strictly between 0 and 180 degrees.");
        }

        var halfHorizontalRadians = horizontalFovDegrees * 0.5d * Math.PI / 180d;
        var halfVerticalRadians = Math.Atan(Math.Tan(halfHorizontalRadians) / ReferenceAspectRatio);
        return halfVerticalRadians * 2d * 180d / Math.PI;
    }

    public static double VerticalToHorizontal16By9Degrees(double verticalFovDegrees)
    {
        if (!double.IsFinite(verticalFovDegrees) || verticalFovDegrees <= 0d || verticalFovDegrees >= 180d)
        {
            throw new ArgumentOutOfRangeException(
                nameof(verticalFovDegrees),
                "Vertical field of view must be finite and strictly between 0 and 180 degrees.");
        }

        var halfVerticalRadians = verticalFovDegrees * 0.5d * Math.PI / 180d;
        var halfHorizontalRadians = Math.Atan(Math.Tan(halfVerticalRadians) * ReferenceAspectRatio);
        return halfHorizontalRadians * 2d * 180d / Math.PI;
    }
}
