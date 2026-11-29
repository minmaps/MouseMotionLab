namespace MouseMotionLab.Core.Domain;

public static class MouseSensitivity
{
    public const double DegreesPerFullTurn = 360d;
    public const double MillimetersPerCentimeter = 10d;
    public const double MillimetersPerInch = 25.4d;
    public const double DegreesPerCentimeterFactor = DegreesPerFullTurn / MillimetersPerCentimeter; // 36 °·cm/mm

    public const double DefaultCmPer360 = 28.8d; // 36 / 28.8 = 1.25 °/mm
    public const double MinCmPer360 = 0.5d;      // 36 / 0.5 = 72 °/mm
    public const double MaxCmPer360 = 360d;      // 36 / 360 = 0.1 °/mm

    public static double CmPer360ToDegreesPerMillimeter(double cmPer360)
    {
        if (!double.IsFinite(cmPer360) || cmPer360 <= 0d)
        {
            throw new ArgumentOutOfRangeException(
                nameof(cmPer360),
                "Sensitivity in cm/360° must be finite and positive.");
        }

        return DegreesPerCentimeterFactor / cmPer360;
    }

    public static double DegreesPerMillimeterToCmPer360(double degreesPerMillimeter)
    {
        if (!double.IsFinite(degreesPerMillimeter) || degreesPerMillimeter <= 0d)
        {
            throw new ArgumentOutOfRangeException(
                nameof(degreesPerMillimeter),
                "Sensitivity in degrees per millimeter must be finite and positive.");
        }

        return DegreesPerCentimeterFactor / degreesPerMillimeter;
    }

    public static double CmPer360ToDegreesPerCount(double cmPer360, int dpi)
    {
        if (dpi <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(dpi), "DPI must be positive.");
        }

        return MillimetersPerInch * CmPer360ToDegreesPerMillimeter(cmPer360) / dpi;
    }

    public static double DegreesPerMillimeterToDegreesPerCount(double degreesPerMillimeter, int dpi)
    {
        if (!double.IsFinite(degreesPerMillimeter) || degreesPerMillimeter <= 0d)
        {
            throw new ArgumentOutOfRangeException(
                nameof(degreesPerMillimeter),
                "Sensitivity in degrees per millimeter must be finite and positive.");
        }

        if (dpi <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(dpi), "DPI must be positive.");
        }

        return MillimetersPerInch * degreesPerMillimeter / dpi;
    }
}
