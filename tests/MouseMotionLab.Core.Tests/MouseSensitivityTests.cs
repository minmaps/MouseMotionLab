using MouseMotionLab.Core.Domain;

namespace MouseMotionLab.Core.Tests;

public sealed class MouseSensitivityTests
{
    [Fact]
    public void DefaultCmPer360MatchesLegacyDefaultDegreesPerMillimeter()
    {
        var degPerMm = MouseSensitivity.CmPer360ToDegreesPerMillimeter(MouseSensitivity.DefaultCmPer360);
        Assert.Equal(1.25d, degPerMm, precision: 10);

        var degPerCount = MouseSensitivity.CmPer360ToDegreesPerCount(MouseSensitivity.DefaultCmPer360, dpi: 800);
        Assert.Equal(25.4d * 1.25d / 800d, degPerCount, precision: 12);
    }

    [Theory]
    [InlineData(10d, 400)]
    [InlineData(28.8d, 800)]
    [InlineData(40d, 1600)]
    [InlineData(65.5d, 3200)]
    public void FullTurnPhysicalDistanceRotatesBy360Degrees(double cmPer360, int dpi)
    {
        var degPerCount = MouseSensitivity.CmPer360ToDegreesPerCount(cmPer360, dpi);
        var countsForFullTurn = (cmPer360 / 2.54d) * dpi;

        Assert.Equal(360d, countsForFullTurn * degPerCount, precision: 9);
    }

    [Theory]
    [InlineData(0.5d)]
    [InlineData(28.8d)]
    [InlineData(360d)]
    public void RoundTripConversionAndProfileValidationSucceed(double cmPer360)
    {
        var degPerMm = MouseSensitivity.CmPer360ToDegreesPerMillimeter(cmPer360);
        var roundTripped = MouseSensitivity.DegreesPerMillimeterToCmPer360(degPerMm);
        Assert.Equal(cmPer360, roundTripped, precision: 10);

        var profile = new CaptureProfile(
            Guid.NewGuid(),
            "HID\\MOUSE",
            "Test Mouse",
            800,
            1_000,
            degPerMm,
            DateTimeOffset.UtcNow);
        profile.Validate();
    }

    [Theory]
    [InlineData(0d)]
    [InlineData(-10d)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void InvalidSensitivityThrows(double invalidValue)
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => MouseSensitivity.CmPer360ToDegreesPerMillimeter(invalidValue));
        Assert.Throws<ArgumentOutOfRangeException>(() => MouseSensitivity.DegreesPerMillimeterToCmPer360(invalidValue));
        Assert.Throws<ArgumentOutOfRangeException>(() => MouseSensitivity.CmPer360ToDegreesPerCount(invalidValue, 800));
        Assert.Throws<ArgumentOutOfRangeException>(() => MouseSensitivity.DegreesPerMillimeterToDegreesPerCount(invalidValue, 800));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-800)]
    public void InvalidDpiThrows(int invalidDpi)
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => MouseSensitivity.CmPer360ToDegreesPerCount(28.8d, invalidDpi));
        Assert.Throws<ArgumentOutOfRangeException>(() => MouseSensitivity.DegreesPerMillimeterToDegreesPerCount(1.25d, invalidDpi));
    }
}
