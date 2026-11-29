using MouseMotionLab.Core.Domain;

namespace MouseMotionLab.Core.Tests;

public sealed class CameraFovTests
{
    [Fact]
    public void ValorantDefault103HorizontalMatchesExpectedVerticalFov()
    {
        Assert.Equal(103d, CameraFov.ValorantHorizontalFovDegrees);
        Assert.Equal(103d, CameraFov.DefaultHorizontalFovDegrees);

        // 2 * atan(tan(103° / 2) / (16 / 9)) ≈ 70.532800°
        Assert.Equal(70.532800d, CameraFov.DefaultVerticalFovDegrees, precision: 5);
    }

    [Theory]
    [InlineData(50d)]
    [InlineData(90d)]
    [InlineData(103d)]
    [InlineData(106.26d)]
    [InlineData(110d)]
    [InlineData(140d)]
    public void RoundTripHorizontalAndVerticalConversionsPreserveAngle(double horizontal16By9)
    {
        var vertical = CameraFov.Horizontal16By9ToVerticalDegrees(horizontal16By9);
        Assert.InRange(vertical, 1d, 179d);

        var roundTripped = CameraFov.VerticalToHorizontal16By9Degrees(vertical);
        Assert.Equal(horizontal16By9, roundTripped, precision: 10);
    }

    [Fact]
    public void Cs2Native16By9ConvertsToExact90DegreesAt4By3()
    {
        // 90° at 4:3 corresponds to vertical FOV 2*atan(tan(45°)*3/4) ≈ 73.7398°
        // and 16:9 horizontal FOV 2*atan(4/3) ≈ 106.2602°
        var expectedVertical = 2d * Math.Atan(0.75d) * 180d / Math.PI;
        var cs2Horizontal16By9 = 2d * Math.Atan(4d / 3d) * 180d / Math.PI;

        var computedVertical = CameraFov.Horizontal16By9ToVerticalDegrees(cs2Horizontal16By9);
        Assert.Equal(expectedVertical, computedVertical, precision: 10);
    }

    [Theory]
    [InlineData(0d)]
    [InlineData(-90d)]
    [InlineData(180d)]
    [InlineData(200d)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void InvalidFovThrows(double invalidDegrees)
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => CameraFov.Horizontal16By9ToVerticalDegrees(invalidDegrees));
        Assert.Throws<ArgumentOutOfRangeException>(() => CameraFov.VerticalToHorizontal16By9Degrees(invalidDegrees));
    }
}
