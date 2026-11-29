using MouseMotionLab.Capture.Services;
using MouseMotionLab.Core.Domain;
using OpenTK.Mathematics;

namespace MouseMotionLab.Capture.Tests;

public sealed class OpenGlTrainingSceneRendererTests
{
    [Theory]
    [InlineData(0d, 0d)]
    [InlineData(90d, 0d)]
    [InlineData(144d, -60d)]
    [InlineData(-179d, 84d)]
    public void ViewProjection_MapsCameraForwardToViewportCenter(double yawDegrees, double pitchDegrees)
    {
        var viewProjection = OpenGlTrainingSceneRenderer.CreateViewProjection(
            1920,
            1080,
            yawDegrees,
            pitchDegrees);
        var eye = new Vector3(0f, 1.7f, 0f);
        var direction = OpenGlTrainingSceneRenderer.CreateCameraDirection(yawDegrees, pitchDegrees);

        var clip = Vector4.TransformRow(new Vector4(eye + direction * 10f, 1f), viewProjection);

        Assert.True(clip.W > 0f);
        Assert.InRange(clip.X / clip.W, -0.0001f, 0.0001f);
        Assert.InRange(clip.Y / clip.W, -0.0001f, 0.0001f);
        Assert.InRange(clip.Z / clip.W, -1f, 1f);
    }

    [Fact]
    public void ViewProjection_UsesViewportAspectRatio()
    {
        var wideProjection = OpenGlTrainingSceneRenderer.CreateViewProjection(1920, 1080, 0d, 0d);
        var squareProjection = OpenGlTrainingSceneRenderer.CreateViewProjection(1080, 1080, 0d, 0d);
        var pointToTheRight = new Vector4(1f, 1.7f, -10f, 1f);

        var wideClip = Vector4.TransformRow(pointToTheRight, wideProjection);
        var squareClip = Vector4.TransformRow(pointToTheRight, squareProjection);

        Assert.True(MathF.Abs(wideClip.X / wideClip.W) < MathF.Abs(squareClip.X / squareClip.W));
    }

    [Fact]
    public void BuildTrajectoryDirections_AnchorsStartIn3DSpaceAndEndsOnCrosshair()
    {
        const double startYaw = 15d;
        const double startPitch = -5d;
        const double degreesPerCount = 0.04d;
        (int Dx, int Dy)[] deltas =
        [
            (120, -40),
            (0, 0),
            (180, -60),
            (100, -25)
        ];

        var controller = new FirstPersonLookController();
        controller.SetOrientation(startYaw, startPitch);
        foreach (var (dx, dy) in deltas)
        {
            controller.ApplyRawDelta(dx, dy, degreesPerCount);
        }

        var (endYaw, endPitch) = controller.GetOrientation();
        var directions = OpenGlTrainingSceneRenderer.BuildTrajectoryDirections(
            startYaw,
            startPitch,
            deltas,
            degreesPerCount);

        Assert.Equal(4, directions.Count); // start + 3 non-zero movement packets
        var eye = new Vector3(0f, 1.7f, 0f);
        var viewProjection = OpenGlTrainingSceneRenderer.CreateViewProjection(1920, 1080, endYaw, endPitch);

        // End of the drawn trajectory must project right onto the crosshair (viewport center).
        var endWorld = eye + directions[^1] * OpenGlTrainingSceneRenderer.TrajectoryWorldRadius;
        Assert.True(OpenGlTrainingSceneRenderer.TryProjectWorldPoint(
            endWorld,
            in viewProjection,
            1920,
            1080,
            out var endPx));
        Assert.InRange(endPx.X, 959.5f, 960.5f);
        Assert.InRange(endPx.Y, 539.5f, 540.5f);

        // Start of the drawn trajectory stays anchored in 3D space (to the left & below the crosshair
        // after flicking right & up).
        var startWorld = eye + directions[0] * OpenGlTrainingSceneRenderer.TrajectoryWorldRadius;
        Assert.True(OpenGlTrainingSceneRenderer.TryProjectWorldPoint(
            startWorld,
            in viewProjection,
            1920,
            1080,
            out var startPx));
        Assert.True(startPx.X < 960f - 100f);
        Assert.True(startPx.Y > 540f + 40f);
    }

    [Fact]
    public void TryProjectWorldPoint_ReturnsFalseWhenPointIsBehindCamera()
    {
        var eye = new Vector3(0f, 1.7f, 0f);
        var viewProjection = OpenGlTrainingSceneRenderer.CreateViewProjection(1920, 1080, 0d, 0d);
        var behindDir = OpenGlTrainingSceneRenderer.CreateCameraDirection(180d, 0d);
        var behindWorld = eye + behindDir * OpenGlTrainingSceneRenderer.TrajectoryWorldRadius;

        var visible = OpenGlTrainingSceneRenderer.TryProjectWorldPoint(
            behindWorld,
            in viewProjection,
            1920,
            1080,
            out _);

        Assert.False(visible);
    }

    [Fact]
    public void ViewProjection_ValorantDefaultFovSpansExact103DegreesHorizontallyAt16By9()
    {
        var eye = new Vector3(0f, 1.7f, 0f);
        var viewProjection = OpenGlTrainingSceneRenderer.CreateViewProjection(
            1920,
            1080,
            0d,
            0d,
            CameraFov.Horizontal16By9ToVerticalDegrees(CameraFov.ValorantHorizontalFovDegrees));

        // At 16:9 with 103° HFOV, a point at +51.5° yaw sits right on the right edge (NDC X = +1.0).
        var rightEdgeDir = OpenGlTrainingSceneRenderer.CreateCameraDirection(51.5d, 0d);
        var clip = Vector4.TransformRow(new Vector4(eye + rightEdgeDir * 10f, 1f), viewProjection);

        Assert.True(clip.W > 0f);
        Assert.InRange(clip.X / clip.W, 0.999f, 1.001f);
        Assert.InRange(clip.Y / clip.W, -0.001f, 0.001f);
    }

    [Fact]
    public void ViewProjection_WiderFovPullsOffCenterPointCloserToCenter()
    {
        var narrowProjection = OpenGlTrainingSceneRenderer.CreateViewProjection(
            1920,
            1080,
            0d,
            0d,
            CameraFov.Horizontal16By9ToVerticalDegrees(80d));
        var wideProjection = OpenGlTrainingSceneRenderer.CreateViewProjection(
            1920,
            1080,
            0d,
            0d,
            CameraFov.Horizontal16By9ToVerticalDegrees(110d));
        var offCenterPoint = new Vector4(2f, 1.7f, -10f, 1f);

        var narrowClip = Vector4.TransformRow(offCenterPoint, narrowProjection);
        var wideClip = Vector4.TransformRow(offCenterPoint, wideProjection);

        Assert.True(MathF.Abs(wideClip.X / wideClip.W) < MathF.Abs(narrowClip.X / narrowClip.W));
    }
}
