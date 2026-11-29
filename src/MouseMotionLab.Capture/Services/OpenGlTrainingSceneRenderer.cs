using System.Runtime.InteropServices;
using MouseMotionLab.Core.Domain;
using MouseMotionLab.Core.Training;
using OpenTK.Graphics.OpenGL4;
using OpenTK.Mathematics;

namespace MouseMotionLab.Capture.Services;

public readonly record struct HudOverlayState(
    Vector3 CrosshairRingColor,
    bool HasHitPulse,
    float HitPulseProgress,
    bool HitPulseWasHit,
    OffscreenIndicatorSnapshot OffscreenIndicator,
    IReadOnlyList<Vector3>? TrajectoryDirections = null,
    int TrajectoryVersion = -1);

public sealed class OpenGlTrainingSceneRenderer
{
    public const float TrajectoryWorldRadius = 10f;
    private const int FloatsPerVertex = 6;
    private const int FloatsPerTrajectoryVertex = 7; // x, y, z, r, g, b, a
    private const int FloatsPerOverlayVertex = 6; // x_px, y_px, r, g, b, a
    private const int InitialDynamicFloatCapacity = 32_768;
    private static readonly Vector3 CameraEye = new(0f, 1.7f, 0f);

    private int _program;
    private int _vertexArray;
    private int _vertexBuffer;
    private int _arenaTriangleVertexCount;
    private int _skyTargetTriangleVertexCount;
    private int _lineVertexCount;
    private int _viewProjectionLocation;

    private int _sphereProgram;
    private int _sphereVao;
    private int _sphereVbo;
    private int _sphereVertexCount;
    private int _sphereViewProjectionLocation;
    private int _sphereCenterLocation;
    private int _sphereRadiusLocation;
    private int _sphereColorLocation;
    private int _sphereHighlightLocation;
    private int _sphereAlphaLocation;
    private int _sphereCameraPosLocation;

    private int _dynamicLineVao;
    private int _dynamicLineVbo;
    private int _dynamicLineVboCapacityFloats;
    private readonly List<float> _dynamicLinesBuffer = new(2048);

    private int _trajectoryProgram;
    private int _trajectoryViewProjectionLocation;
    private int _trajectoryVao;
    private int _trajectoryVbo;
    private int _trajectoryVboCapacityFloats;
    private int _trajectoryVertexCount;
    private int _uploadedTrajectoryVersion = int.MinValue;
    private readonly List<float> _trajectoryBuffer = new(4096);

    private int _overlayProgram;
    private int _overlayVao;
    private int _overlayVbo;
    private int _overlayVboCapacityFloats;
    private int _overlayViewportLocation;
    private readonly List<float> _overlayTrianglesBuffer = new(2048);
    private readonly List<float> _overlayLinesBuffer = new(4096);

    private float _maxLineWidth = 1f;
    private bool _initialized;

    public void Render(double width, double height, double yawDegrees, double pitchDegrees) =>
        Render(
            width,
            height,
            yawDegrees,
            pitchDegrees,
            targets: null,
            bursts: null,
            showSkyTargets: true,
            hudOverlay: null);

    public void Render(
        double width,
        double height,
        double yawDegrees,
        double pitchDegrees,
        IReadOnlyList<SceneTargetSnapshot>? targets,
        IReadOnlyList<HitBurstSnapshot>? bursts,
        bool showSkyTargets,
        HudOverlayState? hudOverlay = null,
        double? verticalFovDegrees = null)
    {
        if (!_initialized)
        {
            Initialize();
        }

        var pixelWidth = Math.Max(1, (int)Math.Ceiling(width));
        var pixelHeight = Math.Max(1, (int)Math.Ceiling(height));
        GL.Viewport(0, 0, pixelWidth, pixelHeight);
        GL.ClearColor(0.023f, 0.043f, 0.071f, 1f);
        GL.Clear(ClearBufferMask.ColorBufferBit | ClearBufferMask.DepthBufferBit);

        var viewProjection = CreateViewProjection(
            pixelWidth,
            pixelHeight,
            yawDegrees,
            pitchDegrees,
            verticalFovDegrees);

        // 1. Static arena (floor, grid, pillars, cardinal walls, optional sky rings)
        GL.UseProgram(_program);
        // OpenTK stores Matrix4 in row-major order. The shader therefore uses a row vector and
        // UniformMatrix4 transposes the in-memory representation during the OpenGL upload.
        GL.UniformMatrix4(_viewProjectionLocation, true, ref viewProjection);
        GL.BindVertexArray(_vertexArray);
        GL.DrawArrays(PrimitiveType.Triangles, 0, _arenaTriangleVertexCount);
        if (showSkyTargets && _skyTargetTriangleVertexCount > 0)
        {
            GL.DrawArrays(PrimitiveType.Triangles, _arenaTriangleVertexCount, _skyTargetTriangleVertexCount);
        }

        GL.LineWidth(1.25f);
        GL.DrawArrays(
            PrimitiveType.Lines,
            _arenaTriangleVertexCount + _skyTargetTriangleVertexCount,
            _lineVertexCount);

        // 2. Dynamic depth tethers, floor shadow rings, and moving-target motion cues
        if (targets is { Count: > 0 })
        {
            RenderDynamicTargetGuides(targets);
        }

        // 3. Shaded 3D target spheres + hit/miss burst shells
        if ((targets is { Count: > 0 }) || (bursts is { Count: > 0 }))
        {
            RenderTargetsAndBursts(ref viewProjection, targets, bursts);
        }

        // 4. World-space 3D trajectory trail (anchored in 3D from flick start to end/crosshair)
        if (hudOverlay is { TrajectoryDirections: { Count: >= 2 } trajectoryDirections } trajectoryOverlay)
        {
            RenderWorldTrajectory(ref viewProjection, trajectoryDirections, trajectoryOverlay.TrajectoryVersion);
        }

        // 5. Native 2D OpenGL HUD pass (projected trajectory endpoints, crosshair, hit pulse, offscreen arrow)
        if (hudOverlay is { } overlay)
        {
            RenderHudOverlay(pixelWidth, pixelHeight, ref viewProjection, overlay);
        }

        GL.BindVertexArray(0);
    }

    public static Matrix4 CreateViewProjection(
        int pixelWidth,
        int pixelHeight,
        double yawDegrees,
        double pitchDegrees,
        double? verticalFovDegrees = null)
    {
        var vfov = verticalFovDegrees ?? CameraFov.DefaultVerticalFovDegrees;
        if (!double.IsFinite(vfov) || vfov <= 0d || vfov >= 180d)
        {
            throw new ArgumentOutOfRangeException(
                nameof(verticalFovDegrees),
                "Vertical field of view must be finite and strictly between 0 and 180 degrees.");
        }

        var direction = CreateCameraDirection(yawDegrees, pitchDegrees);
        var eye = CameraEye;
        var view = Matrix4.LookAt(eye, eye + direction, Vector3.UnitY);
        var projection = Matrix4.CreatePerspectiveFieldOfView(
            MathHelper.DegreesToRadians((float)vfov),
            Math.Max(1, pixelWidth) / (float)Math.Max(1, pixelHeight),
            0.03f,
            240f);
        return view * projection;
    }

    public static Vector3 CreateCameraDirection(double yawDegrees, double pitchDegrees)
    {
        var yaw = MathHelper.DegreesToRadians((float)yawDegrees);
        var pitch = MathHelper.DegreesToRadians((float)pitchDegrees);
        return new Vector3(
            MathF.Cos(pitch) * MathF.Sin(yaw),
            MathF.Sin(pitch),
            -MathF.Cos(pitch) * MathF.Cos(yaw));
    }

    /// <summary>
    /// Converts a start camera orientation and a sequence of raw mouse deltas into
    /// unit 3D look directions anchored in world space, from flick start to flick end.
    /// </summary>
    public static List<Vector3> BuildTrajectoryDirections(
        double startYawDegrees,
        double startPitchDegrees,
        IEnumerable<(int Dx, int Dy)> deltas,
        double degreesPerCount)
    {
        ArgumentNullException.ThrowIfNull(deltas);
        if (!double.IsFinite(degreesPerCount) || degreesPerCount <= 0d)
        {
            throw new ArgumentOutOfRangeException(
                nameof(degreesPerCount),
                "Mouse sensitivity must be finite and positive.");
        }

        var directions = new List<Vector3>();
        var yaw = startYawDegrees;
        var pitch = startPitchDegrees;
        var startDirection = CreateCameraDirection(yaw, pitch);
        directions.Add(startDirection);
        var lastDirection = startDirection;

        foreach (var (dx, dy) in deltas)
        {
            if (dx == 0 && dy == 0)
            {
                continue;
            }

            (yaw, pitch) = FirstPersonLookController.StepOrientation(yaw, pitch, dx, dy, degreesPerCount);
            var nextDirection = CreateCameraDirection(yaw, pitch);
            if ((nextDirection - lastDirection).LengthSquared > 1e-12f)
            {
                directions.Add(nextDirection);
                lastDirection = nextDirection;
            }
        }

        return directions;
    }

    public static bool TryProjectWorldPoint(
        Vector3 worldPosition,
        in Matrix4 viewProjection,
        int pixelWidth,
        int pixelHeight,
        out Vector2 pixelPosition,
        float marginPixels = 24f)
    {
        var clip = Vector4.TransformRow(new Vector4(worldPosition, 1f), viewProjection);
        if (clip.W <= 1e-4f || clip.Z < -clip.W || clip.Z > clip.W)
        {
            pixelPosition = default;
            return false;
        }

        var invW = 1f / clip.W;
        var ndcX = clip.X * invW;
        var ndcY = clip.Y * invW;
        var px = (ndcX + 1f) * 0.5f * pixelWidth;
        var py = (1f - ndcY) * 0.5f * pixelHeight;
        if (px < -marginPixels || px > pixelWidth + marginPixels ||
            py < -marginPixels || py > pixelHeight + marginPixels)
        {
            pixelPosition = default;
            return false;
        }

        pixelPosition = new Vector2(px, py);
        return true;
    }

    private void RenderDynamicTargetGuides(IReadOnlyList<SceneTargetSnapshot> targets)
    {
        _dynamicLinesBuffer.Clear();
        const int floorRingSegments = 20;

        for (var t = 0; t < targets.Count; t++)
        {
            var target = targets[t];
            var pos = new Vector3(target.Position.X, target.Position.Y, target.Position.Z);
            var baseColor = new Vector3(target.ColorRgb.X, target.ColorRgb.Y, target.ColorRgb.Z);
            var guideColor = baseColor * (target.IsPrimary ? 0.55f : 0.30f);

            var top = new Vector3(pos.X, MathF.Max(0.05f, pos.Y - target.WorldRadius), pos.Z);
            var floor = new Vector3(pos.X, 0.025f, pos.Z);
            AddLine(_dynamicLinesBuffer, top, floor, guideColor);

            var ringRadius = MathF.Max(0.22f, target.WorldRadius * 0.92f);
            for (var segment = 0; segment < floorRingSegments; segment++)
            {
                var a0 = segment * MathF.Tau / floorRingSegments;
                var a1 = (segment + 1) * MathF.Tau / floorRingSegments;
                var p0 = new Vector3(pos.X + MathF.Cos(a0) * ringRadius, 0.028f, pos.Z + MathF.Sin(a0) * ringRadius);
                var p1 = new Vector3(pos.X + MathF.Cos(a1) * ringRadius, 0.028f, pos.Z + MathF.Sin(a1) * ringRadius);
                AddLine(_dynamicLinesBuffer, p0, p1, guideColor);
            }

            if (target.IsMoving && target.Velocity.LengthSquared() > 0.04f)
            {
                var vel = new Vector3(target.Velocity.X, target.Velocity.Y, target.Velocity.Z);
                var tip = pos + vel * 0.14f;
                AddLine(_dynamicLinesBuffer, pos, tip, new Vector3(1.0f, 0.88f, 0.52f));
            }
        }

        if (_dynamicLinesBuffer.Count == 0)
        {
            return;
        }

        var lineVertexCount = _dynamicLinesBuffer.Count / FloatsPerVertex;
        var span = CollectionsMarshal.AsSpan(_dynamicLinesBuffer);
        GL.BindVertexArray(_dynamicLineVao);
        GL.BindBuffer(BufferTarget.ArrayBuffer, _dynamicLineVbo);
        UploadDynamicBuffer(ref _dynamicLineVboCapacityFloats, span);
        GL.LineWidth(1.5f);
        GL.DrawArrays(PrimitiveType.Lines, 0, lineVertexCount);
    }

    private void RenderTargetsAndBursts(
        ref Matrix4 viewProjection,
        IReadOnlyList<SceneTargetSnapshot>? targets,
        IReadOnlyList<HitBurstSnapshot>? bursts)
    {
        GL.UseProgram(_sphereProgram);
        GL.UniformMatrix4(_sphereViewProjectionLocation, true, ref viewProjection);
        GL.Uniform3(_sphereCameraPosLocation, CameraEye);
        GL.BindVertexArray(_sphereVao);

        if (targets is { Count: > 0 })
        {
            for (var index = 0; index < targets.Count; index++)
            {
                var target = targets[index];
                var center = new Vector3(target.Position.X, target.Position.Y, target.Position.Z);
                var color = new Vector3(target.ColorRgb.X, target.ColorRgb.Y, target.ColorRgb.Z);
                var highlight = target.IsHovered ? 1.0f : (target.IsPrimary ? 0.35f : 0.0f);
                GL.Uniform3(_sphereCenterLocation, center);
                GL.Uniform1(_sphereRadiusLocation, target.WorldRadius);
                GL.Uniform3(_sphereColorLocation, color);
                GL.Uniform1(_sphereHighlightLocation, highlight);
                GL.Uniform1(_sphereAlphaLocation, 1.0f);
                GL.DrawArrays(PrimitiveType.Triangles, 0, _sphereVertexCount);
            }
        }

        if (bursts is { Count: > 0 })
        {
            GL.Enable(EnableCap.Blend);
            GL.BlendFunc(BlendingFactor.SrcAlpha, BlendingFactor.OneMinusSrcAlpha);
            GL.DepthMask(false);
            for (var index = 0; index < bursts.Count; index++)
            {
                var burst = bursts[index];
                var center = new Vector3(burst.Position.X, burst.Position.Y, burst.Position.Z);
                var radius = burst.InitialRadius * (1.0f + burst.Progress * (burst.WasHit ? 1.65f : 0.9f));
                var alpha = (1.0f - burst.Progress) * (burst.WasHit ? 0.65f : 0.50f);
                var color = burst.WasHit
                    ? new Vector3(0.31f, 0.95f, 0.72f)
                    : new Vector3(1.0f, 0.35f, 0.42f);
                GL.Uniform3(_sphereCenterLocation, center);
                GL.Uniform1(_sphereRadiusLocation, radius);
                GL.Uniform3(_sphereColorLocation, color);
                GL.Uniform1(_sphereHighlightLocation, 0.85f);
                GL.Uniform1(_sphereAlphaLocation, alpha);
                GL.DrawArrays(PrimitiveType.Triangles, 0, _sphereVertexCount);
            }

            GL.DepthMask(true);
            GL.Disable(EnableCap.Blend);
        }
    }

    private void RenderWorldTrajectory(
        ref Matrix4 viewProjection,
        IReadOnlyList<Vector3> directions,
        int version)
    {
        if (directions.Count < 2)
        {
            return;
        }

        if (version < 0 || version != _uploadedTrajectoryVersion)
        {
            BuildWorldTrajectoryVertices(directions);
            _trajectoryVertexCount = _trajectoryBuffer.Count / FloatsPerTrajectoryVertex;
            if (_trajectoryVertexCount >= 2)
            {
                var span = CollectionsMarshal.AsSpan(_trajectoryBuffer);
                GL.BindVertexArray(_trajectoryVao);
                GL.BindBuffer(BufferTarget.ArrayBuffer, _trajectoryVbo);
                UploadDynamicBuffer(ref _trajectoryVboCapacityFloats, span);
            }

            _uploadedTrajectoryVersion = version;
        }

        if (_trajectoryVertexCount < 2)
        {
            return;
        }

        GL.Disable(EnableCap.DepthTest);
        GL.Enable(EnableCap.Blend);
        GL.BlendFunc(BlendingFactor.SrcAlpha, BlendingFactor.OneMinusSrcAlpha);

        GL.UseProgram(_trajectoryProgram);
        GL.UniformMatrix4(_trajectoryViewProjectionLocation, true, ref viewProjection);
        GL.BindVertexArray(_trajectoryVao);
        GL.LineWidth(Math.Min(2.5f, _maxLineWidth));
        GL.DrawArrays(PrimitiveType.LineStrip, 0, _trajectoryVertexCount);

        GL.Disable(EnableCap.Blend);
        GL.Enable(EnableCap.DepthTest);
    }

    private void BuildWorldTrajectoryVertices(IReadOnlyList<Vector3> directions)
    {
        _trajectoryBuffer.Clear();
        var count = directions.Count;
        if (count < 2)
        {
            return;
        }

        var startColor = new Vector4(0.75f, 0.91f, 1.0f, 0.58f);
        var endColor = new Vector4(0.31f, 0.90f, 0.72f, 0.96f);
        var denom = (float)(count - 1);

        var prevDir = Vector3.Normalize(directions[0]);
        AddTrajectoryVertex(_trajectoryBuffer, CameraEye + prevDir * TrajectoryWorldRadius, startColor);

        for (var i = 1; i < count; i++)
        {
            var nextDir = Vector3.Normalize(directions[i]);
            var tPrev = (i - 1) / denom;
            var tNext = i / denom;

            // Subdivide large single angular jumps (> 30°) along the great circle so the
            // 3D chord stays well outside the near plane even for extreme synthetic steps.
            var dot = Math.Clamp(Vector3.Dot(prevDir, nextDir), -1f, 1f);
            if (dot < 0.866f)
            {
                var angle = MathF.Acos(dot);
                var steps = Math.Max(2, (int)MathF.Ceiling(angle / (MathF.PI / 6f)));
                var sinAngle = MathF.Sin(angle);
                for (var s = 1; s < steps; s++)
                {
                    var f = s / (float)steps;
                    Vector3 interpDir;
                    if (sinAngle > 1e-4f)
                    {
                        var w0 = MathF.Sin((1f - f) * angle) / sinAngle;
                        var w1 = MathF.Sin(f * angle) / sinAngle;
                        interpDir = Vector3.Normalize(prevDir * w0 + nextDir * w1);
                    }
                    else
                    {
                        var ortho = MathF.Abs(prevDir.Y) < 0.9f
                            ? Vector3.Normalize(Vector3.Cross(prevDir, Vector3.UnitY))
                            : Vector3.Normalize(Vector3.Cross(prevDir, Vector3.UnitX));
                        interpDir = Vector3.Normalize(
                            prevDir * MathF.Cos(f * MathF.PI) + ortho * MathF.Sin(f * MathF.PI));
                    }

                    var tInterp = tPrev + (tNext - tPrev) * f;
                    var colorInterp = Vector4.Lerp(startColor, endColor, tInterp);
                    AddTrajectoryVertex(_trajectoryBuffer, CameraEye + interpDir * TrajectoryWorldRadius, colorInterp);
                }
            }

            var color = Vector4.Lerp(startColor, endColor, tNext);
            AddTrajectoryVertex(_trajectoryBuffer, CameraEye + nextDir * TrajectoryWorldRadius, color);
            prevDir = nextDir;
        }
    }

    private void RenderHudOverlay(int width, int height, ref Matrix4 viewProjection, HudOverlayState overlay)
    {
        _overlayTrianglesBuffer.Clear();
        _overlayLinesBuffer.Clear();

        var cx = width * 0.5f;
        var cy = height * 0.5f;

        // 1. Projected 3D trajectory endpoint markers (start in 3D space, end on crosshair)
        if (overlay.TrajectoryDirections is { Count: >= 2 } trajectoryDirections)
        {
            BuildTrajectoryEndpointsOverlay(width, height, ref viewProjection, trajectoryDirections);
        }

        // 2. Center crosshair (crisp pixel-aligned quads + ring + dot)
        var white = new Vector4(0.92f, 0.96f, 1.0f, 0.95f);
        var ringColor = new Vector4(
            overlay.CrosshairRingColor.X,
            overlay.CrosshairRingColor.Y,
            overlay.CrosshairRingColor.Z,
            0.95f);
        var centerDotColor = new Vector4(0.31f, 0.84f, 0.70f, 1.0f);

        AddOverlayQuad(_overlayTrianglesBuffer, cx - 1f, cy - 22f, 2f, 10f, white);
        AddOverlayQuad(_overlayTrianglesBuffer, cx - 1f, cy + 12f, 2f, 10f, white);
        AddOverlayQuad(_overlayTrianglesBuffer, cx - 22f, cy - 1f, 10f, 2f, white);
        AddOverlayQuad(_overlayTrianglesBuffer, cx + 12f, cy - 1f, 10f, 2f, white);
        AddOverlayCircleOutline(_overlayLinesBuffer, cx, cy, 6.5f, 24, ringColor);
        AddOverlayDisc(_overlayTrianglesBuffer, cx, cy, 2.0f, 12, centerDotColor);

        // 3. Smooth expanding hit/miss pulse ring around crosshair
        if (overlay.HasHitPulse)
        {
            var progress = Math.Clamp(overlay.HitPulseProgress, 0f, 1f);
            var alpha = 1f - progress;
            var radius = 9f + progress * 17f;
            var pulseColor = overlay.HitPulseWasHit
                ? new Vector4(0.31f, 0.92f, 0.70f, alpha)
                : new Vector4(1.0f, 0.42f, 0.48f, alpha);
            AddOverlayCircleOutline(_overlayLinesBuffer, cx, cy, radius, 28, pulseColor);
            AddOverlayCircleOutline(_overlayLinesBuffer, cx, cy, radius + 1.2f, 28, pulseColor * new Vector4(1f, 1f, 1f, 0.6f));
        }

        // 4. 360-degree off-screen target directional chevron
        if (overlay.OffscreenIndicator.Visible)
        {
            var dx = (float)overlay.OffscreenIndicator.DirectionX;
            var dy = (float)overlay.OffscreenIndicator.DirectionY;
            var len = MathF.Sqrt(dx * dx + dy * dy);
            if (len > 1e-4f)
            {
                dx /= len;
                dy /= len;
            }
            else
            {
                dx = 1f;
                dy = 0f;
            }

            var radiusX = MathF.Max(48f, width * 0.42f);
            var radiusY = MathF.Max(48f, height * 0.40f);
            var tipX = Math.Clamp(cx + dx * radiusX, 26f, width - 26f);
            var tipY = Math.Clamp(cy + dy * radiusY, 26f, height - 26f);
            var perpX = -dy;
            var perpY = dx;
            var arrowColor = new Vector4(1.0f, 0.42f, 0.48f, 0.94f);
            var arrowInner = new Vector4(1.0f, 0.88f, 0.56f, 0.95f);

            var tip = new Vector2(tipX, tipY);
            var backLeft = new Vector2(tipX - dx * 22f + perpX * 13f, tipY - dy * 22f + perpY * 13f);
            var backRight = new Vector2(tipX - dx * 22f - perpX * 13f, tipY - dy * 22f - perpY * 13f);
            var notch = new Vector2(tipX - dx * 15f, tipY - dy * 15f);
            AddOverlayTriangle(_overlayTrianglesBuffer, tip, backLeft, notch, arrowColor);
            AddOverlayTriangle(_overlayTrianglesBuffer, tip, notch, backRight, arrowColor);
            AddOverlayDisc(_overlayTrianglesBuffer, tipX - dx * 9f, tipY - dy * 9f, 2.5f, 10, arrowInner);
        }

        var triVertexCount = _overlayTrianglesBuffer.Count / FloatsPerOverlayVertex;
        var lineVertexCount = _overlayLinesBuffer.Count / FloatsPerOverlayVertex;
        if (triVertexCount == 0 && lineVertexCount == 0)
        {
            return;
        }

        // Pack triangles followed by lines into one single upload!
        var lineOffsetVertices = triVertexCount;
        if (_overlayLinesBuffer.Count > 0)
        {
            _overlayTrianglesBuffer.AddRange(_overlayLinesBuffer);
        }

        var span = CollectionsMarshal.AsSpan(_overlayTrianglesBuffer);
        GL.Disable(EnableCap.DepthTest);
        GL.Enable(EnableCap.Blend);
        GL.BlendFunc(BlendingFactor.SrcAlpha, BlendingFactor.OneMinusSrcAlpha);

        GL.UseProgram(_overlayProgram);
        GL.Uniform2(_overlayViewportLocation, (float)width, (float)height);
        GL.BindVertexArray(_overlayVao);
        GL.BindBuffer(BufferTarget.ArrayBuffer, _overlayVbo);
        UploadDynamicBuffer(ref _overlayVboCapacityFloats, span);

        if (triVertexCount > 0)
        {
            GL.DrawArrays(PrimitiveType.Triangles, 0, triVertexCount);
        }

        if (lineVertexCount > 0)
        {
            GL.LineWidth(2.0f);
            GL.DrawArrays(PrimitiveType.Lines, lineOffsetVertices, lineVertexCount);
        }

        GL.Disable(EnableCap.Blend);
        GL.Enable(EnableCap.DepthTest);
    }

    private void BuildTrajectoryEndpointsOverlay(
        int width,
        int height,
        ref Matrix4 viewProjection,
        IReadOnlyList<Vector3> directions)
    {
        var startWorld = CameraEye + directions[0] * TrajectoryWorldRadius;
        if (TryProjectWorldPoint(startWorld, in viewProjection, width, height, out var startPx))
        {
            AddOverlayDisc(
                _overlayTrianglesBuffer,
                startPx.X,
                startPx.Y,
                3.8f,
                14,
                new Vector4(0.92f, 0.96f, 1.0f, 0.95f));
            AddOverlayCircleOutline(
                _overlayLinesBuffer,
                startPx.X,
                startPx.Y,
                6.8f,
                20,
                new Vector4(0.75f, 0.91f, 1.0f, 0.65f));
        }

        var endWorld = CameraEye + directions[^1] * TrajectoryWorldRadius;
        if (TryProjectWorldPoint(endWorld, in viewProjection, width, height, out var endPx))
        {
            AddOverlayCircleOutline(
                _overlayLinesBuffer,
                endPx.X,
                endPx.Y,
                9.0f,
                24,
                new Vector4(1.0f, 0.81f, 0.45f, 0.92f));
        }
    }

    private static void UploadDynamicBuffer(ref int capacityFloats, ReadOnlySpan<float> data)
    {
        if (data.Length > capacityFloats)
        {
            capacityFloats = Math.Max(data.Length, capacityFloats * 2);
            GL.BufferData(
                BufferTarget.ArrayBuffer,
                capacityFloats * sizeof(float),
                nint.Zero,
                BufferUsageHint.DynamicDraw);
        }

        GL.BufferSubData(
            BufferTarget.ArrayBuffer,
            nint.Zero,
            data.Length * sizeof(float),
            ref MemoryMarshal.GetReference(data));
    }

    private void Initialize()
    {
        _program = CreateProgram(VertexShaderSource, FragmentShaderSource);
        _viewProjectionLocation = GL.GetUniformLocation(_program, "uViewProjection");
        if (_viewProjectionLocation < 0)
        {
            throw new InvalidOperationException("OpenGL camera uniform was optimized away.");
        }

        var arenaTriangles = new List<float>();
        var skyTriangles = new List<float>();
        var lines = new List<float>();

        AddBox(arenaTriangles, new Vector3(0f, -0.12f, 0f), 180f, 0.2f, 180f, Color(20, 29, 41));
        for (var offset = -80; offset <= 80; offset += 5)
        {
            var color = offset % 20 == 0 ? Color(46, 106, 117) : Color(36, 66, 82);
            AddLine(lines, new Vector3(offset, 0.006f, -80f), new Vector3(offset, 0.006f, 80f), color);
            AddLine(lines, new Vector3(-80f, 0.006f, offset), new Vector3(80f, 0.006f, offset), color);
        }

        for (var index = 0; index < 24; index++)
        {
            var angle = index * MathF.PI * 2f / 24f;
            var radius = index % 2 == 0 ? 30f : 46f;
            var pillarHeight = 2.5f + index % 5 * 1.35f;
            var center = new Vector3(
                MathF.Sin(angle) * radius,
                pillarHeight / 2f,
                -MathF.Cos(angle) * radius);
            var color = index % 6 == 0 ? Color(78, 214, 178) : Color(42, 57, 76);
            AddBox(arenaTriangles, center, 1.5f, pillarHeight, 1.5f, color);
        }

        AddBox(arenaTriangles, new Vector3(0f, 4f, -62f), 10f, 8f, 1.2f, Color(78, 214, 178));
        AddBox(arenaTriangles, new Vector3(62f, 3f, 0f), 1.2f, 6f, 12f, Color(255, 165, 94));
        AddBox(arenaTriangles, new Vector3(0f, 5f, 62f), 14f, 10f, 1.2f, Color(72, 92, 142));
        AddBox(arenaTriangles, new Vector3(-62f, 2.5f, 0f), 1.2f, 5f, 8f, Color(133, 76, 130));
        AddSkyTargets(skyTriangles);

        _arenaTriangleVertexCount = arenaTriangles.Count / FloatsPerVertex;
        _skyTargetTriangleVertexCount = skyTriangles.Count / FloatsPerVertex;
        _lineVertexCount = lines.Count / FloatsPerVertex;

        var combined = new List<float>(arenaTriangles.Count + skyTriangles.Count + lines.Count);
        combined.AddRange(arenaTriangles);
        combined.AddRange(skyTriangles);
        combined.AddRange(lines);
        var vertices = combined.ToArray();

        _vertexArray = GL.GenVertexArray();
        _vertexBuffer = GL.GenBuffer();
        GL.BindVertexArray(_vertexArray);
        GL.BindBuffer(BufferTarget.ArrayBuffer, _vertexBuffer);
        GL.BufferData(
            BufferTarget.ArrayBuffer,
            vertices.Length * sizeof(float),
            vertices,
            BufferUsageHint.StaticDraw);
        ConfigurePositionColorAttributes();
        GL.BindVertexArray(0);

        // Pre-allocated dynamic line VAO/VBO (zero reallocation per frame!)
        _dynamicLineVboCapacityFloats = InitialDynamicFloatCapacity;
        _dynamicLineVao = GL.GenVertexArray();
        _dynamicLineVbo = GL.GenBuffer();
        GL.BindVertexArray(_dynamicLineVao);
        GL.BindBuffer(BufferTarget.ArrayBuffer, _dynamicLineVbo);
        GL.BufferData(
            BufferTarget.ArrayBuffer,
            _dynamicLineVboCapacityFloats * sizeof(float),
            nint.Zero,
            BufferUsageHint.DynamicDraw);
        ConfigurePositionColorAttributes();
        GL.BindVertexArray(0);

        InitializeSphereRenderer();
        InitializeTrajectoryRenderer();
        InitializeOverlayRenderer();

        var lineWidthRange = new float[2];
        GL.GetFloat(GetPName.AliasedLineWidthRange, lineWidthRange);
        _maxLineWidth = Math.Max(1f, lineWidthRange[1]);

        GL.Enable(EnableCap.DepthTest);
        GL.DepthFunc(DepthFunction.Lequal);
        GL.Enable(EnableCap.Multisample);
        _initialized = true;
    }

    private void InitializeTrajectoryRenderer()
    {
        _trajectoryProgram = CreateProgram(TrajectoryVertexShaderSource, TrajectoryFragmentShaderSource);
        _trajectoryViewProjectionLocation = GL.GetUniformLocation(_trajectoryProgram, "uViewProjection");
        _trajectoryVboCapacityFloats = InitialDynamicFloatCapacity;
        _trajectoryVao = GL.GenVertexArray();
        _trajectoryVbo = GL.GenBuffer();
        GL.BindVertexArray(_trajectoryVao);
        GL.BindBuffer(BufferTarget.ArrayBuffer, _trajectoryVbo);
        GL.BufferData(
            BufferTarget.ArrayBuffer,
            _trajectoryVboCapacityFloats * sizeof(float),
            nint.Zero,
            BufferUsageHint.DynamicDraw);
        GL.EnableVertexAttribArray(0);
        GL.VertexAttribPointer(0, 3, VertexAttribPointerType.Float, false, FloatsPerTrajectoryVertex * sizeof(float), 0);
        GL.EnableVertexAttribArray(1);
        GL.VertexAttribPointer(1, 4, VertexAttribPointerType.Float, false, FloatsPerTrajectoryVertex * sizeof(float), 3 * sizeof(float));
        GL.BindVertexArray(0);
    }

    private void InitializeSphereRenderer()
    {
        _sphereProgram = CreateProgram(SphereVertexShaderSource, SphereFragmentShaderSource);
        _sphereViewProjectionLocation = GL.GetUniformLocation(_sphereProgram, "uViewProjection");
        _sphereCenterLocation = GL.GetUniformLocation(_sphereProgram, "uCenter");
        _sphereRadiusLocation = GL.GetUniformLocation(_sphereProgram, "uRadius");
        _sphereColorLocation = GL.GetUniformLocation(_sphereProgram, "uColor");
        _sphereHighlightLocation = GL.GetUniformLocation(_sphereProgram, "uHighlight");
        _sphereAlphaLocation = GL.GetUniformLocation(_sphereProgram, "uAlpha");
        _sphereCameraPosLocation = GL.GetUniformLocation(_sphereProgram, "uCameraPos");

        var sphereVertices = BuildUnitSphereVertices(stacks: 16, slices: 24);
        _sphereVertexCount = sphereVertices.Length / FloatsPerVertex;

        _sphereVao = GL.GenVertexArray();
        _sphereVbo = GL.GenBuffer();
        GL.BindVertexArray(_sphereVao);
        GL.BindBuffer(BufferTarget.ArrayBuffer, _sphereVbo);
        GL.BufferData(
            BufferTarget.ArrayBuffer,
            sphereVertices.Length * sizeof(float),
            sphereVertices,
            BufferUsageHint.StaticDraw);
        GL.EnableVertexAttribArray(0);
        GL.VertexAttribPointer(0, 3, VertexAttribPointerType.Float, false, FloatsPerVertex * sizeof(float), 0);
        GL.EnableVertexAttribArray(1);
        GL.VertexAttribPointer(1, 3, VertexAttribPointerType.Float, false, FloatsPerVertex * sizeof(float), 3 * sizeof(float));
        GL.BindVertexArray(0);
    }

    private void InitializeOverlayRenderer()
    {
        _overlayProgram = CreateProgram(OverlayVertexShaderSource, OverlayFragmentShaderSource);
        _overlayViewportLocation = GL.GetUniformLocation(_overlayProgram, "uViewport");
        _overlayVboCapacityFloats = InitialDynamicFloatCapacity;
        _overlayVao = GL.GenVertexArray();
        _overlayVbo = GL.GenBuffer();
        GL.BindVertexArray(_overlayVao);
        GL.BindBuffer(BufferTarget.ArrayBuffer, _overlayVbo);
        GL.BufferData(
            BufferTarget.ArrayBuffer,
            _overlayVboCapacityFloats * sizeof(float),
            nint.Zero,
            BufferUsageHint.DynamicDraw);
        GL.EnableVertexAttribArray(0);
        GL.VertexAttribPointer(0, 2, VertexAttribPointerType.Float, false, FloatsPerOverlayVertex * sizeof(float), 0);
        GL.EnableVertexAttribArray(1);
        GL.VertexAttribPointer(1, 4, VertexAttribPointerType.Float, false, FloatsPerOverlayVertex * sizeof(float), 2 * sizeof(float));
        GL.BindVertexArray(0);
    }

    private static void ConfigurePositionColorAttributes()
    {
        GL.EnableVertexAttribArray(0);
        GL.VertexAttribPointer(
            0,
            3,
            VertexAttribPointerType.Float,
            normalized: false,
            FloatsPerVertex * sizeof(float),
            0);
        GL.EnableVertexAttribArray(1);
        GL.VertexAttribPointer(
            1,
            3,
            VertexAttribPointerType.Float,
            normalized: false,
            FloatsPerVertex * sizeof(float),
            3 * sizeof(float));
    }

    private static float[] BuildUnitSphereVertices(int stacks, int slices)
    {
        var vertices = new List<float>(stacks * slices * 6 * FloatsPerVertex);
        for (var stack = 0; stack < stacks; stack++)
        {
            var phi0 = -MathF.PI / 2f + stack * MathF.PI / stacks;
            var phi1 = -MathF.PI / 2f + (stack + 1) * MathF.PI / stacks;
            for (var slice = 0; slice < slices; slice++)
            {
                var theta0 = slice * MathF.Tau / slices;
                var theta1 = (slice + 1) * MathF.Tau / slices;

                var p00 = SpherePoint(phi0, theta0);
                var p10 = SpherePoint(phi1, theta0);
                var p11 = SpherePoint(phi1, theta1);
                var p01 = SpherePoint(phi0, theta1);

                AddVertex(vertices, p00, p00);
                AddVertex(vertices, p10, p10);
                AddVertex(vertices, p11, p11);

                AddVertex(vertices, p00, p00);
                AddVertex(vertices, p11, p11);
                AddVertex(vertices, p01, p01);
            }
        }

        return vertices.ToArray();
    }

    private static Vector3 SpherePoint(float phi, float theta) => new(
        MathF.Cos(phi) * MathF.Cos(theta),
        MathF.Sin(phi),
        MathF.Cos(phi) * MathF.Sin(theta));

    private static void AddSkyTargets(List<float> vertices)
    {
        for (var tier = 0; tier < 4; tier++)
        {
            var targetCount = 16 - tier * 4;
            var elevation = 18d + tier * 20d;
            var distance = 36f + tier * 3f;
            var radius = distance * MathF.Tan(MathHelper.DegreesToRadians(2.3f));
            var ringColor = tier % 2 == 0 ? Color(78, 214, 178) : Color(255, 206, 115);
            for (var index = 0; index < targetCount; index++)
            {
                var yaw = index * 360d / targetCount + (tier % 2 == 0 ? 0d : 180d / targetCount);
                var direction = CreateCameraDirection(yaw, elevation);
                var center = CameraEye + direction * distance;
                var normal = -direction;
                var right = Vector3.Normalize(Vector3.Cross(Vector3.UnitY, normal));
                var up = Vector3.Normalize(Vector3.Cross(normal, right));

                AddTargetRing(vertices, center, right, up, radius, radius * 0.75f, ringColor);
                AddTargetRing(vertices, center, right, up, radius * 0.75f, radius * 0.42f, Color(20, 29, 41));
                AddTargetRing(vertices, center, right, up, radius * 0.42f, radius * 0.18f, ringColor);
                AddTargetRing(vertices, center, right, up, radius * 0.18f, 0f, Color(236, 244, 255));
            }
        }
    }

    private static void AddTargetRing(
        List<float> vertices,
        Vector3 center,
        Vector3 right,
        Vector3 up,
        float outerRadius,
        float innerRadius,
        Vector3 color)
    {
        const int segments = 40;
        for (var index = 0; index < segments; index++)
        {
            var angle = index * MathF.Tau / segments;
            var nextAngle = (index + 1) * MathF.Tau / segments;
            var from = right * MathF.Cos(angle) + up * MathF.Sin(angle);
            var to = right * MathF.Cos(nextAngle) + up * MathF.Sin(nextAngle);
            var outerFrom = center + from * outerRadius;
            var outerTo = center + to * outerRadius;
            var innerFrom = center + from * innerRadius;
            var innerTo = center + to * innerRadius;
            AddVertex(vertices, outerFrom, color);
            AddVertex(vertices, outerTo, color);
            AddVertex(vertices, innerFrom, color);
            if (innerRadius > 0f)
            {
                AddVertex(vertices, innerFrom, color);
                AddVertex(vertices, outerTo, color);
                AddVertex(vertices, innerTo, color);
            }
        }
    }

    private static void AddBox(
        List<float> vertices,
        Vector3 center,
        float width,
        float height,
        float depth,
        Vector3 color)
    {
        var x = width / 2f;
        var y = height / 2f;
        var z = depth / 2f;
        var corners = new[]
        {
            center + new Vector3(-x, -y, -z),
            center + new Vector3(x, -y, -z),
            center + new Vector3(x, y, -z),
            center + new Vector3(-x, y, -z),
            center + new Vector3(-x, -y, z),
            center + new Vector3(x, -y, z),
            center + new Vector3(x, y, z),
            center + new Vector3(-x, y, z)
        };
        ReadOnlySpan<int> indices =
        [
            0, 2, 1, 0, 3, 2,
            4, 5, 6, 4, 6, 7,
            0, 1, 5, 0, 5, 4,
            3, 7, 6, 3, 6, 2,
            1, 2, 6, 1, 6, 5,
            0, 4, 7, 0, 7, 3
        ];
        foreach (var index in indices)
        {
            AddVertex(vertices, corners[index], color);
        }
    }

    private static void AddLine(List<float> vertices, Vector3 from, Vector3 to, Vector3 color)
    {
        AddVertex(vertices, from, color);
        AddVertex(vertices, to, color);
    }

    private static void AddVertex(List<float> vertices, Vector3 position, Vector3 color)
    {
        vertices.Add(position.X);
        vertices.Add(position.Y);
        vertices.Add(position.Z);
        vertices.Add(color.X);
        vertices.Add(color.Y);
        vertices.Add(color.Z);
    }

    private static void AddTrajectoryVertex(List<float> buffer, Vector3 position, Vector4 color)
    {
        buffer.Add(position.X);
        buffer.Add(position.Y);
        buffer.Add(position.Z);
        buffer.Add(color.X);
        buffer.Add(color.Y);
        buffer.Add(color.Z);
        buffer.Add(color.W);
    }

    private static void AddOverlayVertex(List<float> buffer, float x, float y, Vector4 color)
    {
        buffer.Add(x);
        buffer.Add(y);
        buffer.Add(color.X);
        buffer.Add(color.Y);
        buffer.Add(color.Z);
        buffer.Add(color.W);
    }

    private static void AddOverlayTriangle(List<float> buffer, Vector2 a, Vector2 b, Vector2 c, Vector4 color)
    {
        AddOverlayVertex(buffer, a.X, a.Y, color);
        AddOverlayVertex(buffer, b.X, b.Y, color);
        AddOverlayVertex(buffer, c.X, c.Y, color);
    }

    private static void AddOverlayQuad(List<float> buffer, float x, float y, float w, float h, Vector4 color)
    {
        var a = new Vector2(x, y);
        var b = new Vector2(x + w, y);
        var c = new Vector2(x + w, y + h);
        var d = new Vector2(x, y + h);
        AddOverlayTriangle(buffer, a, b, c, color);
        AddOverlayTriangle(buffer, a, c, d, color);
    }

    private static void AddOverlayLine(List<float> buffer, float x0, float y0, float x1, float y1, Vector4 color)
    {
        AddOverlayVertex(buffer, x0, y0, color);
        AddOverlayVertex(buffer, x1, y1, color);
    }

    private static void AddOverlayCircleOutline(
        List<float> buffer,
        float cx,
        float cy,
        float radius,
        int segments,
        Vector4 color)
    {
        for (var i = 0; i < segments; i++)
        {
            var a0 = i * MathF.Tau / segments;
            var a1 = (i + 1) * MathF.Tau / segments;
            AddOverlayLine(
                buffer,
                cx + MathF.Cos(a0) * radius,
                cy + MathF.Sin(a0) * radius,
                cx + MathF.Cos(a1) * radius,
                cy + MathF.Sin(a1) * radius,
                color);
        }
    }

    private static void AddOverlayDisc(
        List<float> buffer,
        float cx,
        float cy,
        float radius,
        int segments,
        Vector4 color)
    {
        var center = new Vector2(cx, cy);
        for (var i = 0; i < segments; i++)
        {
            var a0 = i * MathF.Tau / segments;
            var a1 = (i + 1) * MathF.Tau / segments;
            AddOverlayTriangle(
                buffer,
                center,
                new Vector2(cx + MathF.Cos(a0) * radius, cy + MathF.Sin(a0) * radius),
                new Vector2(cx + MathF.Cos(a1) * radius, cy + MathF.Sin(a1) * radius),
                color);
        }
    }

    private static Vector3 Color(byte red, byte green, byte blue) =>
        new(red / 255f, green / 255f, blue / 255f);

    private static int CreateProgram(string vertexSource, string fragmentSource)
    {
        var vertex = CompileShader(ShaderType.VertexShader, vertexSource);
        var fragment = CompileShader(ShaderType.FragmentShader, fragmentSource);
        var program = GL.CreateProgram();
        GL.AttachShader(program, vertex);
        GL.AttachShader(program, fragment);
        GL.LinkProgram(program);
        GL.GetProgram(program, GetProgramParameterName.LinkStatus, out var linked);
        var log = GL.GetProgramInfoLog(program);
        GL.DetachShader(program, vertex);
        GL.DetachShader(program, fragment);
        GL.DeleteShader(vertex);
        GL.DeleteShader(fragment);
        if (linked == 0)
        {
            GL.DeleteProgram(program);
            throw new InvalidOperationException($"OpenGL program link failed: {log}");
        }

        return program;
    }

    private static int CompileShader(ShaderType type, string source)
    {
        var shader = GL.CreateShader(type);
        GL.ShaderSource(shader, source);
        GL.CompileShader(shader);
        GL.GetShader(shader, ShaderParameter.CompileStatus, out var compiled);
        if (compiled != 0)
        {
            return shader;
        }

        var log = GL.GetShaderInfoLog(shader);
        GL.DeleteShader(shader);
        throw new InvalidOperationException($"OpenGL {type} compilation failed: {log}");
    }

    private const string VertexShaderSource = """
        #version 410 core
        layout (location = 0) in vec3 aPosition;
        layout (location = 1) in vec3 aColor;
        uniform mat4 uViewProjection;
        out vec3 vColor;
        out float vDepth;
        void main()
        {
            vec4 clip = vec4(aPosition, 1.0) * uViewProjection;
            gl_Position = clip;
            vColor = aColor;
            vDepth = abs(clip.w);
        }
        """;

    private const string FragmentShaderSource = """
        #version 410 core
        in vec3 vColor;
        in float vDepth;
        out vec4 outputColor;
        void main()
        {
            vec3 fogColor = vec3(0.023, 0.043, 0.071);
            float fog = smoothstep(55.0, 150.0, vDepth);
            outputColor = vec4(mix(vColor, fogColor, fog), 1.0);
        }
        """;

    private const string SphereVertexShaderSource = """
        #version 410 core
        layout (location = 0) in vec3 aPosition;
        layout (location = 1) in vec3 aNormal;
        uniform mat4 uViewProjection;
        uniform vec3 uCenter;
        uniform float uRadius;
        out vec3 vNormal;
        out vec3 vWorldPos;
        out float vDepth;
        void main()
        {
            vec3 worldPos = uCenter + aPosition * uRadius;
            vec4 clip = vec4(worldPos, 1.0) * uViewProjection;
            gl_Position = clip;
            vNormal = normalize(aNormal);
            vWorldPos = worldPos;
            vDepth = abs(clip.w);
        }
        """;

    private const string SphereFragmentShaderSource = """
        #version 410 core
        in vec3 vNormal;
        in vec3 vWorldPos;
        in float vDepth;
        uniform vec3 uColor;
        uniform float uHighlight;
        uniform float uAlpha;
        uniform vec3 uCameraPos;
        out vec4 outputColor;
        void main()
        {
            vec3 n = normalize(vNormal);
            vec3 viewDir = normalize(uCameraPos - vWorldPos);
            vec3 lightDir = normalize(vec3(0.35, 0.85, 0.42));
            float diff = max(dot(n, lightDir), 0.0);
            float fresnel = pow(1.0 - max(dot(n, viewDir), 0.0), 2.4);
            vec3 lit = uColor * (0.42 + 0.62 * diff);
            vec3 rimColor = mix(uColor + vec3(0.35), vec3(1.0, 0.96, 0.82), uHighlight);
            vec3 shaded = lit + rimColor * (0.28 + 0.55 * uHighlight) * fresnel;
            shaded = mix(shaded, vec3(1.0, 0.97, 0.86), 0.25 * uHighlight);
            vec3 fogColor = vec3(0.023, 0.043, 0.071);
            float fog = smoothstep(70.0, 180.0, vDepth);
            outputColor = vec4(mix(shaded, fogColor, fog), uAlpha);
        }
        """;

    private const string TrajectoryVertexShaderSource = """
        #version 410 core
        layout (location = 0) in vec3 aPosition;
        layout (location = 1) in vec4 aColor;
        uniform mat4 uViewProjection;
        out vec4 vColor;
        void main()
        {
            gl_Position = vec4(aPosition, 1.0) * uViewProjection;
            vColor = aColor;
        }
        """;

    private const string TrajectoryFragmentShaderSource = """
        #version 410 core
        in vec4 vColor;
        out vec4 outputColor;
        void main()
        {
            outputColor = vColor;
        }
        """;

    private const string OverlayVertexShaderSource = """
        #version 410 core
        layout (location = 0) in vec2 aPositionPx;
        layout (location = 1) in vec4 aColor;
        uniform vec2 uViewport;
        out vec4 vColor;
        void main()
        {
            vec2 ndc = vec2(
                (aPositionPx.x / uViewport.x) * 2.0 - 1.0,
                1.0 - (aPositionPx.y / uViewport.y) * 2.0
            );
            gl_Position = vec4(ndc, 0.0, 1.0);
            vColor = aColor;
        }
        """;

    private const string OverlayFragmentShaderSource = """
        #version 410 core
        in vec4 vColor;
        out vec4 outputColor;
        void main()
        {
            outputColor = vColor;
        }
        """;
}
