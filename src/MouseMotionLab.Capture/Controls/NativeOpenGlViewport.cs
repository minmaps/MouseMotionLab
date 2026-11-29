using System.ComponentModel;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Windows;
using System.Windows.Interop;
using MouseMotionLab.Capture.Interop;
using OpenTK.Graphics.OpenGL4;

namespace MouseMotionLab.Capture.Controls;

/// <summary>
/// High-FPS native Win32 OpenGL 4.1 Core viewport hosted directly via HwndHost.
/// Bypasses WPF's D3DImage/DX9 interop and CompositionTarget.Rendering throttle by
/// presenting directly through a dedicated hardware WGL swapchain on its own thread.
/// </summary>
public sealed class NativeOpenGlViewport : HwndHost
{
    private readonly RawInputNative.WindowProcedure _windowProcedure;
    private readonly string _windowClassName;
    private readonly nint _moduleInstance;
    private readonly nint _arrowCursor;

    private nint _hwnd;
    private Thread? _renderThread;
    private volatile bool _running;
    private int _pixelWidth = 1;
    private int _pixelHeight = 1;
    private int _cursorHidden;
    private int _vsyncEnabled;
    private int _vsyncDirty = 1;
    private int _targetFps;
    private long _fpsBits;

    public NativeOpenGlViewport()
    {
        _windowProcedure = ViewportWndProc;
        _windowClassName = $"MouseMotionLab.OpenGL.{Guid.NewGuid():N}";
        _moduleInstance = RawInputNative.GetModuleHandle(null);
        _arrowCursor = WglNative.LoadCursor(nint.Zero, WglNative.IdcArrow);
    }

    /// <summary>Invoked on the dedicated OpenGL render thread for each frame.</summary>
    public Action<int, int, double>? RenderFrame { get; set; }

    /// <summary>Invoked on the WPF UI thread when the user clicks inside the native viewport.</summary>
    public event EventHandler? ViewportClicked;

    /// <summary>Invoked on the WPF UI thread if OpenGL context creation or rendering fails.</summary>
    public event EventHandler<Exception>? RenderError;

    public double CurrentFps => BitConverter.Int64BitsToDouble(Volatile.Read(ref _fpsBits));

    public bool IsCursorHidden
    {
        get => Volatile.Read(ref _cursorHidden) != 0;
        set
        {
            Volatile.Write(ref _cursorHidden, value ? 1 : 0);
            if (_hwnd != nint.Zero)
            {
                _ = WglNative.SetCursor(value ? nint.Zero : _arrowCursor);
            }
        }
    }

    public bool VSyncEnabled
    {
        get => Volatile.Read(ref _vsyncEnabled) != 0;
        set
        {
            Volatile.Write(ref _vsyncEnabled, value ? 1 : 0);
            Volatile.Write(ref _vsyncDirty, 1);
        }
    }

    /// <summary>0 = uncapped (max FPS); positive value = frame-rate cap in FPS.</summary>
    public int TargetFps
    {
        get => Volatile.Read(ref _targetFps);
        set => Volatile.Write(ref _targetFps, Math.Max(0, value));
    }

    protected override HandleRef BuildWindowCore(HandleRef hwndParent)
    {
        var windowClass = new RawInputNative.WindowClassEx
        {
            Size = (uint)Marshal.SizeOf<RawInputNative.WindowClassEx>(),
            Style = WglNative.CsOwnDc | WglNative.CsHRedraw | WglNative.CsVRedraw,
            WindowProcedure = Marshal.GetFunctionPointerForDelegate(_windowProcedure),
            Instance = _moduleInstance,
            Cursor = _arrowCursor,
            BackgroundBrush = nint.Zero,
            ClassName = _windowClassName
        };
        if (RawInputNative.RegisterClassEx(ref windowClass) == 0)
        {
            throw new Win32Exception(Marshal.GetLastWin32Error(), "RegisterClassEx(OpenGL) failed.");
        }

        var width = Math.Max(1, (int)Math.Ceiling(ActualWidth));
        var height = Math.Max(1, (int)Math.Ceiling(ActualHeight));
        _hwnd = RawInputNative.CreateWindowEx(
            0,
            _windowClassName,
            "MouseMotionLab OpenGL Viewport",
            WglNative.WsChild | WglNative.WsVisible | WglNative.WsClipSiblings | WglNative.WsClipChildren,
            0,
            0,
            width,
            height,
            hwndParent.Handle,
            nint.Zero,
            _moduleInstance,
            nint.Zero);
        if (_hwnd == nint.Zero)
        {
            _ = RawInputNative.UnregisterClass(_windowClassName, _moduleInstance);
            throw new Win32Exception(Marshal.GetLastWin32Error(), "CreateWindowEx(OpenGL) failed.");
        }

        UpdateClientDimensions();
        _running = true;
        _renderThread = new Thread(RenderThreadMain)
        {
            IsBackground = true,
            Priority = ThreadPriority.Normal,
            Name = "MouseMotionLab.OpenGL"
        };
        _renderThread.Start();

        return new HandleRef(this, _hwnd);
    }

    protected override void DestroyWindowCore(HandleRef hwnd)
    {
        _running = false;
        if (_renderThread is { IsAlive: true })
        {
            _ = _renderThread.Join(TimeSpan.FromSeconds(3));
        }

        _renderThread = null;
        if (hwnd.Handle != nint.Zero)
        {
            _ = RawInputNative.DestroyWindow(hwnd.Handle);
        }

        _hwnd = nint.Zero;
        _ = RawInputNative.UnregisterClass(_windowClassName, _moduleInstance);
    }

    protected override void OnWindowPositionChanged(Rect rcBoundingBox)
    {
        base.OnWindowPositionChanged(rcBoundingBox);
        UpdateClientDimensions();
    }

    private void UpdateClientDimensions()
    {
        if (_hwnd == nint.Zero || !WglNative.GetClientRect(_hwnd, out var rect))
        {
            return;
        }

        var width = Math.Max(1, rect.Right - rect.Left);
        var height = Math.Max(1, rect.Bottom - rect.Top);
        Volatile.Write(ref _pixelWidth, width);
        Volatile.Write(ref _pixelHeight, height);
    }

    private nint ViewportWndProc(nint window, uint message, nuint wParam, nint lParam)
    {
        switch (message)
        {
            case WglNative.WmEraseBkgnd:
                return new nint(1);

            case WglNative.WmSize:
                var width = Math.Max(1, (int)(lParam.ToInt64() & 0xFFFF));
                var height = Math.Max(1, (int)((lParam.ToInt64() >> 16) & 0xFFFF));
                Volatile.Write(ref _pixelWidth, width);
                Volatile.Write(ref _pixelHeight, height);
                return nint.Zero;

            case WglNative.WmSetCursor:
                if (Volatile.Read(ref _cursorHidden) != 0)
                {
                    _ = WglNative.SetCursor(nint.Zero);
                    return new nint(1);
                }

                break;

            case WglNative.WmLButtonDown:
                // Never steal Win32 keyboard focus from the parent WPF Window,
                // and skip WPF dispatch on clicks while mouse-look is already active.
                if (Volatile.Read(ref _cursorHidden) == 0 && ViewportClicked is { } clicked)
                {
                    _ = Dispatcher.BeginInvoke(() => clicked(this, EventArgs.Empty));
                }

                return nint.Zero;

            case WglNative.WmRButtonDown:
            case WglNative.WmMButtonDown:
                if (Volatile.Read(ref _cursorHidden) != 0)
                {
                    return nint.Zero;
                }

                break;
        }

        return RawInputNative.DefWindowProc(window, message, wParam, lParam);
    }

    private void RenderThreadMain()
    {
        nint hdc = nint.Zero;
        nint hglrc = nint.Zero;
        WglNative.WglSwapIntervalExtDelegate? swapInterval = null;

        try
        {
            hdc = WglNative.GetDC(_hwnd);
            if (hdc == nint.Zero)
            {
                throw new Win32Exception(Marshal.GetLastWin32Error(), "GetDC(OpenGL) failed.");
            }

            (hglrc, swapInterval) = CreateOpenGlCoreContext(hdc);
            GL.LoadBindings(new WglBindingsContext());

            var frameClock = Stopwatch.StartNew();
            var fpsClock = Stopwatch.StartNew();
            var lastTicks = frameClock.ElapsedTicks;
            var frameCounter = 0;
            var ticksPerSecond = (double)Stopwatch.Frequency;

            while (_running)
            {
                if (Interlocked.Exchange(ref _vsyncDirty, 0) != 0 && swapInterval is not null)
                {
                    _ = swapInterval(Volatile.Read(ref _vsyncEnabled) != 0 ? 1 : 0);
                }

                var nowTicks = frameClock.ElapsedTicks;
                var deltaSeconds = Math.Max(1e-6d, (nowTicks - lastTicks) / ticksPerSecond);
                lastTicks = nowTicks;

                var width = Volatile.Read(ref _pixelWidth);
                var height = Volatile.Read(ref _pixelHeight);
                if (width > 0 && height > 0)
                {
                    RenderFrame?.Invoke(width, height, deltaSeconds);
                    _ = WglNative.SwapBuffers(hdc);
                }

                frameCounter++;
                var fpsElapsed = fpsClock.Elapsed.TotalSeconds;
                if (fpsElapsed >= 0.25d)
                {
                    var fps = frameCounter / fpsElapsed;
                    Volatile.Write(ref _fpsBits, BitConverter.DoubleToInt64Bits(fps));
                    frameCounter = 0;
                    fpsClock.Restart();
                }

                var cap = Volatile.Read(ref _targetFps);
                if (cap > 0 && Volatile.Read(ref _vsyncEnabled) == 0)
                {
                    var targetTicks = (long)(ticksPerSecond / cap);
                    var remaining = targetTicks - (frameClock.ElapsedTicks - nowTicks);
                    if (remaining > 0)
                    {
                        var remainingMs = remaining * 1_000d / ticksPerSecond;
                        if (remainingMs > 2.0d)
                        {
                            Thread.Sleep((int)(remainingMs - 1.5d));
                        }

                        while (frameClock.ElapsedTicks - nowTicks < targetTicks && _running)
                        {
                            Thread.SpinWait(20);
                        }
                    }
                }
            }
        }
        catch (Exception exception)
        {
            if (_running)
            {
                _ = Dispatcher.BeginInvoke(() => RenderError?.Invoke(this, exception));
            }
        }
        finally
        {
            if (hglrc != nint.Zero)
            {
                _ = WglNative.wglMakeCurrent(nint.Zero, nint.Zero);
                _ = WglNative.wglDeleteContext(hglrc);
            }

            if (hdc != nint.Zero && _hwnd != nint.Zero)
            {
                _ = WglNative.ReleaseDC(_hwnd, hdc);
            }
        }
    }

    private static (nint Context, WglNative.WglSwapIntervalExtDelegate? SwapInterval) CreateOpenGlCoreContext(
        nint hdc)
    {
        // Note: SetPixelFormat can only be called once per window. We probe WGL
        // extensions on a lightweight bootstrap context on the same DC, or via a
        // standard double-buffered pixel format (which supports modern GL 4.1 Core
        // directly on NVIDIA/AMD/Intel drivers).
        var pfd = WglNative.CreateStandardPfd();
        var pixelFormat = WglNative.ChoosePixelFormat(hdc, ref pfd);
        if (pixelFormat == 0)
        {
            throw new Win32Exception(Marshal.GetLastWin32Error(), "ChoosePixelFormat failed.");
        }

        _ = WglNative.DescribePixelFormat(hdc, pixelFormat, (uint)Marshal.SizeOf<WglNative.PixelFormatDescriptor>(), ref pfd);
        if (!WglNative.SetPixelFormat(hdc, pixelFormat, ref pfd))
        {
            throw new Win32Exception(Marshal.GetLastWin32Error(), "SetPixelFormat failed.");
        }

        var legacyContext = WglNative.wglCreateContext(hdc);
        if (legacyContext == nint.Zero)
        {
            throw new Win32Exception(Marshal.GetLastWin32Error(), "wglCreateContext failed.");
        }

        if (!WglNative.wglMakeCurrent(hdc, legacyContext))
        {
            _ = WglNative.wglDeleteContext(legacyContext);
            throw new Win32Exception(Marshal.GetLastWin32Error(), "wglMakeCurrent(bootstrap) failed.");
        }

        var createAttribsPtr = WglNative.wglGetProcAddress("wglCreateContextAttribsARB");
        var swapIntervalPtr = WglNative.wglGetProcAddress("wglSwapIntervalEXT");
        var swapInterval = WglNative.IsValidProcAddress(swapIntervalPtr)
            ? Marshal.GetDelegateForFunctionPointer<WglNative.WglSwapIntervalExtDelegate>(swapIntervalPtr)
            : null;

        if (!WglNative.IsValidProcAddress(createAttribsPtr))
        {
            return (legacyContext, swapInterval);
        }

        var createAttribs =
            Marshal.GetDelegateForFunctionPointer<WglNative.WglCreateContextAttribsArbDelegate>(createAttribsPtr);
        int[] attribs =
        [
            WglNative.WglContextMajorVersionArb, 4,
            WglNative.WglContextMinorVersionArb, 1,
            WglNative.WglContextProfileMaskArb, WglNative.WglContextCoreProfileBitArb,
            0
        ];
        var coreContext = createAttribs(hdc, nint.Zero, attribs);
        if (coreContext == nint.Zero)
        {
            return (legacyContext, swapInterval);
        }

        if (!WglNative.wglMakeCurrent(hdc, coreContext))
        {
            _ = WglNative.wglDeleteContext(coreContext);
            _ = WglNative.wglMakeCurrent(hdc, legacyContext);
            return (legacyContext, swapInterval);
        }

        _ = WglNative.wglDeleteContext(legacyContext);
        var coreSwapPtr = WglNative.wglGetProcAddress("wglSwapIntervalEXT");
        if (WglNative.IsValidProcAddress(coreSwapPtr))
        {
            swapInterval =
                Marshal.GetDelegateForFunctionPointer<WglNative.WglSwapIntervalExtDelegate>(coreSwapPtr);
        }

        return (coreContext, swapInterval);
    }
}
