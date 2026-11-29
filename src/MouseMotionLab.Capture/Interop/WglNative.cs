using System.Runtime.InteropServices;
using OpenTK;

namespace MouseMotionLab.Capture.Interop;

internal static class WglNative
{
    internal const uint CsVRedraw = 0x0001;
    internal const uint CsHRedraw = 0x0002;
    internal const uint CsOwnDc = 0x0020;

    internal const uint WsChild = 0x40000000;
    internal const uint WsVisible = 0x10000000;
    internal const uint WsClipSiblings = 0x04000000;
    internal const uint WsClipChildren = 0x02000000;

    internal const uint WmSize = 0x0005;
    internal const uint WmEraseBkgnd = 0x0014;
    internal const uint WmSetCursor = 0x0020;
    internal const uint WmLButtonDown = 0x0201;
    internal const uint WmRButtonDown = 0x0204;
    internal const uint WmMButtonDown = 0x0207;

    internal const uint PfdDrawToWindow = 0x00000004;
    internal const uint PfdSupportOpenGl = 0x00000020;
    internal const uint PfdDoubleBuffer = 0x00000001;
    internal const byte PfdTypeRgba = 0;
    internal const byte PfdMainPlane = 0;

    internal const int WglContextMajorVersionArb = 0x2091;
    internal const int WglContextMinorVersionArb = 0x2092;
    internal const int WglContextProfileMaskArb = 0x9126;
    internal const int WglContextCoreProfileBitArb = 0x00000001;

    internal const int WglDrawToWindowArb = 0x2001;
    internal const int WglSupportOpenGlArb = 0x2010;
    internal const int WglDoubleBufferArb = 0x2011;
    internal const int WglPixelTypeArb = 0x2013;
    internal const int WglTypeRgbaArb = 0x202B;
    internal const int WglColorBitsArb = 0x2014;
    internal const int WglDepthBitsArb = 0x2022;
    internal const int WglStencilBitsArb = 0x2023;
    internal const int WglSampleBuffersArb = 0x2041;
    internal const int WglSamplesArb = 0x2042;
    internal const int WglAccelerationArb = 0x2003;
    internal const int WglFullAccelerationArb = 0x2027;

    internal static readonly nint IdcArrow = new(32512);

    [UnmanagedFunctionPointer(CallingConvention.Winapi)]
    internal delegate nint WglCreateContextAttribsArbDelegate(
        nint hdc,
        nint shareContext,
        int[] attribList);

    [UnmanagedFunctionPointer(CallingConvention.Winapi)]
    internal delegate bool WglSwapIntervalExtDelegate(int interval);

    [UnmanagedFunctionPointer(CallingConvention.Winapi)]
    internal delegate bool WglChoosePixelFormatArbDelegate(
        nint hdc,
        int[] piAttribIList,
        float[]? pfAttribFList,
        uint nMaxFormats,
        int[] piFormats,
        out uint nNumFormats);

    [StructLayout(LayoutKind.Sequential)]
    internal struct PixelFormatDescriptor
    {
        internal ushort Size;
        internal ushort Version;
        internal uint Flags;
        internal byte PixelType;
        internal byte ColorBits;
        internal byte RedBits;
        internal byte RedShift;
        internal byte GreenBits;
        internal byte GreenShift;
        internal byte BlueBits;
        internal byte BlueShift;
        internal byte AlphaBits;
        internal byte AlphaShift;
        internal byte AccumBits;
        internal byte AccumRedBits;
        internal byte AccumGreenBits;
        internal byte AccumBlueBits;
        internal byte AccumAlphaBits;
        internal byte DepthBits;
        internal byte StencilBits;
        internal byte AuxBuffers;
        internal byte LayerType;
        internal byte Reserved;
        internal uint LayerMask;
        internal uint VisibleMask;
        internal uint DamageMask;
    }

    [DllImport("user32.dll", SetLastError = true)]
    internal static extern nint GetDC(nint hWnd);

    [DllImport("user32.dll")]
    internal static extern int ReleaseDC(nint hWnd, nint hDC);

    [DllImport("user32.dll", SetLastError = true)]
    internal static extern bool GetClientRect(nint hWnd, out RawInputNative.Rect lpRect);

    [DllImport("user32.dll")]
    internal static extern nint SetCursor(nint hCursor);

    [DllImport("user32.dll", SetLastError = true)]
    internal static extern nint LoadCursor(nint hInstance, nint lpCursorName);

    [DllImport("gdi32.dll", SetLastError = true)]
    internal static extern int ChoosePixelFormat(nint hdc, ref PixelFormatDescriptor ppfd);

    [DllImport("gdi32.dll", SetLastError = true)]
    internal static extern bool SetPixelFormat(nint hdc, int format, ref PixelFormatDescriptor ppfd);

    [DllImport("gdi32.dll", SetLastError = true)]
    internal static extern int DescribePixelFormat(
        nint hdc,
        int iPixelFormat,
        uint nBytes,
        ref PixelFormatDescriptor ppfd);

    [DllImport("gdi32.dll", SetLastError = true)]
    internal static extern bool SwapBuffers(nint hdc);

    [DllImport("opengl32.dll", SetLastError = true)]
    internal static extern nint wglCreateContext(nint hdc);

    [DllImport("opengl32.dll", SetLastError = true)]
    internal static extern bool wglDeleteContext(nint hglrc);

    [DllImport("opengl32.dll", SetLastError = true)]
    internal static extern bool wglMakeCurrent(nint hdc, nint hglrc);

    [DllImport("opengl32.dll", CharSet = CharSet.Ansi, BestFitMapping = false, ThrowOnUnmappableChar = true)]
    internal static extern nint wglGetProcAddress([MarshalAs(UnmanagedType.LPStr)] string lpszProc);

    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    internal static extern nint LoadLibrary(string lpFileName);

    [DllImport("kernel32.dll", CharSet = CharSet.Ansi, BestFitMapping = false, ThrowOnUnmappableChar = true)]
    internal static extern nint GetProcAddress(nint hModule, [MarshalAs(UnmanagedType.LPStr)] string procName);

    internal static bool IsValidProcAddress(nint address)
    {
        var value = address.ToInt64();
        return value is not (0 or 1 or 2 or 3 or -1);
    }

    internal static PixelFormatDescriptor CreateStandardPfd() => new()
    {
        Size = (ushort)Marshal.SizeOf<PixelFormatDescriptor>(),
        Version = 1,
        Flags = PfdDrawToWindow | PfdSupportOpenGl | PfdDoubleBuffer,
        PixelType = PfdTypeRgba,
        ColorBits = 32,
        AlphaBits = 8,
        DepthBits = 24,
        StencilBits = 8,
        LayerType = PfdMainPlane
    };
}

internal sealed class WglBindingsContext : IBindingsContext
{
    private readonly nint _opengl32Module;

    public WglBindingsContext()
    {
        _opengl32Module = WglNative.LoadLibrary("opengl32.dll");
    }

    public nint GetProcAddress(string procName)
    {
        var address = WglNative.wglGetProcAddress(procName);
        if (WglNative.IsValidProcAddress(address))
        {
            return address;
        }

        return _opengl32Module != nint.Zero
            ? WglNative.GetProcAddress(_opengl32Module, procName)
            : nint.Zero;
    }
}
