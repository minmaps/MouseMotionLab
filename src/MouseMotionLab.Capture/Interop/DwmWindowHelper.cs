using System.Runtime.InteropServices;
using System.Windows;
using System.Windows.Interop;

namespace MouseMotionLab.Capture.Interop;

/// <summary>
/// Configures modern Windows 10/11 DWM attributes (immersive dark frame, native rounded corners,
/// and subtle dark border color) while keeping WPF HwndHost airspace intact.
/// </summary>
internal static class DwmWindowHelper
{
    private const int DwmwaUseImmersiveDarkMode = 20;
    private const int DwmwaWindowCornerPreference = 33;
    private const int DwmwaBorderColor = 34;

    private const int DwmwcpDoNotRound = 1;
    private const int DwmwcpRound = 2;

    // COLORREF is 0x00BBGGRR: RGB(32, 48, 69) -> #203045
    private const uint DarkBorderColorRef = 0x00453020;

    public static void ApplyDarkFrame(Window window, bool roundedCorners = true)
    {
        var handle = new WindowInteropHelper(window).Handle;
        if (handle == nint.Zero)
        {
            return;
        }

        var dark = 1;
        _ = DwmSetWindowAttribute(handle, DwmwaUseImmersiveDarkMode, ref dark, sizeof(int));

        var cornerPreference = roundedCorners ? DwmwcpRound : DwmwcpDoNotRound;
        _ = DwmSetWindowAttribute(handle, DwmwaWindowCornerPreference, ref cornerPreference, sizeof(int));

        var borderColor = DarkBorderColorRef;
        _ = DwmSetWindowAttribute(handle, DwmwaBorderColor, ref borderColor, sizeof(uint));
    }

    [DllImport("dwmapi.dll")]
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    private static extern int DwmSetWindowAttribute(
        nint hwnd,
        int attribute,
        ref int attributeValue,
        int attributeSize);

    [DllImport("dwmapi.dll")]
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    private static extern int DwmSetWindowAttribute(
        nint hwnd,
        int attribute,
        ref uint attributeValue,
        int attributeSize);
}
