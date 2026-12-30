using System.Runtime.InteropServices;

namespace MamboTTS.App.Services;

/// <summary>
/// Non-activating, click-through top-most Win32 overlay toast (UI.md §4, UI-03).
/// Never steals focus, never intercepts mouse clicks, never displays chat body text.
/// </summary>
public sealed class ToastOverlayService : IDisposable
{
    private const uint WS_POPUP = 0x80000000;
    private const uint WS_EX_TOPMOST = 0x00000008;
    private const uint WS_EX_TRANSPARENT = 0x00000020;
    private const uint WS_EX_TOOLWINDOW = 0x00000080;
    private const uint WS_EX_LAYERED = 0x00080000;
    private const uint WS_EX_NOACTIVATE = 0x08000000;
    private const int SW_SHOWNOACTIVATE = 4;
    private const int SW_HIDE = 0;
    private const uint LWA_ALPHA = 0x02;
    private const uint WM_PAINT = 0x000F;

    private readonly IntPtr _hwnd;
    private readonly WndProcDelegate _wndProc;
    private readonly System.Threading.Timer _hideTimer;
    private string _message = "";
    private bool _isWarning;
    private bool _disposed;

    public ToastOverlayService()
    {
        _wndProc = WndProc;
        string cls = "MamboToastOverlay_" + Guid.NewGuid().ToString("N");
        var wc = new WNDCLASSEX
        {
            cbSize = (uint)Marshal.SizeOf<WNDCLASSEX>(),
            lpfnWndProc = Marshal.GetFunctionPointerForDelegate(_wndProc),
            lpszClassName = cls
        };
        RegisterClassEx(ref wc);
        _hwnd = CreateWindowEx(
            WS_EX_TOPMOST | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_LAYERED | WS_EX_NOACTIVATE,
            cls, "", WS_POPUP, 0, 0, 420, 48, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero);
        SetLayeredWindowAttributes(_hwnd, 0, 235, LWA_ALPHA);
        _hideTimer = new System.Threading.Timer(_ => Hide(), null, Timeout.Infinite, Timeout.Infinite);
    }

    public void Show(string message, bool isWarning, bool playErrorSound)
    {
        if (_disposed || _hwnd == IntPtr.Zero) return;
        _message = message;
        _isWarning = isWarning;

        // Position at bottom-center of foreground window's monitor (UI.md §2/§4)
        var fg = GetForegroundWindow();
        var mon = MonitorFromWindow(fg, 2); // MONITOR_DEFAULTTONEAREST
        var mi = new MONITORINFO { cbSize = (uint)Marshal.SizeOf<MONITORINFO>() };
        int x = 400, y = 800, w = 460, h = 44;
        if (GetMonitorInfo(mon, ref mi))
        {
            var wa = mi.rcWork;
            w = Math.Clamp(message.Length * 16 + 48, 260, Math.Min(680, wa.Right - wa.Left - 80));
            x = wa.Left + (wa.Right - wa.Left - w) / 2;
            y = wa.Bottom - h - 72;
        }

        SetWindowPos(_hwnd, (IntPtr)(-1), x, y, w, h, 0x0010 | 0x0040); // SWP_NOACTIVATE | SWP_SHOWWINDOW
        ShowWindow(_hwnd, SW_SHOWNOACTIVATE);
        InvalidateRect(_hwnd, IntPtr.Zero, true);
        _hideTimer.Change(isWarning ? 4500 : 1800, Timeout.Infinite);

        if (isWarning && playErrorSound)
        {
            MessageBeep(0x00000030); // MB_ICONEXCLAMATION
        }
    }

    public void Hide()
    {
        if (_disposed || _hwnd == IntPtr.Zero) return;
        ShowWindow(_hwnd, SW_HIDE);
    }

    private IntPtr WndProc(IntPtr hWnd, uint msg, IntPtr wParam, IntPtr lParam)
    {
        if (msg == WM_PAINT)
        {
            IntPtr hdc = BeginPaint(hWnd, out PAINTSTRUCT ps);
            GetClientRect(hWnd, out RECT rc);
            uint bg = _isWarning ? 0x0024224Au : 0x002B2622u; // dark crimson-tint or dark slate (BGR)
            IntPtr brush = CreateSolidBrush(bg);
            FillRect(hdc, ref rc, brush);
            DeleteObject(brush);

            SetBkMode(hdc, 1); // TRANSPARENT
            SetTextColor(hdc, _isWarning ? 0x00A8D8FFu : 0x00F5F5F5u);
            IntPtr font = CreateFont(-16, 0, 0, 0, 600, 0, 0, 0, 1, 0, 0, 5, 0, "Microsoft YaHei UI");
            IntPtr oldFont = SelectObject(hdc, font);
            DrawText(hdc, _message, -1, ref rc, 0x0001 | 0x0004 | 0x0020); // DT_CENTER | DT_VCENTER | DT_SINGLELINE
            SelectObject(hdc, oldFont);
            DeleteObject(font);
            EndPaint(hWnd, ref ps);
            return IntPtr.Zero;
        }
        return DefWindowProc(hWnd, msg, wParam, lParam);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _hideTimer.Dispose();
        if (_hwnd != IntPtr.Zero) DestroyWindow(_hwnd);
    }

    private delegate IntPtr WndProcDelegate(IntPtr hWnd, uint msg, IntPtr wParam, IntPtr lParam);

    [StructLayout(LayoutKind.Sequential)] private struct RECT { public int Left, Top, Right, Bottom; }
    [StructLayout(LayoutKind.Sequential)] private struct MONITORINFO { public uint cbSize; public RECT rcMonitor, rcWork; public uint dwFlags; }
    [StructLayout(LayoutKind.Sequential)] private struct PAINTSTRUCT { public IntPtr hdc; public bool fErase; public RECT rcPaint; public bool fRestore, fIncUpdate; [MarshalAs(UnmanagedType.ByValArray, SizeConst = 32)] public byte[] rgbReserved; }
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    private struct WNDCLASSEX
    {
        public uint cbSize, style; public IntPtr lpfnWndProc; public int cbClsExtra, cbWndExtra;
        public IntPtr hInstance, hIcon, hCursor, hbrBackground;
        public string? lpszMenuName; public string lpszClassName; public IntPtr hIconSm;
    }

    [DllImport("user32.dll", CharSet = CharSet.Unicode)] private static extern ushort RegisterClassEx(ref WNDCLASSEX lpwcx);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] private static extern IntPtr CreateWindowEx(uint ex, string cls, string title, uint style, int x, int y, int w, int h, IntPtr p, IntPtr m, IntPtr i, IntPtr lp);
    [DllImport("user32.dll")] private static extern bool DestroyWindow(IntPtr hWnd);
    [DllImport("user32.dll")] private static extern bool ShowWindow(IntPtr hWnd, int nCmdShow);
    [DllImport("user32.dll")] private static extern bool SetWindowPos(IntPtr hWnd, IntPtr after, int x, int y, int cx, int cy, uint flags);
    [DllImport("user32.dll")] private static extern bool SetLayeredWindowAttributes(IntPtr hWnd, uint crKey, byte bAlpha, uint dwFlags);
    [DllImport("user32.dll")] private static extern bool InvalidateRect(IntPtr hWnd, IntPtr rect, bool erase);
    [DllImport("user32.dll")] private static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll")] private static extern IntPtr MonitorFromWindow(IntPtr hWnd, uint dwFlags);
    [DllImport("user32.dll")] private static extern bool GetMonitorInfo(IntPtr hMonitor, ref MONITORINFO lpmi);
    [DllImport("user32.dll")] private static extern IntPtr BeginPaint(IntPtr hWnd, out PAINTSTRUCT lpPaint);
    [DllImport("user32.dll")] private static extern bool EndPaint(IntPtr hWnd, ref PAINTSTRUCT lpPaint);
    [DllImport("user32.dll")] private static extern bool GetClientRect(IntPtr hWnd, out RECT lpRect);
    [DllImport("user32.dll")] private static extern int FillRect(IntPtr hDC, ref RECT lprc, IntPtr hbr);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] private static extern int DrawText(IntPtr hDC, string text, int count, ref RECT rect, uint format);
    [DllImport("user32.dll")] private static extern IntPtr DefWindowProc(IntPtr hWnd, uint msg, IntPtr wParam, IntPtr lParam);
    [DllImport("user32.dll")] private static extern bool MessageBeep(uint uType);
    [DllImport("gdi32.dll")] private static extern IntPtr CreateSolidBrush(uint crColor);
    [DllImport("gdi32.dll")] private static extern bool DeleteObject(IntPtr hObject);
    [DllImport("gdi32.dll")] private static extern int SetBkMode(IntPtr hdc, int mode);
    [DllImport("gdi32.dll")] private static extern uint SetTextColor(IntPtr hdc, uint color);
    [DllImport("gdi32.dll", CharSet = CharSet.Unicode)] private static extern IntPtr CreateFont(int h, int w, int esc, int ori, int wt, uint it, uint ul, uint so, uint cs, uint op, uint cp, uint q, uint paf, string face);
    [DllImport("gdi32.dll")] private static extern IntPtr SelectObject(IntPtr hdc, IntPtr obj);
}

