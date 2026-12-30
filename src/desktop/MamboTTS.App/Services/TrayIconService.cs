using System.Runtime.InteropServices;

namespace MamboTTS.App.Services;

public sealed record TrayMenuState(
    string StatusSummary,
    bool IsPaused,
    bool HasFault,
    bool CanUnload,
    bool IsEngineLoaded);

/// <summary>
/// Native Win32 system tray icon strictly matching UI.md §4:
/// Left-click: open/focus main window.
/// Right-click: Status summary, Open, Pause/Resume/Recover, Skip, Stop All, Warmup/Unload, Exit.
/// (NO device switcher or quick-input menu item per UI.md §4.)
/// </summary>
public sealed class TrayIconService : IDisposable
{
    private const uint WM_TRAY = 0x0400 + 42;
    private const uint WM_LBUTTONUP = 0x0202;
    private const uint WM_RBUTTONUP = 0x0205;
    private const uint NIM_ADD = 0x00;
    private const uint NIM_MODIFY = 0x01;
    private const uint NIM_DELETE = 0x02;
    private const uint NIF_MESSAGE = 0x01;
    private const uint NIF_ICON = 0x02;
    private const uint NIF_TIP = 0x04;
    private const uint MF_STRING = 0x0000;
    private const uint MF_GRAYED = 0x0001;
    private const uint MF_SEPARATOR = 0x0800;
    private const uint TPM_RETURNCMD = 0x0100;
    private const uint TPM_RIGHTBUTTON = 0x0002;

    private const uint CMD_OPEN = 1001;
    private const uint CMD_PAUSE_RESUME_RECOVER = 1002;
    private const uint CMD_SKIP = 1003;
    private const uint CMD_STOP_ALL = 1004;
    private const uint CMD_WARMUP_UNLOAD = 1005;
    private const uint CMD_EXIT = 1006;

    private readonly IntPtr _hwnd;
    private readonly IntPtr _origWndProc;
    private readonly WndProcDelegate _wndProc;
    private readonly Func<TrayMenuState> _getState;
    private IntPtr _hIcon;
    private bool _added;
    private bool _disposed;

    public event Action? OpenMainWindowRequested;
    public event Action? PauseOrResumeOrRecoverRequested;
    public event Action? SkipRequested;
    public event Action? StopAllRequested;
    public event Action? WarmupOrUnloadRequested;
    public event Action? ExitRequested;

    public TrayIconService(IntPtr hwnd, Func<TrayMenuState> getState)
    {
        _hwnd = hwnd;
        _getState = getState;
        _wndProc = WndProc;
        _origWndProc = SetWindowLongPtr(_hwnd, -4, Marshal.GetFunctionPointerForDelegate(_wndProc));
        var icoPath = Path.Combine(AppContext.BaseDirectory, "Assets", "app.ico");
        _hIcon = File.Exists(icoPath) ? LoadImage(IntPtr.Zero, icoPath, 1, 32, 32, 0x0010) : IntPtr.Zero;
        if (_hIcon == IntPtr.Zero) _hIcon = LoadIcon(IntPtr.Zero, (IntPtr)32512);

        var nid = new NOTIFYICONDATA
        {
            cbSize = (uint)Marshal.SizeOf<NOTIFYICONDATA>(),
            hWnd = _hwnd,
            uID = 1,
            uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP,
            uCallbackMessage = WM_TRAY,
            hIcon = _hIcon,
            szTip = "MamboTTS Live"
        };
        _added = Shell_NotifyIcon(NIM_ADD, ref nid);
    }

    public void UpdateTooltip(string tip)
    {
        if (!_added || _disposed) return;
        var nid = new NOTIFYICONDATA
        {
            cbSize = (uint)Marshal.SizeOf<NOTIFYICONDATA>(),
            hWnd = _hwnd,
            uID = 1,
            uFlags = NIF_TIP,
            szTip = tip.Length > 120 ? tip[..120] : tip
        };
        Shell_NotifyIcon(NIM_MODIFY, ref nid);
    }

    private IntPtr WndProc(IntPtr hWnd, uint msg, IntPtr wParam, IntPtr lParam)
    {
        if (msg == WM_TRAY)
        {
            uint mouseMsg = (uint)(lParam.ToInt64() & 0xFFFF);
            if (mouseMsg == WM_LBUTTONUP)
            {
                OpenMainWindowRequested?.Invoke();
            }
            else if (mouseMsg == WM_RBUTTONUP)
            {
                ShowContextMenu();
            }
            return IntPtr.Zero;
        }
        return CallWindowProc(_origWndProc, hWnd, msg, wParam, lParam);
    }

    private void ShowContextMenu()
    {
        var st = _getState();
        IntPtr menu = CreatePopupMenu();
        if (menu == IntPtr.Zero) return;
        try
        {
            AppendMenu(menu, MF_STRING | MF_GRAYED, 0, st.StatusSummary);
            AppendMenu(menu, MF_SEPARATOR, 0, "");
            AppendMenu(menu, MF_STRING, CMD_OPEN, "打开主窗口");
            string pauseLabel = st.HasFault ? "异常恢复" : (st.IsPaused ? "继续播报" : "暂停播报");
            AppendMenu(menu, MF_STRING, CMD_PAUSE_RESUME_RECOVER, pauseLabel);
            AppendMenu(menu, MF_STRING, CMD_SKIP, "跳过当前");
            AppendMenu(menu, MF_STRING, CMD_STOP_ALL, "全部停止");
            AppendMenu(menu, MF_SEPARATOR, 0, "");
            string engLabel = st.IsEngineLoaded ? "释放模型显存" : "预热模型";
            uint engFlags = MF_STRING | (st.IsEngineLoaded && !st.CanUnload ? MF_GRAYED : 0);
            AppendMenu(menu, engFlags, CMD_WARMUP_UNLOAD, engLabel);
            AppendMenu(menu, MF_SEPARATOR, 0, "");
            AppendMenu(menu, MF_STRING, CMD_EXIT, "退出 MamboTTS Live");

            GetCursorPos(out POINT pt);
            SetForegroundWindow(_hwnd);
            uint cmd = TrackPopupMenuEx(menu, TPM_RETURNCMD | TPM_RIGHTBUTTON, pt.X, pt.Y, _hwnd, IntPtr.Zero);
            switch (cmd)
            {
                case CMD_OPEN: OpenMainWindowRequested?.Invoke(); break;
                case CMD_PAUSE_RESUME_RECOVER: PauseOrResumeOrRecoverRequested?.Invoke(); break;
                case CMD_SKIP: SkipRequested?.Invoke(); break;
                case CMD_STOP_ALL: StopAllRequested?.Invoke(); break;
                case CMD_WARMUP_UNLOAD: WarmupOrUnloadRequested?.Invoke(); break;
                case CMD_EXIT: ExitRequested?.Invoke(); break;
            }
        }
        finally
        {
            DestroyMenu(menu);
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_added)
        {
            var nid = new NOTIFYICONDATA { cbSize = (uint)Marshal.SizeOf<NOTIFYICONDATA>(), hWnd = _hwnd, uID = 1 };
            Shell_NotifyIcon(NIM_DELETE, ref nid);
            _added = false;
        }
        if (_origWndProc != IntPtr.Zero)
        {
            SetWindowLongPtr(_hwnd, -4, _origWndProc);
        }
    }

    private delegate IntPtr WndProcDelegate(IntPtr hWnd, uint msg, IntPtr wParam, IntPtr lParam);

    [StructLayout(LayoutKind.Sequential)]
    private struct POINT { public int X, Y; }

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    private struct NOTIFYICONDATA
    {
        public uint cbSize;
        public IntPtr hWnd;
        public uint uID;
        public uint uFlags;
        public uint uCallbackMessage;
        public IntPtr hIcon;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 128)]
        public string szTip;
    }

    [DllImport("shell32.dll", CharSet = CharSet.Unicode)]
    private static extern bool Shell_NotifyIcon(uint dwMessage, ref NOTIFYICONDATA lpData);

    [DllImport("user32.dll")] private static extern IntPtr LoadIcon(IntPtr hInstance, IntPtr lpIconName);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] private static extern IntPtr LoadImage(IntPtr hInst, string name, uint type, int cx, int cy, uint fuLoad);
    [DllImport("user32.dll")] private static extern IntPtr CreatePopupMenu();
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] private static extern bool AppendMenu(IntPtr hMenu, uint uFlags, uint uIDNewItem, string lpNewItem);
    [DllImport("user32.dll")] private static extern uint TrackPopupMenuEx(IntPtr hMenu, uint uFlags, int x, int y, IntPtr hWnd, IntPtr lptpm);
    [DllImport("user32.dll")] private static extern bool DestroyMenu(IntPtr hMenu);
    [DllImport("user32.dll")] private static extern bool GetCursorPos(out POINT lpPoint);
    [DllImport("user32.dll")] private static extern bool SetForegroundWindow(IntPtr hWnd);
    [DllImport("user32.dll", EntryPoint = "SetWindowLongPtrW")] private static extern IntPtr SetWindowLongPtr(IntPtr hWnd, int nIndex, IntPtr dwNewLong);
    [DllImport("user32.dll", EntryPoint = "CallWindowProcW")] private static extern IntPtr CallWindowProc(IntPtr lpPrevWndFunc, IntPtr hWnd, uint msg, IntPtr wParam, IntPtr lParam);
}

