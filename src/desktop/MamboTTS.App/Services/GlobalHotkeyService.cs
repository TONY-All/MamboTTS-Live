using System.Runtime.InteropServices;

namespace MamboTTS.App.Services;

public enum HotkeyAction
{
    QuickInput = 1,
    SkipCurrent = 2,
    StopAll = 3,
    PauseResume = 4
}

public sealed record HotkeyStatus(HotkeyAction Action, string Binding, bool Registered, string Error);

public sealed class GlobalHotkeyService : IDisposable
{
    private const int WM_HOTKEY = 0x0312;
    private const uint MOD_ALT = 0x0001;
    private const uint MOD_CONTROL = 0x0002;
    private const uint MOD_SHIFT = 0x0004;
    private const uint MOD_WIN = 0x0008;
    private const uint MOD_NOREPEAT = 0x4000;

    private readonly IntPtr _hwnd;
    private readonly IntPtr _origWndProc;
    private readonly WndProcDelegate _wndProcDelegate;
    private readonly Dictionary<HotkeyAction, HotkeyStatus> _statuses = new();
    private bool _disposed;

    public event Action<HotkeyAction>? HotkeyPressed;

    public GlobalHotkeyService(IntPtr hwnd)
    {
        _hwnd = hwnd;
        _wndProcDelegate = WndProc;
        _origWndProc = SetWindowLongPtr(_hwnd, -4, Marshal.GetFunctionPointerForDelegate(_wndProcDelegate));
    }

    public IReadOnlyDictionary<HotkeyAction, HotkeyStatus> Statuses => _statuses;

    public HotkeyStatus Bind(HotkeyAction action, string binding)
    {
        string trimmed = (binding ?? "").Trim();
        var prev = _statuses.GetValueOrDefault(action);

        if (string.IsNullOrEmpty(trimmed))
        {
            UnregisterHotKey(_hwnd, (int)action);
            var st = new HotkeyStatus(action, "", false, "");
            _statuses[action] = st;
            return st;
        }

        if (!TryParseHotkey(trimmed, out uint mods, out uint vk, out string parseErr))
        {
            var errSt = new HotkeyStatus(action, prev?.Binding ?? "", prev?.Registered ?? false, parseErr);
            return errSt;
        }

        UnregisterHotKey(_hwnd, (int)action);
        bool ok = RegisterHotKey(_hwnd, (int)action, mods | MOD_NOREPEAT, vk);
        if (!ok)
        {
            // Restore previous working binding on failure (UI-02)
            if (prev != null && prev.Registered && TryParseHotkey(prev.Binding, out uint pm, out uint pvk, out _))
            {
                RegisterHotKey(_hwnd, (int)action, pm | MOD_NOREPEAT, pvk);
            }
            var failSt = new HotkeyStatus(action, prev?.Binding ?? trimmed, prev?.Registered ?? false, $"快捷键 {trimmed} 已被其他程序占用");
            _statuses[action] = failSt;
            return failSt;
        }

        var okSt = new HotkeyStatus(action, trimmed, true, "");
        _statuses[action] = okSt;
        return okSt;
    }

    public static bool TryParseHotkey(string text, out uint mods, out uint vk, out string error)
    {
        mods = 0;
        vk = 0;
        error = "";
        var parts = text.Split('+', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        if (parts.Length == 0) { error = "快捷键为空"; return false; }

        string keyPart = parts[^1].ToUpperInvariant();
        for (int i = 0; i < parts.Length - 1; i++)
        {
            switch (parts[i].ToUpperInvariant())
            {
                case "ALT": mods |= MOD_ALT; break;
                case "CTRL":
                case "CONTROL": mods |= MOD_CONTROL; break;
                case "SHIFT": mods |= MOD_SHIFT; break;
                case "WIN": mods |= MOD_WIN; break;
                default: error = $"未知修饰键：{parts[i]}"; return false;
            }
        }

        if (keyPart == "F12") { error = "系统保留 F12，不可绑定"; return false; }

        if (keyPart.StartsWith("F") && int.TryParse(keyPart[1..], out int fn) && fn >= 1 && fn <= 24)
        {
            vk = (uint)(0x70 + fn - 1);
            return true;
        }

        if (mods == 0)
        {
            error = "普通字母/数字键必须配合 Alt/Ctrl/Shift 修饰键";
            return false;
        }

        if (keyPart.Length == 1 && ((keyPart[0] >= 'A' && keyPart[0] <= 'Z') || (keyPart[0] >= '0' && keyPart[0] <= '9')))
        {
            vk = keyPart[0];
            return true;
        }

        vk = keyPart switch
        {
            "SPACE" => 0x20,
            "TAB" => 0x09,
            "INSERT" => 0x2D,
            "DELETE" => 0x2E,
            "HOME" => 0x24,
            "END" => 0x23,
            "PAGEUP" => 0x21,
            "PAGEDOWN" => 0x22,
            "OEM3" or "`" => 0xC0,
            _ => 0
        };
        if (vk == 0) { error = $"不支持的按键：{keyPart}"; return false; }
        return true;
    }

    private IntPtr WndProc(IntPtr hWnd, uint msg, IntPtr wParam, IntPtr lParam)
    {
        if (msg == WM_HOTKEY)
        {
            int id = wParam.ToInt32();
            if (Enum.IsDefined(typeof(HotkeyAction), id))
            {
                HotkeyPressed?.Invoke((HotkeyAction)id);
            }
            return IntPtr.Zero;
        }
        return CallWindowProc(_origWndProc, hWnd, msg, wParam, lParam);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (HotkeyAction a in Enum.GetValues<HotkeyAction>())
        {
            UnregisterHotKey(_hwnd, (int)a);
        }
        if (_origWndProc != IntPtr.Zero)
        {
            SetWindowLongPtr(_hwnd, -4, _origWndProc);
        }
    }

    private delegate IntPtr WndProcDelegate(IntPtr hWnd, uint msg, IntPtr wParam, IntPtr lParam);

    [DllImport("user32.dll", SetLastError = true)]
    private static extern bool RegisterHotKey(IntPtr hWnd, int id, uint fsModifiers, uint vk);

    [DllImport("user32.dll", SetLastError = true)]
    private static extern bool UnregisterHotKey(IntPtr hWnd, int id);

    [DllImport("user32.dll", EntryPoint = "SetWindowLongPtrW")]
    private static extern IntPtr SetWindowLongPtr(IntPtr hWnd, int nIndex, IntPtr dwNewLong);

    [DllImport("user32.dll", EntryPoint = "CallWindowProcW")]
    private static extern IntPtr CallWindowProc(IntPtr lpPrevWndFunc, IntPtr hWnd, uint msg, IntPtr wParam, IntPtr lParam);
}
