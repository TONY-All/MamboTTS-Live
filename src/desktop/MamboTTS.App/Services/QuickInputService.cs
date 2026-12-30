using System.Runtime.InteropServices;
using MamboTTS.Application;
using MamboTTS.Domain;
using Microsoft.UI;
using Microsoft.UI.Input;
using Microsoft.UI.Windowing;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Input;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Media.Animation;
using Microsoft.UI.Xaml.Shapes;
using Windows.Graphics;
using Windows.System;
using Windows.UI;
using Windows.UI.Core;

namespace MamboTTS.App.Services;

/// <summary>
/// Compact single-line borderless rounded spotlight pill for MamboTTS Live.
/// - Single compact row: [status dot] [frameless input] [circular send button]
/// - Zero white DWM border (DWMWA_BORDER_COLOR = DWMWA_COLOR_NONE) + hardware-antialiased DWM rounded corners
/// - DesktopAcrylicBackdrop + subtle fade/slide animation
/// - Auto-grows cleanly up to 3 lines when Shift+Enter / long text is entered
/// </summary>
public sealed class QuickInputOverlay : IDisposable
{
    private const int BaseWidthDip = 480;
    private const int BaseHeightDip = 52;
    private const int MaxHeightDip = 104;

    private const int DWMWA_WINDOW_CORNER_PREFERENCE = 33;
    private const int DWMWA_BORDER_COLOR = 34;
    private const int DWMWCP_DONOTROUND = 1;
    private const uint DWMWA_COLOR_NONE = 0xFFFFFFFE;

    private readonly Func<AppSettings> _getSettings;
    private readonly Func<PauseReasons> _getPauseReasons;
    private readonly Func<EngineStatus> _getEngineStatus;
    private readonly Func<IReadOnlyList<HistoryRecord>> _getRecentHistory;
    private readonly Func<string, Task<SubmitResult>> _submitAsync;
    private readonly Action<string, bool> _showToast;

    private Window? _win;
    private IntPtr _hwnd;
    private Grid? _rootGrid;
    private TextBox? _edit;
    private Ellipse? _statusDot;
    private TextBlock? _errorBanner;
    private Button? _sendBtn;
    private IntPtr _prevForeground;
    private bool _isVisible;
    private bool _isComposing;
    private string _savedDraft = "";
    private string _preHistoryDraft = "";
    private int _historyIndex = -1;
    private IReadOnlyList<HistoryRecord> _historyCache = Array.Empty<HistoryRecord>();
    private RectInt32 _monitorWorkArea;
    private double _dpiScale = 1.0;

    public QuickInputOverlay(
        Func<AppSettings> getSettings,
        Func<PauseReasons> getPauseReasons,
        Func<EngineStatus> getEngineStatus,
        Func<IReadOnlyList<HistoryRecord>> getRecentHistory,
        Func<string, Task<SubmitResult>> submitAsync,
        Action<string, bool> showToast)
    {
        _getSettings = getSettings;
        _getPauseReasons = getPauseReasons;
        _getEngineStatus = getEngineStatus;
        _getRecentHistory = getRecentHistory;
        _submitAsync = submitAsync;
        _showToast = showToast;
    }

    public void Toggle()
    {
        if (_isVisible) HideAndRestoreFocus();
        else ShowAtForegroundMonitor();
    }

    public void ApplyTheme(AppThemeMode mode)
    {
        if (_rootGrid == null) return;
        _rootGrid.RequestedTheme = mode switch
        {
            AppThemeMode.Light => ElementTheme.Light,
            AppThemeMode.Dark => ElementTheme.Dark,
            _ => ElementTheme.Default
        };
    }

    private void EnsureWindow()
    {
        if (_win != null) return;

        _win = new Window { Title = "MamboTTS 快速输入" };
        _win.SystemBackdrop = new DesktopAcrylicBackdrop();
        _hwnd = WinRT.Interop.WindowNative.GetWindowHandle(_win);

        var presenter = OverlappedPresenter.Create();
        presenter.IsAlwaysOnTop = true;
        presenter.IsResizable = false;
        presenter.IsMaximizable = false;
        presenter.IsMinimizable = false;
        presenter.SetBorderAndTitleBar(false, false);
        _win.AppWindow.SetPresenter(presenter);
        _win.AppWindow.IsShownInSwitchers = false;

        // Disable DWM's own 8px corner rounding so its curved white non-client border cannot collide
        // with our inset rounded pill region (eliminates both the 1px white border and corner crescent artifacts).
        int darkMode = 1; DwmSetWindowAttribute(_hwnd, 20, ref darkMode, sizeof(int));
        int cornerPref = DWMWCP_DONOTROUND;
        DwmSetWindowAttribute(_hwnd, DWMWA_WINDOW_CORNER_PREFERENCE, ref cornerPref, sizeof(int));
        uint noBorder = DWMWA_COLOR_NONE;
        DwmSetWindowAttribute(_hwnd, DWMWA_BORDER_COLOR, ref noBorder, sizeof(uint));

        _statusDot = new Ellipse
        {
            Width = 8,
            Height = 8,
            Fill = new SolidColorBrush(Color.FromArgb(255, 76, 195, 138)),
            VerticalAlignment = VerticalAlignment.Center,
            Margin = new Thickness(4, 0, 6, 0)
        };

        _edit = new TextBox
        {
            PlaceholderText = "说点什么…",
            AcceptsReturn = true,
            TextWrapping = TextWrapping.Wrap,
            BorderThickness = new Thickness(0),
            Background = new SolidColorBrush(Colors.Transparent),
            FontSize = 15,
            Padding = new Thickness(4, 6, 6, 6),
            MinHeight = 32,
            MaxHeight = 76,
            VerticalAlignment = VerticalAlignment.Center,
            VerticalContentAlignment = VerticalAlignment.Center
        };
        _edit.Resources["TextControlBorderBrush"] = new SolidColorBrush(Colors.Transparent);
        _edit.Resources["TextControlBorderBrushPointerOver"] = new SolidColorBrush(Colors.Transparent);
        _edit.Resources["TextControlBorderBrushFocused"] = new SolidColorBrush(Colors.Transparent);
        _edit.Resources["TextControlBackground"] = new SolidColorBrush(Colors.Transparent);
        _edit.Resources["TextControlBackgroundPointerOver"] = new SolidColorBrush(Colors.Transparent);
        _edit.Resources["TextControlBackgroundFocused"] = new SolidColorBrush(Colors.Transparent);
        _edit.PreviewKeyDown += Edit_PreviewKeyDown;
        _edit.TextChanged += Edit_TextChanged;
        _edit.TextCompositionStarted += (_, _) => _isComposing = true;
        _edit.TextCompositionEnded += (_, _) => _isComposing = false;

        _sendBtn = new Button
        {
            Width = 32,
            Height = 32,
            Padding = new Thickness(0),
            CornerRadius = new CornerRadius(16),
            BorderThickness = new Thickness(0),
            Style = (Style)Microsoft.UI.Xaml.Application.Current.Resources["AccentButtonStyle"],
            IsEnabled = false,
            VerticalAlignment = VerticalAlignment.Center,
            Content = new FontIcon { Glyph = "\uE74A", FontSize = 13 }
        };
        ToolTipService.SetToolTip(_sendBtn, "发送");
        _sendBtn.Click += async (_, _) => await TrySubmitAsync(keepFocus: false);

        var rowGrid = new Grid { ColumnSpacing = 4 };
        rowGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        rowGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        rowGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        Grid.SetColumn(_statusDot, 0);
        Grid.SetColumn(_edit, 1);
        Grid.SetColumn(_sendBtn, 2);
        rowGrid.Children.Add(_statusDot);
        rowGrid.Children.Add(_edit);
        rowGrid.Children.Add(_sendBtn);

        _errorBanner = new TextBlock
        {
            FontSize = 11,
            Foreground = new SolidColorBrush(Color.FromArgb(255, 255, 138, 128)),
            Visibility = Visibility.Collapsed,
            Margin = new Thickness(18, 2, 8, 2),
            TextTrimming = TextTrimming.CharacterEllipsis
        };

        var outerStack = new StackPanel
        {
            VerticalAlignment = VerticalAlignment.Center,
            Children = { rowGrid, _errorBanner }
        };

        _rootGrid = new Grid
        {
            Background = new SolidColorBrush(Colors.Transparent),
            Padding = new Thickness(12, 6, 10, 6),
            RenderTransform = new TranslateTransform(),
            Children = { outerStack }
        };
        ApplyTheme(_getSettings().Theme);
        _win.Content = _rootGrid;

        _win.Activated += (_, e) =>
        {
            if (e.WindowActivationState == WindowActivationState.Deactivated && _isVisible)
            {
                SaveDraftAndHide(restoreFocus: false);
            }
        };
    }

    private void ShowAtForegroundMonitor()
    {
        _prevForeground = GetForegroundWindow();
        EnsureWindow();
        if (_win == null || _edit == null || _statusDot == null || _errorBanner == null) return;

        ApplyTheme(_getSettings().Theme);
        var pause = _getPauseReasons();
        var eng = _getEngineStatus();
        _errorBanner.Visibility = Visibility.Collapsed;

        if (pause.HasFault())
        {
            _statusDot.Fill = new SolidColorBrush(Color.FromArgb(255, 240, 96, 96));
            ToolTipService.SetToolTip(_statusDot, $"异常暂停（{pause.ToDisplayText()}）");
            _errorBanner.Text = $"异常暂停（{pause.ToDisplayText()}）· 请从主窗口或托盘恢复";
            _errorBanner.Visibility = Visibility.Visible;
            _edit.IsEnabled = false;
        }
        else if (pause.HasFlag(PauseReasons.Manual))
        {
            _statusDot.Fill = new SolidColorBrush(Color.FromArgb(255, 240, 180, 70));
            ToolTipService.SetToolTip(_statusDot, "已手动暂停");
            _edit.IsEnabled = true;
        }
        else if (eng == EngineStatus.Synthesizing)
        {
            _statusDot.Fill = new SolidColorBrush(Color.FromArgb(255, 96, 178, 255));
            ToolTipService.SetToolTip(_statusDot, "合成中");
            _edit.IsEnabled = true;
        }
        else if (eng == EngineStatus.Ready)
        {
            _statusDot.Fill = new SolidColorBrush(Color.FromArgb(255, 76, 195, 138));
            ToolTipService.SetToolTip(_statusDot, "就绪");
            _edit.IsEnabled = true;
        }
        else
        {
            _statusDot.Fill = new SolidColorBrush(Color.FromArgb(255, 240, 180, 70));
            ToolTipService.SetToolTip(_statusDot, "预热中");
            _edit.IsEnabled = true;
        }

        _edit.Text = _savedDraft;
        _edit.SelectionStart = _edit.Text.Length;
        _historyIndex = -1;
        _historyCache = _getRecentHistory();

        var mon = MonitorFromWindow(_prevForeground, 2);
        var mi = new MONITORINFO { cbSize = (uint)Marshal.SizeOf<MONITORINFO>() };
        _dpiScale = Math.Max(1.0, GetDpiForWindow(_hwnd) / 96.0);
        if (GetMonitorInfo(mon, ref mi))
        {
            _monitorWorkArea = new RectInt32(mi.rcWork.Left, mi.rcWork.Top, mi.rcWork.Right - mi.rcWork.Left, mi.rcWork.Bottom - mi.rcWork.Top);
        }
        else
        {
            _monitorWorkArea = new RectInt32(0, 0, (int)(1920 * _dpiScale), (int)(1080 * _dpiScale));
        }

        UpdateStateAndHeight();
        _isVisible = true;
        _win.Activate();
        SetForegroundWindow(_hwnd);
        _edit.Focus(FocusState.Programmatic);
        PlayShowAnimation();
    }

    private void PlayShowAnimation()
    {
        if (_rootGrid == null) return;
        var sb = new Storyboard();
        var ease = new CubicEase { EasingMode = EasingMode.EaseOut };

        _rootGrid.Opacity = 0;
        var fade = new DoubleAnimation { From = 0, To = 1, Duration = new Duration(TimeSpan.FromMilliseconds(130)), EasingFunction = ease };
        Storyboard.SetTarget(fade, _rootGrid);
        Storyboard.SetTargetProperty(fade, "Opacity");
        sb.Children.Add(fade);

        if (_rootGrid.RenderTransform is TranslateTransform tt)
        {
            tt.Y = 10;
            var slide = new DoubleAnimation { From = 10, To = 0, Duration = new Duration(TimeSpan.FromMilliseconds(150)), EasingFunction = ease };
            Storyboard.SetTarget(slide, tt);
            Storyboard.SetTargetProperty(slide, "Y");
            sb.Children.Add(slide);
        }
        sb.Begin();
    }

    private void Edit_TextChanged(object sender, TextChangedEventArgs e)
    {
        if (_errorBanner != null && !_getPauseReasons().HasFault())
        {
            _errorBanner.Visibility = Visibility.Collapsed;
        }
        UpdateStateAndHeight();
    }

    private void UpdateStateAndHeight()
    {
        if (_edit == null || _sendBtn == null || _win == null || _errorBanner == null) return;

        string text = _edit.Text ?? "";
        int g = GraphemeHelper.CountGraphemes(text.Trim());
        int max = _getSettings().MaxGraphemeLength;
        bool over = g > max;
        bool empty = string.IsNullOrWhiteSpace(text);

        if (over)
        {
            _errorBanner.Text = $"超出字数上限（{g}/{max}）";
            _errorBanner.Visibility = Visibility.Visible;
        }
        _sendBtn.IsEnabled = !empty && !over && _edit.IsEnabled;

        int lines = Math.Clamp(text.Split('\n').Length + (text.Length / 26), 1, 3);
        int extraErr = _errorBanner.Visibility == Visibility.Visible ? 20 : 0;
        int hDip = Math.Clamp(BaseHeightDip + (lines - 1) * 22 + extraErr, BaseHeightDip, MaxHeightDip);

        int wPx = (int)Math.Round(BaseWidthDip * _dpiScale);
        int hPx = (int)Math.Round(hDip * _dpiScale);
        int bottomMarginPx = (int)Math.Round(Math.Clamp(_getSettings().OverlayBottomMarginDip, 16, 300) * _dpiScale);
        int x = _monitorWorkArea.X + (_monitorWorkArea.Width - wPx) / 2;
        int y = _monitorWorkArea.Y + _monitorWorkArea.Height - hPx - bottomMarginPx;
        _win.AppWindow.MoveAndResize(new RectInt32(x, y, wPx, hPx));

        // Cleanly clip the outer square 2px non-client white frame using a single rounded pill region.
        // Because DWM corner rounding is disabled (DWMWCP_DONOTROUND), the white frame stays strictly on
        // the outer square perimeter and is 100% excluded from all 4 corners (zero double-corner crescent).
        int inset = (int)Math.Ceiling(2.0 * _dpiScale);
        int cornerDiam = (int)Math.Round(24 * _dpiScale);
        IntPtr rgn = CreateRoundRectRgn(inset, inset, wPx - inset + 1, hPx - inset + 1, cornerDiam, cornerDiam);
        if (rgn != IntPtr.Zero)
        {
            SetWindowRgn(_hwnd, rgn, true);
        }
    }

    private async void Edit_PreviewKeyDown(object sender, KeyRoutedEventArgs e)
    {
        if (_edit == null || _isComposing) return;
        var ctrl = InputKeyboardSource.GetKeyStateForCurrentThread(VirtualKey.Control).HasFlag(CoreVirtualKeyStates.Down);
        var shift = InputKeyboardSource.GetKeyStateForCurrentThread(VirtualKey.Shift).HasFlag(CoreVirtualKeyStates.Down);

        var s = _getSettings();

        if (e.Key == VirtualKey.Escape && s.OverlayEscToHide)
        {
            e.Handled = true;
            HideAndRestoreFocus();
            return;
        }

        if (s.OverlayHistoryBrowseEnabled && ctrl && e.Key == VirtualKey.Up)
        {
            e.Handled = true;
            if (_historyCache.Count == 0) return;
            if (_historyIndex == -1) _preHistoryDraft = _edit.Text;
            if (_historyIndex + 1 < _historyCache.Count)
            {
                _historyIndex++;
                _edit.Text = _historyCache[_historyIndex].OriginalText;
                _edit.SelectionStart = _edit.Text.Length;
            }
            return;
        }

        if (s.OverlayHistoryBrowseEnabled && ctrl && e.Key == VirtualKey.Down)
        {
            e.Handled = true;
            if (_historyIndex > 0)
            {
                _historyIndex--;
                _edit.Text = _historyCache[_historyIndex].OriginalText;
                _edit.SelectionStart = _edit.Text.Length;
            }
            else if (_historyIndex == 0)
            {
                _historyIndex = -1;
                _edit.Text = _preHistoryDraft;
                _edit.SelectionStart = _edit.Text.Length;
            }
            return;
        }

        if (e.Key == VirtualKey.Enter)
        {
            bool ctrlSendMode = s.OverlaySendMode == "CtrlEnterToSend";
            if (!ctrlSendMode)
            {
                if (!shift)
                {
                    if (e.KeyStatus.RepeatCount > 1) { e.Handled = true; return; }
                    e.Handled = true;
                    await TrySubmitAsync(keepFocus: ctrl);
                }
            }
            else
            {
                if (ctrl)
                {
                    if (e.KeyStatus.RepeatCount > 1) { e.Handled = true; return; }
                    e.Handled = true;
                    await TrySubmitAsync(keepFocus: shift);
                }
            }
        }
    }

    private async Task TrySubmitAsync(bool keepFocus)
    {
        if (_edit == null || _errorBanner == null) return;
        string text = _edit.Text.Trim();
        if (string.IsNullOrEmpty(text)) return;

        var res = await _submitAsync(text);
        if (!res.Accepted)
        {
            _errorBanner.Text = res.ErrorReason;
            _errorBanner.Visibility = Visibility.Visible;
            UpdateStateAndHeight();
            _showToast(res.ErrorReason, true);
            return;
        }

        _savedDraft = "";
        _edit.Text = "";
        _historyIndex = -1;
        if (!keepFocus) SaveDraftAndHide(restoreFocus: true);
    }

    private void HideAndRestoreFocus() => SaveDraftAndHide(restoreFocus: true);

    private void SaveDraftAndHide(bool restoreFocus)
    {
        if (!_isVisible || _win == null) return;
        _isVisible = false;
        if (_edit != null) _savedDraft = _edit.Text;
        _win.AppWindow.Hide();
        if (restoreFocus && _prevForeground != IntPtr.Zero && _prevForeground != _hwnd)
        {
            SetForegroundWindow(_prevForeground);
        }
    }

    public void Dispose()
    {
        try { _win?.Close(); } catch { }
    }

    [StructLayout(LayoutKind.Sequential)] private struct RECT { public int Left, Top, Right, Bottom; }
    [StructLayout(LayoutKind.Sequential)] private struct MONITORINFO { public uint cbSize; public RECT rcMonitor, rcWork; public uint dwFlags; }

    [DllImport("user32.dll")] private static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll")] private static extern bool SetForegroundWindow(IntPtr hWnd);
    [DllImport("user32.dll")] private static extern IntPtr MonitorFromWindow(IntPtr hWnd, uint dwFlags);
    [DllImport("user32.dll")] private static extern bool GetMonitorInfo(IntPtr hMonitor, ref MONITORINFO lpmi);
    [DllImport("user32.dll")] private static extern uint GetDpiForWindow(IntPtr hwnd);
    [DllImport("dwmapi.dll")] private static extern int DwmSetWindowAttribute(IntPtr hwnd, int attr, ref int attrValue, int attrSize);
    [DllImport("dwmapi.dll")] private static extern int DwmSetWindowAttribute(IntPtr hwnd, int attr, ref uint attrValue, int attrSize);
    [DllImport("gdi32.dll")] private static extern IntPtr CreateRoundRectRgn(int x1, int y1, int x2, int y2, int cx, int cy);
    [DllImport("user32.dll")] private static extern int SetWindowRgn(IntPtr hWnd, IntPtr hRgn, bool bRedraw);
}




