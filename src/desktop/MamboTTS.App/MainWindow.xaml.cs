using MamboTTS.App.Services;
using MamboTTS.Application;
using MamboTTS.Audio;
using MamboTTS.Domain;
using MamboTTS.Infrastructure.Ipc;
using MamboTTS.Infrastructure.Logging;
using MamboTTS.Infrastructure.Persistence;
using MamboTTS.Infrastructure.Updates;
using Windows.Storage.Pickers;
using Microsoft.UI.Input;
using Microsoft.UI.Windowing;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Input;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Media.Animation;
using System.Runtime.InteropServices;
using Microsoft.Win32;
using Windows.ApplicationModel.DataTransfer;
using Windows.Graphics;
using Windows.System;
using Windows.UI;
using Windows.UI.Core;

namespace MamboTTS.App;

public sealed partial class MainWindow : Window
{
    private readonly SingleInstanceGuard _singleInstance;
    private readonly SettingsStore _settingsStore = new();
    private readonly SqliteStore _sqlite = new();
    private readonly WasapiAudioPlayer _player = new();
    private readonly CoreSynthesisClient _client;
    private readonly PlaybackQueueCoordinator _coord;
    private readonly IntPtr _hwnd;
    private readonly GlobalHotkeyService _hotkeys;
    private readonly TrayIconService _tray;
    private readonly ToastOverlayService _toast = new();
    private readonly QuickInputOverlay _quickInput;
    private readonly DispatcherTimer _uiTimer;

    private AppSettings _settings;
    private IReadOnlyList<AudioDeviceInfo> _devices = Array.Empty<AudioDeviceInfo>();
    private CoreStatusSnapshot? _lastCoreStatus;
    private ResourceValidationResult _resCheck = null!;
    private string _latestReleaseUrl = "";
    private int _tickCount;
    private bool _isLoadingUi = true;
    private bool _isExiting;
    private bool _isSidebarOpen = true;
    private string _activePage = "live";

    public MainWindow(SingleInstanceGuard singleInstance, bool startMinimized)
    {
        InitializeComponent();
        _singleInstance = singleInstance;
        _hwnd = WinRT.Interop.WindowNative.GetWindowHandle(this);

        ExtendsContentIntoTitleBar = true;
        SetTitleBar(AppTitleBar);
        var icoPath = Path.Combine(AppContext.BaseDirectory, "Assets", "app.ico");
        if (File.Exists(icoPath)) AppWindow.SetIcon(icoPath);
        double dpiScale = Math.Max(1.0, GetDpiForWindow(_hwnd) / 96.0);
        AppWindow.Resize(new SizeInt32((int)Math.Round(1020 * dpiScale), (int)Math.Round(740 * dpiScale)));
        SizeChanged += MainWindow_SizeChanged;

        _settings = _settingsStore.Load();
        AppLogger.VerboseEnabled = _settings.VerboseLogging;
        _sqlite.MarkUnfinishedAsInterrupted();

        _player.Volume = Math.Clamp(_settings.Volume, 0f, 1f);
        if (!string.IsNullOrEmpty(_settings.PreferredDeviceId))
        {
            _player.SelectDevice(_settings.PreferredDeviceId);
        }

        _resCheck = AppPaths.ValidateResources(_settings);
        _client = new CoreSynthesisClient(BuildCoreOptions());
        _client.VerbosePerfReceived += OnVerbosePerfReceived;

        _coord = new PlaybackQueueCoordinator(_client, _player, _sqlite, _sqlite, () => _settings);
        _coord.StateChanged += snap => DispatcherQueue.TryEnqueue(() => RenderSnapshot(snap));
        _coord.ToastRequested += (msg, warn) => DispatcherQueue.TryEnqueue(() => ShowToast(msg, warn));
        _coord.DebugTrace += (cat, msg) => AppLogger.Debug(cat, msg);

        _quickInput = new QuickInputOverlay(
            () => _settings,
            () => _coord.GetSnapshot().PauseReasons,
            () => _coord.GetSnapshot().EngineStatus,
            () => _sqlite.Query(limit: 30),
            text => { AppLogger.LogSynthesisText("quick_overlay", text); return _coord.SubmitAsync(text); },
            ShowToast);

        _hotkeys = new GlobalHotkeyService(_hwnd);
        _hotkeys.HotkeyPressed += OnGlobalHotkeyPressed;

        _tray = new TrayIconService(_hwnd, BuildTrayState);
        _tray.OpenMainWindowRequested += () => DispatcherQueue.TryEnqueue(ShowAndFocus);
        _tray.PauseOrResumeOrRecoverRequested += () => DispatcherQueue.TryEnqueue(HandleTrayPauseOrRecover);
        _tray.SkipRequested += () => _ = _coord.SkipCurrentAsync();
        _tray.StopAllRequested += () => _ = _coord.StopAllAsync();
        _tray.WarmupOrUnloadRequested += () => DispatcherQueue.TryEnqueue(HandleTrayWarmupOrUnload);
        _tray.ExitRequested += () => DispatcherQueue.TryEnqueue(() => _ = ExitApplicationAsync());

        _singleInstance.ActivationRequested += () => DispatcherQueue.TryEnqueue(ShowAndFocus);
        AppWindow.Closing += AppWindow_Closing;

        LoadDevices();
        ApplySettingsToUi();
        ApplyHotkeysFromSettings();
        RefreshLexiconList();
        RefreshHistoryList();
        _isLoadingUi = false;

        _uiTimer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(500) };
        _uiTimer.Tick += UiTimer_Tick;
        _uiTimer.Start();

        _ = InitializeCoreAsync(autoWarmup: !startMinimized);
    }

    private CoreClientOptions BuildCoreOptions() => new()
    {
        CoreExePath = Path.Combine(AppContext.BaseDirectory, "MamboCore.exe"),
        PackDir = _resCheck.ResolvedModelDir,
        OrtDllPath = _resCheck.ResolvedOrtDllPath,
        ExtraDllDir = _resCheck.ResolvedExtraDllDir,
        UseCuda = _settings.ExecutionDevice != ExecutionDeviceMode.Cpu,
        SampleSteps = _settings.SampleSteps is 8 or 16 or 32 ? _settings.SampleSteps : 16,
        CpuThreads = _settings.CpuThreads
    };

    private async Task StartOrRestartCoreAsync(bool autoWarmup)
    {
        if (!_resCheck.IsReady)
        {
            DispatcherQueue.TryEnqueue(() =>
            {
                HomeEngineStatusText.Text = "引擎：等待配置模型包与运行库";
            });
            return;
        }
        DispatcherQueue.TryEnqueue(() =>
        {
            HomeEngineStatusText.Text = "引擎：正在启动核心并预热...";
        });
        try
        {
            await _client.ReconfigureAndStartAsync(BuildCoreOptions());
            if (autoWarmup) await _client.WarmupAsync();
            _lastCoreStatus = await _client.GetStatusAsync();
            AppLogger.Info("Engine", $"Core ready: provider={_lastCoreStatus.ExecutionProvider} pack={_lastCoreStatus.ModelPackId}");
            DispatcherQueue.TryEnqueue(() => RenderSnapshot(_coord.GetSnapshot()));
        }
        catch (Exception ex)
        {
            AppLogger.Error("Engine", "Core start/warmup failed", ex);
            DispatcherQueue.TryEnqueue(() =>
            {
                HomeEngineStatusText.Text = $"引擎启动失败：{ex.Message}";
                ShowToast($"核心启动失败：{ex.Message}", true);
            });
        }
    }

    private async Task InitializeCoreAsync(bool autoWarmup)
    {
        DispatcherQueue.TryEnqueue(() =>
        {
            RefreshSetupWizardUi(autoShowIfMissing: true);
            var prevUpdateErr = UpdateCheckerService.ConsumeLastUpdateError(AppPaths.DataRootDir);
            if (!string.IsNullOrEmpty(prevUpdateErr))
            {
                ShowToast($"上次静默升级未完成：{prevUpdateErr}", true);
                SetUpdateStatusDisplay($"上次升级异常：{prevUpdateErr}", new SolidColorBrush(Color.FromArgb(255, 248, 113, 113)));
            }
        });
        if (_settings.AutoCheckUpdates && !string.IsNullOrWhiteSpace(_settings.UpdateRepo))
        {
            _ = RunUpdateCheckAsync(silentIfUpToDate: true);
        }
        await StartOrRestartCoreAsync(autoWarmup);
    }

    private void ShowSetupPage(bool show)
    {
        PageSetup.Visibility = show ? Visibility.Visible : Visibility.Collapsed;
        MainWorkspaceGrid.Visibility = show ? Visibility.Collapsed : Visibility.Visible;
        AppTitleBar.IsPaneToggleButtonVisible = !show;
        if (show)
        {
            AppTitleBar.Subtitle = "首次环境配置";
            ShowSetupStep(1);
        }
        else
        {
            NavigateTo(_activePage);
        }
    }

    private CancellationTokenSource? _downloadCts;
    private bool _isUpdatingSetupBox;

    private void ShowSetupStep(int step)
    {
        bool isStep1 = step == 1;
        SetupStep1Panel.Visibility = isStep1 ? Visibility.Visible : Visibility.Collapsed;
        SetupStep2Panel.Visibility = isStep1 ? Visibility.Collapsed : Visibility.Visible;
        SetupPageHeading.Text = isStep1 ? "1 · 选择资源目录" : "2 · 在线并行下载";

        var accentBrush = (Brush)Microsoft.UI.Xaml.Application.Current.Resources["AccentFillColorDefaultBrush"];
        var cardBrush = (Brush)Microsoft.UI.Xaml.Application.Current.Resources["CardBackgroundFillColorDefaultBrush"];
        var textOnAccent = (Brush)Microsoft.UI.Xaml.Application.Current.Resources["TextOnAccentFillColorPrimaryBrush"];
        var textNormal = (Brush)Microsoft.UI.Xaml.Application.Current.Resources["TextFillColorPrimaryBrush"];

        SetupStep1Pill.Background = isStep1 ? accentBrush : cardBrush;
        SetupStep1PillText.Foreground = isStep1 ? textOnAccent : textNormal;
        SetupStep1PillText.Opacity = isStep1 ? 1.0 : 0.72;

        SetupStep2Pill.Background = isStep1 ? cardBrush : accentBrush;
        SetupStep2PillText.Foreground = isStep1 ? textNormal : textOnAccent;
        SetupStep2PillText.Opacity = isStep1 ? 0.72 : 1.0;

        if (!isStep1)
        {
            string rootDir = GetEffectiveResourceRoot();
            SetupStep2TargetSummary.Text = $"目标资源目录：{rootDir}（模型 → models\\，运行库 → runtime\\）";
            SetupFinishBtn.Visibility = _resCheck.IsReady ? Visibility.Visible : Visibility.Collapsed;
            _ = RunMirrorLatencyProbeAsync();
        }
    }

    private string GetEffectiveResourceRoot()
    {
        var txt = SetupResourceRootBox?.Text?.Trim();
        return string.IsNullOrWhiteSpace(txt) ? AppPaths.ResolveResourceRootDir(_settings) : txt;
    }

    private (string ModelDir, string RuntimeDir) DeriveDirsFromResourceRoot(string rootDir) =>
        (Path.Combine(rootDir, "models", "voices", "manbo"), Path.Combine(rootDir, "runtime"));

    private void RefreshSetupWizardUi(bool autoShowIfMissing = true)
    {
        string rootDir = AppPaths.ResolveResourceRootDir(_settings);
        _isUpdatingSetupBox = true;
        SetupResourceRootBox.Text = rootDir;
        _isUpdatingSetupBox = false;

        string manifestUrl = string.IsNullOrWhiteSpace(_settings.ResourceManifestUrl)
            ? ResourceDownloaderService.ModelScopeManifestUrl
            : _settings.ResourceManifestUrl;
        SetupManifestUrlBox.Text = manifestUrl;

        EvaluateResourceRootPreview(rootDir);

        if (!_resCheck.IsReady && autoShowIfMissing)
        {
            ShowSetupPage(true);
        }
    }

    private void EvaluateResourceRootPreview(string rootDir)
    {
        var (modelDir, runtimeDir) = DeriveDirsFromResourceRoot(rootDir);
        SetupDerivedModelPathText.Text = modelDir;
        SetupDerivedRuntimePathText.Text = runtimeDir;

        double freeGb = ResourceDownloaderService.GetAvailableDiskSpaceGb(rootDir);
        SetupDiskInfoText.Text = freeGb >= 0 ? $"目标盘可用 {freeGb:F1} GB" : "";

        var probeSettings = new AppSettings { ModelPackDir = modelDir, RuntimeDir = runtimeDir };
        var check = AppPaths.ValidateResources(probeSettings);
        _resCheck = check;

        var okBrush = new SolidColorBrush(Color.FromArgb(255, 76, 195, 138));
        var warnBrush = new SolidColorBrush(Color.FromArgb(255, 248, 113, 113));

        SetupModelStatusText.Text = check.ModelPackReady ? "✓ 已就绪" : "✗ 缺失模型文件";
        SetupModelStatusText.Foreground = check.ModelPackReady ? okBrush : warnBrush;

        SetupRuntimeStatusText.Text = check.RuntimeReady ? "✓ 已就绪" : "✗ 未检测到 onnxruntime.dll";
        SetupRuntimeStatusText.Foreground = check.RuntimeReady ? okBrush : warnBrush;

        if (!check.IsReady)
        {
            SetupMissingText.Text = "检测到资源未就绪：" + string.Join("；", check.MissingItems);
            SetupMissingText.Foreground = warnBrush;
            SetupBackBtn.Visibility = Visibility.Collapsed;
            SetupStep1SaveBtn.Visibility = Visibility.Collapsed;
            SetupGoStep2Btn.Style = (Style)Microsoft.UI.Xaml.Application.Current.Resources["AccentButtonStyle"];
        }
        else
        {
            SetupMissingText.Text = "✓ 模型包与 CUDA 运行库均已就绪，可直接进入主界面。";
            SetupMissingText.Foreground = okBrush;
            SetupBackBtn.Visibility = Visibility.Visible;
            SetupStep1SaveBtn.Visibility = Visibility.Visible;
            SetupGoStep2Btn.Style = (Style)Microsoft.UI.Xaml.Application.Current.Resources["DefaultButtonStyle"];
        }
    }

    private void SetupResourceRootBox_TextChanged(object sender, TextChangedEventArgs e)
    {
        if (_isUpdatingSetupBox) return;
        var rootDir = SetupResourceRootBox.Text.Trim();
        if (!string.IsNullOrEmpty(rootDir))
        {
            EvaluateResourceRootPreview(rootDir);
        }
    }

    private async void BrowseResourceRootBtn_Click(object sender, RoutedEventArgs e)
    {
        var path = await PickFolderAsync();
        if (!string.IsNullOrEmpty(path))
        {
            SetupResourceRootBox.Text = path;
        }
    }

    private void SetupGoStep2Btn_Click(object sender, RoutedEventArgs e)
    {
        string rootDir = GetEffectiveResourceRoot();
        var (modelDir, rtDir) = DeriveDirsFromResourceRoot(rootDir);
        _settings.ModelPackDir = modelDir;
        _settings.RuntimeDir = rtDir;
        _settingsStore.Save(_settings);
        EvaluateResourceRootPreview(rootDir);
        ShowSetupStep(2);
    }

    private void SetupPrevStepBtn_Click(object sender, RoutedEventArgs e)
    {
        ShowSetupStep(1);
    }

    private void SetupProbeBtn_Click(object sender, RoutedEventArgs e)
    {
        _ = RunMirrorLatencyProbeAsync();
    }

    private async Task RunMirrorLatencyProbeAsync()
    {
        var infoBrush = new SolidColorBrush(Color.FromArgb(255, 96, 178, 255));
        var okBrush = new SolidColorBrush(Color.FromArgb(255, 76, 195, 138));
        var warnBrush = new SolidColorBrush(Color.FromArgb(255, 245, 158, 11));

        SetupProbeBtn.IsEnabled = false;
        SetupProbeStatusText.Foreground = infoBrush;
        SetupProbeStatusText.Text = "正在并发检测各线路延迟...";

        try
        {
            var modelTask = ResourceDownloaderService.ProbeModelMirrorsAsync();
            var rtTask = ResourceDownloaderService.ProbeRuntimeMirrorsAsync();
            await Task.WhenAll(modelTask, rtTask);
            var modelRes = modelTask.Result;
            var rtRes = rtTask.Result;

            static string Fmt(MirrorProbeResult r) => r.Reachable ? $"{r.Label} ({r.LatencyMs} ms)" : $"{r.Label} (超时)";
            foreach (var r in modelRes)
            {
                if (r.Id == "ms") MirrorItemMs.Content = Fmt(r);
                else if (r.Id == "hfm") MirrorItemHfm.Content = Fmt(r);
                else if (r.Id == "hf") MirrorItemHf.Content = Fmt(r);
            }
            foreach (var r in rtRes)
            {
                if (r.Id == "tuna") RtItemTuna.Content = Fmt(r);
                else if (r.Id == "tencent") RtItemTencent.Content = Fmt(r);
                else if (r.Id == "aliyun") RtItemAliyun.Content = Fmt(r);
                else if (r.Id == "huawei") RtItemHuawei.Content = Fmt(r);
                else if (r.Id == "ustc") RtItemUstc.Content = Fmt(r);
                else if (r.Id == "bfsu") RtItemBfsu.Content = Fmt(r);
                else if (r.Id == "pypi") RtItemPypi.Content = Fmt(r);
            }

            var bestModel = modelRes.Where(r => r.Reachable).OrderBy(r => r.LatencyMs).FirstOrDefault();
            var bestRt = rtRes.Where(r => r.Reachable).OrderBy(r => r.LatencyMs).FirstOrDefault();

            if (!_isSetupDownloading)
            {
                if (bestModel != null)
                {
                    int mIdx = bestModel.Id == "ms" ? 0 : bestModel.Id == "hfm" ? 1 : 2;
                    SetupMirrorCombo.SelectedIndex = -1;
                    SetupMirrorCombo.SelectedIndex = mIdx;
                    SetupManifestUrlBox.Text = bestModel.Url;
                }
                if (bestRt != null)
                {
                    int rIdx = bestRt.Id switch
                    {
                        "tuna" => 0,
                        "tencent" => 1,
                        "aliyun" => 2,
                        "huawei" => 3,
                        "ustc" => 4,
                        "bfsu" => 5,
                        "pypi" => 6,
                        _ => 0
                    };
                    SetupRuntimeMirrorCombo.SelectedIndex = -1;
                    SetupRuntimeMirrorCombo.SelectedIndex = rIdx;
                }
            }

            if (bestModel != null && bestRt != null)
            {
                SetupProbeStatusText.Foreground = okBrush;
                SetupProbeStatusText.Text = _isSetupDownloading
                    ? $"✓ 测速完成：最快 {bestModel.Label} ({bestModel.LatencyMs} ms) + {bestRt.Label} ({bestRt.LatencyMs} ms)（切源后可点「换源并续传」）"
                    : $"✓ 已自动优选：{bestModel.Label} ({bestModel.LatencyMs} ms) + {bestRt.Label} ({bestRt.LatencyMs} ms)";
            }
            else
            {
                SetupProbeStatusText.Foreground = warnBrush;
                SetupProbeStatusText.Text = "部分线路测速超时，可手动切换源或重试";
            }
        }
        catch (Exception ex)
        {
            SetupProbeStatusText.Foreground = warnBrush;
            SetupProbeStatusText.Text = $"测速异常：{ex.Message}";
        }
        finally
        {
            SetupProbeBtn.IsEnabled = true;
        }
    }

    private bool _isSetupDownloading;
    private bool _switchMirrorRequested;
    private string _activeDownloadModelUrl = "";
    private string _activeDownloadRtMirrorId = "";

    private void SetupMirrorCombo_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (SetupManifestUrlBox == null) return;
        if (SetupMirrorCombo.SelectedItem is ComboBoxItem item && item.Tag is string tag)
        {
            if (tag == "ms") SetupManifestUrlBox.Text = ResourceDownloaderService.ModelScopeManifestUrl;
            else if (tag == "hfm") SetupManifestUrlBox.Text = ResourceDownloaderService.HfMirrorManifestUrl;
            else if (tag == "hf") SetupManifestUrlBox.Text = ResourceDownloaderService.HuggingFaceManifestUrl;
        }
        UpdateSwitchMirrorButtonState();
    }

    private void SetupRuntimeMirrorCombo_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        UpdateSwitchMirrorButtonState();
    }

    private void UpdateSwitchMirrorButtonState()
    {
        if (!_isSetupDownloading || SetupSwitchMirrorBtn == null) return;
        string curModelUrl = SetupManifestUrlBox.Text.Trim();
        string curRtId = GetSelectedRuntimeMirrorId();
        bool changed = !curModelUrl.Equals(_activeDownloadModelUrl, StringComparison.OrdinalIgnoreCase)
            || !curRtId.Equals(_activeDownloadRtMirrorId, StringComparison.OrdinalIgnoreCase);
        SetupSwitchMirrorBtn.Visibility = changed ? Visibility.Visible : Visibility.Collapsed;
    }

    private string GetSelectedRuntimeMirrorId() =>
        SetupRuntimeMirrorCombo.SelectedItem is ComboBoxItem rtItem && rtItem.Tag is string id && !string.IsNullOrWhiteSpace(id)
            ? id
            : "tuna";

    private void SetupCancelDownloadBtn_Click(object sender, RoutedEventArgs e)
    {
        _switchMirrorRequested = false;
        _downloadCts?.Cancel();
        SetupCancelDownloadBtn.IsEnabled = false;
        SetupSwitchMirrorBtn.Visibility = Visibility.Collapsed;
        SetupDownloadStatus.Foreground = new SolidColorBrush(Color.FromArgb(255, 245, 158, 11));
        SetupDownloadStatus.Text = "正在停止下载（已保留 .part/.seg 断点缓存，可随时换源或续传）...";
    }

    private void SetupSwitchMirrorBtn_Click(object sender, RoutedEventArgs e)
    {
        if (!_isSetupDownloading) return;
        _switchMirrorRequested = true;
        SetupSwitchMirrorBtn.Visibility = Visibility.Collapsed;
        SetupCancelDownloadBtn.IsEnabled = false;
        SetupDownloadStatus.Foreground = new SolidColorBrush(Color.FromArgb(255, 96, 178, 255));
        SetupDownloadStatus.Text = "正在切换下载源并保留断点续传...";
        _downloadCts?.Cancel();
    }

    private void OpenSetupWizardBtn_Click(object sender, RoutedEventArgs e)
    {
        _resCheck = AppPaths.ValidateResources(_settings);
        RefreshSetupWizardUi(autoShowIfMissing: false);
        ShowSetupPage(true);
    }

    private void SetupBackBtn_Click(object sender, RoutedEventArgs e)
    {
        ShowSetupPage(false);
    }

    private async Task<string?> PickFolderAsync()
    {
        var picker = new FolderPicker();
        picker.FileTypeFilter.Add("*");
        WinRT.Interop.InitializeWithWindow.Initialize(picker, _hwnd);
        var folder = await picker.PickSingleFolderAsync();
        return folder?.Path;
    }

    private async void SetupDownloadBtn_Click(object sender, RoutedEventArgs e)
    {
        await RunSetupDownloadAsync();
    }

    private async Task RunSetupDownloadAsync()
    {
        var url = string.IsNullOrWhiteSpace(SetupManifestUrlBox.Text)
            ? ResourceDownloaderService.ModelScopeManifestUrl
            : SetupManifestUrlBox.Text.Trim();
        SetupManifestUrlBox.Text = url;

        string rootDir = GetEffectiveResourceRoot();
        var (modelDir, rtDir) = DeriveDirsFromResourceRoot(rootDir);

        _settings.ModelPackDir = modelDir;
        _settings.RuntimeDir = rtDir;
        _settings.ResourceManifestUrl = url;
        _settingsStore.Save(_settings);
        _resCheck = AppPaths.ValidateResources(_settings);

        bool needModel = !_resCheck.ModelPackReady;
        bool needRuntime = !_resCheck.RuntimeReady;
        var okBrush = new SolidColorBrush(Color.FromArgb(255, 76, 195, 138));
        var errBrush = new SolidColorBrush(Color.FromArgb(255, 248, 113, 113));
        var infoBrush = new SolidColorBrush(Color.FromArgb(255, 96, 178, 255));

        if (!needModel && !needRuntime)
        {
            SetupDownloadStatus.Foreground = okBrush;
            SetupDownloadStatus.Text = "✓ 目标资源目录的模型包与运行库均已就绪，无需重复下载。";
            SetupFinishBtn.Visibility = Visibility.Visible;
            return;
        }

        string rtMirrorId = GetSelectedRuntimeMirrorId();
        var rtFlavor = (SetupRuntimeFlavorCombo.SelectedItem is ComboBoxItem flItem && flItem.Tag as string == "cpu")
            ? RuntimePackageFlavor.CpuOnly
            : RuntimePackageFlavor.CudaGpu;

        if (rtFlavor == RuntimePackageFlavor.CpuOnly && _settings.ExecutionDevice != ExecutionDeviceMode.Cpu)
        {
            _settings.ExecutionDevice = ExecutionDeviceMode.Cpu;
            _settings.SampleSteps = 8;
            _settingsStore.Save(_settings);
        }

        _downloadCts?.Dispose();
        _downloadCts = new CancellationTokenSource();
        _isSetupDownloading = true;
        _switchMirrorRequested = false;
        _activeDownloadModelUrl = url;
        _activeDownloadRtMirrorId = rtMirrorId;

        SetupDownloadBtn.IsEnabled = false;
        SetupPrevStepBtn.IsEnabled = false;
        SetupRuntimeFlavorCombo.IsEnabled = false;
        SetupCancelDownloadBtn.IsEnabled = true;
        SetupCancelDownloadBtn.Visibility = Visibility.Visible;
        SetupSwitchMirrorBtn.Visibility = Visibility.Collapsed;
        SetupDownloadStatus.Foreground = infoBrush;

        var prog = new Progress<DownloadProgress>(p =>
        {
            SetupDownloadProgress.Value = p.Percent;
            SetupDownloadStatus.Text = p.StatusText;
        });

        bool shouldRestartWithNewMirror = false;
        try
        {
            await ResourceDownloaderService.DownloadAllNeededInParallelAsync(
                url, modelDir, rtDir, needModel, needRuntime, rtMirrorId, prog, _downloadCts.Token, rtFlavor);
            EvaluateResourceRootPreview(rootDir);
            SetupDownloadStatus.Foreground = _resCheck.IsReady ? okBrush : errBrush;
            SetupDownloadStatus.Text = _resCheck.IsReady
                ? "✓ 全部资源并行下载、SHA-256 校验与解压完成！点击「完成并进入主界面」即可开始使用。"
                : "下载已完成，但仍有文件缺失，请返回上一步检查目录。";
            SetupFinishBtn.Visibility = _resCheck.IsReady ? Visibility.Visible : Visibility.Collapsed;
            SetupDownloadBtn.Content = "开始并行下载";
        }
        catch (OperationCanceledException)
        {
            if (_switchMirrorRequested)
            {
                shouldRestartWithNewMirror = true;
            }
            else
            {
                SetupDownloadStatus.Foreground = new SolidColorBrush(Color.FromArgb(255, 245, 158, 11));
                SetupDownloadStatus.Text = "已停止下载（已保留 .part/.seg 断点缓存，切换上方镜像源后点击「继续下载」即可续传）。";
                SetupDownloadBtn.Content = "继续下载（断点续传）";
            }
        }
        catch (Exception ex)
        {
            SetupDownloadStatus.Foreground = errBrush;
            SetupDownloadStatus.Text = $"下载失败：{ex.Message}（可切换上方模型源或 Python 源后点「继续下载」重试）";
            SetupDownloadBtn.Content = "继续下载（断点续传）";
        }
        finally
        {
            _isSetupDownloading = false;
            _switchMirrorRequested = false;
            SetupDownloadBtn.IsEnabled = true;
            SetupPrevStepBtn.IsEnabled = true;
            SetupRuntimeFlavorCombo.IsEnabled = true;
            SetupCancelDownloadBtn.Visibility = Visibility.Collapsed;
            SetupSwitchMirrorBtn.Visibility = Visibility.Collapsed;
        }

        if (shouldRestartWithNewMirror)
        {
            await RunSetupDownloadAsync();
        }
    }

    private void SetupSaveVerifyBtn_Click(object sender, RoutedEventArgs e)
    {
        string rootDir = GetEffectiveResourceRoot();
        var (modelDir, rtDir) = DeriveDirsFromResourceRoot(rootDir);
        _settings.ModelPackDir = modelDir;
        _settings.RuntimeDir = rtDir;
        _settings.ResourceManifestUrl = SetupManifestUrlBox.Text.Trim();
        _settingsStore.Save(_settings);
        EvaluateResourceRootPreview(rootDir);
        if (_resCheck.IsReady)
        {
            ShowSetupPage(false);
            ShowToast("模型与运行库校验通过，正在自动启动并预热引擎...", false);
            _ = StartOrRestartCoreAsync(autoWarmup: true);
        }
        else
        {
            ShowToast("仍有资源缺失，请先完成在线下载或选择包含资源的目录。", true);
        }
    }

    private UpdateCheckResult? _latestUpdate;
    private CancellationTokenSource? _upgradeCts;
    private bool _isUpgrading;

    private async void CheckUpdateBtn_Click(object sender, RoutedEventArgs e) => await RunUpdateCheckAsync(silentIfUpToDate: false);

    private void CancelUpgradeBtn_Click(object sender, RoutedEventArgs e)
    {
        _upgradeCts?.Cancel();
        SetUpdateStatusDisplay("正在取消升级（已保留断点缓存）...", new SolidColorBrush(Color.FromArgb(255, 245, 158, 11)));
    }

    private void SetUpdateProgressDisplay(bool visible, double percent = 0)
    {
        var vis = visible ? Visibility.Visible : Visibility.Collapsed;
        HelpUpdateProgress.Visibility = vis;
        SettingsUpdateProgress.Visibility = vis;
        HelpUpdateProgress.Value = percent;
        SettingsUpdateProgress.Value = percent;
    }

    private void SetUpdateStatusDisplay(string text, SolidColorBrush? brush = null)
    {
        UpdateStatusText.Text = text;
        UpdateStatusText.Visibility = Visibility.Visible;
        SettingsUpdateStatusText.Text = text;
        SettingsUpdateStatusText.Visibility = Visibility.Visible;
        if (brush != null)
        {
            UpdateStatusText.Foreground = brush;
            SettingsUpdateStatusText.Foreground = brush;
        }
    }

    private async Task RunUpdateCheckAsync(bool silentIfUpToDate)
    {
        var infoBrush = new SolidColorBrush(Color.FromArgb(255, 96, 178, 255));
        var okBrush = new SolidColorBrush(Color.FromArgb(255, 76, 195, 138));
        var errBrush = new SolidColorBrush(Color.FromArgb(255, 248, 113, 113));

        DispatcherQueue.TryEnqueue(() =>
        {
            CheckUpdateBtn.IsEnabled = false;
            SettingsCheckUpdateBtn.IsEnabled = false;
            if (!silentIfUpToDate)
            {
                SetUpdateStatusDisplay("正在检查 GitHub Releases...", infoBrush);
            }
        });
        string repo = string.IsNullOrWhiteSpace(_settings.UpdateRepo) ? "TONY-All/MamboTTS-Live" : _settings.UpdateRepo;
        var res = await UpdateCheckerService.CheckGitHubReleaseAsync(repo, _settings.LastUpdateETag, AppPaths.DataRootDir);
        if (res.Ok && !string.IsNullOrWhiteSpace(res.ETag) && res.ETag != _settings.LastUpdateETag)
        {
            _settings.LastUpdateETag = res.ETag;
            _settingsStore.Save(_settings);
        }

        DispatcherQueue.TryEnqueue(async () =>
        {
            CheckUpdateBtn.IsEnabled = true;
            SettingsCheckUpdateBtn.IsEnabled = true;
            if (!res.Ok)
            {
                if (!silentIfUpToDate)
                {
                    SetUpdateStatusDisplay($"检查更新失败：{res.Error}", errBrush);
                    if (!string.IsNullOrEmpty(res.ReleaseUrl))
                    {
                        _latestReleaseUrl = res.ReleaseUrl;
                        OpenReleaseBtn.Visibility = Visibility.Visible;
                    }
                }
                return;
            }
            if (res.HasUpdate)
            {
                // Respect "Skip this version" only for automatic startup checks
                if (silentIfUpToDate && res.LatestVersion.Equals(_settings.IgnoredUpdateVersion, StringComparison.OrdinalIgnoreCase))
                {
                    return;
                }

                _latestUpdate = res;
                _latestReleaseUrl = res.ReleaseUrl;
                bool canSilent = res.CanSilentUpgrade(AppPaths.IsPortable);
                SetUpdateStatusDisplay($"✓ 发现新版本 v{res.LatestVersion}（当前 v{res.CurrentVersion}）", okBrush);
                OpenReleaseBtn.Visibility = Visibility.Visible;
                HelpSilentUpgradeBtn.Visibility = canSilent ? Visibility.Visible : Visibility.Collapsed;
                SettingsSilentUpgradeBtn.Visibility = canSilent ? Visibility.Visible : Visibility.Collapsed;
                ShowToast($"发现新版本 v{res.LatestVersion}，可点击「立即静默升级」", false);

                if (Content?.XamlRoot != null)
                {
                    string notes = string.IsNullOrWhiteSpace(res.ReleaseNotes)
                        ? "（暂无更新说明）"
                        : (res.ReleaseNotes.Length > 400 ? res.ReleaseNotes[..400] + "…" : res.ReleaseNotes);
                    var dlg = new ContentDialog
                    {
                        Title = $"发现新版本 v{res.LatestVersion}",
                        Content = $"当前版本：v{res.CurrentVersion}\n升级模式：{(AppPaths.IsPortable ? "便携版（原子目录切换 + 失败自动回滚，保留 data / models / runtime）" : "安装版（强 SHA-256 校验 + 静默覆盖升级，保留用户数据）")}\n\n{notes}",
                        PrimaryButtonText = canSilent ? "立即静默升级" : "前往下载",
                        SecondaryButtonText = "跳过此版本",
                        CloseButtonText = "稍后再说",
                        DefaultButton = ContentDialogButton.Primary,
                        XamlRoot = Content.XamlRoot
                    };
                    var choice = await dlg.ShowAsync();
                    if (choice == ContentDialogResult.Primary)
                    {
                        if (canSilent) await StartSilentUpgradeAsync(res);
                        else OpenReleaseBtn_Click(this, new RoutedEventArgs());
                    }
                    else if (choice == ContentDialogResult.Secondary)
                    {
                        _settings.IgnoredUpdateVersion = res.LatestVersion;
                        _settingsStore.Save(_settings);
                        SetUpdateStatusDisplay($"已跳过 v{res.LatestVersion}（自动检查不再提示，仍可随时手动升级）", infoBrush);
                    }
                }
            }
            else if (!silentIfUpToDate)
            {
                SetUpdateStatusDisplay($"✓ 当前已是最新版本（v{res.CurrentVersion}）", okBrush);
                OpenReleaseBtn.Visibility = Visibility.Collapsed;
                HelpSilentUpgradeBtn.Visibility = Visibility.Collapsed;
                SettingsSilentUpgradeBtn.Visibility = Visibility.Collapsed;
            }
        });
    }

    private async void SilentUpgradeBtn_Click(object sender, RoutedEventArgs e)
    {
        if (_latestUpdate != null)
        {
            await StartSilentUpgradeAsync(_latestUpdate);
        }
    }

    private async Task StartSilentUpgradeAsync(UpdateCheckResult update)
    {
        if (_isUpgrading) return;
        _isUpgrading = true;
        _upgradeCts?.Dispose();
        _upgradeCts = new CancellationTokenSource();

        var infoBrush = new SolidColorBrush(Color.FromArgb(255, 96, 178, 255));
        var errBrush = new SolidColorBrush(Color.FromArgb(255, 248, 113, 113));
        var warnBrush = new SolidColorBrush(Color.FromArgb(255, 245, 158, 11));

        CheckUpdateBtn.IsEnabled = false;
        SettingsCheckUpdateBtn.IsEnabled = false;
        HelpSilentUpgradeBtn.IsEnabled = false;
        SettingsSilentUpgradeBtn.IsEnabled = false;
        HelpCancelUpgradeBtn.Visibility = Visibility.Visible;
        SettingsCancelUpgradeBtn.Visibility = Visibility.Visible;
        SetUpdateProgressDisplay(true, 0);

        var prog = new Progress<DownloadProgress>(p =>
        {
            DispatcherQueue.TryEnqueue(() =>
            {
                SetUpdateProgressDisplay(true, p.Percent);
                SetUpdateStatusDisplay(p.StatusText, infoBrush);
            });
        });

        try
        {
            await UpdateCheckerService.DownloadAndLaunchSilentUpgradeAsync(
                update, AppPaths.IsPortable, AppPaths.PortableRootDir, AppPaths.DataRootDir, prog, _upgradeCts.Token);
            ShowToast($"新版本 v{update.LatestVersion} 校验通过，正在静默升级并重启...", false);
            await Task.Delay(500);
            await ExitApplicationAsync();
        }
        catch (OperationCanceledException)
        {
            SetUpdateStatusDisplay("已取消升级（已保留断点缓存，下次可续传）。", warnBrush);
        }
        catch (Exception ex)
        {
            SetUpdateStatusDisplay($"静默升级失败：{ex.Message}", errBrush);
            ShowToast($"静默升级失败：{ex.Message}", true);
        }
        finally
        {
            _isUpgrading = false;
            CheckUpdateBtn.IsEnabled = true;
            SettingsCheckUpdateBtn.IsEnabled = true;
            HelpSilentUpgradeBtn.IsEnabled = true;
            SettingsSilentUpgradeBtn.IsEnabled = true;
            HelpCancelUpgradeBtn.Visibility = Visibility.Collapsed;
            SettingsCancelUpgradeBtn.Visibility = Visibility.Collapsed;
            SetUpdateProgressDisplay(false, 0);
        }
    }

    private void OpenReleaseBtn_Click(object sender, RoutedEventArgs e)
    {
        if (!string.IsNullOrEmpty(_latestReleaseUrl))
        {
            try { System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo { FileName = _latestReleaseUrl, UseShellExecute = true }); } catch { }
        }
    }

    private void ShowAndFocus() { AppWindow.Show(); Activate(); }

    private void ShowToast(string message, bool isWarning)
    {
        if (_settings.ShowToastOverlay) _toast.Show(message, isWarning, _settings.PlayErrorSound);
    }

    private TrayMenuState BuildTrayState()
    {
        var snap = _coord.GetSnapshot();
        string summary = $"MamboTTS · {MapEngineText(snap.EngineStatus)} · {snap.ActiveDeviceName}";
        if (snap.PauseReasons.IsPaused()) summary += $" ({snap.PauseReasons.ToDisplayText()})";
        bool loaded = snap.EngineStatus is EngineStatus.Ready or EngineStatus.Synthesizing;
        return new TrayMenuState(summary, snap.PauseReasons.IsPaused(), snap.PauseReasons.HasFault(), snap.CanUnloadEngine, loaded);
    }

    private async void HandleTrayPauseOrRecover()
    {
        var snap = _coord.GetSnapshot();
        if (snap.PauseReasons.HasFault())
        {
            var (ok, msg) = await _coord.RecoverFromFaultAsync();
            ShowToast(msg, !ok);
        }
        else if (snap.PauseReasons.HasFlag(PauseReasons.Manual)) _coord.TryResumeManual(false);
        else _coord.PauseManual();
    }

    private async void HandleTrayWarmupOrUnload()
    {
        var snap = _coord.GetSnapshot();
        bool loaded = snap.EngineStatus is EngineStatus.Ready or EngineStatus.Synthesizing;
        if (loaded) { if (snap.CanUnloadEngine) await _client.UnloadAsync(); }
        else if (!_client.IsConnected) await StartOrRestartCoreAsync(autoWarmup: true);
        else await _client.WarmupAsync();
    }

    private void OnGlobalHotkeyPressed(HotkeyAction action)
    {
        DispatcherQueue.TryEnqueue(() =>
        {
            switch (action)
            {
                case HotkeyAction.QuickInput: _quickInput.Toggle(); break;
                case HotkeyAction.SkipCurrent: _ = _coord.SkipCurrentAsync(); break;
                case HotkeyAction.StopAll: _ = _coord.StopAllAsync(); break;
                case HotkeyAction.PauseResume: _coord.ToggleManualPauseFromHotkey(); break;
            }
        });
    }

    private async void UiTimer_Tick(object? sender, object e)
    {
        _tickCount++;
        if (_tickCount % 6 == 0)
        {
            try { _lastCoreStatus = await _client.GetStatusAsync(); } catch { }
        }
        RenderSnapshot(_coord.GetSnapshot());
    }

    private void RenderSnapshot(QueueSnapshot snap)
    {
        string engLabel = MapEngineText(snap.EngineStatus);
        string prov = string.IsNullOrEmpty(snap.ExecutionProvider) ? "" : $" · {snap.ExecutionProvider}";
        HomeEngineStatusText.Text = $"引擎：{engLabel}{prov}";
        HomeFirstChunkText.Text = snap.LastFirstChunkMs > 0 ? $"{snap.LastFirstChunkMs:F0} ms" : "—";
        HomeVramText.Text = _lastCoreStatus != null && _lastCoreStatus.VramTotalMb > 0
            ? $"{_lastCoreStatus.VramUsedMb} / {_lastCoreStatus.VramTotalMb} MiB" : "—";

        if (snap.PauseReasons.HasFault())
        {
            HomeAlertBar.Severity = InfoBarSeverity.Error;
            HomeAlertBar.Title = "异常暂停";
            HomeAlertBar.Message = $"{snap.PauseReasons.ToDisplayText()}。请检查设备或显存后点击「故障恢复」。";
            HomeAlertBar.IsOpen = true;
        }
        else if (snap.IsFallbackToDefault)
        {
            HomeAlertBar.Severity = InfoBarSeverity.Warning;
            HomeAlertBar.Title = "已临时回退到系统默认输出（可能外放）";
            HomeAlertBar.Message = $"实际输出：{snap.ActiveDeviceName}（首选设备暂不可用，原偏好已保留）";
            HomeAlertBar.IsOpen = true;
        }
        else HomeAlertBar.IsOpen = false;

        string pbState = snap.PauseReasons.IsPaused()
            ? $"已暂停（{snap.PauseReasons.ToDisplayText()}）"
            : snap.PlaybackStatus switch
            {
                PlaybackStatus.Playing => "播报中",
                PlaybackStatus.Buffering => "缓冲中",
                PlaybackStatus.Rebuffering => "正在重新缓冲",
                PlaybackStatus.Paused => "已暂停",
                _ => "空闲"
            };
        PlaybackStateText.Text = $"{pbState} · 待播 {snap.PendingMessages.Count} / {snap.MaxPendingCapacity}";
        RecoverBtn.Visibility = snap.PauseReasons.HasFault() ? Visibility.Visible : Visibility.Collapsed;
        PauseResumeBtn.Content = snap.PauseReasons.HasFlag(PauseReasons.Manual) ? "继续" : "暂停";
        PauseResumeBtn.IsEnabled = !snap.PauseReasons.HasFault();

        if (snap.CurrentMessage == null)
        {
            CurrentText.Text = "当前无正在播报的消息";
            CurrentTimeText.Text = "";
            CurrentProgress.Visibility = Visibility.Collapsed;
        }
        else
        {
            var cur = snap.CurrentMessage;
            CurrentText.Text = $"[{cur.Status.ToDisplayText()}] {cur.OriginalText}";
            double playedSec = cur.PlayedSamples / 48000.0;
            CurrentProgress.Visibility = Visibility.Visible;
            if (cur.TotalSamples > 0)
            {
                double totalSec = cur.TotalSamples / 48000.0;
                CurrentProgress.IsIndeterminate = false;
                CurrentProgress.Value = Math.Clamp(playedSec / Math.Max(0.01, totalSec) * 100.0, 0, 100);
                CurrentTimeText.Text = $"{playedSec:F1}s / {totalSec:F1}s";
            }
            else
            {
                CurrentProgress.IsIndeterminate = true;
                CurrentTimeText.Text = $"{playedSec:F1}s";
            }
        }

        PendingListPanel.Children.Clear();
        int warnSec = Math.Max(3, _settings.WaitWarningSeconds);
        for (int i = 0; i < snap.PendingMessages.Count; i++)
        {
            var item = snap.PendingMessages[i];
            bool waitingLong = (DateTimeOffset.Now - item.AcceptedAt).TotalSeconds >= warnSec;
            PendingListPanel.Children.Add(BuildPendingRow(item, i == 0, waitingLong));
        }

        // ---- Engine Dashboard bindings ----
        var okBrush = new SolidColorBrush(Color.FromArgb(255, 76, 195, 138));
        var blueBrush = new SolidColorBrush(Color.FromArgb(255, 96, 178, 255));
        var amberBrush = new SolidColorBrush(Color.FromArgb(255, 245, 158, 11));
        var redBrush = new SolidColorBrush(Color.FromArgb(255, 248, 113, 113));
        var grayBrush = new SolidColorBrush(Color.FromArgb(255, 156, 163, 175));

        EngStatusBadgeText.Text = engLabel;
        EngStatusDot.Fill = snap.EngineStatus switch
        {
            EngineStatus.Ready => okBrush,
            EngineStatus.Synthesizing => blueBrush,
            EngineStatus.WarmingUp or EngineStatus.Unloading => amberBrush,
            EngineStatus.Fault => redBrush,
            _ => grayBrush
        };

        string provFull = string.IsNullOrEmpty(snap.ExecutionProvider) ? (_lastCoreStatus?.ExecutionProvider ?? "") : snap.ExecutionProvider;
        if (provFull.Contains("CUDA", StringComparison.OrdinalIgnoreCase))
        {
            EngKpiBackend.Text = "CUDA";
            EngKpiBackend.Foreground = okBrush;
            EngKpiBackendSub.Text = provFull.Contains("6/6") || provFull.Contains("all 6") ? "NVIDIA GPU · 6/6 模型" : provFull;
        }
        else if (provFull.Contains("CPU", StringComparison.OrdinalIgnoreCase))
        {
            EngKpiBackend.Text = "CPU";
            EngKpiBackend.Foreground = blueBrush;
            EngKpiBackendSub.Text = provFull;
        }
        else
        {
            EngKpiBackend.Text = "—";
            EngKpiBackendSub.Text = "等待引擎预热";
        }

        EngKpiFirstChunk.Text = snap.LastFirstChunkMs > 0 ? $"{snap.LastFirstChunkMs:F0} ms" : "—";
        EngKpiSendToPlay.Text = snap.LastSendToPlayMs > 0 ? $"{snap.LastSendToPlayMs:F0} ms" : "—";
        if (snap.LastRtf > 0)
        {
            EngKpiRtf.Text = $"{snap.LastRtf:F2}×";
            EngKpiRtf.Foreground = snap.LastRtf < 1.0 ? okBrush : amberBrush;
        }
        else
        {
            EngKpiRtf.Text = "—";
        }
        EngKpiStepsSub.Text = $"CFM {_settings.SampleSteps} 步 · 48 kHz";

        if (_lastCoreStatus != null && _lastCoreStatus.VramTotalMb > 0)
        {
            double pct = Math.Clamp(_lastCoreStatus.VramUsedMb * 100.0 / _lastCoreStatus.VramTotalMb, 0, 100);
            EngVramDetailText.Text = $"{_lastCoreStatus.VramUsedMb:N0} / {_lastCoreStatus.VramTotalMb:N0} MiB";
            EngVramPctText.Text = $"{pct:F0}%";
            EngVramBar.Value = pct;
            EngVramBar.Foreground = pct >= 88 ? redBrush : pct >= 70 ? amberBrush : okBrush;
        }
        else if (provFull.Contains("CPU", StringComparison.OrdinalIgnoreCase))
        {
            EngVramDetailText.Text = "CPU 模式（未使用 GPU 显存）";
            EngVramPctText.Text = "0%";
            EngVramBar.Value = 0;
        }
        else
        {
            EngVramDetailText.Text = "—";
            EngVramPctText.Text = "—";
            EngVramBar.Value = 0;
        }

        EngDevicePolicyText.Text = _settings.ExecutionDevice switch
        {
            ExecutionDeviceMode.Cpu => $"仅 CPU（{(_settings.CpuThreads > 0 ? $"{_settings.CpuThreads} 线程" : "自动线程")}）",
            ExecutionDeviceMode.Cuda => "强制 CUDA（NVIDIA GPU）",
            _ => "自动（优先 CUDA，无 N 卡切 CPU）"
        };

        EngModelText.Text = string.IsNullOrEmpty(snap.ModelPackId) ? "manbo-v4-split-p1" : snap.ModelPackId;
        EngPrecisionText.Text = snap.ModelPackId.Contains("fp16", StringComparison.OrdinalIgnoreCase)
            ? "FP16 混合精度（v4 LoRA）"
            : "FP32 + GPT FP16（v4 LoRA）";
        EngProviderText.Text = string.IsNullOrEmpty(provFull) ? "—" : provFull;

        bool coreUp = _lastCoreStatus != null && _lastCoreStatus.CorePid > 0;
        bool workerUp = _lastCoreStatus != null && _lastCoreStatus.WorkerPid > 0;
        EngCoreDot.Fill = coreUp ? okBrush : grayBrush;
        EngCorePidText.Text = coreUp ? $"PID {_lastCoreStatus!.CorePid} · 在线" : "未连接";
        EngWorkerDot.Fill = workerUp ? okBrush : grayBrush;
        EngWorkerPidText.Text = workerUp ? $"PID {_lastCoreStatus!.WorkerPid} · 运行中" : "已释放";

        bool hasFault = !string.IsNullOrEmpty(_lastCoreStatus?.LastError) || snap.PauseReasons.HasFault();
        EngFaultText.Text = hasFault
            ? $"✗ 故障：{_lastCoreStatus?.LastError ?? snap.PauseReasons.ToDisplayText()}"
            : "✓ 引擎运行正常，当前无故障";
        EngFaultText.Foreground = hasFault ? redBrush : okBrush;
        EngRecoverBtn.Visibility = hasFault ? Visibility.Visible : Visibility.Collapsed;
        EngUnloadBtn.IsEnabled = snap.CanUnloadEngine && snap.EngineStatus is EngineStatus.Ready;

        _tray.UpdateTooltip($"MamboTTS Live · {engLabel} · 待播 {snap.PendingMessages.Count}/{snap.MaxPendingCapacity}");
        UpdateInputValidation();
    }
    private Border BuildPendingRow(SpeechMessage msg, bool isFirst, bool waitingLong)
    {
        var grid = new Grid { ColumnSpacing = 8 };
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        string statusTag = msg.Status.ToDisplayText();
        if (waitingLong) statusTag += " · 等待较久";

        var info = new StackPanel { Spacing = 2 };
        info.Children.Add(new TextBlock { Text = msg.OriginalText, TextTrimming = TextTrimming.CharacterEllipsis, FontSize = 13 });
        info.Children.Add(new TextBlock { Text = $"{statusTag} · {msg.Speed:F2}×", FontSize = 11, Opacity = 0.68 });
        Grid.SetColumn(info, 0);
        grid.Children.Add(info);

        var menu = new MenuFlyout();
        if (!isFirst)
        {
            var nextItem = new MenuFlyoutItem { Text = "下一条播" };
            nextItem.Click += async (_, _) => await _coord.PromoteNextUpAsync(msg.Id);
            menu.Items.Add(nextItem);
        }
        var recallItem = new MenuFlyoutItem { Text = "撤回到输入框" };
        recallItem.Click += async (_, _) => await RecallPendingWithConfirmAsync(msg.Id);
        menu.Items.Add(recallItem);

        var moreBtn = new Button { Content = "操作", Flyout = menu, VerticalAlignment = VerticalAlignment.Center };
        Grid.SetColumn(moreBtn, 1);
        grid.Children.Add(moreBtn);

        var cancelBtn = new Button { Content = "取消", VerticalAlignment = VerticalAlignment.Center };
        cancelBtn.Click += async (_, _) => await _coord.CancelPendingAsync(msg.Id);
        Grid.SetColumn(cancelBtn, 2);
        grid.Children.Add(cancelBtn);

        return new Border
        {
            CornerRadius = new CornerRadius(6),
            Padding = new Thickness(10, 6, 10, 6),
            Background = (Microsoft.UI.Xaml.Media.Brush)Microsoft.UI.Xaml.Application.Current.Resources["SubtleFillColorTertiaryBrush"],
            Child = grid
        };
    }

    private async Task RecallPendingWithConfirmAsync(ulong id)
    {
        if (!string.IsNullOrWhiteSpace(InputBox.Text))
        {
            var dlg = new ContentDialog
            {
                Title = "覆盖当前输入框草稿？",
                Content = "输入框中已有未发送文本，撤回该待播项将覆盖当前草稿。",
                PrimaryButtonText = "覆盖并撤回",
                CloseButtonText = "取消",
                XamlRoot = Content.XamlRoot
            };
            if (await dlg.ShowAsync() != ContentDialogResult.Primary) return;
        }
        var orig = await _coord.RecallPendingAsync(id);
        if (orig != null)
        {
            InputBox.Text = orig;
            InputBox.SelectionStart = orig.Length;
            InputBox.Focus(FocusState.Programmatic);
        }
    }

    private void AppTitleBar_PaneToggleRequested(TitleBar sender, object args) => SetSidebarOpen(!_isSidebarOpen);

    private Storyboard? _sidebarAnim;

    private void SetSidebarOpen(bool open)
    {
        if (_isSidebarOpen == open) return;
        _isSidebarOpen = open;

        double curWidth = SidebarPane.ActualWidth > 0 ? SidebarPane.ActualWidth : (open ? 52.0 : 202.0);
        double targetWidth = open ? 202.0 : 52.0;
        var labels = new[] { NavLblLive, NavLblHistory, NavLblLexicon, NavLblEngine, NavLblHelp, NavLblSettings };

        _sidebarAnim?.Stop();
        SidebarPane.Width = curWidth;
        var sb = new Storyboard();
        var ease = new CubicEase { EasingMode = EasingMode.EaseOut };

        var widthAnim = new DoubleAnimation
        {
            From = curWidth,
            To = targetWidth,
            Duration = new Duration(TimeSpan.FromMilliseconds(180)),
            EasingFunction = ease,
            EnableDependentAnimation = true
        };
        sb.Completed += (_, _) => { SidebarPane.Width = targetWidth; };
        Storyboard.SetTarget(widthAnim, SidebarPane);
        Storyboard.SetTargetProperty(widthAnim, "Width");
        sb.Children.Add(widthAnim);

        if (open)
        {
            foreach (var lbl in labels)
            {
                lbl.Visibility = Visibility.Visible;
                lbl.Opacity = 0;
                var opAnim = new DoubleAnimation
                {
                    To = 1.0,
                    BeginTime = TimeSpan.FromMilliseconds(40),
                    Duration = new Duration(TimeSpan.FromMilliseconds(140)),
                    EasingFunction = ease
                };
                Storyboard.SetTarget(opAnim, lbl);
                Storyboard.SetTargetProperty(opAnim, "Opacity");
                sb.Children.Add(opAnim);
            }
        }
        else
        {
            foreach (var lbl in labels)
            {
                var opAnim = new DoubleAnimation
                {
                    To = 0.0,
                    Duration = new Duration(TimeSpan.FromMilliseconds(90)),
                    EasingFunction = ease
                };
                Storyboard.SetTarget(opAnim, lbl);
                Storyboard.SetTargetProperty(opAnim, "Opacity");
                sb.Children.Add(opAnim);
            }
            sb.Completed += (_, _) =>
            {
                if (!_isSidebarOpen)
                {
                    foreach (var lbl in labels) lbl.Visibility = Visibility.Collapsed;
                }
            };
        }

        _sidebarAnim = sb;
        sb.Begin();
    }

    private void MainWindow_SizeChanged(object sender, Microsoft.UI.Xaml.WindowSizeChangedEventArgs args)
    {
        if (args.Size.Width < 720 && _isSidebarOpen) SetSidebarOpen(false);
    }

    private void NavBtn_Click(object sender, RoutedEventArgs e)
    {
        if (sender is Button btn && btn.Tag is string tag) NavigateTo(tag);
    }

    private void NavigateTo(string tag)
    {
        _activePage = tag;
        PageLive.Visibility = tag == "live" ? Visibility.Visible : Visibility.Collapsed;
        PageHistory.Visibility = tag == "history" ? Visibility.Visible : Visibility.Collapsed;
        PageLexicon.Visibility = tag == "lexicon" ? Visibility.Visible : Visibility.Collapsed;
        PageEngine.Visibility = tag == "engine" ? Visibility.Visible : Visibility.Collapsed;
        PageHelp.Visibility = tag == "help" ? Visibility.Visible : Visibility.Collapsed;
        PageSettings.Visibility = tag == "settings" ? Visibility.Visible : Visibility.Collapsed;
        AppTitleBar.Subtitle = tag switch
        {
            "live" => "实时播报",
            "history" => "历史记录",
            "lexicon" => "发音词典",
            "engine" => "引擎状态",
            "help" => "帮助与关于",
            "settings" => "设置",
            _ => ""
        };

        var activeBg = (Microsoft.UI.Xaml.Media.Brush)Microsoft.UI.Xaml.Application.Current.Resources["SubtleFillColorSecondaryBrush"];
        var transparent = new Microsoft.UI.Xaml.Media.SolidColorBrush(Microsoft.UI.Colors.Transparent);
        NavBtnLive.Background = tag == "live" ? activeBg : transparent;
        NavBtnHistory.Background = tag == "history" ? activeBg : transparent;
        NavBtnLexicon.Background = tag == "lexicon" ? activeBg : transparent;
        NavBtnEngine.Background = tag == "engine" ? activeBg : transparent;
        NavBtnHelp.Background = tag == "help" ? activeBg : transparent;
        NavBtnSettings.Background = tag == "settings" ? activeBg : transparent;

        if (tag == "history") RefreshHistoryList();
        if (tag == "lexicon") RefreshLexiconList();
    }

    private void OpenDataDirBtn_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            var dir = AppPaths.DataRootDir;
            Directory.CreateDirectory(dir);
            System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo { FileName = dir, UseShellExecute = true });
        }
        catch { }
    }

    private readonly List<string> _perfTraces = new();

    private void EngVerboseToggle_Toggled(object sender, RoutedEventArgs e)
    {
        if (_isLoadingUi) return;
        bool on = EngVerboseToggle.IsOn;
        _settings.VerboseLogging = on;
        AppLogger.VerboseEnabled = on;
        _settingsStore.Save(_settings);
        EngVerboseCard.Visibility = on ? Visibility.Visible : Visibility.Collapsed;
        AppLogger.Info("Diagnostics", $"Verbose latency profiling {(on ? "ENABLED" : "DISABLED")}");
    }

    private void EngClearPerfBtn_Click(object sender, RoutedEventArgs e)
    {
        _perfTraces.Clear();
        EngPerfLogText.Text = "已清空记录。发送任意播报文本后，此处将实时显示逐阶段耗时明细。";
        EngPerfSummaryText.Text = "等待下一次合成… 详细耗时同步写入 app.log（[DEBUG]）与 core.log（[VERBOSE]）。";
    }

    private void OnVerbosePerfReceived(string json)
    {
        DispatcherQueue.TryEnqueue(() =>
        {
            try
            {
                using var doc = System.Text.Json.JsonDocument.Parse(json);
                var root = doc.RootElement;
                string type = root.TryGetProperty("type", out var tp) ? tp.GetString() ?? "" : "";
                string ts = DateTime.Now.ToString("HH:mm:ss.fff");

                if (type == "clause")
                {
                    ulong msgId = root.GetProperty("msg_id").GetUInt64();
                    int clause = root.GetProperty("clause").GetInt32();
                    int clauses = root.GetProperty("clauses").GetInt32();
                    int chars = root.GetProperty("chars").GetInt32();
                    int phones = root.GetProperty("phones").GetInt32();
                    double fe = root.GetProperty("frontend_ms").GetDouble();
                    double rob = root.GetProperty("roberta_ms").GetDouble();
                    double pre = root.GetProperty("gpt_prefill_ms").GetDouble();
                    double dec = root.GetProperty("gpt_decode_ms").GetDouble();
                    int gptSteps = root.GetProperty("gpt_steps").GetInt32();
                    double encp = root.GetProperty("encp_ms").GetDouble();
                    int melFrames = root.GetProperty("mel_frames").GetInt32();
                    double cfm = root.GetProperty("cfm_ms").GetDouble();
                    int cfmChunks = root.GetProperty("cfm_chunks").GetInt32();
                    int cfmSteps = root.GetProperty("cfm_steps").GetInt32();
                    double hifi = root.GetProperty("hifigan_ms").GetDouble();
                    double post = root.GetProperty("post_ms").GetDouble();
                    double total = Math.Max(0.01, root.GetProperty("total_ms").GetDouble());
                    double audioSec = root.GetProperty("audio_sec").GetDouble();
                    double rtf = root.GetProperty("rtf").GetDouble();

                    // Update proportional bar
                    PerfColFrontend.Width = new GridLength(Math.Max(0.1, fe), GridUnitType.Star);
                    PerfColRoberta.Width = new GridLength(Math.Max(0.1, rob), GridUnitType.Star);
                    PerfColPrefill.Width = new GridLength(Math.Max(0.1, pre), GridUnitType.Star);
                    PerfColDecode.Width = new GridLength(Math.Max(0.1, dec), GridUnitType.Star);
                    PerfColEncp.Width = new GridLength(Math.Max(0.1, encp), GridUnitType.Star);
                    PerfColCfm.Width = new GridLength(Math.Max(0.1, cfm), GridUnitType.Star);
                    PerfColHifi.Width = new GridLength(Math.Max(0.1, hifi), GridUnitType.Star);

                    string Pct(double v) => $"{Math.Round(v / total * 100)}%";
                    string FmtMs(double v) => v >= 100 ? $"{v:F0}ms" : $"{v:F1}ms";
                    PerfLblFrontend.Text = $"前端 {FmtMs(fe)} ({Pct(fe)})";
                    PerfLblRoberta.Text = $"RoBERTa {FmtMs(rob)} ({Pct(rob)})";
                    PerfLblPrefill.Text = $"GPT预填 {FmtMs(pre)} ({Pct(pre)})";
                    PerfLblDecode.Text = $"GPT解码 {FmtMs(dec)} ({Pct(dec)}·{gptSteps}步)";
                    PerfLblEncp.Text = $"SoVITS {FmtMs(encp)} ({Pct(encp)})";
                    PerfLblCfm.Text = $"CFM {FmtMs(cfm)} ({Pct(cfm)}·{cfmSteps}步)";
                    PerfLblHifi.Text = $"HiFi-GAN {FmtMs(hifi)} ({Pct(hifi)})";
                    PerfLblPost.Text = $"后处理 {FmtMs(post)}";

                    double msPerTok = gptSteps > 0 ? dec / gptSteps : 0;
                    EngPerfSummaryText.Text = $"最近分句：#{msgId} ({clause}/{clauses}) · {chars}字/{phones}音素 · GPT {gptSteps}步({msPerTok:F1}ms/tok) · Mel {melFrames}帧 · 总 {total:F1}ms / 音频 {audioSec:F2}s (RTF {rtf:F2})";

                    string line = $"[{ts}] #{msgId} [{clause}/{clauses}] {chars}字/{phones}ph | 总={total:F1}ms 音频={audioSec:F2}s RTF={rtf:F2} | FE={fe:F1} RoBERTa={rob:F1} Pre={pre:F1} Dec={dec:F1}({gptSteps}t) Encp={encp:F1} CFM={cfm:F1}({cfmSteps}s×{cfmChunks}) HiFi={hifi:F1}";
                    _perfTraces.Insert(0, line);
                }
                else if (type == "summary")
                {
                    ulong msgId = root.GetProperty("msg_id").GetUInt64();
                    int clauses = root.GetProperty("clauses").GetInt32();
                    double fc = root.GetProperty("first_chunk_ms").GetDouble();
                    double tot = root.GetProperty("total_synth_ms").GetDouble();
                    double sec = root.GetProperty("audio_sec").GetDouble();
                    double rtf = root.GetProperty("rtf").GetDouble();
                    uint frames = root.GetProperty("pcm_frames").GetUInt32();
                    string line = $"[{ts}] #{msgId} [汇总] {clauses}句 | 首包={fc:F1}ms 总合成={tot:F1}ms 音频={sec:F2}s RTF={rtf:F2} PCM帧={frames}";
                    _perfTraces.Insert(0, line);
                }

                if (_perfTraces.Count > 30) _perfTraces.RemoveRange(30, _perfTraces.Count - 30);
                if (_perfTraces.Count > 0) EngPerfLogText.Text = string.Join(Environment.NewLine, _perfTraces);
            }
            catch { }
        });
    }

    private void OpenLogsDirBtn_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            var dir = AppPaths.LogsDir;
            System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo { FileName = dir, UseShellExecute = true });
        }
        catch { }
    }

    private async void ExportSanitizedLogsBtn_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            var picker = new FileSavePicker
            {
                SuggestedStartLocation = PickerLocationId.Desktop,
                SuggestedFileName = $"MamboTTS-Live-logs-{DateTime.Now:yyyyMMdd-HHmmss}"
            };
            picker.FileTypeChoices.Add("ZIP 脱敏日志包", new List<string> { ".zip" });
            WinRT.Interop.InitializeWithWindow.Initialize(picker, _hwnd);
            var file = await picker.PickSaveFileAsync();
            if (file == null) return;

            string envSummary = $"ExecutionDevice={_settings.ExecutionDevice}\nSampleSteps={_settings.SampleSteps}\nCpuThreads={_settings.CpuThreads}\nProvider={_lastCoreStatus?.ExecutionProvider ?? "N/A"}\nResourcesReady={_resCheck.IsReady}";
            AppLogger.ExportSanitizedLogsZip(file.Path, envSummary);
            AppLogger.Info("Logs", $"Exported sanitized log bundle to {file.Path}");
            ShowToast($"已导出脱敏日志：{Path.GetFileName(file.Path)}", false);
        }
        catch (Exception ex)
        {
            AppLogger.Error("Logs", "Export sanitized logs failed", ex);
            ShowToast($"导出日志失败：{ex.Message}", true);
        }
    }

    private void HomeEngineStatusLink_Click(object sender, RoutedEventArgs e) => NavigateTo("engine");
    private void InputBox_TextChanged(object sender, TextChangedEventArgs e) => UpdateInputValidation();

    private void UpdateInputValidation()
    {
        string text = InputBox.Text.Trim();
        int g = GraphemeHelper.CountGraphemes(text);
        int max = _settings.MaxGraphemeLength;
        bool over = g > max;
        bool empty = string.IsNullOrEmpty(text);
        InputHintText.Text = over
            ? $"超出上限：{g} / {max} 字（不自动截断，请删减后再发）"
            : $"{g} / {max} 字 · Enter 发送 · Shift+Enter 换行";
        SendBtn.IsEnabled = !empty && !over;
    }

    private async void InputBox_PreviewKeyDown(object sender, KeyRoutedEventArgs e)
    {
        if (e.Key == VirtualKey.Enter)
        {
            var shift = InputKeyboardSource.GetKeyStateForCurrentThread(VirtualKey.Shift).HasFlag(CoreVirtualKeyStates.Down);
            if (!shift) { e.Handled = true; await SendFromMainInputAsync(); }
        }
    }

    private async void SendBtn_Click(object sender, RoutedEventArgs e) => await SendFromMainInputAsync();

    private async Task SendFromMainInputAsync()
    {
        var text = InputBox.Text.Trim();
        if (string.IsNullOrEmpty(text)) return;
        AppLogger.LogSynthesisText("main_input", text);
        var res = await _coord.SubmitAsync(text);
        if (!res.Accepted)
        {
            AppLogger.Warn("Synth", $"Rejected: {res.ErrorReason}");
            InputHintText.Text = res.ErrorReason;
            ShowToast(res.ErrorReason, true);
            return;
        }
        InputBox.Text = "";
        UpdateInputValidation();
    }

    private void QuickInputTestBtn_Click(object sender, RoutedEventArgs e) => _quickInput.Toggle();
    private void PauseResumeBtn_Click(object sender, RoutedEventArgs e)
    {
        if (_coord.GetSnapshot().PauseReasons.HasFlag(PauseReasons.Manual)) _coord.TryResumeManual(false);
        else _coord.PauseManual();
    }
    private async void SkipBtn_Click(object sender, RoutedEventArgs e) => await _coord.SkipCurrentAsync();
    private async void StopAllBtn_Click(object sender, RoutedEventArgs e) => await _coord.StopAllAsync();
    private async void WarmupBtn_Click(object sender, RoutedEventArgs e)
    {
        _resCheck = AppPaths.ValidateResources(_settings);
        await StartOrRestartCoreAsync(autoWarmup: true);
    }
    private async void UnloadBtn_Click(object sender, RoutedEventArgs e) => await _client.UnloadAsync();
    private async void RecoverBtn_Click(object sender, RoutedEventArgs e)
    {
        var (ok, msg) = await _coord.RecoverFromFaultAsync();
        ShowToast(msg, !ok);
    }

    private bool _syncingAudioUi;

    private void LoadDevices()
    {
        _syncingAudioUi = true;
        try
        {
            _devices = _player.EnumerateOutputDevices();
            var names = _devices.Select(d => d.Name).ToList();
            DeviceCombo.ItemsSource = names;
            SetDeviceCombo.ItemsSource = names;
            int idx = 0;
            if (!string.IsNullOrEmpty(_settings.PreferredDeviceId))
            {
                int found = _devices.ToList().FindIndex(d => d.Id == _settings.PreferredDeviceId);
                if (found >= 0) idx = found;
            }
            DeviceCombo.SelectedIndex = idx;
            SetDeviceCombo.SelectedIndex = idx;
            UpdateAudioRouteHint();
        }
        finally { _syncingAudioUi = false; }
    }

    private void RefreshDevicesBtn_Click(object sender, RoutedEventArgs e) => LoadDevices();

    private void DeviceCombo_SelectionChanged(object sender, SelectionChangedEventArgs e) => ApplyDeviceSelection(DeviceCombo.SelectedIndex);
    private void SetDeviceCombo_SelectionChanged(object sender, SelectionChangedEventArgs e) => ApplyDeviceSelection(SetDeviceCombo.SelectedIndex);

    private void ApplyDeviceSelection(int idx)
    {
        if (_isLoadingUi || _syncingAudioUi) return;
        if (idx < 0 || idx >= _devices.Count) return;
        var dev = _devices[idx];
        _syncingAudioUi = true;
        try
        {
            if (_player.SelectDevice(dev.Id))
            {
                _settings.PreferredDeviceId = dev.Id;
                _settingsStore.Save(_settings);
                DeviceCombo.SelectedIndex = idx;
                SetDeviceCombo.SelectedIndex = idx;
                UpdateAudioRouteHint();
            }
            else
            {
                ShowToast($"无法打开设备：{dev.Name}，已保留原输出", true);
            }
        }
        finally { _syncingAudioUi = false; }
    }

    private void UpdateAudioRouteHint()
    {
        if (SetAudioRouteHint == null) return;
        string fb = _player.IsFallbackToDefault ? "（已临时回退到系统默认，可能外放）" : "";
        SetAudioRouteHint.Text = $"当前实际输出：{_player.ActiveDeviceName}{fb}";
    }

    private void SpeedSlider_ValueChanged(object sender, Microsoft.UI.Xaml.Controls.Primitives.RangeBaseValueChangedEventArgs e) => ApplySpeedValue(e.NewValue);
    private void SetSpeedSlider_ValueChanged(object sender, Microsoft.UI.Xaml.Controls.Primitives.RangeBaseValueChangedEventArgs e) => ApplySpeedValue(e.NewValue);

    private void ApplySpeedValue(double val)
    {
        if (SpeedText != null) SpeedText.Text = $"{val:F2}×";
        if (SetSpeedText != null) SetSpeedText.Text = $"{val:F2}×";
        if (_isLoadingUi || _syncingAudioUi) return;
        _syncingAudioUi = true;
        try
        {
            if (Math.Abs(SpeedSlider.Value - val) > 0.001) SpeedSlider.Value = val;
            if (Math.Abs(SetSpeedSlider.Value - val) > 0.001) SetSpeedSlider.Value = val;
            _settings.Speed = (float)Math.Round(val, 2);
            _settingsStore.Save(_settings);
        }
        finally { _syncingAudioUi = false; }
    }

    private void VolumeSlider_ValueChanged(object sender, Microsoft.UI.Xaml.Controls.Primitives.RangeBaseValueChangedEventArgs e) => ApplyVolumeValue(e.NewValue);
    private void SetVolumeSlider_ValueChanged(object sender, Microsoft.UI.Xaml.Controls.Primitives.RangeBaseValueChangedEventArgs e) => ApplyVolumeValue(e.NewValue);

    private void ApplyVolumeValue(double val)
    {
        if (VolumeText != null) VolumeText.Text = $"{(int)val}%";
        if (SetVolumeText != null) SetVolumeText.Text = $"{(int)val}%";
        _player.Volume = (float)(val / 100.0);
        if (_isLoadingUi || _syncingAudioUi) return;
        _syncingAudioUi = true;
        try
        {
            if (Math.Abs(VolumeSlider.Value - val) > 0.1) VolumeSlider.Value = val;
            if (Math.Abs(SetVolumeSlider.Value - val) > 0.1) SetVolumeSlider.Value = val;
            _settings.Volume = _player.Volume;
            _settingsStore.Save(_settings);
        }
        finally { _syncingAudioUi = false; }
    }

    private void HistoryFilter_Changed(object sender, object e) { if (!_isLoadingUi) RefreshHistoryList(); }

    private void RefreshHistoryList()
    {
        if (HistoryListPanel == null) return;
        string? q = HistorySearchBox?.Text;
        int? days = null;
        if (HistoryDaysCombo?.SelectedItem is ComboBoxItem dItem && int.TryParse(dItem.Tag?.ToString(), out int dVal) && dVal > 0) days = dVal;
        MessageStatus? st = null;
        if (HistoryStatusCombo?.SelectedItem is ComboBoxItem sItem && int.TryParse(sItem.Tag?.ToString(), out int sVal) && sVal >= 0) st = (MessageStatus)sVal;

        var rows = _sqlite.Query(q, st, days, 200);
        HistoryListPanel.Children.Clear();
        if (rows.Count == 0)
        {
            HistoryListPanel.Children.Add(new TextBlock { Text = "暂无匹配的历史记录", Opacity = 0.65, Margin = new Thickness(4) });
            return;
        }
        foreach (var r in rows) HistoryListPanel.Children.Add(BuildHistoryRow(r));
    }

    private Border BuildHistoryRow(HistoryRecord r)
    {
        var grid = new Grid { ColumnSpacing = 8 };
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        string meta = $"{r.AcceptedAt:MM-dd HH:mm:ss} · {r.Status.ToDisplayText()}" +
                      (r.PartiallyPlayed && r.Status != MessageStatus.Completed ? "（部分播出）" : "") +
                      $" · {r.Speed:F2}×";
        var info = new StackPanel { Spacing = 2 };
        info.Children.Add(new TextBlock { Text = r.OriginalText, TextWrapping = TextWrapping.Wrap, FontSize = 13 });
        info.Children.Add(new TextBlock { Text = meta, FontSize = 11, Opacity = 0.68 });
        Grid.SetColumn(info, 0);
        grid.Children.Add(info);

        var btns = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 4, VerticalAlignment = VerticalAlignment.Center };
        var fillBtn = new Button { Content = "回填" };
        fillBtn.Click += (_, _) => { InputBox.Text = r.OriginalText; NavigateTo("live"); InputBox.Focus(FocusState.Programmatic); };
        var resendBtn = new Button { Content = "重发" };
        resendBtn.Click += async (_, _) =>
        {
            var res = await _coord.SubmitAsync(r.OriginalText);
            if (!res.Accepted) ShowToast(res.ErrorReason, true);
            else NavigateTo("live");
        };
        var copyBtn = new Button { Content = "复制" };
        copyBtn.Click += (_, _) => { var dp = new DataPackage(); dp.SetText(r.OriginalText); Clipboard.SetContent(dp); };
        var delBtn = new Button { Content = "删除" };
        delBtn.Click += (_, _) => { _sqlite.Delete(r.Id); RefreshHistoryList(); };
        btns.Children.Add(fillBtn); btns.Children.Add(resendBtn); btns.Children.Add(copyBtn); btns.Children.Add(delBtn);
        Grid.SetColumn(btns, 1);
        grid.Children.Add(btns);

        return new Border
        {
            CornerRadius = new CornerRadius(6),
            Padding = new Thickness(10, 8, 10, 8),
            Background = (Microsoft.UI.Xaml.Media.Brush)Microsoft.UI.Xaml.Application.Current.Resources["CardBackgroundFillColorDefaultBrush"],
            BorderBrush = (Microsoft.UI.Xaml.Media.Brush)Microsoft.UI.Xaml.Application.Current.Resources["CardStrokeColorDefaultBrush"],
            BorderThickness = new Thickness(1),
            Child = grid
        };
    }

    private async void ClearHistoryBtn_Click(object sender, RoutedEventArgs e)
    {
        var dlg = new ContentDialog
        {
            Title = "清空全部历史记录？",
            Content = "此操作不可撤销，不会影响当前正在播报的队列。",
            PrimaryButtonText = "确认清空",
            CloseButtonText = "取消",
            XamlRoot = Content.XamlRoot
        };
        if (await dlg.ShowAsync() == ContentDialogResult.Primary) { _sqlite.ClearAll(); RefreshHistoryList(); }
    }

    private void AddLexiconBtn_Click(object sender, RoutedEventArgs e)
    {
        var src = LexSourceBox.Text.Trim();
        var rd = LexReadingBox.Text.Trim();
        if (string.IsNullOrEmpty(src) || string.IsNullOrEmpty(rd)) return;
        _sqlite.Upsert(0, src, rd);
        LexSourceBox.Text = "";
        LexReadingBox.Text = "";
        RefreshLexiconList();
    }

    private void RefreshLexiconList()
    {
        if (LexiconListPanel == null) return;
        var items = _sqlite.GetAll();
        LexiconListPanel.Children.Clear();
        if (items.Count == 0)
        {
            LexiconListPanel.Children.Add(new TextBlock { Text = "暂无词典条目（例如添加 UE5 → 虚幻引擎五）", Opacity = 0.65, Margin = new Thickness(4) });
            return;
        }
        foreach (var item in items)
        {
            var grid = new Grid { ColumnSpacing = 8 };
            grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            var tb = new TextBlock { Text = $"{item.SourceTerm}  →  {item.ReadingText}", VerticalAlignment = VerticalAlignment.Center, FontSize = 13 };
            Grid.SetColumn(tb, 0);
            grid.Children.Add(tb);
            var del = new Button { Content = "删除" };
            del.Click += (_, _) => { ((ILexiconStore)_sqlite).Delete(item.Id); RefreshLexiconList(); };
            Grid.SetColumn(del, 1);
            grid.Children.Add(del);
            LexiconListPanel.Children.Add(new Border
            {
                CornerRadius = new CornerRadius(6),
                Padding = new Thickness(10, 6, 10, 6),
                Background = (Microsoft.UI.Xaml.Media.Brush)Microsoft.UI.Xaml.Application.Current.Resources["CardBackgroundFillColorDefaultBrush"],
                BorderBrush = (Microsoft.UI.Xaml.Media.Brush)Microsoft.UI.Xaml.Application.Current.Resources["CardStrokeColorDefaultBrush"],
                BorderThickness = new Thickness(1),
                Child = grid
            });
        }
    }

    private void ApplySettingsToUi()
    {
        SpeedSlider.Value = Math.Clamp(_settings.Speed, 0.10, 3.00);
        SetSpeedSlider.Value = SpeedSlider.Value;
        SetSpeedText.Text = $"{_settings.Speed:F2}×";
        SpeedText.Text = $"{_settings.Speed:F2}×";
        VolumeSlider.Value = Math.Round(Math.Clamp(_settings.Volume, 0f, 1f) * 100);
        SetVolumeSlider.Value = VolumeSlider.Value;
        SetVolumeText.Text = $"{(int)VolumeSlider.Value}%";
        VolumeText.Text = $"{(int)VolumeSlider.Value}%";

        SetLaunchAtLogin.IsOn = _settings.LaunchAtLogin;
        SetMinimizeOnClose.IsOn = _settings.MinimizeToTrayOnClose;
        SetThemeCombo.SelectedIndex = _settings.Theme switch { AppThemeMode.Light => 1, AppThemeMode.Dark => 2, _ => 0 };
        ApplyTheme(_settings.Theme);

        SetStepsCombo.SelectedIndex = _settings.SampleSteps switch { 8 => 0, 32 => 2, _ => 1 };
        SetExecutionDeviceCombo.SelectedIndex = _settings.ExecutionDevice switch
        {
            ExecutionDeviceMode.Cpu => 1,
            ExecutionDeviceMode.Cuda => 2,
            _ => 0
        };
        SetCpuThreadsCombo.SelectedIndex = _settings.CpuThreads switch
        {
            4 => 1,
            8 => 2,
            12 => 3,
            16 => 4,
            _ => 0
        };
        SetHkQuickInput.Text = _settings.QuickInputHotkey;
        SetHkSkip.Text = _settings.SkipHotkey;
        SetHkStopAll.Text = _settings.StopAllHotkey;
        SetHkPause.Text = _settings.PauseResumeHotkey;
        SetOverlaySendMode.SelectedIndex = _settings.OverlaySendMode == "CtrlEnterToSend" ? 1 : 0;
        SetOverlayHistoryBrowse.IsOn = _settings.OverlayHistoryBrowseEnabled;
        SetOverlayEscToHide.IsOn = _settings.OverlayEscToHide;
        EngVerboseToggle.IsOn = _settings.VerboseLogging;
        EngVerboseCard.Visibility = _settings.VerboseLogging ? Visibility.Visible : Visibility.Collapsed;

        SetOverlayMargin.Value = Math.Clamp(_settings.OverlayBottomMarginDip, 16, 300);
        SetQueueCap.Value = _settings.MaxPendingCapacity;
        SetMaxLen.Value = _settings.MaxGraphemeLength;
        SetWaitWarn.Value = _settings.WaitWarningSeconds;
        SetShowToast.IsOn = _settings.ShowToastOverlay;
        SetPlayErrorSound.IsOn = _settings.PlayErrorSound;
        AboutVersionText.Text = $"版本：v{UpdateCheckerService.CurrentVersionString}";
        SetupVersionBadgeText.Text = $"v{UpdateCheckerService.CurrentVersionString}";
        AboutDataDirText.Text = $"数据目录：{AppPaths.DataRootDir}";
        AboutModeText.Text = AppPaths.IsPortable ? "运行模式：便携绿色版（检测到 portable.flag）" : "运行模式：标准安装版";
        SetAutoCheckUpdates.IsOn = _settings.AutoCheckUpdates;
    }

    private void SettingsChanged(object sender, object e)
    {
        if (_isLoadingUi) return;
        _settings.LaunchAtLogin = SetLaunchAtLogin.IsOn;
        ApplyLaunchAtLoginRegistry(_settings.LaunchAtLogin);
        _settings.MinimizeToTrayOnClose = SetMinimizeOnClose.IsOn;
        _settings.Theme = SetThemeCombo.SelectedIndex switch { 1 => AppThemeMode.Light, 2 => AppThemeMode.Dark, _ => AppThemeMode.System };
        ApplyTheme(_settings.Theme);
        _settings.SampleSteps = SetStepsCombo.SelectedIndex switch { 0 => 8, 2 => 32, _ => 16 };
        _settings.ExecutionDevice = SetExecutionDeviceCombo.SelectedIndex switch
        {
            1 => ExecutionDeviceMode.Cpu,
            2 => ExecutionDeviceMode.Cuda,
            _ => ExecutionDeviceMode.Auto
        };
        _settings.CpuThreads = SetCpuThreadsCombo.SelectedIndex switch
        {
            1 => 4,
            2 => 8,
            3 => 12,
            4 => 16,
            _ => 0
        };
        _settings.ShowToastOverlay = SetShowToast.IsOn;
        _settings.PlayErrorSound = SetPlayErrorSound.IsOn;
        _settings.OverlaySendMode = SetOverlaySendMode.SelectedIndex == 1 ? "CtrlEnterToSend" : "EnterToSend";
        _settings.OverlayHistoryBrowseEnabled = SetOverlayHistoryBrowse.IsOn;
        _settings.OverlayEscToHide = SetOverlayEscToHide.IsOn;
        _settings.AutoCheckUpdates = SetAutoCheckUpdates.IsOn;
        _settingsStore.Save(_settings);
    }

    private void NumberSettingsChanged(NumberBox sender, NumberBoxValueChangedEventArgs args)
    {
        if (_isLoadingUi || double.IsNaN(args.NewValue)) return;
        _settings.MaxPendingCapacity = Math.Clamp((int)SetQueueCap.Value, 1, 20);
        _settings.MaxGraphemeLength = Math.Clamp((int)SetMaxLen.Value, 10, 500);
        _settings.WaitWarningSeconds = Math.Clamp((int)SetWaitWarn.Value, 3, 60);
        _settings.OverlayBottomMarginDip = Math.Clamp((int)SetOverlayMargin.Value, 16, 300);
        _settingsStore.Save(_settings);
        UpdateInputValidation();
    }

    private void ApplyHotkeysBtn_Click(object sender, RoutedEventArgs e)
    {
        _settings.QuickInputHotkey = SetHkQuickInput.Text.Trim();
        _settings.SkipHotkey = SetHkSkip.Text.Trim();
        _settings.StopAllHotkey = SetHkStopAll.Text.Trim();
        _settings.PauseResumeHotkey = SetHkPause.Text.Trim();
        ApplyHotkeysFromSettings();
        _settingsStore.Save(_settings);
    }

    private void ApplyHotkeysFromSettings()
    {
        SetHkQuickInputSt.Text = FormatHkStatus(_hotkeys.Bind(HotkeyAction.QuickInput, _settings.QuickInputHotkey));
        SetHkSkipSt.Text = FormatHkStatus(_hotkeys.Bind(HotkeyAction.SkipCurrent, _settings.SkipHotkey));
        SetHkStopAllSt.Text = FormatHkStatus(_hotkeys.Bind(HotkeyAction.StopAll, _settings.StopAllHotkey));
        SetHkPauseSt.Text = FormatHkStatus(_hotkeys.Bind(HotkeyAction.PauseResume, _settings.PauseResumeHotkey));
    }

    private static string FormatHkStatus(HotkeyStatus st)
    {
        if (!string.IsNullOrEmpty(st.Error)) return $"冲突/无效：{st.Error}";
        if (string.IsNullOrEmpty(st.Binding)) return "未绑定";
        return st.Registered ? "已注册" : "未生效";
    }

    private void ApplyTheme(AppThemeMode mode)
    {
        if (Content is FrameworkElement fe)
        {
            fe.RequestedTheme = mode switch { AppThemeMode.Light => ElementTheme.Light, AppThemeMode.Dark => ElementTheme.Dark, _ => ElementTheme.Default };
            _quickInput?.ApplyTheme(mode);
        }
    }

    private static void ApplyLaunchAtLoginRegistry(bool enabled)
    {
        try
        {
            using var key = Registry.CurrentUser.OpenSubKey(@"Software\Microsoft\Windows\CurrentVersion\Run", writable: true);
            if (key == null) return;
            const string name = "MamboTTSLive";
            if (enabled) { var exe = Environment.ProcessPath; if (!string.IsNullOrEmpty(exe)) key.SetValue(name, $"\"{exe}\" --minimized"); }
            else key.DeleteValue(name, throwOnMissingValue: false);
        }
        catch { }
    }

    private static string MapEngineText(EngineStatus st) => st switch
    {
        EngineStatus.Unloaded => "未加载",
        EngineStatus.WarmingUp => "预热中",
        EngineStatus.Ready => "就绪",
        EngineStatus.Synthesizing => "合成中",
        EngineStatus.Unloading => "释放中",
        EngineStatus.Fault => "故障",
        _ => st.ToString()
    };

    private void AppWindow_Closing(AppWindow sender, AppWindowClosingEventArgs args)
    {
        if (!_isExiting && _settings.MinimizeToTrayOnClose) { args.Cancel = true; AppWindow.Hide(); return; }
        if (!_isExiting) { args.Cancel = true; _ = ExitApplicationAsync(); }
    }

    [DllImport("user32.dll")] private static extern uint GetDpiForWindow(IntPtr hwnd);

    private async Task ExitApplicationAsync()
    {
        if (_isExiting) return;
        _isExiting = true;
        _uiTimer.Stop();
        try { await _coord.StopAllAsync(); } catch { }
        _hotkeys.Dispose();
        _tray.Dispose();
        _toast.Dispose();
        _quickInput.Dispose();
        _player.Dispose();
        await _client.DisposeAsync();
        _singleInstance.Dispose();
        Close();
    }
}












