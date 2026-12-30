namespace MamboTTS.Domain;

public enum AppThemeMode
{
    System,
    Light,
    Dark
}

public enum ExecutionDeviceMode
{
    Auto, // 优先 CUDA，无 GPU 或加载失败时自动回退 CPU
    Cuda,
    Cpu
}


public sealed class AppSettings
{
    public int SchemaVersion { get; set; } = 1;

    // 1. 常规
    public bool LaunchAtLogin { get; set; } = false;
    public AppThemeMode Theme { get; set; } = AppThemeMode.System;
    public bool MinimizeToTrayOnClose { get; set; } = true;

    // 2. 音频
    public string PreferredDeviceId { get; set; } = "";
    public float Volume { get; set; } = 1.0f; // PRD §3 default 100%
    public float Speed { get; set; } = 1.0f;  // PRD §3 default 1.00x (0.10 - 3.00)
    public int SampleSteps { get; set; } = 16; // Tuned via M4 benchmark (8/16/32)
    public ExecutionDeviceMode ExecutionDevice { get; set; } = ExecutionDeviceMode.Auto;
    public int CpuThreads { get; set; } = 0; // 0 = 自动（按物理核心数）

    // 3. 快捷键
    public string QuickInputHotkey { get; set; } = "Alt+Q";
    public string SkipHotkey { get; set; } = "Alt+X";
    public string StopAllHotkey { get; set; } = "Alt+Shift+X";
    public string PauseResumeHotkey { get; set; } = ""; // PRD §3/UI §3: unbound by default
    public string MouseSideButtonAction { get; set; } = "None"; // None | QuickInput | StopAll
    public string OverlaySendMode { get; set; } = "EnterToSend"; // EnterToSend | CtrlEnterToSend
    public bool OverlayHistoryBrowseEnabled { get; set; } = true;
    public bool OverlayEscToHide { get; set; } = true;

    // 4. 快速输入（已固定独立 WinUI 3 单行胶囊浮窗）
    public int OverlayBottomMarginDip { get; set; } = 64;

    // 5. 播报队列
    public int MaxPendingCapacity { get; set; } = 5;   // PRD §3: 5 pending + 1 current = 6 active
    public int MaxGraphemeLength { get; set; } = 100;  // PRD §3: 100 visible graphemes
    public int WaitWarningSeconds { get; set; } = 10;  // PRD §3: 10s -> "等待较久"

    // 6. 通知
    public bool ShowToastOverlay { get; set; } = true;
    public bool PlayErrorSound { get; set; } = false; // PRD §3: default off

    // 7. 资源路径与更新 (M7)
    public bool AutoCheckUpdates { get; set; } = false; // 默认关闭
    public string UpdateRepo { get; set; } = "TONY-All/MamboTTS-Live";
    public string IgnoredUpdateVersion { get; set; } = "";
    public string LastUpdateETag { get; set; } = "";
    public string ModelPackDir { get; set; } = "";
    public string RuntimeDir { get; set; } = "";
    public string ResourceManifestUrl { get; set; } = "https://www.modelscope.cn/models/tonyall/MamboTTS-Live-Models/resolve/master/resource_manifest.json";

    // 8. 诊断与调试
    public bool VerboseLogging { get; set; } = false; // Debug/Verbose 延迟剖析模式
}



