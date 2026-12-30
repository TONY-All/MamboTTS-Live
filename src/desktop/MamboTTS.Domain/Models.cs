namespace MamboTTS.Domain;

public enum EngineStatus
{
    Unloaded,
    WarmingUp,
    Ready,
    Synthesizing,
    Unloading,
    Fault
}

public enum PlaybackStatus
{
    Idle,
    Buffering,
    Playing,
    Rebuffering,
    Paused
}

[Flags]
public enum PauseReasons
{
    None = 0,
    Manual = 1 << 0,
    DeviceUnavailable = 1 << 1,
    GpuOom = 1 << 2,
    WorkerFault = 1 << 3,
    CoreDisconnected = 1 << 4
}

public static class PauseReasonsExtensions
{
    public static bool HasFault(this PauseReasons r) => (r & ~PauseReasons.Manual) != PauseReasons.None;
    public static bool IsPaused(this PauseReasons r) => r != PauseReasons.None;

    public static string ToDisplayText(this PauseReasons r)
    {
        if (r == PauseReasons.None) return "正常";
        var parts = new List<string>();
        if (r.HasFlag(PauseReasons.GpuOom)) parts.Add("显存不足");
        if (r.HasFlag(PauseReasons.WorkerFault)) parts.Add("推理进程故障");
        if (r.HasFlag(PauseReasons.CoreDisconnected)) parts.Add("核心进程失联");
        if (r.HasFlag(PauseReasons.DeviceUnavailable)) parts.Add("无可用输出设备");
        if (r.HasFlag(PauseReasons.Manual)) parts.Add("手动暂停");
        return string.Join(" · ", parts);
    }
}

public enum MessageStatus
{
    Pending,
    Synthesizing,
    Ready,
    Playing,
    Completed,
    Skipped,
    Cancelled,
    Failed,
    Interrupted
}

public static class MessageStatusExtensions
{
    public static bool IsTerminal(this MessageStatus s) =>
        s is MessageStatus.Completed or MessageStatus.Skipped or MessageStatus.Cancelled or MessageStatus.Failed or MessageStatus.Interrupted;

    public static string ToDisplayText(this MessageStatus s) => s switch
    {
        MessageStatus.Pending => "待播",
        MessageStatus.Synthesizing => "合成中",
        MessageStatus.Ready => "已就绪",
        MessageStatus.Playing => "播报中",
        MessageStatus.Completed => "已完成",
        MessageStatus.Skipped => "已跳过",
        MessageStatus.Cancelled => "已取消",
        MessageStatus.Failed => "失败",
        MessageStatus.Interrupted => "异常中断",
        _ => s.ToString()
    };
}

public sealed record AudioDeviceInfo(string Id, string Name, bool IsDefault);

public sealed class LexiconEntry
{
    public long Id { get; set; }
    public string SourceTerm { get; set; } = "";
    public string ReadingText { get; set; } = "";
    public DateTimeOffset UpdatedAt { get; set; } = DateTimeOffset.Now;
}

public sealed class HistoryRecord
{
    public long Id { get; set; }
    public string OriginalText { get; set; } = "";
    public float Speed { get; set; } = 1.0f;
    public DateTimeOffset AcceptedAt { get; set; } = DateTimeOffset.Now;
    public DateTimeOffset? FinishedAt { get; set; }
    public MessageStatus Status { get; set; } = MessageStatus.Pending;
    public bool PartiallyPlayed { get; set; }
    public string EndReason { get; set; } = "";
}

public sealed class SpeechMessage
{
    public ulong Id { get; init; }
    public ulong Epoch { get; set; }
    public uint Attempt { get; set; } = 1;
    public string OriginalText { get; init; } = "";
    public string SynthText { get; init; } = "";
    public float Speed { get; init; } = 1.0f;
    public DateTimeOffset AcceptedAt { get; init; } = DateTimeOffset.Now;
    public MessageStatus Status { get; set; } = MessageStatus.Pending;
    public bool HasPlayedAnyAudio { get; set; }
    public bool SynthCompleted { get; set; }
    public bool AudioEndReceived { get; set; }
    public ulong TotalSamples { get; set; }
    public ulong PlayedSamples { get; set; }
    public double FirstChunkMs { get; set; }
    public double SendToPlayMs { get; set; }
    public double TotalSynthMs { get; set; }
    public string Detail { get; set; } = "";
}
