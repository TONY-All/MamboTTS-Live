using MamboTTS.Domain;

namespace MamboTTS.Application;

public sealed record PcmChunkEvent(
    ulong SessionId,
    ulong Epoch,
    ulong MessageId,
    uint Attempt,
    uint Sequence,
    ulong FirstSample,
    bool IsTaskStart,
    bool IsTaskEnd,
    float[] Samples);

public sealed record EngineEventArgs(
    string EventKind,
    EngineStatus EngineStatus,
    ulong Epoch,
    ulong MessageId,
    uint Attempt,
    string ExecutionProvider,
    ulong TotalSamples,
    double FirstChunkMs,
    double TotalSynthMs,
    string Detail,
    int ErrorCode = 0);

public sealed record CoreStatusSnapshot(
    EngineStatus EngineStatus,
    string ExecutionProvider,
    string ModelPackId,
    uint CorePid,
    uint WorkerPid,
    ulong VramUsedMb,
    ulong VramTotalMb,
    string LastError);

public interface ISynthesisClient : IAsyncDisposable
{
    ulong SessionId { get; }
    EngineStatus Status { get; }
    string ExecutionProvider { get; }
    string ModelPackId { get; }

    event Action<EngineEventArgs>? EngineEventReceived;
    event Action<PcmChunkEvent>? PcmChunkReceived;

    Task StartAsync(CancellationToken ct = default);
    Task<CoreStatusSnapshot> GetStatusAsync(CancellationToken ct = default);
    Task<bool> WarmupAsync(CancellationToken ct = default);
    Task<bool> UnloadAsync(CancellationToken ct = default);
    Task<(bool Accepted, string Error)> SynthesizeAsync(ulong epoch, ulong messageId, uint attempt, string text, float speed = 1.0f, CancellationToken ct = default);
    Task CancelAsync(ulong messageId, uint attempt, CancellationToken ct = default);
    Task CancelAllAsync(ulong upToEpoch, CancellationToken ct = default);
    Task ShutdownAsync(CancellationToken ct = default);
}

public interface IAudioPlayer : IDisposable
{
    PlaybackStatus Status { get; }
    float Volume { get; set; }
    string ActiveDeviceName { get; }
    string ActiveDeviceId { get; }
    bool IsFallbackToDefault { get; }
    ulong CurrentPlayedSamples { get; }

    IReadOnlyList<AudioDeviceInfo> EnumerateOutputDevices();
    bool SelectDevice(string? deviceId);
    void BeginTask(ulong epoch, ulong messageId, uint attempt);
    void EnqueuePcm(PcmChunkEvent chunk);
    void Pause();
    void Resume();
    void StopCurrent(ulong nextExpectedMessageId = 0);
    void StopAll(ulong newActiveEpoch);
    event Action<ulong, ulong>? FirstAudioPlayed;
    event Action<ulong, ulong>? TaskPlaybackCompleted;
}

public interface IHistoryStore
{
    long InsertAccepted(string originalText, float speed, DateTimeOffset acceptedAt);
    void UpdateTerminal(long id, MessageStatus status, bool partiallyPlayed, string endReason);
    void MarkUnfinishedAsInterrupted();
    IReadOnlyList<HistoryRecord> Query(string? search = null, MessageStatus? statusFilter = null, int? withinDays = null, int limit = 200);
    void Delete(long id);
    void DeleteMany(IEnumerable<long> ids);
    void ClearAll();
}

public interface ILexiconStore
{
    IReadOnlyList<LexiconEntry> GetAll();
    long Upsert(long id, string sourceTerm, string readingText);
    void Delete(long id);
}

public interface ISettingsStore
{
    AppSettings Load();
    void Save(AppSettings settings);
}
