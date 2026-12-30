using MamboTTS.Application;
using MamboTTS.Domain;
using MamboTTS.Infrastructure.Logging;
using MamboTTS.Infrastructure.Persistence;
using MamboTTS.Infrastructure.Updates;

static void Assert(bool cond, string msg) { if (!cond) throw new Exception("ASSERT FAILED: " + msg); }

// ---- TEXT-01: Lexicon Replacer ----
{
    var entries = new List<LexiconEntry>
    {
        new() { SourceTerm = "UE5", ReadingText = "虚幻引擎五" },
        new() { SourceTerm = "UE", ReadingText = "虚幻引擎" },
        new() { SourceTerm = "666", ReadingText = "六六六" },
        new() { SourceTerm = "甲", ReadingText = "乙" },
        new() { SourceTerm = "乙", ReadingText = "甲" }
    };
    Assert(LexiconReplacer.Apply("用 ue5 做测试", entries) == "用 虚幻引擎五 做测试", "UE5 case-insensitive + longest match");
    Assert(LexiconReplacer.Apply("XUE5 和 UE50 不变", entries) == "XUE5 和 UE50 不变", "ASCII boundary protection");
    Assert(LexiconReplacer.Apply("说666吧，但6667不变", entries) == "说六六六吧，但6667不变", "Digit boundary protection");
    Assert(LexiconReplacer.Apply("甲乙", entries) == "乙甲", "Non-recursive single-pass");
    Console.WriteLine("[PASS] TEXT-01 LexiconReplacer");
}

// ---- QUEUE-02: Grapheme counting ----
{
    Assert(GraphemeHelper.CountGraphemes("👨‍👩‍👧‍👦") == 1, "Family emoji = 1 grapheme");
    Assert(GraphemeHelper.CountGraphemes("e\u0301") == 1, "Combining accent = 1 grapheme");
    Assert(GraphemeHelper.CountGraphemes(new string('测', 100)) == 100, "100 CJK chars");
    Assert(GraphemeHelper.CountGraphemes(new string('测', 101)) == 101, "101 CJK chars");
    Console.WriteLine("[PASS] QUEUE-02 GraphemeHelper");
}

// ---- HIST-01 & LIFE-02: SqliteStore ----
string tmpDb = Path.Combine(Path.GetTempPath(), $"mambo_m6_test_{Guid.NewGuid():N}.db");
try
{
    var store = new SqliteStore(tmpDb);
    long id1 = store.InsertAccepted("第一条测试", 1.0f, DateTimeOffset.Now);
    long id2 = store.InsertAccepted("第二条会被删除", 1.2f, DateTimeOffset.Now);
    store.Delete(id2);
    // Late terminal update on deleted row MUST NOT resurrect it (HIST-01)
    store.UpdateTerminal(id2, MessageStatus.Completed, true, "完成");
    Assert(store.Query().Count == 1, "Deleted row not resurrected");

    // Crash recovery marks unfinished row as Interrupted (LIFE-02)
    store.MarkUnfinishedAsInterrupted();
    var rows = store.Query();
    Assert(rows[0].Id == id1 && rows[0].Status == MessageStatus.Interrupted, "Unfinished marked Interrupted");
    Console.WriteLine("[PASS] HIST-01 & LIFE-02 SqliteStore");

    // ---- QUEUE-01, QUEUE-03, QUEUE-04, QUEUE-05, FAIL-01, FAIL-02 ----
    var settings = new AppSettings { MaxPendingCapacity = 5, MaxGraphemeLength = 100 };
    var fakeClient = new FakeSynthClient();
    var fakePlayer = new FakeAudioPlayer();
    var coord = new PlaybackQueueCoordinator(fakeClient, fakePlayer, store, store, () => settings);

    // Reject empty and >100 graphemes
    Assert(!(await coord.SubmitAsync("   ")).Accepted, "Empty rejected");
    Assert(!(await coord.SubmitAsync(new string('字', 101))).Accepted, "101 graphemes rejected");

    // QUEUE-01: 1 current + 5 pending = 6 accepted, 7th rejected
    var ids = new List<ulong>();
    for (int i = 1; i <= 6; i++)
    {
        var r = await coord.SubmitAsync($"消息{i}");
        Assert(r.Accepted, $"Message {i} should be accepted");
        ids.Add(r.MessageId);
    }
    var r7 = await coord.SubmitAsync("消息7");
    Assert(!r7.Accepted, "7th message should be rejected when 1+5 full");
    Assert(!coord.GetSnapshot().CanUnloadEngine, "Cannot unload while queue non-empty");
    Console.WriteLine("[PASS] QUEUE-01 Capacity 1+5=6");

    // QUEUE-03: Promote item 4 (ids[3]) to NextUp
    await coord.PromoteNextUpAsync(ids[3]);
    Assert(coord.GetSnapshot().PendingMessages[0].Id == ids[3], "Promoted item is now pending[0]");
    Console.WriteLine("[PASS] QUEUE-03 PromoteNextUp");

    // QUEUE-04: Recall pending item
    var recalled = await coord.RecallPendingAsync(ids[4]);
    Assert(recalled == "消息5", "Recalled original text matches");
    Assert(coord.GetSnapshot().PendingMessages.All(m => m.Id != ids[4]), "Recalled removed from pending");
    Console.WriteLine("[PASS] QUEUE-04 RecallPending");

    // QUEUE-05: Manual pause rejects submit; hotkey resume works
    coord.PauseManual();
    Assert(!(await coord.SubmitAsync("暂停期间消息")).Accepted, "Submit rejected while paused");
    Assert(coord.TryResumeManual(true), "Manual pause resumed by hotkey");
    Console.WriteLine("[PASS] QUEUE-05 Manual Pause/Resume");

    // FAIL-01 & FAIL-02: OOM fault CANNOT be cleared by hotkey!
    fakeClient.RaiseOom(ids[0]);
    Assert(coord.GetSnapshot().PauseReasons.HasFlag(PauseReasons.GpuOom), "OOM sets GpuOom pause");
    Assert(!coord.TryResumeManual(true), "Hotkey MUST NOT clear OOM fault");
    var (recOk, _) = await coord.RecoverFromFaultAsync();
    Assert(recOk && !coord.GetSnapshot().PauseReasons.IsPaused(), "Explicit RecoverFromFault clears fault");
    Console.WriteLine("[PASS] FAIL-01 & FAIL-02 Fault Pause Isolation");

    await coord.StopAllAsync();
    Assert(coord.GetSnapshot().CanUnloadEngine, "Can unload after StopAll");
    Console.WriteLine("[PASS] StopAll & CanUnloadEngine");
}
finally
{
    try { File.Delete(tmpDb); } catch { }
}
Console.WriteLine("\nALL M6 AUTOMATED REGRESSION TESTS PASSED!");

// ---- M7: Packaging, Paths, Update Checker & SHA-256 ----
{
    var defaults = new AppSettings();
    Assert(defaults.AutoCheckUpdates == false, "AutoCheckUpdates must default to false");

    Assert(UpdateCheckerService.IsNewerVersion("1.0.0", "v1.0.1"), "1.0.1 > 1.0.0");
    Assert(!UpdateCheckerService.IsNewerVersion("1.0.0", "v1.0.0"), "1.0.0 == 1.0.0");
    Assert(!UpdateCheckerService.IsNewerVersion("1.2.0", "v1.1.9"), "1.1.9 < 1.2.0");
    Assert(UpdateCheckerService.IsNewerVersion("1.0.0", "2.0.0-beta.1"), "2.0.0 > 1.0.0");

    string tmpHashFile = Path.Combine(Path.GetTempPath(), $"mambo_sha_{Guid.NewGuid():N}.txt");
    string tmpResDir = Path.Combine(Path.GetTempPath(), $"mambo_res_{Guid.NewGuid():N}");
    try
    {
        File.WriteAllText(tmpHashFile, "hello", new System.Text.UTF8Encoding(false));
        string sha = await ResourceDownloaderService.ComputeSha256Async(tmpHashFile);
        Assert(sha.Equals("2CF24DBA5FB0A30E26E83B2AC5B9E29E1B161E5C1FA7425E73043362938B9824", StringComparison.OrdinalIgnoreCase),
            $"SHA-256 mismatch: {sha}");

        string modelDir = Path.Combine(tmpResDir, "models");
        string rtDir = Path.Combine(tmpResDir, "runtime");
        Directory.CreateDirectory(modelDir);
        Directory.CreateDirectory(rtDir);

        var customSettings = new AppSettings { ModelPackDir = modelDir, RuntimeDir = rtDir };
        File.WriteAllText(Path.Combine(modelDir, "manifest.json"), "{}");
        foreach (var f in new[] { "roberta.onnx", "gpt_prefill.onnx", "gpt_decode.onnx", "sovits_encp.onnx", "cfm_step.onnx", "hifigan.onnx" })
            File.WriteAllText(Path.Combine(modelDir, f), "");
        File.WriteAllText(Path.Combine(rtDir, "onnxruntime.dll"), "");

        var resOk = AppPaths.ValidateResources(customSettings);
        Assert(resOk.ModelPackReady && resOk.RuntimeReady && resOk.IsReady, "Populated custom dirs should pass resource validation");
        Assert(resOk.ResolvedModelDir == modelDir, "Custom model dir should take priority");
        Assert(resOk.ResolvedOrtDllPath == Path.Combine(rtDir, "onnxruntime.dll"), "Custom runtime dir should take priority");
    }
    finally
    {
        try { File.Delete(tmpHashFile); } catch { }
        try { Directory.Delete(tmpResDir, true); } catch { }
    }
    Console.WriteLine("[PASS] M7 defaults, UpdateChecker, SHA-256 & ResourceValidation");

    string sampleLog = "[2026-12-30] [INFO] [Synth] source=main len=6 [TEXT]绝密聊天正文[/TEXT]\n" +
                       @"Path=C:\Users\Alice\AppData\Local\MamboTTS-Live\models Bearer ghp_1234567890abcdef";
    string sanitized = AppLogger.SanitizeLogContent(sampleLog);
    Assert(!sanitized.Contains("绝密聊天正文"), "Synthesis text must be redacted on export");
    Assert(sanitized.Contains("[TEXT]<REDACTED len=6>[/TEXT]"), "Redacted length placeholder expected");
    Assert(!sanitized.Contains("Alice"), "Windows username path must be redacted");
    Assert(sanitized.Contains(@"C:\Users\<USER>\AppData"), "Redacted user path expected");
    Assert(!sanitized.Contains("ghp_1234567890abcdef"), "Bearer token must be redacted");
    Console.WriteLine("[PASS] AppLogger sanitization (text, user path, secrets)");
}
Console.WriteLine("ALL M6 + M7 AUTOMATED REGRESSION TESTS PASSED!");

sealed class FakeSynthClient : ISynthesisClient
{
    public ulong SessionId => 1;
    public EngineStatus Status => EngineStatus.Ready;
    public string ExecutionProvider => "Fake";
    public string ModelPackId => "fake-v4";
    public event Action<EngineEventArgs>? EngineEventReceived;
    public event Action<PcmChunkEvent>? PcmChunkReceived;
    public Task StartAsync(CancellationToken ct = default) => Task.CompletedTask;
    public Task<CoreStatusSnapshot> GetStatusAsync(CancellationToken ct = default) => Task.FromResult(new CoreStatusSnapshot(EngineStatus.Ready, "Fake", "fake-v4", 1, 2, 1000, 16000, ""));
    public Task<bool> WarmupAsync(CancellationToken ct = default) => Task.FromResult(true);
    public Task<bool> UnloadAsync(CancellationToken ct = default) => Task.FromResult(true);
    public Task<(bool Accepted, string Error)> SynthesizeAsync(ulong epoch, ulong messageId, uint attempt, string text, float speed = 1.0f, CancellationToken ct = default) => Task.FromResult((true, ""));
    public Task CancelAsync(ulong messageId, uint attempt, CancellationToken ct = default) => Task.CompletedTask;
    public Task CancelAllAsync(ulong upToEpoch, CancellationToken ct = default) => Task.CompletedTask;
    public Task ShutdownAsync(CancellationToken ct = default) => Task.CompletedTask;
    public ValueTask DisposeAsync() => ValueTask.CompletedTask;
    public void RaiseOom(ulong msgId) => EngineEventReceived?.Invoke(new EngineEventArgs("SynthFailed", EngineStatus.Fault, 1, msgId, 1, "Fake", 0, 0, 0, "CUDA out of memory", 6));
}

sealed class FakeAudioPlayer : IAudioPlayer
{
    public PlaybackStatus Status { get; private set; } = PlaybackStatus.Idle;
    public float Volume { get; set; } = 1f;
    public string ActiveDeviceName => "Fake Device";
    public string ActiveDeviceId => "fake";
    public bool IsFallbackToDefault => false;
    public ulong CurrentPlayedSamples => 0;
    public event Action<ulong, ulong>? FirstAudioPlayed;
    public event Action<ulong, ulong>? TaskPlaybackCompleted;
    public IReadOnlyList<AudioDeviceInfo> EnumerateOutputDevices() => new[] { new AudioDeviceInfo("", "Default", true) };
    public bool SelectDevice(string? deviceId) => true;
    public void BeginTask(ulong epoch, ulong messageId, uint attempt) => Status = PlaybackStatus.Buffering;
    public void EnqueuePcm(PcmChunkEvent chunk) => Status = PlaybackStatus.Playing;
    public void Pause() => Status = PlaybackStatus.Paused;
    public void Resume() => Status = PlaybackStatus.Idle;
    public void StopCurrent(ulong nextExpectedMessageId = 0) => Status = PlaybackStatus.Idle;
    public void StopAll(ulong newActiveEpoch) => Status = PlaybackStatus.Idle;
    public void Dispose() { }
}
