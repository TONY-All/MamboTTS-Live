using System.Diagnostics;
using System.Text;
using MamboTTS.Application;
using MamboTTS.Audio;
using MamboTTS.Domain;
using MamboTTS.Infrastructure.Ipc;

static void WriteWav16(string path, List<float> samples, int sr)
{
    Directory.CreateDirectory(Path.GetDirectoryName(path)!);
    using var fs = File.Create(path);
    using var bw = new BinaryWriter(fs);
    int dataSize = samples.Count * 2;
    bw.Write(Encoding.ASCII.GetBytes("RIFF"));
    bw.Write(36 + dataSize);
    bw.Write(Encoding.ASCII.GetBytes("WAVE"));
    bw.Write(Encoding.ASCII.GetBytes("fmt "));
    bw.Write(16);
    bw.Write((short)1);
    bw.Write((short)1);
    bw.Write(sr);
    bw.Write(sr * 2);
    bw.Write((short)2);
    bw.Write((short)16);
    bw.Write(Encoding.ASCII.GetBytes("data"));
    bw.Write(dataSize);
    foreach (var s in samples)
    {
        float c = Math.Clamp(s, -1f, 1f);
        bw.Write((short)Math.Round(c * 32767f));
    }
}

string repoRoot = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", ".."));
string coreExe = Environment.GetEnvironmentVariable("MAMBO_CORE_EXE") ?? Path.Combine(repoRoot, "out", "MamboCore.exe");
string artDir = Environment.GetEnvironmentVariable("MAMBO_ARTIFACTS_DIR") ?? Path.Combine(repoRoot, "artifacts", "m3");
string packDir = Environment.GetEnvironmentVariable("MAMBO_PACK_DIR") ?? Path.Combine(repoRoot, "models", "voices", "manbo");
string ortDll = Environment.GetEnvironmentVariable("MAMBO_ORT_DLL") ?? "";
string extraDll = Environment.GetEnvironmentVariable("MAMBO_EXTRA_DLL_DIR") ?? "";
Directory.CreateDirectory(artDir);

// --- PART 1: IPC-01 / IPC-02 with MockWorker ---
Console.WriteLine("=== PART 1: C# <-> Go IPC-01/02 (MockWorker) ===");
await using (var mockClient = new CoreSynthesisClient(new CoreClientOptions { CoreExePath = coreExe, UseMockWorker = true }))
{
    var readyTcs = new TaskCompletionSource<EngineEventArgs>(TaskCreationOptions.RunContinuationsAsynchronously);
    var doneTcs = new TaskCompletionSource<EngineEventArgs>(TaskCreationOptions.RunContinuationsAsynchronously);
    var pcmSamples = new List<float>();
    bool sawTaskEnd = false;

    mockClient.EngineEventReceived += ev =>
    {
        if (ev.EngineStatus == EngineStatus.Ready && !readyTcs.Task.IsCompleted) readyTcs.TrySetResult(ev);
        if (ev.EventKind == "SynthCompleted" && ev.MessageId == 1) doneTcs.TrySetResult(ev);
    };
    mockClient.PcmChunkReceived += chunk =>
    {
        if (chunk.MessageId == 1)
        {
            if (chunk.Samples.Length > 0) lock (pcmSamples) pcmSamples.AddRange(chunk.Samples);
            if (chunk.IsTaskEnd) sawTaskEnd = true;
        }
    };

    await mockClient.StartAsync();
    await mockClient.WarmupAsync();
    var r = await readyTcs.Task.WaitAsync(TimeSpan.FromSeconds(10));
    Console.WriteLine($"Mock Ready: provider={r.ExecutionProvider}");

    var (acc, err) = await mockClient.SynthesizeAsync(1, 1, 1, "mock test", 1.0f);
    if (!acc) throw new Exception($"Mock synth rejected: {err}");
    var d = await doneTcs.Task.WaitAsync(TimeSpan.FromSeconds(10));
    await Task.Delay(100);
    Console.WriteLine($"Mock Synth Done: totalSamples={d.TotalSamples}, received={pcmSamples.Count}, taskEnd={sawTaskEnd}");
    if (pcmSamples.Count != (int)d.TotalSamples || !sawTaskEnd)
        throw new Exception($"Mock PCM mismatch: got {pcmSamples.Count} vs {d.TotalSamples}, taskEnd={sawTaskEnd}");
}
Console.WriteLine("PART 1 PASSED!");

// --- PART 2: REAL-01..04 with Real v4 CUDA Worker + WASAPI (muted for automated test) ---
Console.WriteLine("\n=== PART 2: C# <-> Go REAL-01..04 (Real v4 CUDA + WASAPI) ===");
using var player = new WasapiAudioPlayer { Volume = 0.0f }; // muted for unattended 3AM test
Console.WriteLine($"WASAPI Output: {player.ActiveDeviceName} (devices={player.EnumerateOutputDevices().Count})");

await using (var realClient = new CoreSynthesisClient(new CoreClientOptions
{
    CoreExePath = coreExe,
    UseCuda = true,
    PackDir = packDir,
    OrtDllPath = ortDll,
    ExtraDllDir = extraDll,
    SampleSteps = 32,
    UseMockWorker = false
}))
{
    var readyTcs = new TaskCompletionSource<EngineEventArgs>(TaskCreationOptions.RunContinuationsAsynchronously);
    var synthTcs = new Dictionary<ulong, TaskCompletionSource<EngineEventArgs>>();
    var pcmByMsg = new Dictionary<ulong, List<float>>();
    var taskEndByMsg = new Dictionary<ulong, bool>();
    var firstPlayMs = new Dictionary<ulong, double>();
    var timers = new Dictionary<ulong, Stopwatch>();
    var sync = new object();

    player.FirstAudioPlayed += (ep, msgId) =>
    {
        lock (sync)
        {
            if (timers.TryGetValue(msgId, out var sw))
                firstPlayMs[msgId] = sw.Elapsed.TotalMilliseconds;
        }
    };

    realClient.EngineEventReceived += ev =>
    {
        if (ev.EngineStatus == EngineStatus.Ready && !readyTcs.Task.IsCompleted)
            readyTcs.TrySetResult(ev);
        if (ev.EventKind is "SynthCompleted" or "SynthFailed" or "SynthCancelled")
        {
            lock (sync)
            {
                if (synthTcs.TryGetValue(ev.MessageId, out var tcs))
                    tcs.TrySetResult(ev);
            }
        }
    };

    realClient.PcmChunkReceived += chunk =>
    {
        player.EnqueuePcm(chunk);
        lock (sync)
        {
            if (!pcmByMsg.TryGetValue(chunk.MessageId, out var list))
            {
                list = new List<float>();
                pcmByMsg[chunk.MessageId] = list;
            }
            if (chunk.Samples.Length > 0) list.AddRange(chunk.Samples);
            if (chunk.IsTaskEnd) taskEndByMsg[chunk.MessageId] = true;
        }
    };

    var tStart = Stopwatch.StartNew();
    await realClient.StartAsync();
    await realClient.WarmupAsync();
    var ready = await readyTcs.Task.WaitAsync(TimeSpan.FromSeconds(60));
    Console.WriteLine($"Real Engine Ready in {tStart.Elapsed.TotalSeconds:F2}s | provider={ready.ExecutionProvider} | pack={ready.Detail}");

    async Task RunRealCase(ulong epoch, ulong msgId, string label, string text)
    {
        var tcs = new TaskCompletionSource<EngineEventArgs>(TaskCreationOptions.RunContinuationsAsynchronously);
        var sw = Stopwatch.StartNew();
        lock (sync)
        {
            synthTcs[msgId] = tcs;
            timers[msgId] = sw;
        }
        player.BeginTask(epoch, msgId, 1);
        var (accepted, err) = await realClient.SynthesizeAsync(epoch, msgId, 1, text, 1.0f);
        if (!accepted) throw new Exception($"Synth {label} rejected: {err}");
        var ev = await tcs.Task.WaitAsync(TimeSpan.FromSeconds(120));
        await Task.Delay(150);
        if (ev.EventKind != "SynthCompleted")
            throw new Exception($"Synth {label} failed: {ev.EventKind} {ev.Detail}");

        List<float> samples;
        bool ended;
        double playMs;
        lock (sync)
        {
            samples = pcmByMsg.GetValueOrDefault(msgId) ?? new List<float>();
            ended = taskEndByMsg.GetValueOrDefault(msgId);
            playMs = firstPlayMs.GetValueOrDefault(msgId);
        }
        double dur = samples.Count / 48000.0;
        double rtf = dur > 0 ? (ev.TotalSynthMs / 1000.0) / dur : 0;
        string wavPath = Path.Combine(artDir, $"e2e_{label}.wav");
        WriteWav16(wavPath, samples, 48000);
        Console.WriteLine($"[{label}] dur={dur:F2}s samples={samples.Count} taskEnd={ended} firstChunk={ev.FirstChunkMs:F0}ms sendToPlay={playMs:F0}ms totalSynth={ev.TotalSynthMs:F0}ms RTF={rtf:F2} -> {wavPath}");
        if (samples.Count == 0 || !ended)
            throw new Exception($"Invalid PCM output for {label}");
    }

    await RunRealCase(1, 10, "cold_zh", "你好，这是一条曼波语音测试。");
    await RunRealCase(1, 11, "warm_mixed", "今天用 UE5 做第 3 个测试。");

    // REAL-03: Start a longer sentence, stop mid-way, immediately send new sentence on epoch 2
    Console.WriteLine("Testing REAL-03 stop & immediate resend...");
    var cancelTcs = new TaskCompletionSource<EngineEventArgs>(TaskCreationOptions.RunContinuationsAsynchronously);
    lock (sync) { synthTcs[12] = cancelTcs; }
    player.BeginTask(1, 12, 1);
    await realClient.SynthesizeAsync(1, 12, 1, "这是一句比较长的测试消息，用来验证中途停止后立即发送新句子不会发生音频串播。", 1.0f);
    await Task.Delay(300);
    player.StopAll(2);
    await realClient.CancelAllAsync(1);
    var cancelEv = await cancelTcs.Task.WaitAsync(TimeSpan.FromSeconds(15));
    Console.WriteLine($"Cancelled msg #12 event={cancelEv.EventKind}");
    await RunRealCase(2, 13, "after_stop", "停止后的新消息播报正常。");
}

await Task.Delay(500);
var lingering = Process.GetProcessesByName("MamboCore").Concat(Process.GetProcessesByName("MamboWorker")).ToList();
Console.WriteLine($"Lingering MamboCore/MamboWorker processes after exit: {lingering.Count}");
if (lingering.Count > 0)
    throw new Exception($"Found {lingering.Count} lingering backend processes!");

Console.WriteLine("\nALL M3 E2E ACCEPTANCE CHECKS PASSED!");

