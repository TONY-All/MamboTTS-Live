using System.Diagnostics;
using System.IO.Pipes;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Grpc.Net.Client;
using MamboTTS.Application;
using MamboTTS.Domain;
using MamboTTS.Infrastructure.Ipc.Pb;
using MamboTTS.Infrastructure.Logging;

namespace MamboTTS.Infrastructure.Ipc;

public sealed class CoreClientOptions
{
    public string CoreExePath { get; init; } = "";
    public string WorkerExePath { get; init; } = "";
    public string PackDir { get; init; } = "";
    public string OrtDllPath { get; init; } = "";
    public string ExtraDllDir { get; init; } = "";
    public bool UseCuda { get; init; } = true;
    public int SampleSteps { get; init; } = 32;
    public int CpuThreads { get; init; } = 0;
    public bool UseMockWorker { get; init; } = false;
}

public sealed class CoreSynthesisClient : ISynthesisClient
{
    private CoreClientOptions _options;
    private string _controlPipeName = "";
    private string _audioPipeName = "";
    private Process? _coreProcess;
    private IntPtr _jobHandle;
    private GrpcChannel? _channel;
    private MamboCore.MamboCoreClient? _grpc;
    private NamedPipeClientStream? _audioPipe;
    private CancellationTokenSource? _bgCts;
    private Task? _eventLoopTask;
    private Task? _audioLoopTask;

    public ulong SessionId { get; private set; }
    public bool IsConnected => _grpc != null && _coreProcess is { HasExited: false };
    public EngineStatus Status { get; private set; } = EngineStatus.Unloaded;
    public string ExecutionProvider { get; private set; } = "";
    public string ModelPackId { get; private set; } = "";

    public event Action<EngineEventArgs>? EngineEventReceived;
    public event Action<PcmChunkEvent>? PcmChunkReceived;
    public event Action<string>? VerbosePerfReceived;

    public CoreSynthesisClient(CoreClientOptions options)
    {
        _options = options;
        AllocateNewSessionPipes();
    }

    private void AllocateNewSessionPipes()
    {
        Span<byte> rnd = stackalloc byte[8];
        RandomNumberGenerator.Fill(rnd);
        SessionId = BitConverter.ToUInt64(rnd) & 0x7FFFFFFFFFFFFFFFUL;
        if (SessionId == 0) SessionId = 1;
        _controlPipeName = $"mambo-ctrl-{SessionId}";
        _audioPipeName = $"mambo-audio-{SessionId}";
    }

    /// <summary>
    /// Cleanly tears down any previous Core process/pipes, applies updated options (e.g. after first-run setup
    /// or device/steps settings change), and starts a fresh MamboCore session with new named pipes.
    /// </summary>
    public async Task ReconfigureAndStartAsync(CoreClientOptions newOptions, CancellationToken ct = default)
    {
        await StopInternalAsync().ConfigureAwait(false);
        _options = newOptions;
        AllocateNewSessionPipes();
        await StartAsync(ct).ConfigureAwait(false);
    }

    private async Task StopInternalAsync()
    {
        if (_grpc != null)
        {
            try
            {
                using var cts = new CancellationTokenSource(800);
                await _grpc.ShutdownAsync(new ShutdownRequest { SessionId = SessionId }, cancellationToken: cts.Token).ConfigureAwait(false);
            }
            catch { }
        }
        try { _bgCts?.Cancel(); } catch { }
        try { _audioPipe?.Dispose(); } catch { }
        try { _channel?.Dispose(); } catch { }
        try
        {
            if (_coreProcess != null && !_coreProcess.HasExited)
            {
                _coreProcess.Kill(entireProcessTree: true);
            }
        }
        catch { }
        try { _coreProcess?.Dispose(); } catch { }
        if (_jobHandle != IntPtr.Zero)
        {
            try { CloseHandle(_jobHandle); } catch { }
            _jobHandle = IntPtr.Zero;
        }
        _grpc = null;
        _audioPipe = null;
        _channel = null;
        _coreProcess = null;
        _bgCts = null;
        Status = EngineStatus.Unloaded;
    }

    public async Task StartAsync(CancellationToken ct = default)
    {
        _jobHandle = CreateKillOnCloseJob();

        var coreExe = _options.CoreExePath;
        if (string.IsNullOrWhiteSpace(coreExe))
        {
            coreExe = Path.Combine(AppContext.BaseDirectory, "MamboCore.exe");
        }
        var args = $"--session {SessionId} --control-pipe \\\\.\\pipe\\{_controlPipeName} --audio-pipe \\\\.\\pipe\\{_audioPipeName} --pack \"{_options.PackDir}\" --ort-dll \"{_options.OrtDllPath}\" --extra-dll-dir \"{_options.ExtraDllDir}\" --cuda={_options.UseCuda.ToString().ToLowerInvariant()} --steps {_options.SampleSteps} --cpu-threads {_options.CpuThreads}";
        if (_options.UseMockWorker)
        {
            args += " --mock";
        }
        if (!string.IsNullOrWhiteSpace(_options.WorkerExePath))
        {
            args += $" --worker \"{_options.WorkerExePath}\"";
        }

        var psi = new ProcessStartInfo
        {
            FileName = coreExe,
            Arguments = args,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardError = true,
            RedirectStandardOutput = true,
            WorkingDirectory = Path.GetDirectoryName(coreExe) ?? AppContext.BaseDirectory
        };
        AppLogger.Info("CoreClient", $"Launching MamboCore: cuda={_options.UseCuda} steps={_options.SampleSteps} cpuThreads={_options.CpuThreads} pack={_options.PackDir}");
        _coreProcess = Process.Start(psi) ?? throw new InvalidOperationException($"Failed to start {coreExe}");
        _coreProcess.ErrorDataReceived += (_, e) => HandleCoreProcessLog(e.Data);
        _coreProcess.OutputDataReceived += (_, e) => HandleCoreProcessLog(e.Data);
        _coreProcess.BeginErrorReadLine();
        _coreProcess.BeginOutputReadLine();
        if (_jobHandle != IntPtr.Zero)
        {
            AssignProcessToJobObject(_jobHandle, _coreProcess.Handle);
        }

        // Wait briefly for named pipe server to listen
        var handler = new SocketsHttpHandler
        {
            ConnectCallback = async (_, token) =>
            {
                var pipe = new NamedPipeClientStream(".", _controlPipeName, PipeDirection.InOut, PipeOptions.Asynchronous);
                await pipe.ConnectAsync(10000, token).ConfigureAwait(false);
                return pipe;
            }
        };
        _channel = GrpcChannel.ForAddress("http://localhost", new GrpcChannelOptions { HttpHandler = handler });
        _grpc = new MamboCore.MamboCoreClient(_channel);

        // Handshake with retry while Core initializes pipes
        HandshakeResponse? hs = null;
        for (int attempt = 0; attempt < 20; attempt++)
        {
            try
            {
                hs = await _grpc.HandshakeAsync(new HandshakeRequest
                {
                    ProtocolMajor = 1,
                    ProtocolMinor = 0,
                    SessionId = SessionId,
                    ClientVersion = "0.3.0-m3"
                }, cancellationToken: ct);
                break;
            }
            catch when (attempt < 19)
            {
                await Task.Delay(150, ct);
            }
        }
        if (hs == null || !hs.Ok)
        {
            throw new InvalidOperationException($"Core handshake failed: {hs?.ErrorMessage ?? "timeout"}");
        }
        Status = MapState(hs.EngineState);
        ExecutionProvider = hs.ExecutionProvider;
        ModelPackId = hs.ModelPackId;

        // Connect binary audio pipe and verify OPEN_STREAM frame
        _audioPipe = new NamedPipeClientStream(".", _audioPipeName, PipeDirection.In, PipeOptions.Asynchronous);
        await _audioPipe.ConnectAsync(10000, ct).ConfigureAwait(false);
        var (openHdr, _) = await PcmFrameCodec.ReadFrameAsync(_audioPipe, ct).ConfigureAwait(false);
        if ((openHdr.Flags & PcmFrameCodec.FlagOpenStream) == 0 || openHdr.SessionId != SessionId)
        {
            throw new InvalidDataException($"Invalid OPEN_STREAM frame: flags={openHdr.Flags} session={openHdr.SessionId}");
        }
        var confirm = await _grpc.ConfirmAudioStreamAsync(new ConfirmAudioStreamRequest { SessionId = SessionId }, cancellationToken: ct);
        if (!confirm.Ok)
        {
            throw new InvalidOperationException($"ConfirmAudioStream failed: {confirm.ErrorMessage}");
        }

        _bgCts = new CancellationTokenSource();
        _eventLoopTask = Task.Run(() => PumpEventsAsync(_bgCts.Token));
        _audioLoopTask = Task.Run(() => PumpAudioAsync(_bgCts.Token));
    }

    public async Task<CoreStatusSnapshot> GetStatusAsync(CancellationToken ct = default)
    {
        if (_grpc == null)
        {
            return new CoreStatusSnapshot(EngineStatus.Unloaded, "", "", 0, 0, 0, 0, "未连接");
        }
        var r = await _grpc.GetStatusAsync(new GetStatusRequest { SessionId = SessionId }, cancellationToken: ct);
        return new CoreStatusSnapshot(
            MapState(r.EngineState),
            r.ExecutionProvider,
            r.ModelPackId,
            r.CorePid,
            r.WorkerPid,
            r.VramUsedMb,
            r.VramTotalMb,
            r.LastErrorMessage);
    }

    public async Task<bool> WarmupAsync(CancellationToken ct = default)
    {
        if (_grpc == null) return false;
        var res = await _grpc.WarmupAsync(new WarmupRequest { SessionId = SessionId, OperationId = Guid.NewGuid().ToString("N") }, cancellationToken: ct);
        return res.Ok;
    }

    public async Task<bool> UnloadAsync(CancellationToken ct = default)
    {
        if (_grpc == null) return false;
        var res = await _grpc.UnloadAsync(new UnloadRequest { SessionId = SessionId, OperationId = Guid.NewGuid().ToString("N") }, cancellationToken: ct);
        return res.Ok;
    }

    public async Task<(bool Accepted, string Error)> SynthesizeAsync(ulong epoch, ulong messageId, uint attempt, string text, float speed = 1.0f, CancellationToken ct = default)
    {
        if (_grpc == null) return (false, "Core 未连接");
        var sw = Stopwatch.StartNew();
        var res = await _grpc.SynthesizeAsync(new SynthesizeRequest
        {
            SessionId = SessionId,
            Epoch = epoch,
            MessageId = messageId,
            Attempt = attempt,
            Text = text,
            Speed = speed
        }, cancellationToken: ct);
        sw.Stop();
        AppLogger.Debug("IPC", $"SynthesizeAsync msg={messageId} ep={epoch} att={attempt} accepted={res.Accepted} grpc_ms={sw.Elapsed.TotalMilliseconds:F2}");
        return (res.Accepted, res.ErrorMessage);
    }

    private void HandleCoreProcessLog(string? line)
    {
        if (string.IsNullOrEmpty(line)) return;
        const string perfPrefix = "[VERBOSE][PERF] ";
        if (line.StartsWith(perfPrefix, StringComparison.Ordinal))
        {
            if (AppLogger.VerboseEnabled)
            {
                AppLogger.WriteCoreVerbose(line);
                try { VerbosePerfReceived?.Invoke(line[perfPrefix.Length..]); } catch { }
            }
            return;
        }
        if (line.StartsWith("[VERBOSE]", StringComparison.Ordinal))
        {
            AppLogger.WriteCoreVerbose(line);
            return;
        }
        AppLogger.WriteCore(line);
    }

    public async Task CancelAsync(ulong messageId, uint attempt, CancellationToken ct = default)
    {
        if (_grpc == null) return;
        try { await _grpc.CancelAsync(new CancelRequest { SessionId = SessionId, MessageId = messageId, Attempt = attempt }, cancellationToken: ct); } catch { }
    }

    public async Task CancelAllAsync(ulong upToEpoch, CancellationToken ct = default)
    {
        if (_grpc == null) return;
        try { await _grpc.CancelAllAsync(new CancelAllRequest { SessionId = SessionId, UpToEpoch = upToEpoch }, cancellationToken: ct); } catch { }
    }

    public async Task ShutdownAsync(CancellationToken ct = default)
    {
        if (_grpc != null)
        {
            try
            {
                using var cts = CancellationTokenSource.CreateLinkedTokenSource(ct);
                cts.CancelAfter(1000);
                await _grpc.ShutdownAsync(new ShutdownRequest { SessionId = SessionId }, cancellationToken: cts.Token);
            }
            catch { }
        }
        _bgCts?.Cancel();
    }

    private async Task PumpEventsAsync(CancellationToken ct)
    {
        if (_grpc == null) return;
        try
        {
            using var call = _grpc.SubscribeEvents(new SubscribeEventsRequest { SessionId = SessionId }, cancellationToken: ct);
            while (await call.ResponseStream.MoveNext(ct).ConfigureAwait(false))
            {
                var ev = call.ResponseStream.Current;
                Status = MapState(ev.EngineState);
                if (!string.IsNullOrEmpty(ev.ExecutionProvider)) ExecutionProvider = ev.ExecutionProvider;
                if (ev.Type == EventType.EngineState && ev.EngineState == EngineState.Ready && !string.IsNullOrEmpty(ev.Detail))
                {
                    ModelPackId = ev.Detail;
                }
                EngineEventReceived?.Invoke(new EngineEventArgs(
                    ev.Type.ToString(),
                    Status,
                    ev.Epoch,
                    ev.MessageId,
                    ev.Attempt,
                    ExecutionProvider,
                    ev.TotalSamples,
                    ev.FirstChunkMs,
                    ev.TotalSynthMs,
                    ev.Detail,
                    (int)ev.ErrorCode));
            }
        }
        catch (OperationCanceledException) { }
        catch { }
    }

    private async Task PumpAudioAsync(CancellationToken ct)
    {
        if (_audioPipe == null) return;
        try
        {
            while (!ct.IsCancellationRequested)
            {
                var (hdr, samples) = await PcmFrameCodec.ReadFrameAsync(_audioPipe, ct).ConfigureAwait(false);
                if (hdr.SessionId != SessionId) continue;
                PcmChunkReceived?.Invoke(new PcmChunkEvent(
                    hdr.SessionId,
                    hdr.Epoch,
                    hdr.MessageId,
                    hdr.Attempt,
                    hdr.Sequence,
                    hdr.FirstSample,
                    (hdr.Flags & PcmFrameCodec.FlagTaskStart) != 0,
                    (hdr.Flags & PcmFrameCodec.FlagTaskEnd) != 0,
                    samples));
            }
        }
        catch (OperationCanceledException) { }
        catch (EndOfStreamException) { }
        catch { }
    }

    private static EngineStatus MapState(EngineState s) => s switch
    {
        EngineState.Unloaded => EngineStatus.Unloaded,
        EngineState.WarmingUp => EngineStatus.WarmingUp,
        EngineState.Ready => EngineStatus.Ready,
        EngineState.Synthesizing => EngineStatus.Synthesizing,
        EngineState.Unloading => EngineStatus.Unloading,
        EngineState.Fault => EngineStatus.Fault,
        _ => EngineStatus.Unloaded
    };

    public async ValueTask DisposeAsync()
    {
        await ShutdownAsync();
        try { _audioPipe?.Dispose(); } catch { }
        try { _channel?.Dispose(); } catch { }
        if (_coreProcess != null)
        {
            try
            {
                if (!_coreProcess.HasExited)
                {
                    _coreProcess.WaitForExit(500);
                    if (!_coreProcess.HasExited) _coreProcess.Kill(entireProcessTree: true);
                }
            }
            catch { }
            _coreProcess.Dispose();
        }
        if (_jobHandle != IntPtr.Zero)
        {
            CloseHandle(_jobHandle);
            _jobHandle = IntPtr.Zero;
        }
    }

    // ---- Win32 Job Object (KILL_ON_JOB_CLOSE) ----
    private static IntPtr CreateKillOnCloseJob()
    {
        var job = CreateJobObject(IntPtr.Zero, null);
        if (job == IntPtr.Zero) return IntPtr.Zero;
        var info = new JOBOBJECT_EXTENDED_LIMIT_INFORMATION();
        info.BasicLimitInformation.LimitFlags = 0x2000; // JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        int len = Marshal.SizeOf<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>();
        IntPtr ptr = Marshal.AllocHGlobal(len);
        try
        {
            Marshal.StructureToPtr(info, ptr, false);
            SetInformationJobObject(job, 9, ptr, (uint)len);
        }
        finally
        {
            Marshal.FreeHGlobal(ptr);
        }
        return job;
    }

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode)]
    private static extern IntPtr CreateJobObject(IntPtr lpJobAttributes, string? lpName);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool SetInformationJobObject(IntPtr hJob, int infoType, IntPtr lpJobObjectInfo, uint cbJobObjectInfoLength);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool AssignProcessToJobObject(IntPtr hJob, IntPtr hProcess);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool CloseHandle(IntPtr hObject);

    [StructLayout(LayoutKind.Sequential)]
    private struct JOBOBJECT_BASIC_LIMIT_INFORMATION
    {
        public long PerProcessUserTimeLimit;
        public long PerJobUserTimeLimit;
        public uint LimitFlags;
        public UIntPtr MinimumWorkingSetSize;
        public UIntPtr MaximumWorkingSetSize;
        public uint ActiveProcessLimit;
        public UIntPtr Affinity;
        public uint PriorityClass;
        public uint SchedulingClass;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct IO_COUNTERS
    {
        public ulong ReadOperationCount, WriteOperationCount, OtherOperationCount;
        public ulong ReadTransferCount, WriteTransferCount, OtherTransferCount;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct JOBOBJECT_EXTENDED_LIMIT_INFORMATION
    {
        public JOBOBJECT_BASIC_LIMIT_INFORMATION BasicLimitInformation;
        public IO_COUNTERS IoInfo;
        public UIntPtr ProcessMemoryLimit;
        public UIntPtr JobMemoryLimit;
        public UIntPtr PeakProcessMemoryUsed;
        public UIntPtr PeakJobMemoryUsed;
    }
}

