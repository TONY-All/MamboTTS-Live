using System.IO.Pipes;

namespace MamboTTS.App.Services;

public sealed class SingleInstanceGuard : IDisposable
{
    private const string MutexName = @"Local\MamboTTS-Live-SingleInstance-v1";
    private const string PipeName = "mambo-live-activate-v1";

    private readonly Mutex _mutex;
    private readonly bool _isOwner;
    private CancellationTokenSource? _cts;

    public bool IsFirstInstance => _isOwner;
    public event Action? ActivationRequested;

    public SingleInstanceGuard()
    {
        _mutex = new Mutex(true, MutexName, out _isOwner);
    }

    public void StartListening()
    {
        if (!_isOwner) return;
        _cts = new CancellationTokenSource();
        var ct = _cts.Token;
        _ = Task.Run(async () =>
        {
            while (!ct.IsCancellationRequested)
            {
                try
                {
                    using var server = new NamedPipeServerStream(PipeName, PipeDirection.In, 1, PipeTransmissionMode.Byte, PipeOptions.Asynchronous);
                    await server.WaitForConnectionAsync(ct).ConfigureAwait(false);
                    var buf = new byte[16];
                    _ = await server.ReadAsync(buf, ct).ConfigureAwait(false);
                    ActivationRequested?.Invoke();
                }
                catch (OperationCanceledException) { break; }
                catch { await Task.Delay(200, ct); }
            }
        }, ct);
    }

    public static void NotifyExistingInstance()
    {
        try
        {
            using var client = new NamedPipeClientStream(".", PipeName, PipeDirection.Out);
            client.Connect(1000);
            client.WriteByte(1);
            client.Flush();
        }
        catch { }
    }

    public void Dispose()
    {
        _cts?.Cancel();
        if (_isOwner)
        {
            try { _mutex.ReleaseMutex(); } catch { }
        }
        _mutex.Dispose();
    }
}
