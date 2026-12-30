using MamboTTS.Application;
using MamboTTS.Domain;
using NAudio.CoreAudioApi;
using NAudio.Wave;
using NAudio.Wave.SampleProviders;

namespace MamboTTS.Audio;

public sealed class WasapiAudioPlayer : IAudioPlayer
{
    private const int SourceSampleRate = 48000;
    private const int SourceChannels = 1;

    private readonly object _lock = new();
    private readonly MMDeviceEnumerator _enumerator = new();
    private WasapiOut? _wasapiOut;
    private BufferedWaveProvider? _buffer;
    private VolumeSampleProvider? _volumeProvider;
    private string? _preferredDeviceId;
    private float _volume = 1.0f;
    private ulong _activeEpoch;
    private ulong _activeMessageId;
    private uint _activeAttempt;
    private ulong _enqueuedSamples;
    private bool _hasNotifiedFirstAudio;
    private bool _taskEndReceived;
    private bool _isPaused;
    private System.Threading.Timer? _drainTimer;
    private bool _disposed;

    public PlaybackStatus Status { get; private set; } = PlaybackStatus.Idle;
    public string ActiveDeviceName { get; private set; } = "系统默认设备";
    public string ActiveDeviceId { get; private set; } = "";
    public bool IsFallbackToDefault { get; private set; }

    public ulong CurrentPlayedSamples
    {
        get
        {
            lock (_lock)
            {
                if (_buffer == null || _enqueuedSamples == 0) return 0;
                ulong bufferedSamples = (ulong)(_buffer.BufferedBytes / 4);
                return _enqueuedSamples > bufferedSamples ? _enqueuedSamples - bufferedSamples : 0;
            }
        }
    }

    public event Action<ulong, ulong>? FirstAudioPlayed;
    public event Action<ulong, ulong>? TaskPlaybackCompleted;

    public float Volume
    {
        get => _volume;
        set
        {
            _volume = Math.Clamp(value, 0f, 1f);
            lock (_lock)
            {
                if (_volumeProvider != null) _volumeProvider.Volume = _volume;
            }
        }
    }

    public WasapiAudioPlayer()
    {
        _drainTimer = new System.Threading.Timer(CheckDrain, null, 80, 80);
        EnsureOutputOpen();
    }

    public IReadOnlyList<AudioDeviceInfo> EnumerateOutputDevices()
    {
        var list = new List<AudioDeviceInfo>
        {
            new AudioDeviceInfo("", "跟随 Windows 默认输出", true)
        };
        try
        {
            string? defId = null;
            try
            {
                using var def = _enumerator.GetDefaultAudioEndpoint(DataFlow.Render, Role.Multimedia);
                defId = def.ID;
            }
            catch { }

            foreach (var dev in _enumerator.EnumerateAudioEndPoints(DataFlow.Render, DeviceState.Active))
            {
                list.Add(new AudioDeviceInfo(dev.ID, dev.FriendlyName, dev.ID == defId));
                dev.Dispose();
            }
        }
        catch { }
        return list;
    }

    public bool SelectDevice(string? deviceId)
    {
        lock (_lock)
        {
            _preferredDeviceId = string.IsNullOrWhiteSpace(deviceId) ? null : deviceId;
            return ReopenOutputLocked();
        }
    }

    public void BeginTask(ulong epoch, ulong messageId, uint attempt)
    {
        lock (_lock)
        {
            if (epoch < _activeEpoch) return;
            _activeEpoch = epoch;
            _activeMessageId = messageId;
            _activeAttempt = attempt;
            _enqueuedSamples = 0;
            _hasNotifiedFirstAudio = false;
            _taskEndReceived = false;
            Status = _isPaused ? PlaybackStatus.Paused : PlaybackStatus.Buffering;
            EnsureOutputOpenLocked();
        }
    }

    public void EnqueuePcm(PcmChunkEvent chunk)
    {
        bool notifyFirst = false;
        ulong msgId = chunk.MessageId;
        ulong ep = chunk.Epoch;

        lock (_lock)
        {
            if (_disposed) return;
            if (chunk.Epoch < _activeEpoch) return;
            if (chunk.Epoch == _activeEpoch && _activeMessageId != 0 &&
                (chunk.MessageId != _activeMessageId || chunk.Attempt != _activeAttempt))
            {
                return;
            }

            if (chunk.Samples.Length > 0)
            {
                if (!EnsureOutputOpenLocked() || _buffer == null || _wasapiOut == null) return;
                var bytes = new byte[chunk.Samples.Length * 4];
                Buffer.BlockCopy(chunk.Samples, 0, bytes, 0, bytes.Length);
                _buffer.AddSamples(bytes, 0, bytes.Length);
                _enqueuedSamples += (ulong)chunk.Samples.Length;

                if (!_isPaused)
                {
                    if (_wasapiOut.PlaybackState != NAudio.Wave.PlaybackState.Playing) _wasapiOut.Play();
                    Status = PlaybackStatus.Playing;
                    if (!_hasNotifiedFirstAudio)
                    {
                        _hasNotifiedFirstAudio = true;
                        notifyFirst = true;
                    }
                }
            }

            if (chunk.IsTaskEnd) _taskEndReceived = true;
        }

        if (notifyFirst) FirstAudioPlayed?.Invoke(ep, msgId);
    }

    public void Pause()
    {
        lock (_lock)
        {
            _isPaused = true;
            try { _wasapiOut?.Pause(); } catch { }
            Status = PlaybackStatus.Paused;
        }
    }

    public void Resume()
    {
        lock (_lock)
        {
            _isPaused = false;
            if (_buffer != null && _buffer.BufferedBytes > 0 && _wasapiOut != null)
            {
                try { _wasapiOut.Play(); } catch { }
                Status = PlaybackStatus.Playing;
            }
            else
            {
                Status = _activeMessageId != 0 ? PlaybackStatus.Buffering : PlaybackStatus.Idle;
            }
        }
    }

    public void StopCurrent(ulong nextExpectedMessageId = 0)
    {
        lock (_lock)
        {
            _activeMessageId = nextExpectedMessageId;
            _activeAttempt = 0;
            _enqueuedSamples = 0;
            _taskEndReceived = false;
            _hasNotifiedFirstAudio = false;
            Status = _isPaused ? PlaybackStatus.Paused : PlaybackStatus.Idle;
            try
            {
                _wasapiOut?.Stop();
                _buffer?.ClearBuffer();
            }
            catch { }
        }
    }

    public void StopAll(ulong newActiveEpoch)
    {
        lock (_lock)
        {
            if (newActiveEpoch > _activeEpoch) _activeEpoch = newActiveEpoch;
            _activeMessageId = 0;
            _activeAttempt = 0;
            _enqueuedSamples = 0;
            _taskEndReceived = false;
            _hasNotifiedFirstAudio = false;
            Status = _isPaused ? PlaybackStatus.Paused : PlaybackStatus.Idle;
            try
            {
                _wasapiOut?.Stop();
                _buffer?.ClearBuffer();
            }
            catch { }
        }
    }

    private void CheckDrain(object? state)
    {
        ulong completedEp = 0;
        ulong completedMsg = 0;
        lock (_lock)
        {
            if (_disposed || _isPaused || !_taskEndReceived || _buffer == null) return;
            if (_buffer.BufferedBytes == 0)
            {
                completedEp = _activeEpoch;
                completedMsg = _activeMessageId;
                _taskEndReceived = false;
                _activeMessageId = 0;
                Status = PlaybackStatus.Idle;
                try { _wasapiOut?.Stop(); } catch { }
            }
        }
        if (completedMsg != 0) TaskPlaybackCompleted?.Invoke(completedEp, completedMsg);
    }

    private void EnsureOutputOpen()
    {
        lock (_lock) { EnsureOutputOpenLocked(); }
    }

    private bool EnsureOutputOpenLocked()
    {
        if (_wasapiOut != null && _buffer != null) return true;
        return ReopenOutputLocked();
    }

    private bool ReopenOutputLocked()
    {
        // Preserve any unplayed buffered samples across device switch!
        byte[]? carryBytes = null;
        if (_buffer != null && _buffer.BufferedBytes > 0)
        {
            carryBytes = new byte[_buffer.BufferedBytes];
            _buffer.Read(carryBytes, 0, carryBytes.Length);
        }

        try { _wasapiOut?.Stop(); _wasapiOut?.Dispose(); } catch { }
        _wasapiOut = null;
        _buffer = null;
        _volumeProvider = null;

        MMDevice? device = null;
        IsFallbackToDefault = false;
        try
        {
            if (!string.IsNullOrEmpty(_preferredDeviceId))
            {
                try
                {
                    device = _enumerator.GetDevice(_preferredDeviceId);
                    if (device.State != DeviceState.Active)
                    {
                        device.Dispose();
                        device = null;
                    }
                }
                catch { device = null; }
            }
            if (device == null)
            {
                device = _enumerator.GetDefaultAudioEndpoint(DataFlow.Render, Role.Multimedia);
                if (!string.IsNullOrEmpty(_preferredDeviceId)) IsFallbackToDefault = true;
            }

            ActiveDeviceName = device.FriendlyName;
            ActiveDeviceId = device.ID;
            var srcFormat = WaveFormat.CreateIeeeFloatWaveFormat(SourceSampleRate, SourceChannels);
            _buffer = new BufferedWaveProvider(srcFormat)
            {
                BufferDuration = TimeSpan.FromSeconds(20),
                DiscardOnBufferOverflow = false,
                ReadFully = true
            };
            if (carryBytes != null && carryBytes.Length > 0)
            {
                _buffer.AddSamples(carryBytes, 0, carryBytes.Length);
            }
            ISampleProvider sp = _buffer.ToSampleProvider();
            _volumeProvider = new VolumeSampleProvider(sp) { Volume = _volume };
            var stereo = new MonoToStereoSampleProvider(_volumeProvider);

            _wasapiOut = new WasapiOut(device, AudioClientShareMode.Shared, useEventSync: true, latency: 50);
            _wasapiOut.Init(stereo);
            if (!_isPaused && _buffer.BufferedBytes > 0)
            {
                _wasapiOut.Play();
            }
            return true;
        }
        catch
        {
            device?.Dispose();
            ActiveDeviceName = "无可用音频输出设备";
            ActiveDeviceId = "";
            return false;
        }
    }

    public void Dispose()
    {
        lock (_lock)
        {
            if (_disposed) return;
            _disposed = true;
            _drainTimer?.Dispose();
            try { _wasapiOut?.Stop(); } catch { }
            try { _wasapiOut?.Dispose(); } catch { }
            _enumerator.Dispose();
        }
    }
}
