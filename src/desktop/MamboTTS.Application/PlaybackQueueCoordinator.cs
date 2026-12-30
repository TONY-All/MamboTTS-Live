using System.Diagnostics;
using MamboTTS.Domain;

namespace MamboTTS.Application;

public sealed record SubmitResult(bool Accepted, ulong MessageId, string ErrorReason);

public sealed record QueueSnapshot(
    EngineStatus EngineStatus,
    PlaybackStatus PlaybackStatus,
    PauseReasons PauseReasons,
    string ExecutionProvider,
    string ModelPackId,
    string ActiveDeviceName,
    bool IsFallbackToDefault,
    int MaxPendingCapacity,
    SpeechMessage? CurrentMessage,
    IReadOnlyList<SpeechMessage> PendingMessages,
    bool CanUnloadEngine,
    double LastFirstChunkMs,
    double LastSendToPlayMs,
    double LastTotalSynthMs,
    double LastRtf,
    string LastNotice);

public sealed class PlaybackQueueCoordinator
{
    private readonly object _lock = new();
    private readonly ISynthesisClient _client;
    private readonly IAudioPlayer _player;
    private readonly IHistoryStore _history;
    private readonly ILexiconStore _lexicon;
    private readonly Func<AppSettings> _getSettings;

    private ulong _epoch = 1;
    private SpeechMessage? _current;
    private readonly List<SpeechMessage> _pending = new();
    private ulong _synthesizingMessageId;
    private uint _synthesizingAttempt;
    private readonly Dictionary<ulong, List<PcmChunkEvent>> _prefetchBuffers = new();
    private readonly Dictionary<ulong, Stopwatch> _sendTimers = new();
    private readonly Dictionary<ulong, double> _firstPcmMs = new();
    private PauseReasons _pauseReasons = PauseReasons.None;

    private double _lastFirstChunkMs;
    private double _lastSendToPlayMs;
    private double _lastTotalSynthMs;
    private double _lastRtf;
    private string _lastNotice = "";

    public event Action<QueueSnapshot>? StateChanged;
    public event Action<string, bool>? ToastRequested;
    public event Action<string, string>? DebugTrace;

    public PlaybackQueueCoordinator(
        ISynthesisClient client,
        IAudioPlayer player,
        IHistoryStore history,
        ILexiconStore lexicon,
        Func<AppSettings> getSettings)
    {
        _client = client;
        _player = player;
        _history = history;
        _lexicon = lexicon;
        _getSettings = getSettings;

        _client.EngineEventReceived += OnEngineEvent;
        _client.PcmChunkReceived += OnPcmChunk;
        _player.FirstAudioPlayed += OnFirstAudioPlayed;
        _player.TaskPlaybackCompleted += OnTaskPlaybackCompleted;
    }

    public QueueSnapshot GetSnapshot()
    {
        lock (_lock)
        {
            if (_current != null) _current.PlayedSamples = _player.CurrentPlayedSamples;
            var settings = _getSettings();
            return new QueueSnapshot(
                _client.Status,
                _player.Status,
                _pauseReasons,
                _client.ExecutionProvider,
                _client.ModelPackId,
                _player.ActiveDeviceName,
                _player.IsFallbackToDefault,
                settings.MaxPendingCapacity,
                _current,
                _pending.ToList(),
                _current == null && _pending.Count == 0,
                _lastFirstChunkMs,
                _lastSendToPlayMs,
                _lastTotalSynthMs,
                _lastRtf,
                _lastNotice);
        }
    }

    public async Task<SubmitResult> SubmitAsync(string rawText)
    {
        var settings = _getSettings();
        var text = rawText.Trim();
        if (string.IsNullOrEmpty(text))
            return new SubmitResult(false, 0, "请输入要播报的文本");

        int graphemes = GraphemeHelper.CountGraphemes(text);
        if (graphemes > settings.MaxGraphemeLength)
            return new SubmitResult(false, 0, $"文本超出上限（{graphemes}/{settings.MaxGraphemeLength} 字）");

        SpeechMessage msg;
        bool shouldDispatch = false;
        ulong dispatchEpoch = 0;

        lock (_lock)
        {
            if (_pauseReasons.HasFault())
                return new SubmitResult(false, 0, $"异常暂停中（{_pauseReasons.ToDisplayText()}），请从主窗口或托盘恢复");
            if (_pauseReasons.HasFlag(PauseReasons.Manual))
                return new SubmitResult(false, 0, "播报已手动暂停，请先继续播报");

            int maxPending = Math.Max(1, settings.MaxPendingCapacity);
            if (_current != null && _pending.Count >= maxPending)
                return new SubmitResult(false, 0, $"待播队列已满（{_pending.Count}/{maxPending}）");

            var synthText = LexiconReplacer.Apply(text, _lexicon.GetAll());
            long id;
            try
            {
                id = _history.InsertAccepted(text, settings.Speed, DateTimeOffset.Now);
            }
            catch (Exception ex)
            {
                return new SubmitResult(false, 0, $"历史记录写入失败：{ex.Message}");
            }

            msg = new SpeechMessage
            {
                Id = (ulong)id,
                Epoch = _epoch,
                Attempt = 1,
                OriginalText = text,
                SynthText = synthText,
                Speed = Math.Clamp(settings.Speed, 0.10f, 3.00f),
                AcceptedAt = DateTimeOffset.Now,
                Status = MessageStatus.Pending
            };
            _sendTimers[msg.Id] = Stopwatch.StartNew();

            if (_current == null)
            {
                _current = msg;
                _player.BeginTask(msg.Epoch, msg.Id, msg.Attempt);
                shouldDispatch = true;
                dispatchEpoch = msg.Epoch;
                _synthesizingMessageId = msg.Id;
                _synthesizingAttempt = msg.Attempt;
                msg.Status = MessageStatus.Synthesizing;
            }
            else
            {
                _pending.Add(msg);
                if (_current.SynthCompleted && _synthesizingMessageId == 0 && _pending.Count == 1)
                {
                    shouldDispatch = true;
                    dispatchEpoch = msg.Epoch;
                    _synthesizingMessageId = msg.Id;
                    _synthesizingAttempt = msg.Attempt;
                    msg.Status = MessageStatus.Synthesizing;
                }
            }
        }

        EmitState();
        DebugTrace?.Invoke("Queue", $"Submit msg={msg.Id} graphemes={graphemes} speed={msg.Speed:F2} dispatchNow={shouldDispatch} pending={_pending.Count}");
        if (shouldDispatch) await DispatchSynthesisAsync(msg, dispatchEpoch);
        return new SubmitResult(true, msg.Id, "");
    }

    public async Task CancelPendingAsync(ulong id)
    {
        bool needCancelCore = false;
        uint cancelAttempt = 0;
        lock (_lock)
        {
            int idx = _pending.FindIndex(m => m.Id == id);
            if (idx < 0) return;
            var msg = _pending[idx];
            _pending.RemoveAt(idx);
            _prefetchBuffers.Remove(id);
            _sendTimers.Remove(id);
            msg.Status = MessageStatus.Cancelled;
            _history.UpdateTerminal((long)id, MessageStatus.Cancelled, false, "用户取消");
            if (_synthesizingMessageId == id)
            {
                needCancelCore = true;
                cancelAttempt = _synthesizingAttempt;
                _synthesizingMessageId = 0;
            }
        }
        if (needCancelCore)
        {
            await _client.CancelAsync(id, cancelAttempt);
            await MaybeStartNextPrefetchAsync();
        }
        EmitState();
    }

    public async Task<string?> RecallPendingAsync(ulong id)
    {
        string? orig = null;
        lock (_lock)
        {
            var msg = _pending.FirstOrDefault(m => m.Id == id);
            if (msg != null) orig = msg.OriginalText;
        }
        if (orig != null) await CancelPendingAsync(id);
        return orig;
    }

    public async Task PromoteNextUpAsync(ulong id)
    {
        ulong cancelOldId = 0;
        uint cancelOldAttempt = 0;
        SpeechMessage? toPrefetch = null;
        ulong prefetchEpoch = 0;

        lock (_lock)
        {
            int idx = _pending.FindIndex(m => m.Id == id);
            if (idx <= 0) return;
            var target = _pending[idx];
            _pending.RemoveAt(idx);
            _pending.Insert(0, target);

            if (_synthesizingMessageId != 0 && _synthesizingMessageId != _current?.Id && _synthesizingMessageId != target.Id)
            {
                cancelOldId = _synthesizingMessageId;
                cancelOldAttempt = _synthesizingAttempt;
                _synthesizingMessageId = 0;
                var old = _pending.FirstOrDefault(m => m.Id == cancelOldId);
                if (old != null)
                {
                    old.Status = MessageStatus.Pending;
                    old.SynthCompleted = false;
                    old.AudioEndReceived = false;
                    old.Attempt++;
                }
                _prefetchBuffers.Remove(cancelOldId);
            }

            if (_current != null && _current.SynthCompleted && _synthesizingMessageId == 0 && !target.SynthCompleted)
            {
                toPrefetch = target;
                prefetchEpoch = _epoch;
                target.Epoch = _epoch;
                _synthesizingMessageId = target.Id;
                _synthesizingAttempt = target.Attempt;
                target.Status = MessageStatus.Synthesizing;
            }
        }

        if (cancelOldId != 0) await _client.CancelAsync(cancelOldId, cancelOldAttempt);
        if (toPrefetch != null) await DispatchSynthesisAsync(toPrefetch, prefetchEpoch);
        EmitState();
    }

    public void PauseManual()
    {
        lock (_lock)
        {
            _pauseReasons |= PauseReasons.Manual;
            _player.Pause();
            _lastNotice = "已手动暂停播报";
        }
        EmitState();
        ToastRequested?.Invoke("已暂停播报", false);
    }

    public bool TryResumeManual(bool fromHotkey)
    {
        lock (_lock)
        {
            if (_pauseReasons.HasFault())
            {
                if (fromHotkey) ToastRequested?.Invoke($"异常暂停（{_pauseReasons.ToDisplayText()}），请从主窗口或托盘恢复", true);
                return false;
            }
            _pauseReasons &= ~PauseReasons.Manual;
            if (!_pauseReasons.IsPaused())
            {
                _player.Resume();
                _lastNotice = "已继续播报";
            }
        }
        EmitState();
        ToastRequested?.Invoke("已继续播报", false);
        _ = AdvanceQueueIfIdleAsync();
        return true;
    }

    public void ToggleManualPauseFromHotkey()
    {
        bool isManualPaused;
        lock (_lock)
        {
            if (_pauseReasons.HasFault())
            {
                ToastRequested?.Invoke($"异常暂停（{_pauseReasons.ToDisplayText()}），快捷键不可解除", true);
                return;
            }
            isManualPaused = _pauseReasons.HasFlag(PauseReasons.Manual);
        }
        if (isManualPaused) TryResumeManual(true);
        else PauseManual();
    }

    public async Task<(bool Ok, string Message)> RecoverFromFaultAsync()
    {
        if (_client.Status == EngineStatus.Fault || _client.Status == EngineStatus.Unloaded)
        {
            await _client.WarmupAsync();
        }
        if (!_player.SelectDevice(_getSettings().PreferredDeviceId))
        {
            return (false, "仍无可用音频输出设备，无法恢复");
        }
        lock (_lock)
        {
            _pauseReasons = PauseReasons.None;
            _player.Resume();
            _lastNotice = "已从故障恢复";
        }
        EmitState();
        await AdvanceQueueIfIdleAsync();
        return (true, "已恢复播报");
    }

    public async Task SkipCurrentAsync()
    {
        ulong cancelId = 0;
        uint cancelAttempt = 0;
        lock (_lock)
        {
            if (_current == null) return;
            var cur = _current;
            _current = null;
            _sendTimers.Remove(cur.Id);
            _player.StopCurrent();
            cur.Status = MessageStatus.Skipped;
            _history.UpdateTerminal((long)cur.Id, MessageStatus.Skipped, cur.HasPlayedAnyAudio, "用户跳过");
            if (_synthesizingMessageId == cur.Id)
            {
                cancelId = cur.Id;
                cancelAttempt = cur.Attempt;
                _synthesizingMessageId = 0;
            }
            _lastNotice = "已跳过当前消息";
        }
        if (cancelId != 0) await _client.CancelAsync(cancelId, cancelAttempt);
        EmitState();
        ToastRequested?.Invoke("已跳过当前播报", false);
        await AdvanceQueueIfIdleAsync();
    }

    public async Task StopAllAsync()
    {
        ulong oldEpoch;
        lock (_lock)
        {
            oldEpoch = _epoch;
            _epoch++;
            _player.StopAll(_epoch);
            if (_current != null)
            {
                _current.Status = MessageStatus.Cancelled;
                _history.UpdateTerminal((long)_current.Id, MessageStatus.Cancelled, _current.HasPlayedAnyAudio, "全部停止");
                _current = null;
            }
            foreach (var p in _pending)
            {
                p.Status = MessageStatus.Cancelled;
                _history.UpdateTerminal((long)p.Id, MessageStatus.Cancelled, false, "全部停止");
            }
            _pending.Clear();
            _prefetchBuffers.Clear();
            _sendTimers.Clear();
            _firstPcmMs.Clear();
            _synthesizingMessageId = 0;
            _lastNotice = "已全部停止并清空队列";
        }
        await _client.CancelAllAsync(oldEpoch);
        EmitState();
        ToastRequested?.Invoke("已全部停止", false);
    }

    private async Task DispatchSynthesisAsync(SpeechMessage msg, ulong epoch)
    {
        double queueWaitMs = 0;
        lock (_lock)
        {
            if (_sendTimers.TryGetValue(msg.Id, out var sw)) queueWaitMs = sw.Elapsed.TotalMilliseconds;
        }
        DebugTrace?.Invoke("Queue", $"Dispatch msg={msg.Id} ep={epoch} att={msg.Attempt} queue_wait_ms={queueWaitMs:F2}");
        var (accepted, err) = await _client.SynthesizeAsync(epoch, msg.Id, msg.Attempt, msg.SynthText, msg.Speed);
        if (!accepted) HandleSynthFailure(msg.Id, err, isOom: false);
    }

    private void OnPcmChunk(PcmChunkEvent chunk)
    {
        bool feedPlayer = false;
        string? firstPcmTrace = null;
        lock (_lock)
        {
            if (chunk.Epoch < _epoch) return;
            if (chunk.IsTaskStart && _sendTimers.TryGetValue(chunk.MessageId, out var sw) && !_firstPcmMs.ContainsKey(chunk.MessageId))
            {
                double elapsed = sw.Elapsed.TotalMilliseconds;
                _firstPcmMs[chunk.MessageId] = elapsed;
                firstPcmTrace = $"FirstPcm msg={chunk.MessageId} ep={chunk.Epoch} seq={chunk.Sequence} samples={chunk.Samples.Length} send_to_first_pcm_ms={elapsed:F2}";
            }
            if (_current != null && chunk.MessageId == _current.Id && chunk.Attempt == _current.Attempt)
            {
                if (chunk.IsTaskEnd) _current.AudioEndReceived = true;
                feedPlayer = true;
            }
            else if (_pending.Any(p => p.Id == chunk.MessageId && p.Attempt == chunk.Attempt))
            {
                if (!_prefetchBuffers.TryGetValue(chunk.MessageId, out var list))
                {
                    list = new List<PcmChunkEvent>();
                    _prefetchBuffers[chunk.MessageId] = list;
                }
                list.Add(chunk);
                if (chunk.IsTaskEnd) _pending.First(x => x.Id == chunk.MessageId).AudioEndReceived = true;
            }
        }
        if (firstPcmTrace != null) DebugTrace?.Invoke("Audio", firstPcmTrace);
        if (feedPlayer) _player.EnqueuePcm(chunk);
    }

    private void OnFirstAudioPlayed(ulong epoch, ulong msgId)
    {
        string? playTrace = null;
        lock (_lock)
        {
            if (_current != null && _current.Id == msgId)
            {
                _current.HasPlayedAnyAudio = true;
                _current.Status = MessageStatus.Playing;
                if (_sendTimers.TryGetValue(msgId, out var sw))
                {
                    _current.SendToPlayMs = sw.Elapsed.TotalMilliseconds;
                    _lastSendToPlayMs = _current.SendToPlayMs;
                    double pcmToPlayMs = _firstPcmMs.TryGetValue(msgId, out var fp) ? Math.Max(0, _current.SendToPlayMs - fp) : 0;
                    playTrace = $"FirstAudioPlayed msg={msgId} send_to_play_ms={_current.SendToPlayMs:F2} wasapi_start_ms={pcmToPlayMs:F2}";
                }
            }
        }
        if (playTrace != null) DebugTrace?.Invoke("Audio", playTrace);
        EmitState();
    }

    private void OnTaskPlaybackCompleted(ulong epoch, ulong msgId)
    {
        bool advanced = false;
        string? doneTrace = null;
        lock (_lock)
        {
            if (_current != null && _current.Id == msgId)
            {
                if (_sendTimers.TryGetValue(msgId, out var sw))
                {
                    doneTrace = $"PlaybackDone msg={msgId} total_e2e_ms={sw.Elapsed.TotalMilliseconds:F2} played_samples={_player.CurrentPlayedSamples}";
                }
                _current.Status = MessageStatus.Completed;
                _history.UpdateTerminal((long)msgId, MessageStatus.Completed, true, "播放完成");
                _sendTimers.Remove(msgId);
                _firstPcmMs.Remove(msgId);
                _current = null;
                advanced = true;
            }
        }
        if (doneTrace != null) DebugTrace?.Invoke("Audio", doneTrace);
        EmitState();
        if (advanced) _ = AdvanceQueueIfIdleAsync();
    }

    private void OnEngineEvent(EngineEventArgs ev)
    {
        bool triggerPrefetch = false;
        switch (ev.EventKind)
        {
            case "SynthCompleted":
                lock (_lock)
                {
                    if (_synthesizingMessageId == ev.MessageId) _synthesizingMessageId = 0;
                    var msg = FindActiveLocked(ev.MessageId);
                    if (msg != null)
                    {
                        msg.SynthCompleted = true;
                        msg.TotalSamples = ev.TotalSamples;
                        msg.FirstChunkMs = ev.FirstChunkMs;
                        msg.TotalSynthMs = ev.TotalSynthMs;
                        if (msg != _current && msg.Status == MessageStatus.Synthesizing) msg.Status = MessageStatus.Ready;
                        _lastFirstChunkMs = ev.FirstChunkMs;
                        _lastTotalSynthMs = ev.TotalSynthMs;
                        double dur = ev.TotalSamples / 48000.0;
                        _lastRtf = dur > 0 ? (ev.TotalSynthMs / 1000.0) / dur : 0;
                        DebugTrace?.Invoke("Synth", $"SynthDone msg={ev.MessageId} first_chunk_ms={ev.FirstChunkMs:F2} total_synth_ms={ev.TotalSynthMs:F2} audio_sec={dur:F3} rtf={_lastRtf:F3} provider={ev.ExecutionProvider}");
                        if (msg == _current) triggerPrefetch = true;
                    }
                }
                EmitState();
                if (triggerPrefetch) _ = MaybeStartNextPrefetchAsync();
                break;

            case "SynthFailed":
                HandleSynthFailure(ev.MessageId, ev.Detail, isOom: ev.ErrorCode == 6);
                break;

            case "WorkerFault":
                lock (_lock)
                {
                    _pauseReasons |= PauseReasons.WorkerFault;
                    _player.Pause();
                    _lastNotice = $"推理进程异常退出：{ev.Detail}";
                    _synthesizingMessageId = 0;
                }
                EmitState();
                ToastRequested?.Invoke("推理进程故障，已异常暂停，请从主窗口或托盘恢复", true);
                break;

            default:
                EmitState();
                break;
        }
    }

    private void HandleSynthFailure(ulong msgId, string detail, bool isOom)
    {
        lock (_lock)
        {
            if (_synthesizingMessageId == msgId) _synthesizingMessageId = 0;
            if (isOom)
            {
                _pauseReasons |= PauseReasons.GpuOom;
                _player.Pause();
                _lastNotice = $"显存不足（OOM），已异常暂停：{detail}";
            }
            var msg = FindActiveLocked(msgId);
            if (msg != null && msg == _current && !isOom)
            {
                msg.Status = MessageStatus.Failed;
                _history.UpdateTerminal((long)msg.Id, MessageStatus.Failed, msg.HasPlayedAnyAudio, detail);
                _current = null;
            }
        }
        EmitState();
        ToastRequested?.Invoke(isOom ? "显存不足，已异常暂停" : $"合成失败：{detail}", true);
        if (!isOom) _ = AdvanceQueueIfIdleAsync();
    }

    private async Task AdvanceQueueIfIdleAsync()
    {
        SpeechMessage? next = null;
        List<PcmChunkEvent>? prefetched = null;
        bool needSynth = false;
        ulong dispatchEpoch = 0;

        lock (_lock)
        {
            if (_pauseReasons.IsPaused() || _current != null || _pending.Count == 0) return;
            next = _pending[0];
            _pending.RemoveAt(0);
            _current = next;
            _player.BeginTask(next.Epoch, next.Id, next.Attempt);
            if (_prefetchBuffers.TryGetValue(next.Id, out prefetched)) _prefetchBuffers.Remove(next.Id);
            if (!next.SynthCompleted && _synthesizingMessageId != next.Id)
            {
                needSynth = true;
                dispatchEpoch = _epoch;
                next.Epoch = _epoch;
                _synthesizingMessageId = next.Id;
                _synthesizingAttempt = next.Attempt;
                next.Status = MessageStatus.Synthesizing;
            }
        }

        EmitState();
        if (prefetched != null)
        {
            foreach (var chunk in prefetched) _player.EnqueuePcm(chunk);
        }
        if (needSynth && next != null) await DispatchSynthesisAsync(next, dispatchEpoch);
        else if (next != null && next.SynthCompleted) await MaybeStartNextPrefetchAsync();
    }

    private async Task MaybeStartNextPrefetchAsync()
    {
        SpeechMessage? target = null;
        ulong dispatchEpoch = 0;
        lock (_lock)
        {
            if (_pauseReasons.IsPaused() || _current == null || !_current.SynthCompleted) return;
            if (_synthesizingMessageId != 0 || _pending.Count == 0) return;
            var first = _pending[0];
            if (first.SynthCompleted) return;
            target = first;
            dispatchEpoch = _epoch;
            target.Epoch = _epoch;
            _synthesizingMessageId = target.Id;
            _synthesizingAttempt = target.Attempt;
            target.Status = MessageStatus.Synthesizing;
        }
        if (target != null)
        {
            EmitState();
            await DispatchSynthesisAsync(target, dispatchEpoch);
        }
    }

    private SpeechMessage? FindActiveLocked(ulong id) =>
        _current != null && _current.Id == id ? _current : _pending.FirstOrDefault(p => p.Id == id);

    private void EmitState() => StateChanged?.Invoke(GetSnapshot());
}
