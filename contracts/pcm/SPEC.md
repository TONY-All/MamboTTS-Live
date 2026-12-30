# Binary PCM Frame Specification (v1)

Fixed 64-byte little-endian header followed by `payload_bytes` of raw interleaved PCM (no Base64, no WAV header).

| Offset | Size | Type | Field | Notes |
|---:|---:|---|---|---|
| 0 | 4 | bytes | `magic` | ASCII `MPCM` (`0x4D 0x50 0x43 0x4D`) |
| 4 | 2 | uint16 LE | `version` | `1` |
| 6 | 2 | uint16 LE | `header_bytes` | `64` |
| 8 | 2 | uint16 LE | `flags` | bit0=OPEN_STREAM(1), bit1=TASK_START(2), bit2=DATA(4), bit3=TASK_END(8) |
| 10 | 2 | uint16 LE | `format_id` | `1` = 48000 Hz, 1 ch, Float32 LE (4 bytes/sample) |
| 12 | 4 | uint32 LE | `payload_bytes` | Must be `<= 4194304` (4 MiB) and equal `sample_count * channels * bytes_per_sample` |
| 16 | 8 | uint64 LE | `session_id` | Must match active control session |
| 24 | 8 | uint64 LE | `epoch` | Queue cancellation epoch |
| 32 | 8 | uint64 LE | `message_id` | Stable C# user message ID |
| 40 | 4 | uint32 LE | `attempt` | Synthesis attempt number |
| 44 | 4 | uint32 LE | `sequence` | Per-task monotonic frame sequence starting at 0 |
| 48 | 8 | uint64 LE | `first_sample` | Starting source sample index (per channel) |
| 56 | 4 | uint32 LE | `sample_count` | Number of source samples in this frame |
| 60 | 4 | uint32 LE | `reserved` | `0` |
