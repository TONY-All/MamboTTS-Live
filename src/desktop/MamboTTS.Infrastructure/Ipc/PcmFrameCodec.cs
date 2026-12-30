using System.Buffers.Binary;
using System.IO;
using MamboTTS.Application;

namespace MamboTTS.Infrastructure.Ipc;

public static class PcmFrameCodec
{
    public const int HeaderBytes = 64;
    public const int MaxPayloadBytes = 4 * 1024 * 1024;
    public const ushort FlagOpenStream = 1 << 0;
    public const ushort FlagTaskStart = 1 << 1;
    public const ushort FlagData = 1 << 2;
    public const ushort FlagTaskEnd = 1 << 3;
    public const ushort FormatFloat32Mono48k = 1;

    public readonly record struct FrameHeader(
        ushort Version,
        ushort HeaderSize,
        ushort Flags,
        ushort FormatId,
        uint PayloadBytes,
        ulong SessionId,
        ulong Epoch,
        ulong MessageId,
        uint Attempt,
        uint Sequence,
        ulong FirstSample,
        uint SampleCount);

    public static async Task<(FrameHeader Header, float[] Samples)> ReadFrameAsync(Stream stream, CancellationToken ct)
    {
        var hdrBuf = new byte[HeaderBytes];
        await stream.ReadExactlyAsync(hdrBuf, ct).ConfigureAwait(false);

        if (hdrBuf[0] != (byte)'M' || hdrBuf[1] != (byte)'P' || hdrBuf[2] != (byte)'C' || hdrBuf[3] != (byte)'M')
        {
            throw new InvalidDataException("Invalid PCM frame magic");
        }
        ushort version = BinaryPrimitives.ReadUInt16LittleEndian(hdrBuf.AsSpan(4, 2));
        ushort hdrSize = BinaryPrimitives.ReadUInt16LittleEndian(hdrBuf.AsSpan(6, 2));
        ushort flags = BinaryPrimitives.ReadUInt16LittleEndian(hdrBuf.AsSpan(8, 2));
        ushort formatId = BinaryPrimitives.ReadUInt16LittleEndian(hdrBuf.AsSpan(10, 2));
        uint payloadBytes = BinaryPrimitives.ReadUInt32LittleEndian(hdrBuf.AsSpan(12, 4));
        ulong sessionId = BinaryPrimitives.ReadUInt64LittleEndian(hdrBuf.AsSpan(16, 8));
        ulong epoch = BinaryPrimitives.ReadUInt64LittleEndian(hdrBuf.AsSpan(24, 8));
        ulong messageId = BinaryPrimitives.ReadUInt64LittleEndian(hdrBuf.AsSpan(32, 8));
        uint attempt = BinaryPrimitives.ReadUInt32LittleEndian(hdrBuf.AsSpan(40, 4));
        uint sequence = BinaryPrimitives.ReadUInt32LittleEndian(hdrBuf.AsSpan(44, 4));
        ulong firstSample = BinaryPrimitives.ReadUInt64LittleEndian(hdrBuf.AsSpan(48, 8));
        uint sampleCount = BinaryPrimitives.ReadUInt32LittleEndian(hdrBuf.AsSpan(56, 4));

        if (version != 1 || hdrSize != HeaderBytes)
        {
            throw new InvalidDataException($"Unsupported PCM frame version={version} headerBytes={hdrSize}");
        }
        if (payloadBytes > MaxPayloadBytes)
        {
            throw new InvalidDataException($"PCM payload too large: {payloadBytes}");
        }
        if (formatId == FormatFloat32Mono48k && (ulong)sampleCount * 4UL != payloadBytes)
        {
            throw new InvalidDataException($"PCM payload mismatch: payload={payloadBytes} sampleCount={sampleCount}");
        }

        float[] samples = Array.Empty<float>();
        if (payloadBytes > 0)
        {
            var payload = new byte[payloadBytes];
            await stream.ReadExactlyAsync(payload, ct).ConfigureAwait(false);
            samples = new float[sampleCount];
            Buffer.BlockCopy(payload, 0, samples, 0, (int)payloadBytes);
        }

        var header = new FrameHeader(version, hdrSize, flags, formatId, payloadBytes, sessionId, epoch, messageId, attempt, sequence, firstSample, sampleCount);
        return (header, samples);
    }
}
