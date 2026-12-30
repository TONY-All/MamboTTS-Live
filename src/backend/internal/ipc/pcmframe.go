package ipc

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
)

const (
	PCMMagic           = "MPCM"
	PCMVersion         = 1
	PCMHeaderBytes     = 64
	PCMMaxPayloadBytes = 4 * 1024 * 1024 // 4 MiB

	PCMFlagOpenStream uint16 = 1 << 0
	PCMFlagTaskStart  uint16 = 1 << 1
	PCMFlagData       uint16 = 1 << 2
	PCMFlagTaskEnd    uint16 = 1 << 3

	PCMFormatFloat32Mono48k uint16 = 1
)

type PCMFrameHeader struct {
	Version      uint16
	HeaderBytes  uint16
	Flags        uint16
	FormatID     uint16
	PayloadBytes uint32
	SessionID    uint64
	Epoch        uint64
	MessageID    uint64
	Attempt      uint32
	Sequence     uint32
	FirstSample  uint64
	SampleCount  uint32
	Reserved     uint32
}

type PCMFrame struct {
	Header  PCMFrameHeader
	Payload []byte
}

func EncodePCMHeader(h PCMFrameHeader) [PCMHeaderBytes]byte {
	var buf [PCMHeaderBytes]byte
	copy(buf[0:4], PCMMagic)
	binary.LittleEndian.PutUint16(buf[4:6], PCMVersion)
	binary.LittleEndian.PutUint16(buf[6:8], PCMHeaderBytes)
	binary.LittleEndian.PutUint16(buf[8:10], h.Flags)
	binary.LittleEndian.PutUint16(buf[10:12], h.FormatID)
	binary.LittleEndian.PutUint32(buf[12:16], h.PayloadBytes)
	binary.LittleEndian.PutUint64(buf[16:24], h.SessionID)
	binary.LittleEndian.PutUint64(buf[24:32], h.Epoch)
	binary.LittleEndian.PutUint64(buf[32:40], h.MessageID)
	binary.LittleEndian.PutUint32(buf[40:44], h.Attempt)
	binary.LittleEndian.PutUint32(buf[44:48], h.Sequence)
	binary.LittleEndian.PutUint64(buf[48:56], h.FirstSample)
	binary.LittleEndian.PutUint32(buf[56:60], h.SampleCount)
	binary.LittleEndian.PutUint32(buf[60:64], h.Reserved)
	return buf
}

func DecodePCMHeader(buf []byte) (PCMFrameHeader, error) {
	if len(buf) < PCMHeaderBytes {
		return PCMFrameHeader{}, errors.New("short PCM header")
	}
	if string(buf[0:4]) != PCMMagic {
		return PCMFrameHeader{}, fmt.Errorf("invalid PCM magic: %q", string(buf[0:4]))
	}
	h := PCMFrameHeader{
		Version:      binary.LittleEndian.Uint16(buf[4:6]),
		HeaderBytes:  binary.LittleEndian.Uint16(buf[6:8]),
		Flags:        binary.LittleEndian.Uint16(buf[8:10]),
		FormatID:     binary.LittleEndian.Uint16(buf[10:12]),
		PayloadBytes: binary.LittleEndian.Uint32(buf[12:16]),
		SessionID:    binary.LittleEndian.Uint64(buf[16:24]),
		Epoch:        binary.LittleEndian.Uint64(buf[24:32]),
		MessageID:    binary.LittleEndian.Uint64(buf[32:40]),
		Attempt:      binary.LittleEndian.Uint32(buf[40:44]),
		Sequence:     binary.LittleEndian.Uint32(buf[44:48]),
		FirstSample:  binary.LittleEndian.Uint64(buf[48:56]),
		SampleCount:  binary.LittleEndian.Uint32(buf[56:60]),
		Reserved:     binary.LittleEndian.Uint32(buf[60:64]),
	}
	if h.Version != PCMVersion {
		return PCMFrameHeader{}, fmt.Errorf("unsupported PCM version: %d", h.Version)
	}
	if h.HeaderBytes != PCMHeaderBytes {
		return PCMFrameHeader{}, fmt.Errorf("unsupported PCM header bytes: %d", h.HeaderBytes)
	}
	if h.PayloadBytes > PCMMaxPayloadBytes {
		return PCMFrameHeader{}, fmt.Errorf("PCM payload too large: %d", h.PayloadBytes)
	}
	if h.FormatID == PCMFormatFloat32Mono48k {
		expected := uint64(h.SampleCount) * 4
		if expected != uint64(h.PayloadBytes) {
			return PCMFrameHeader{}, fmt.Errorf("PCM payload mismatch: payload=%d sampleCount=%d", h.PayloadBytes, h.SampleCount)
		}
	}
	return h, nil
}

func WritePCMFrame(w io.Writer, h PCMFrameHeader, payload []byte) error {
	if len(payload) > PCMMaxPayloadBytes {
		return fmt.Errorf("payload exceeds max %d", PCMMaxPayloadBytes)
	}
	h.PayloadBytes = uint32(len(payload))
	hdr := EncodePCMHeader(h)
	if _, err := w.Write(hdr[:]); err != nil {
		return err
	}
	if len(payload) > 0 {
		if _, err := w.Write(payload); err != nil {
			return err
		}
	}
	return nil
}

func ReadPCMFrame(r io.Reader) (PCMFrame, error) {
	var hdrBuf [PCMHeaderBytes]byte
	if _, err := io.ReadFull(r, hdrBuf[:]); err != nil {
		return PCMFrame{}, err
	}
	h, err := DecodePCMHeader(hdrBuf[:])
	if err != nil {
		return PCMFrame{}, err
	}
	var payload []byte
	if h.PayloadBytes > 0 {
		payload = make([]byte, h.PayloadBytes)
		if _, err := io.ReadFull(r, payload); err != nil {
			return PCMFrame{}, err
		}
	}
	return PCMFrame{Header: h, Payload: payload}, nil
}

func Float32ToBytes(samples []float32) []byte {
	b := make([]byte, len(samples)*4)
	for i, s := range samples {
		binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(s))
	}
	return b
}
