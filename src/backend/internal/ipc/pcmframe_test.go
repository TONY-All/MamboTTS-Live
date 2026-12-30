package ipc

import (
	"bytes"
	"testing"
)

func TestPCMFrameRoundTripAndValidation(t *testing.T) {
	samples := []float32{0.0, 0.5, -0.5, 1.0}
	payload := Float32ToBytes(samples)
	h := PCMFrameHeader{
		Flags:       PCMFlagData,
		FormatID:    PCMFormatFloat32Mono48k,
		SessionID:   123456,
		Epoch:       2,
		MessageID:   99,
		Attempt:     1,
		Sequence:    0,
		FirstSample: 0,
		SampleCount: uint32(len(samples)),
	}
	var buf bytes.Buffer
	if err := WritePCMFrame(&buf, h, payload); err != nil {
		t.Fatalf("WritePCMFrame: %v", err)
	}
	if buf.Len() != PCMHeaderBytes+len(payload) {
		t.Fatalf("unexpected wire len: %d", buf.Len())
	}
	got, err := ReadPCMFrame(&buf)
	if err != nil {
		t.Fatalf("ReadPCMFrame: %v", err)
	}
	if got.Header.SessionID != 123456 || got.Header.MessageID != 99 || got.Header.SampleCount != 4 {
		t.Fatalf("header mismatch: %+v", got.Header)
	}
	if !bytes.Equal(got.Payload, payload) {
		t.Fatalf("payload mismatch")
	}

	// Corrupt length check
	bad := EncodePCMHeader(h)
	bad[12] = 0xFF // corrupt payload_bytes
	if _, err := DecodePCMHeader(bad[:]); err == nil {
		t.Fatalf("expected error on mismatched payload_bytes")
	}
}
