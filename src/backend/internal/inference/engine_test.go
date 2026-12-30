//go:build windows

package inference

import (
	"context"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func writeWAV16(path string, pcm []float32, sr int) error {
	if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
		return err
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	dataSize := uint32(len(pcm) * 2)
	var hdr [44]byte
	copy(hdr[0:4], "RIFF")
	binary.LittleEndian.PutUint32(hdr[4:8], 36+dataSize)
	copy(hdr[8:12], "WAVE")
	copy(hdr[12:16], "fmt ")
	binary.LittleEndian.PutUint32(hdr[16:20], 16)
	binary.LittleEndian.PutUint16(hdr[20:22], 1)
	binary.LittleEndian.PutUint16(hdr[22:24], 1)
	binary.LittleEndian.PutUint32(hdr[24:28], uint32(sr))
	binary.LittleEndian.PutUint32(hdr[28:32], uint32(sr*2))
	binary.LittleEndian.PutUint16(hdr[32:34], 2)
	binary.LittleEndian.PutUint16(hdr[34:36], 16)
	copy(hdr[36:40], "data")
	binary.LittleEndian.PutUint32(hdr[40:44], dataSize)
	if _, err := f.Write(hdr[:]); err != nil {
		return err
	}
	buf := make([]byte, len(pcm)*2)
	for i, s := range pcm {
		if s > 1 {
			s = 1
		} else if s < -1 {
			s = -1
		}
		v := int16(math.Round(float64(s) * 32767.0))
		binary.LittleEndian.PutUint16(buf[i*2:], uint16(v))
	}
	_, err = f.Write(buf)
	return err
}

func TestPureGoV4Synthesis(t *testing.T) {
	packDir := os.Getenv("MAMBO_PACK_DIR")
	if packDir == "" {
		packDir = filepath.Join("..", "..", "..", "..", "models", "voices", "manbo")
	}
	ortDll := os.Getenv("MAMBO_ORT_DLL")
	if ortDll == "" {
		t.Skip("MAMBO_ORT_DLL not set")
	}
	if _, err := os.Stat(filepath.Join(packDir, "manifest.json")); err != nil {
		t.Skip("model pack not found")
	}
	t0 := time.Now()
	eng, err := NewEngine(Config{
		PackDir:     packDir,
		ORTDllPath:  ortDll,
		ExtraDllDir: os.Getenv("MAMBO_EXTRA_DLL_DIR"),
		UseCUDA:     true,
		SampleSteps: 32,
	})
	if err != nil {
		t.Fatalf("NewEngine: %v", err)
	}
	defer eng.Close()
	t.Logf("Engine loaded in %v | provider=%s | per-model=%v", time.Since(t0), eng.ExecutionProvider(), eng.ProvidersByModel())

	cases := []struct {
		id   string
		text string
	}{
		{"S1_go_cuda", "你好，这是一条曼波语音测试。"},
		{"S2_go_cuda", "今天用 UE5 做第 3 个测试。"},
	}

	for _, tc := range cases {
		ts := time.Now()
		var full []float32
		total, err := eng.Synthesize(context.Background(), tc.text, 1.0, 1234, func(pcm []float32, firstSample uint64) error {
			full = append(full, pcm...)
			return nil
		})
		if err != nil {
			t.Fatalf("Synthesize %s: %v", tc.id, err)
		}
		elapsed := time.Since(ts)
		dur := float64(total) / float64(eng.SampleRate())
		rtf := elapsed.Seconds() / dur
		outWav := filepath.Join(t.TempDir(), tc.id+".wav")
		if err := writeWAV16(outWav, full, eng.SampleRate()); err != nil {
			t.Fatalf("writeWAV16: %v", err)
		}
		t.Logf("[%s] samples=%d dur=%.2fs elapsed=%v RTF=%.3f -> %s", tc.id, total, dur, elapsed, rtf, outWav)
	}
}
