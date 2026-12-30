//go:build windows

package inference

import (
	"context"
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"time"
)

func runSynthOnce(eng *Engine, text string) (elapsed time.Duration, firstChunkMs float64, samples int, err error) {
	t0 := time.Now()
	var totalSamples int
	_, err = eng.Synthesize(context.Background(), text, 1.0, 1234, func(pcm []float32, firstSample uint64) error {
		if firstChunkMs == 0 && len(pcm) > 0 {
			firstChunkMs = float64(time.Since(t0).Microseconds()) / 1000.0
		}
		totalSamples += len(pcm)
		return nil
	})
	return time.Since(t0), firstChunkMs, totalSamples, err
}

func TestCpuInferenceBenchmark(t *testing.T) {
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

	t.Logf("Host logical CPUs: %d", runtime.NumCPU())

	shortText := "哈喽，这里是曼波实时语音测试。"
	mixedText := "欢迎来到 MamboTTS Live，现在正在进行 CPU 性能测试。"

	bestThreads := 8
	bestRTF := 999.0

	t.Logf("=== PART 1: CPU Thread Sweep (steps=8) ===")
	for _, th := range []int{4, 8, 12, 16} {
		if th > runtime.NumCPU() {
			continue
		}
		tLoad := time.Now()
		eng, err := NewEngine(Config{
			PackDir:     packDir,
			ORTDllPath:  ortDll,
			ExtraDllDir: os.Getenv("MAMBO_EXTRA_DLL_DIR"),
			UseCUDA:     false,
			SampleSteps: 8,
			CPUThreads:  th,
		})
		if err != nil {
			t.Fatalf("NewEngine(cpu, th=%d): %v", th, err)
		}
		loadDur := time.Since(tLoad)

		coldDur, coldFirst, s1, err := runSynthOnce(eng, shortText)
		if err != nil {
			eng.Close()
			t.Fatalf("cold synth(th=%d): %v", th, err)
		}
		dur1 := float64(s1) / 48000.0

		warmDur, warmFirst, s2, err := runSynthOnce(eng, shortText)
		if err != nil {
			eng.Close()
			t.Fatalf("warm synth(th=%d): %v", th, err)
		}
		dur2 := float64(s2) / 48000.0
		rtf := warmDur.Seconds() / dur2
		if rtf < bestRTF {
			bestRTF = rtf
			bestThreads = th
		}

		t.Logf("[CPU th=%2d steps=8] provider=%s | load=%.2fs | cold=%.2fs (first=%.0fms dur=%.2fs RTF=%.2f) | warm=%.2fs (first=%.0fms dur=%.2fs RTF=%.2f)",
			th, eng.ExecutionProvider(), loadDur.Seconds(), coldDur.Seconds(), coldFirst, dur1, coldDur.Seconds()/dur1, warmDur.Seconds(), warmFirst, dur2, rtf)
		eng.Close()
	}

	t.Logf("=== PART 2: CPU Step Sweep (bestThreads=%d) ===", bestThreads)
	for _, steps := range []int{8, 16, 32} {
		eng, err := NewEngine(Config{
			PackDir:     packDir,
			ORTDllPath:  ortDll,
			ExtraDllDir: os.Getenv("MAMBO_EXTRA_DLL_DIR"),
			UseCUDA:     false,
			SampleSteps: steps,
			CPUThreads:  bestThreads,
		})
		if err != nil {
			t.Fatalf("NewEngine(cpu, steps=%d): %v", steps, err)
		}
		_, _, _, _ = runSynthOnce(eng, "测试。")

		for _, tc := range []struct {
			name string
			text string
		}{
			{"short_zh", shortText},
			{"mixed_zh_en", mixedText},
		} {
			dt, firstMs, samples, err := runSynthOnce(eng, tc.text)
			if err != nil {
				eng.Close()
				t.Fatalf("synth(steps=%d, %s): %v", steps, tc.name, err)
			}
			audioDur := float64(samples) / 48000.0
			t.Logf("[CPU th=%d steps=%2d %-11s] synth=%.2fs | first=%.0fms | audio=%.2fs | RTF=%.2f | samples=%d",
				bestThreads, steps, tc.name, dt.Seconds(), firstMs, audioDur, dt.Seconds()/audioDur, samples)
		}
		eng.Close()
	}
}
