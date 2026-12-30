//go:build windows

package inference

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"
)

func queryGpuVramMB() (used, total uint64) {
	out, err := exec.Command("nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits").Output()
	if err != nil {
		return 0, 0
	}
	parts := strings.Split(strings.TrimSpace(string(out)), ",")
	if len(parts) >= 2 {
		used, _ = strconv.ParseUint(strings.TrimSpace(parts[0]), 10, 64)
		total, _ = strconv.ParseUint(strings.TrimSpace(parts[1]), 10, 64)
	}
	return used, total
}

func TestM4StepSweepAndVramRelease(t *testing.T) {
	packDir := os.Getenv("MAMBO_PACK_DIR")
	if packDir == "" {
		packDir = filepath.Join("..", "..", "..", "..", "models", "voices", "manbo")
	}
	ortDll := os.Getenv("MAMBO_ORT_DLL")
	if ortDll == "" {
		t.Skip("MAMBO_ORT_DLL not set")
	}
	u0, tot := queryGpuVramMB()
	t.Logf("VRAM before load: %d / %d MiB", u0, tot)

	for _, steps := range []int{32, 16, 8} {
		tLoad := time.Now()
		eng, err := NewEngine(Config{
			PackDir:     packDir,
			ORTDllPath:  ortDll,
			ExtraDllDir: os.Getenv("MAMBO_EXTRA_DLL_DIR"),
			UseCUDA:     true,
			SampleSteps: steps,
		})
		if err != nil {
			t.Fatalf("NewEngine(steps=%d): %v", steps, err)
		}
		uLoaded, _ := queryGpuVramMB()
		t.Logf("[steps=%d] Loaded in %v | provider=%s | VRAM=%d/%d MiB (+%d MiB)",
			steps, time.Since(tLoad), eng.ExecutionProvider(), uLoaded, tot, int64(uLoaded)-int64(u0))

		// Cold + Warm runs
		texts := []struct{ tag, text string }{
			{"cold", "你好，这是一条曼波语音测试。"},
			{"warm1", "今天用 UE5 做第 3 个测试。"},
			{"warm2", "连接已经建立，现在开始测试长句子的停顿与连贯效果。"},
		}
		for _, tc := range texts {
			ts := time.Now()
			var full []float32
			var firstMs float64
			total, err := eng.Synthesize(context.Background(), tc.text, 1.0, 1234, func(pcm []float32, firstSample uint64) error {
				if firstMs == 0 {
					firstMs = float64(time.Since(ts).Microseconds()) / 1000.0
				}
				full = append(full, pcm...)
				return nil
			})
			if err != nil {
				eng.Close()
				t.Fatalf("Synthesize(steps=%d, %s): %v", steps, tc.tag, err)
			}
			el := time.Since(ts)
			dur := float64(total) / float64(eng.SampleRate())
			rtf := el.Seconds() / dur
			uPeak, _ := queryGpuVramMB()
			outWav := filepath.Join(t.TempDir(), tc.tag+"_steps"+strconv.Itoa(steps)+".wav")
			_ = writeWAV16(outWav, full, eng.SampleRate())
			t.Logf("  [steps=%d %s] dur=%.2fs first=%.0fms total=%v RTF=%.3f VRAM=%d/%d MiB",
				steps, tc.tag, dur, firstMs, el, rtf, uPeak, tot)
		}
		eng.Close()
		time.Sleep(500 * time.Millisecond)
		uAfter, _ := queryGpuVramMB()
		t.Logf("[steps=%d] VRAM after Close(): %d / %d MiB", steps, uAfter, tot)
	}
}

func TestGpuIoBindingProfile(t *testing.T) {
	packDir := os.Getenv("MAMBO_PACK_DIR")
	if packDir == "" {
		t.Skip("MAMBO_PACK_DIR not set")
	}
	ortDll := os.Getenv("MAMBO_ORT_DLL")
	if ortDll == "" {
		t.Skip("MAMBO_ORT_DLL not set")
	}

	u0, tot := queryGpuVramMB()
	tLoad := time.Now()
	eng, err := NewEngine(Config{
		PackDir:     packDir,
		ORTDllPath:  ortDll,
		ExtraDllDir: os.Getenv("MAMBO_EXTRA_DLL_DIR"),
		UseCUDA:     true,
		SampleSteps: 16,
	})
	if err != nil {
		t.Fatalf("NewEngine: %v", err)
	}
	defer eng.Close()

	tWarm := time.Now()
	if err := eng.Warmup(context.Background()); err != nil {
		t.Fatalf("Warmup: %v", err)
	}
	uLoaded, _ := queryGpuVramMB()
	t.Logf("Loaded in %v | Warmup in %v | cudaMem=%v | VRAM=%d/%d MiB (+%d MiB)",
		tWarm.Sub(tLoad), time.Since(tWarm), eng.cudaMem != nil, uLoaded, tot, int64(uLoaded)-int64(u0))

	cases := []string{
		"你好你好",
		"我给你们带点补给",
		"今天用 UE5 做第 3 个测试。",
		"连接已经建立，现在开始测试长句子的停顿与连贯效果。",
	}
	for _, txt := range cases {
		_, err := eng.SynthesizeWithProfile(context.Background(), txt, 1.0, 1234, func(pcm []float32, _ uint64) error {
			if len(pcm) == 0 {
				t.Errorf("empty pcm for %q", txt)
			}
			return nil
		}, func(p ClauseProfile) {
			msPerTok := 0.0
			if p.GptSteps > 0 {
				msPerTok = p.GptDecodeMs / float64(p.GptSteps)
			}
			t.Logf("  [%q] total=%.0fms audio=%.2fs RTF=%.2f | RoBERTa=%.0f Pre=%.0f GptDec=%.0f(%dt,%.1fms/t) Encp=%.0f CFM=%.0f(%ds) HiFi=%.0f",
				txt, p.TotalMs, p.AudioSec, p.RTF, p.RobertaMs, p.GptPrefillMs, p.GptDecodeMs, p.GptSteps, msPerTok, p.EncpMs, p.CfmMs, p.CfmSteps, p.HifiGanMs)
		})
		if err != nil {
			t.Fatalf("Synthesize(%q): %v", txt, err)
		}
	}
}
