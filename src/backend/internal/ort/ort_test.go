//go:build windows

package ort

import (
	"os"
	"path/filepath"
	"testing"
)

func TestLoadAndRunHifiGAN(t *testing.T) {
	dllDir := os.Getenv("MAMBO_ORT_DLL_DIR")
	torchLib := os.Getenv("MAMBO_EXTRA_DLL_DIR")
	modelPath := os.Getenv("MAMBO_HIFIGAN_ONNX")
	if modelPath == "" {
		modelPath = filepath.Join("..", "..", "..", "..", "models", "shared-v4", "hifigan.onnx")
	}
	if dllDir == "" {
		t.Skip("MAMBO_ORT_DLL_DIR not set")
	}
	if _, err := os.Stat(modelPath); err != nil {
		t.Skip("hifigan.onnx not present")
	}
	AddDllSearchDirs(dllDir, torchLib)
	api, err := Load(filepath.Join(dllDir, "onnxruntime.dll"))
	if err != nil {
		t.Fatalf("Load ORT failed: %v", err)
	}
	t.Logf("Loaded ORT version: %s", api.Version())

	env, err := api.CreateEnv(LogLevelWarning, "mambo_test")
	if err != nil {
		t.Fatalf("CreateEnv: %v", err)
	}
	defer env.Close()

	opts, err := api.CreateSessionOptions()
	if err != nil {
		t.Fatalf("CreateSessionOptions: %v", err)
	}
	defer opts.Close()
	_ = opts.SetGraphOptimizationLevel(GraphOptEnableAll)

	provider := "CPU"
	if err := opts.AppendCUDA(0, "kSameAsRequested"); err != nil {
		t.Logf("CUDA EP unavailable (%v), falling back to CPU", err)
	} else {
		provider = "CUDA"
	}

	sess, err := api.CreateSession(env, modelPath, opts)
	if err != nil {
		t.Fatalf("CreateSession (%s): %v", provider, err)
	}
	defer sess.Close()

	mem, err := api.CreateCpuMemoryInfo()
	if err != nil {
		t.Fatalf("CreateCpuMemoryInfo: %v", err)
	}
	defer mem.Close()

	mel := make([]float32, 1*100*20)
	inVal, err := api.NewFloat32Tensor(mem, mel, []int64{1, 100, 20})
	if err != nil {
		t.Fatalf("NewFloat32Tensor: %v", err)
	}
	defer inVal.Close()

	outs, err := sess.Run(nil, []string{"mel"}, []*Value{inVal}, []string{"wav"})
	if err != nil {
		t.Fatalf("Run (%s): %v", provider, err)
	}
	defer outs[0].Close()

	wav, dims, err := outs[0].Float32Data()
	if err != nil {
		t.Fatalf("Float32Data: %v", err)
	}
	t.Logf("ORT Go %s HifiGAN output dims=%v len=%d", provider, dims, len(wav))
	if len(wav) == 0 {
		t.Fatalf("empty output")
	}
}
