package model

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
)

type Manifest struct {
	SchemaVersion   int                  `json:"schema_version"`
	PackID          string               `json:"pack_id"`
	VoiceID         string               `json:"voice_id,omitempty"`
	VoiceName       string               `json:"voice_name,omitempty"`
	ModelVersion    string               `json:"model_version"`
	SharedDir       string               `json:"shared_dir,omitempty"`
	SampleRate      int                  `json:"sample_rate"`
	TRef            int                  `json:"t_ref"`
	TChunk          int                  `json:"t_chunk"`
	TMin            int                  `json:"t_min"`
	EOSToken        int64                `json:"eos_token"`
	DefaultParams   DefaultParams        `json:"default_params"`
	Models          map[string]ModelFile `json:"models"`
	ExternalWeights map[string]ModelFile `json:"external_weights,omitempty"`
	Reference       map[string]RefTensor `json:"reference"`
	Assets          map[string]string    `json:"assets"`
}

type DefaultParams struct {
	TopK              int     `json:"top_k"`
	TopP              float64 `json:"top_p"`
	Temperature       float64 `json:"temperature"`
	RepetitionPenalty float64 `json:"repetition_penalty"`
	SampleSteps       int     `json:"sample_steps"`
	Speed             float64 `json:"speed"`
}

type ModelFile struct {
	File         string `json:"file"`
	SizeBytes    int64  `json:"size_bytes"`
	SHA256       string `json:"sha256"`
	ExternalData string `json:"external_data,omitempty"`
}

type RefTensor struct {
	File   string  `json:"file"`
	DType  string  `json:"dtype"`
	Shape  []int64 `json:"shape"`
	SHA256 string  `json:"sha256"`
}

type ReferenceData struct {
	PromptSemantic      []int64
	PromptSemanticShape []int64
	Phones1             []int64
	Phones1Shape        []int64
	Bert1               []float32 // [1024, T_ph1]
	Bert1Shape          []int64
	FeaRef              []float32 // [1, 512, T_min]
	FeaRefShape         []int64
	GE                  []float32 // [1, 512, 1]
	GEShape             []int64
	Mel2                []float32 // [1, 100, T_min]
	Mel2Shape           []int64
}

type Pack struct {
	Dir      string
	Manifest Manifest
	Ref      ReferenceData
}

func (p *Pack) ModelPath(name string) string {
	if meta, ok := p.Manifest.Models[name]; ok && meta.File != "" {
		return filepath.Clean(filepath.Join(p.Dir, meta.File))
	}
	return filepath.Join(p.Dir, name)
}

func (p *Pack) AssetsDir() string {
	if p.Manifest.SharedDir != "" {
		return filepath.Clean(filepath.Join(p.Dir, p.Manifest.SharedDir))
	}
	return p.Dir
}

func LoadPack(dir string) (*Pack, error) {
	mPath := filepath.Join(dir, "manifest.json")
	raw, err := os.ReadFile(mPath)
	if err != nil {
		return nil, fmt.Errorf("read manifest.json: %w", err)
	}
	var m Manifest
	if err := json.Unmarshal(raw, &m); err != nil {
		return nil, fmt.Errorf("parse manifest.json: %w", err)
	}
	if m.SchemaVersion != 1 || m.ModelVersion != "v4" {
		return nil, fmt.Errorf("unsupported model pack schema=%d version=%s", m.SchemaVersion, m.ModelVersion)
	}
	requiredModels := []string{"roberta.onnx", "gpt_prefill.onnx", "gpt_decode.onnx", "sovits_encp.onnx", "cfm_step.onnx", "hifigan.onnx"}
	for _, name := range requiredModels {
		meta, ok := m.Models[name]
		if !ok {
			return nil, fmt.Errorf("manifest missing model %s", name)
		}
		fullPath := filepath.Clean(filepath.Join(dir, meta.File))
		st, err := os.Stat(fullPath)
		if err != nil {
			return nil, fmt.Errorf("missing model file %s: %w", fullPath, err)
		}
		if meta.SizeBytes > 0 && st.Size() != meta.SizeBytes {
			return nil, fmt.Errorf("model %s size mismatch: got %d want %d", name, st.Size(), meta.SizeBytes)
		}
	}
	for name, ext := range m.ExternalWeights {
		fullPath := filepath.Clean(filepath.Join(dir, ext.File))
		st, err := os.Stat(fullPath)
		if err != nil {
			return nil, fmt.Errorf("missing external weight %s: %w", fullPath, err)
		}
		if ext.SizeBytes > 0 && st.Size() != ext.SizeBytes {
			return nil, fmt.Errorf("external weight %s size mismatch: got %d want %d", name, st.Size(), ext.SizeBytes)
		}
	}

	var ref ReferenceData
	if ref.PromptSemantic, ref.PromptSemanticShape, err = loadI64(dir, m.Reference["prompt_semantic"]); err != nil {
		return nil, err
	}
	if ref.Phones1, ref.Phones1Shape, err = loadI64(dir, m.Reference["phones1"]); err != nil {
		return nil, err
	}
	if ref.Bert1, ref.Bert1Shape, err = loadF32(dir, m.Reference["bert1"]); err != nil {
		return nil, err
	}
	if ref.FeaRef, ref.FeaRefShape, err = loadF32(dir, m.Reference["fea_ref"]); err != nil {
		return nil, err
	}
	if ref.GE, ref.GEShape, err = loadF32(dir, m.Reference["ge"]); err != nil {
		return nil, err
	}
	if ref.Mel2, ref.Mel2Shape, err = loadF32(dir, m.Reference["mel2"]); err != nil {
		return nil, err
	}

	return &Pack{Dir: dir, Manifest: m, Ref: ref}, nil
}

func loadI64(dir string, meta RefTensor) ([]int64, []int64, error) {
	b, err := os.ReadFile(filepath.Join(dir, meta.File))
	if err != nil {
		return nil, nil, fmt.Errorf("read %s: %w", meta.File, err)
	}
	n := len(b) / 8
	out := make([]int64, n)
	for i := 0; i < n; i++ {
		out[i] = int64(binary.LittleEndian.Uint64(b[i*8 : (i+1)*8]))
	}
	return out, meta.Shape, nil
}

func loadF32(dir string, meta RefTensor) ([]float32, []int64, error) {
	b, err := os.ReadFile(filepath.Join(dir, meta.File))
	if err != nil {
		return nil, nil, fmt.Errorf("read %s: %w", meta.File, err)
	}
	n := len(b) / 4
	out := make([]float32, n)
	for i := 0; i < n; i++ {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4 : (i+1)*4]))
	}
	return out, meta.Shape, nil
}
