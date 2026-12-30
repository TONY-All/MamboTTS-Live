//go:build windows

package inference

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"

	"github.com/mambotts/mambotts-live/backend/internal/model"
	"github.com/mambotts/mambotts-live/backend/internal/ort"
	"github.com/mambotts/mambotts-live/backend/internal/sampling"
	"github.com/mambotts/mambotts-live/backend/internal/text"
)

type Config struct {
	PackDir     string
	ORTDllPath  string
	ExtraDllDir string
	UseCUDA     bool
	SampleSteps int
	CPUThreads  int // 0 = auto (physical core heuristic)
}

type Engine struct {
	mu         sync.Mutex
	cfg        Config
	cpuThreads int
	pack       *model.Pack
	frontend *text.Frontend
	api      *ort.API
	env      *ort.Env
	mem      *ort.MemoryInfo
	cudaMem  *ort.MemoryInfo

	sessRoberta *ort.Session
	sessPrefill *ort.Session
	sessDecode  *ort.Session
	sessEncp    *ort.Session
	sessCFM     *ort.Session
	sessHifiGAN *ort.Session

	providerSummary string
	providersByModel map[string]string
}

func NewEngine(cfg Config) (*Engine, error) {
	if cfg.ExtraDllDir != "" {
		ort.AddDllSearchDirs(cfg.ExtraDllDir)
	}
	if cfg.ORTDllPath != "" {
		ort.AddDllSearchDirs(filepath.Dir(cfg.ORTDllPath))
	}

	pack, err := model.LoadPack(cfg.PackDir)
	if err != nil {
		return nil, err
	}
	fe, err := text.Load(pack.AssetsDir())
	if err != nil {
		return nil, err
	}
	api, err := ort.Load(cfg.ORTDllPath)
	if err != nil {
		return nil, err
	}
	env, err := api.CreateEnv(ort.LogLevelWarning, "mambo_worker")
	if err != nil {
		return nil, err
	}
	mem, err := api.CreateCpuMemoryInfo()
	if err != nil {
		env.Close()
		return nil, err
	}

	if cfg.SampleSteps <= 0 {
		cfg.SampleSteps = pack.Manifest.DefaultParams.SampleSteps
		if cfg.SampleSteps <= 0 {
			cfg.SampleSteps = 32
		}
	}

	cpuThreads := cfg.CPUThreads
	if cpuThreads <= 0 {
		// Empirical optimum on modern SMT/hybrid CPUs (benchmarked on i9-14900K: 12 threads beats 16 by 24%)
		cpuThreads = runtime.NumCPU() / 2
		if cpuThreads < 1 {
			cpuThreads = 1
		}
		if cpuThreads > 12 {
			cpuThreads = 12
		}
	}

	e := &Engine{
		cfg:              cfg,
		cpuThreads:       cpuThreads,
		pack:             pack,
		frontend:         fe,
		api:              api,
		env:              env,
		mem:              mem,
		providersByModel: make(map[string]string),
	}

	// Load compute-heaviest models on CUDA first so diffusion & AR decode always get GPU if VRAM is limited.
	loadOrder := []struct {
		name string
		dst  **ort.Session
	}{
		{"cfm_step.onnx", &e.sessCFM},
		{"gpt_decode.onnx", &e.sessDecode},
		{"gpt_prefill.onnx", &e.sessPrefill},
		{"hifigan.onnx", &e.sessHifiGAN},
		{"sovits_encp.onnx", &e.sessEncp},
		{"roberta.onnx", &e.sessRoberta},
	}

	cudaCount := 0
	for _, item := range loadOrder {
		sess, prov, err := e.loadSession(pack.ModelPath(item.name))
		if err != nil {
			e.Close()
			return nil, fmt.Errorf("load %s: %w", item.name, err)
		}
		*item.dst = sess
		e.providersByModel[item.name] = prov
		if prov == "CUDA" {
			cudaCount++
		}
	}

	if e.providersByModel["gpt_prefill.onnx"] == "CUDA" && e.providersByModel["gpt_decode.onnx"] == "CUDA" {
		if cm, err := e.api.CreateCudaMemoryInfo(0); err == nil {
			e.cudaMem = cm
		}
	}

	switch {
	case cudaCount == len(loadOrder):
		e.providerSummary = "CUDAExecutionProvider (all 6 models)"
	case cudaCount > 0:
		e.providerSummary = fmt.Sprintf("CUDAExecutionProvider (%d/6 models, rest CPU %d threads)", cudaCount, e.cpuThreads)
	default:
		e.providerSummary = fmt.Sprintf("CPUExecutionProvider (%d threads)", e.cpuThreads)
	}

	return e, nil
}

func (e *Engine) loadSession(path string) (*ort.Session, string, error) {
	if e.cfg.UseCUDA {
		opts, err := e.api.CreateSessionOptions()
		if err == nil {
			_ = opts.SetGraphOptimizationLevel(ort.GraphOptEnableAll)
			if err := opts.AppendCUDA(0, "kSameAsRequested"); err == nil {
				sess, err := e.api.CreateSession(e.env, path, opts)
				opts.Close()
				if err == nil {
					return sess, "CUDA", nil
				}
			} else {
				opts.Close()
			}
		}
	}
	opts, err := e.api.CreateSessionOptions()
	if err != nil {
		return nil, "", err
	}
	defer opts.Close()
	_ = opts.SetGraphOptimizationLevel(ort.GraphOptEnableAll)
	_ = opts.SetIntraOpNumThreads(e.cpuThreads)
	_ = opts.SetInterOpNumThreads(1)
	sess, err := e.api.CreateSession(e.env, path, opts)
	if err != nil {
		return nil, "", err
	}
	return sess, "CPU", nil
}

func (e *Engine) PackID() string           { return e.pack.Manifest.PackID }
func (e *Engine) SampleRate() int          { return e.pack.Manifest.SampleRate }
func (e *Engine) ExecutionProvider() string { return e.providerSummary }
func (e *Engine) ProvidersByModel() map[string]string {
	out := make(map[string]string, len(e.providersByModel))
	for k, v := range e.providersByModel {
		out[k] = v
	}
	return out
}

func (e *Engine) Close() {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.sessRoberta != nil {
		e.sessRoberta.Close()
		e.sessRoberta = nil
	}
	if e.sessPrefill != nil {
		e.sessPrefill.Close()
		e.sessPrefill = nil
	}
	if e.sessDecode != nil {
		e.sessDecode.Close()
		e.sessDecode = nil
	}
	if e.sessEncp != nil {
		e.sessEncp.Close()
		e.sessEncp = nil
	}
	if e.sessCFM != nil {
		e.sessCFM.Close()
		e.sessCFM = nil
	}
	if e.sessHifiGAN != nil {
		e.sessHifiGAN.Close()
		e.sessHifiGAN = nil
	}
	if e.cudaMem != nil {
		e.cudaMem.Close()
		e.cudaMem = nil
	}
	if e.mem != nil {
		e.mem.Close()
		e.mem = nil
	}
	if e.env != nil {
		e.env.Close()
		e.env = nil
	}
}

type ChunkCallback func(pcm []float32, firstSample uint64) error

// ClauseProfile holds detailed per-stage latency metrics for a single synthesized clause.
type ClauseProfile struct {
	ClauseIndex  int     `json:"clause"`
	TotalClauses int     `json:"clauses"`
	CharCount    int     `json:"chars"`
	PhoneCount   int     `json:"phones"`
	ZhSegs       int     `json:"zh_segs"`
	EnSegs       int     `json:"en_segs"`
	FrontendMs   float64 `json:"frontend_ms"`
	RobertaMs    float64 `json:"roberta_ms"`
	GptPrefillMs float64 `json:"gpt_prefill_ms"`
	GptDecodeMs  float64 `json:"gpt_decode_ms"`
	GptSteps     int     `json:"gpt_steps"`
	EncpMs       float64 `json:"encp_ms"`
	MelFrames    int     `json:"mel_frames"`
	CfmMs        float64 `json:"cfm_ms"`
	CfmChunks    int     `json:"cfm_chunks"`
	CfmSteps     int     `json:"cfm_steps"`
	HifiGanMs    float64 `json:"hifigan_ms"`
	PostMs       float64 `json:"post_ms"`
	TotalMs      float64 `json:"total_ms"`
	AudioSec     float64 `json:"audio_sec"`
	RTF          float64 `json:"rtf"`
}

type ProfileCallback func(p ClauseProfile)

func durMs(d time.Duration) float64 {
	return math.Round(float64(d.Microseconds())/10.0) / 100.0
}

// Warmup runs a short silent synthesis so CUDA PTX JIT & cuBLAS/cuDNN kernels compile during startup
// instead of stalling the user's first message.
func (e *Engine) Warmup(ctx context.Context) error {
	_, err := e.Synthesize(ctx, "你好。", 1.0, 42, func(_ []float32, _ uint64) error {
		return nil
	})
	return err
}

// Synthesize runs the full v4 pipeline for text, splitting into natural clauses and invoking onChunk for each clause's 48kHz float32 PCM.
func (e *Engine) Synthesize(ctx context.Context, rawText string, speed float32, seed int64, onChunk ChunkCallback) (uint64, error) {
	return e.SynthesizeWithProfile(ctx, rawText, speed, seed, onChunk, nil)
}

// SynthesizeWithProfile runs Synthesize and optionally invokes onProfile after each clause with per-stage timings.
func (e *Engine) SynthesizeWithProfile(ctx context.Context, rawText string, speed float32, seed int64, onChunk ChunkCallback, onProfile ProfileCallback) (uint64, error) {
	e.mu.Lock()
	defer e.mu.Unlock()

	if e.sessCFM == nil {
		return 0, errors.New("engine is closed")
	}
	clauses := splitClauses(rawText)
	if len(clauses) == 0 {
		return 0, errors.New("empty text")
	}

	if seed == 0 {
		seed = time.Now().UnixNano()
	}
	rng := rand.New(rand.NewSource(seed))

	var totalSamples uint64
	for idx, clause := range clauses {
		if err := ctx.Err(); err != nil {
			return totalSamples, err
		}
		pcm, prof, err := e.synthesizeClause(ctx, clause, speed, rng)
		if err != nil {
			return totalSamples, err
		}
		if len(pcm) == 0 {
			continue
		}
		if onProfile != nil {
			prof.ClauseIndex = idx + 1
			prof.TotalClauses = len(clauses)
			onProfile(prof)
		}
		if err := onChunk(pcm, totalSamples); err != nil {
			return totalSamples, err
		}
		totalSamples += uint64(len(pcm))
	}
	return totalSamples, nil
}

func (e *Engine) synthesizeClause(ctx context.Context, clause string, speed float32, rng *rand.Rand) ([]float32, ClauseProfile, error) {
	tClauseStart := time.Now()
	var prof ClauseProfile
	prof.CharCount = len([]rune(clause))

	t0 := time.Now()
	segs := e.frontend.Process(clause)
	prof.FrontendMs = durMs(time.Since(t0))
	if len(segs) == 0 {
		return nil, prof, nil
	}

	// 1. Run RoBERTa for ZH segments, zeros for EN segments -> concat bert2 [1024, T_ph2]
	var phones2 []int64
	for _, seg := range segs {
		phones2 = append(phones2, seg.PhoneIDs...)
		if seg.Lang == "zh" {
			prof.ZhSegs++
		} else {
			prof.EnSegs++
		}
	}
	tPh2 := len(phones2)
	prof.PhoneCount = tPh2
	if tPh2 == 0 {
		return nil, prof, nil
	}
	bert2 := make([]float32, 1024*tPh2) // [1024, T_ph2] row-major
	phOffset := 0
	tRobertaStart := time.Now()
	for _, seg := range segs {
		if err := ctx.Err(); err != nil {
			return nil, prof, err
		}
		if seg.Lang == "zh" && len(seg.InputIDs) >= 3 {
			hs, err := e.runRoberta(seg.InputIDs)
			if err != nil {
				return nil, prof, fmt.Errorf("roberta: %w", err)
			}
			// hs is [seqLen, 1024]; trim [CLS] (0) and [SEP] (seqLen-1)
			charIdx := 0
			for _, rep := range seg.Word2Ph {
				srcRow := (charIdx + 1) * 1024
				for r := 0; r < rep; r++ {
					for c := 0; c < 1024; c++ {
						bert2[c*tPh2+phOffset] = hs[srcRow+c]
					}
					phOffset++
				}
				charIdx++
			}
		} else {
			// EN segment: zeros already in bert2
			phOffset += len(seg.PhoneIDs)
		}
	}
	prof.RobertaMs = durMs(time.Since(tRobertaStart))

	// Combine with reference phones1 and bert1
	ref := e.pack.Ref
	tPh1 := len(ref.Phones1)
	tAll := tPh1 + tPh2
	allPhones := make([]int64, tAll)
	copy(allPhones, ref.Phones1)
	copy(allPhones[tPh1:], phones2)

	bertAll := make([]float32, 1024*tAll)
	for c := 0; c < 1024; c++ {
		copy(bertAll[c*tAll:c*tAll+tPh1], ref.Bert1[c*tPh1:(c+1)*tPh1])
		copy(bertAll[c*tAll+tPh1:(c+1)*tAll], bert2[c*tPh2:(c+1)*tPh2])
	}

	// 2. GPT Prefill + 3. GPT Autoregressive Decode loop
	// When both GPT sessions are on CUDA, use ORT IO Binding so k_cache/v_cache stay GPU-resident
	// across all decode steps (eliminating 20–90x full KV-cache CPU<->GPU copies per sentence).
	if err := ctx.Err(); err != nil {
		return nil, prof, err
	}
	sp := sampling.DefaultParams()
	sp.EOSToken = e.pack.Manifest.EOSToken
	yHist := make([]int64, len(ref.PromptSemantic), len(ref.PromptSemantic)+256)
	copy(yHist, ref.PromptSemantic)
	yPromptLen := int64(len(ref.PromptSemantic))

	var predSem []int64
	const maxSteps = 1500

	if e.cudaMem != nil {
		tPrefillStart := time.Now()
		logits, kVal, vVal, err := e.runGPTPrefillGPU(allPhones, bertAll, ref.PromptSemantic)
		if err != nil {
			return nil, prof, fmt.Errorf("gpt_prefill_gpu: %w", err)
		}
		prof.GptPrefillMs = durMs(time.Since(tPrefillStart))
		defer func() {
			if kVal != nil {
				kVal.Close()
			}
			if vVal != nil {
				vVal.Close()
			}
		}()

		decBinding, err := e.sessDecode.CreateIoBinding()
		if err != nil {
			return nil, prof, fmt.Errorf("gpt_decode create io binding: %w", err)
		}
		defer decBinding.Close()

		tDecodeStart := time.Now()
		for step := 0; step < maxSteps; step++ {
			if err := ctx.Err(); err != nil {
				return nil, prof, err
			}
			tok, stop := sampling.SampleNext(logits, yHist, step, sp, rng)
			if stop {
				break
			}
			yHist = append(yHist, tok)
			predSem = append(predSem, tok)
			if step == maxSteps-1 {
				break
			}

			nextLogits, nextK, nextV, err := e.runGPTDecodeGPU(decBinding, tok, yPromptLen+int64(step), kVal, vVal)
			kVal.Close()
			vVal.Close()
			kVal = nextK
			vVal = nextV
			if err != nil {
				return nil, prof, fmt.Errorf("gpt_decode_gpu step %d: %w", step, err)
			}
			logits = nextLogits
		}
		prof.GptDecodeMs = durMs(time.Since(tDecodeStart))
	} else {
		tPrefillStart := time.Now()
		logits, kCache, vCache, kvShape, err := e.runGPTPrefill(allPhones, bertAll, ref.PromptSemantic)
		if err != nil {
			return nil, prof, fmt.Errorf("gpt_prefill: %w", err)
		}
		prof.GptPrefillMs = durMs(time.Since(tPrefillStart))

		tDecodeStart := time.Now()
		for step := 0; step < maxSteps; step++ {
			if err := ctx.Err(); err != nil {
				return nil, prof, err
			}
			tok, stop := sampling.SampleNext(logits, yHist, step, sp, rng)
			if stop {
				break
			}
			yHist = append(yHist, tok)
			predSem = append(predSem, tok)
			if step == maxSteps-1 {
				break
			}

			logits, kCache, vCache, kvShape, err = e.runGPTDecode(tok, yPromptLen+int64(step), kCache, vCache, kvShape)
			if err != nil {
				return nil, prof, fmt.Errorf("gpt_decode step %d: %w", step, err)
			}
		}
		prof.GptDecodeMs = durMs(time.Since(tDecodeStart))
	}
	prof.GptSteps = len(predSem)
	if len(predSem) == 0 {
		predSem = []int64{0}
	}

	// 4. SoVITS encp
	if err := ctx.Err(); err != nil {
		return nil, prof, err
	}
	tEncpStart := time.Now()
	feaTodo, feaShape, err := e.runSoVITSEncp(predSem, phones2, ref.GE)
	if err != nil {
		return nil, prof, fmt.Errorf("sovits_encp: %w", err)
	}
	prof.EncpMs = durMs(time.Since(tEncpStart))
	tTodo := int(feaShape[2])
	prof.MelFrames = tTodo

	// 5. CFM chunked Euler diffusion loop
	tMin := e.pack.Manifest.TMin
	tChunk := e.pack.Manifest.TChunk
	chunkLen := tChunk - tMin
	steps := e.cfg.SampleSteps
	prof.CfmSteps = steps
	dVal := float32(1.0 / float64(steps))

	curMel2 := make([]float32, len(ref.Mel2))
	copy(curMel2, ref.Mel2)
	curFeaRef := make([]float32, len(ref.FeaRef))
	copy(curFeaRef, ref.FeaRef)

	// Collect output mel frames: [100, tTodo]
	allMel := make([]float32, 100*tTodo)
	tCfmStart := time.Now()
	for cIdx := 0; cIdx < tTodo; cIdx += chunkLen {
		prof.CfmChunks++
		end := cIdx + chunkLen
		if end > tTodo {
			end = tTodo
		}
		curChunkLen := end - cIdx
		tTotal := tMin + curChunkLen

		// Build mu = cat([curFeaRef, feaTodo[:, :, cIdx:end]], dim=2) -> [1, 512, tTotal]
		mu := make([]float32, 512*tTotal)
		for ch := 0; ch < 512; ch++ {
			copy(mu[ch*tTotal:ch*tTotal+tMin], curFeaRef[ch*tMin:(ch+1)*tMin])
			copy(mu[ch*tTotal+tMin:(ch+1)*tTotal], feaTodo[ch*tTodo+cIdx:ch*tTodo+end])
		}

		// Build prompt_x [1, 100, tTotal] and initial noise x [1, 100, tTotal]
		promptX := make([]float32, 100*tTotal)
		x := make([]float32, 100*tTotal)
		for ch := 0; ch < 100; ch++ {
			copy(promptX[ch*tTotal:ch*tTotal+tMin], curMel2[ch*tMin:(ch+1)*tMin])
			for ti := tMin; ti < tTotal; ti++ {
				x[ch*tTotal+ti] = float32(rng.NormFloat64())
			}
		}

		L := int64(tTotal)
		tx, err := e.api.NewFloat32Tensor(e.mem, x, []int64{1, 100, L})
		if err != nil {
			return nil, prof, fmt.Errorf("cfm x tensor: %w", err)
		}
		tp, err := e.api.NewFloat32Tensor(e.mem, promptX, []int64{1, 100, L})
		if err != nil {
			tx.Close()
			return nil, prof, fmt.Errorf("cfm prompt_x tensor: %w", err)
		}
		tm, err := e.api.NewFloat32Tensor(e.mem, mu, []int64{1, 512, L})
		if err != nil {
			tx.Close()
			tp.Close()
			return nil, prof, fmt.Errorf("cfm mu tensor: %w", err)
		}
		td, err := e.api.NewFloat32Tensor(e.mem, []float32{dVal}, []int64{1})
		if err != nil {
			tx.Close()
			tp.Close()
			tm.Close()
			return nil, prof, fmt.Errorf("cfm d tensor: %w", err)
		}
		tBuf := []float32{0}
		tt, err := e.api.NewFloat32Tensor(e.mem, tBuf, []int64{1})
		if err != nil {
			tx.Close()
			tp.Close()
			tm.Close()
			td.Close()
			return nil, prof, fmt.Errorf("cfm t tensor: %w", err)
		}
		cfmInputs := []*ort.Value{tx, tp, tm, tt, td}
		cfmInNames := []string{"x", "prompt_x", "mu", "t", "d"}
		cfmOutNames := []string{"v_pred"}

		var cfmErr error
		for j := 0; j < steps; j++ {
			if err := ctx.Err(); err != nil {
				cfmErr = err
				break
			}
			tBuf[0] = float32(float64(j) / float64(steps))
			outs, err := e.sessCFM.Run(nil, cfmInNames, cfmInputs, cfmOutNames)
			if err != nil {
				cfmErr = fmt.Errorf("cfm_step %d: %w", j, err)
				break
			}
			vPred, _, err := outs[0].Float32Data()
			outs[0].Close()
			if err != nil {
				cfmErr = fmt.Errorf("cfm_step %d out: %w", j, err)
				break
			}
			for ch := 0; ch < 100; ch++ {
				base := ch * tTotal
				for ti := 0; ti < tMin; ti++ {
					x[base+ti] = 0
				}
				for ti := tMin; ti < tTotal; ti++ {
					x[base+ti] += dVal * vPred[base+ti]
				}
			}
		}
		tt.Close()
		td.Close()
		tm.Close()
		tp.Close()
		tx.Close()
		if cfmErr != nil {
			return nil, prof, cfmErr
		}

		// Slice generated part x[:, :, tMin:] into allMel[:, cIdx:end]
		for ch := 0; ch < 100; ch++ {
			copy(allMel[ch*tTodo+cIdx:ch*tTodo+end], x[ch*tTotal+tMin:(ch+1)*tTotal])
		}

		// Update rolling reference if more chunks remain
		if end < tTodo && curChunkLen >= tMin {
			for ch := 0; ch < 100; ch++ {
				copy(curMel2[ch*tMin:(ch+1)*tMin], x[ch*tTotal+tTotal-tMin:(ch+1)*tTotal])
			}
			for ch := 0; ch < 512; ch++ {
				copy(curFeaRef[ch*tMin:(ch+1)*tMin], feaTodo[ch*tTodo+end-tMin:ch*tTodo+end])
			}
		}
	}
	prof.CfmMs = durMs(time.Since(tCfmStart))

	// Denormalize mel: (x + 1) / 2 * (2 - (-12)) + (-12) = (x + 1) * 7 - 12
	for i := range allMel {
		allMel[i] = (allMel[i]+1.0)*7.0 - 12.0
	}

	// 6. HiFi-GAN Vocoder -> 48kHz waveform
	if err := ctx.Err(); err != nil {
		return nil, prof, err
	}
	tHifiStart := time.Now()
	wav, err := e.runHifiGAN(allMel, tTodo)
	if err != nil {
		return nil, prof, fmt.Errorf("hifigan: %w", err)
	}
	prof.HifiGanMs = durMs(time.Since(tHifiStart))

	// Peak normalize only if > 1.0 (matches api.py)
	tPostStart := time.Now()
	var maxAbs float32
	for _, s := range wav {
		if a := float32(math.Abs(float64(s))); a > maxAbs {
			maxAbs = a
		}
	}
	if maxAbs > 1.0 {
		inv := 1.0 / maxAbs
		for i := range wav {
			wav[i] *= inv
		}
	}

	// Optional simple linear speed adjustment if speed != 1.0
	if speed > 0.5 && speed < 2.0 && math.Abs(float64(speed-1.0)) > 0.01 {
		wav = resampleLinear(wav, float64(speed))
	}
	prof.PostMs = durMs(time.Since(tPostStart))
	prof.TotalMs = durMs(time.Since(tClauseStart))
	sr := e.SampleRate()
	if sr <= 0 {
		sr = 48000
	}
	prof.AudioSec = math.Round(float64(len(wav))/float64(sr)*1000.0) / 1000.0
	if prof.AudioSec > 0 {
		prof.RTF = math.Round((prof.TotalMs/1000.0)/prof.AudioSec*1000.0) / 1000.0
	}

	return wav, prof, nil
}

func (e *Engine) runRoberta(inputIDs []int64) ([]float32, error) {
	L := int64(len(inputIDs))
	mask := make([]int64, L)
	types := make([]int64, L)
	for i := range mask {
		mask[i] = 1
	}
	tIDs, err := e.api.NewInt64Tensor(e.mem, inputIDs, []int64{1, L})
	if err != nil {
		return nil, err
	}
	defer tIDs.Close()
	tMask, err := e.api.NewInt64Tensor(e.mem, mask, []int64{1, L})
	if err != nil {
		return nil, err
	}
	defer tMask.Close()
	tTypes, err := e.api.NewInt64Tensor(e.mem, types, []int64{1, L})
	if err != nil {
		return nil, err
	}
	defer tTypes.Close()

	outs, err := e.sessRoberta.Run(nil, []string{"input_ids", "attention_mask", "token_type_ids"}, []*ort.Value{tIDs, tMask, tTypes}, []string{"hidden_state"})
	if err != nil {
		return nil, err
	}
	defer outs[0].Close()
	data, _, err := outs[0].Float32Data()
	return data, err
}

func (e *Engine) runGPTPrefill(x []int64, bert []float32, yPrompt []int64) ([]float32, []float32, []float32, []int64, error) {
	tx, err := e.api.NewInt64Tensor(e.mem, x, []int64{1, int64(len(x))})
	if err != nil {
		return nil, nil, nil, nil, err
	}
	defer tx.Close()
	tb, err := e.api.NewFloat32Tensor(e.mem, bert, []int64{1, 1024, int64(len(x))})
	if err != nil {
		return nil, nil, nil, nil, err
	}
	defer tb.Close()
	ty, err := e.api.NewInt64Tensor(e.mem, yPrompt, []int64{1, int64(len(yPrompt))})
	if err != nil {
		return nil, nil, nil, nil, err
	}
	defer ty.Close()

	outs, err := e.sessPrefill.Run(nil, []string{"x", "bert_feature", "y_prompt"}, []*ort.Value{tx, tb, ty}, []string{"logits", "k_cache", "v_cache"})
	if err != nil {
		return nil, nil, nil, nil, err
	}
	defer func() {
		for _, o := range outs {
			o.Close()
		}
	}()
	logits, _, err := outs[0].Float32Data()
	if err != nil {
		return nil, nil, nil, nil, err
	}
	kc, kDims, err := outs[1].Float32Data()
	if err != nil {
		return nil, nil, nil, nil, err
	}
	vc, _, err := outs[2].Float32Data()
	if err != nil {
		return nil, nil, nil, nil, err
	}
	return logits, kc, vc, kDims, nil
}

func (e *Engine) runGPTDecode(tok int64, posIdx int64, kc, vc []float32, kvShape []int64) ([]float32, []float32, []float32, []int64, error) {
	tt, err := e.api.NewInt64Tensor(e.mem, []int64{tok}, []int64{1, 1})
	if err != nil {
		return nil, nil, nil, nil, err
	}
	defer tt.Close()
	tp, err := e.api.NewInt64Tensor(e.mem, []int64{posIdx}, []int64{1})
	if err != nil {
		return nil, nil, nil, nil, err
	}
	defer tp.Close()
	tk, err := e.api.NewFloat32Tensor(e.mem, kc, kvShape)
	if err != nil {
		return nil, nil, nil, nil, err
	}
	defer tk.Close()
	tv, err := e.api.NewFloat32Tensor(e.mem, vc, kvShape)
	if err != nil {
		return nil, nil, nil, nil, err
	}
	defer tv.Close()

	outs, err := e.sessDecode.Run(nil, []string{"y_token", "pos_idx", "k_cache", "v_cache"}, []*ort.Value{tt, tp, tk, tv}, []string{"logits", "k_cache_out", "v_cache_out"})
	if err != nil {
		return nil, nil, nil, nil, err
	}
	defer func() {
		for _, o := range outs {
			o.Close()
		}
	}()
	logits, _, err := outs[0].Float32Data()
	if err != nil {
		return nil, nil, nil, nil, err
	}
	kOut, kDims, err := outs[1].Float32Data()
	if err != nil {
		return nil, nil, nil, nil, err
	}
	vOut, _, err := outs[2].Float32Data()
	if err != nil {
		return nil, nil, nil, nil, err
	}
	return logits, kOut, vOut, kDims, nil
}

func (e *Engine) runGPTPrefillGPU(x []int64, bert []float32, yPrompt []int64) ([]float32, *ort.Value, *ort.Value, error) {
	tx, err := e.api.NewInt64Tensor(e.mem, x, []int64{1, int64(len(x))})
	if err != nil {
		return nil, nil, nil, err
	}
	defer tx.Close()
	tb, err := e.api.NewFloat32Tensor(e.mem, bert, []int64{1, 1024, int64(len(x))})
	if err != nil {
		return nil, nil, nil, err
	}
	defer tb.Close()
	ty, err := e.api.NewInt64Tensor(e.mem, yPrompt, []int64{1, int64(len(yPrompt))})
	if err != nil {
		return nil, nil, nil, err
	}
	defer ty.Close()

	binding, err := e.sessPrefill.CreateIoBinding()
	if err != nil {
		return nil, nil, nil, err
	}
	defer binding.Close()

	if err := binding.BindInput("x", tx); err != nil {
		return nil, nil, nil, err
	}
	if err := binding.BindInput("bert_feature", tb); err != nil {
		return nil, nil, nil, err
	}
	if err := binding.BindInput("y_prompt", ty); err != nil {
		return nil, nil, nil, err
	}
	if err := binding.BindOutputToDevice("logits", e.mem); err != nil {
		return nil, nil, nil, err
	}
	if err := binding.BindOutputToDevice("k_cache", e.cudaMem); err != nil {
		return nil, nil, nil, err
	}
	if err := binding.BindOutputToDevice("v_cache", e.cudaMem); err != nil {
		return nil, nil, nil, err
	}

	if err := e.sessPrefill.RunWithBinding(nil, binding); err != nil {
		return nil, nil, nil, err
	}
	outs, err := binding.GetBoundOutputValues()
	if err != nil {
		return nil, nil, nil, err
	}
	if len(outs) < 3 {
		for _, o := range outs {
			o.Close()
		}
		return nil, nil, nil, fmt.Errorf("gpt_prefill_gpu expected 3 outputs, got %d", len(outs))
	}
	logits, _, err := outs[0].Float32Data()
	outs[0].Close()
	if err != nil {
		outs[1].Close()
		outs[2].Close()
		return nil, nil, nil, err
	}
	return logits, outs[1], outs[2], nil
}

func (e *Engine) runGPTDecodeGPU(binding *ort.IoBinding, tok int64, posIdx int64, kVal, vVal *ort.Value) ([]float32, *ort.Value, *ort.Value, error) {
	tt, err := e.api.NewInt64Tensor(e.mem, []int64{tok}, []int64{1, 1})
	if err != nil {
		return nil, nil, nil, err
	}
	defer tt.Close()
	tp, err := e.api.NewInt64Tensor(e.mem, []int64{posIdx}, []int64{1})
	if err != nil {
		return nil, nil, nil, err
	}
	defer tp.Close()

	binding.ClearBoundInputs()
	binding.ClearBoundOutputs()
	if err := binding.BindInput("y_token", tt); err != nil {
		return nil, nil, nil, err
	}
	if err := binding.BindInput("pos_idx", tp); err != nil {
		return nil, nil, nil, err
	}
	if err := binding.BindInput("k_cache", kVal); err != nil {
		return nil, nil, nil, err
	}
	if err := binding.BindInput("v_cache", vVal); err != nil {
		return nil, nil, nil, err
	}
	if err := binding.BindOutputToDevice("logits", e.mem); err != nil {
		return nil, nil, nil, err
	}
	if err := binding.BindOutputToDevice("k_cache_out", e.cudaMem); err != nil {
		return nil, nil, nil, err
	}
	if err := binding.BindOutputToDevice("v_cache_out", e.cudaMem); err != nil {
		return nil, nil, nil, err
	}

	if err := e.sessDecode.RunWithBinding(nil, binding); err != nil {
		return nil, nil, nil, err
	}
	outs, err := binding.GetBoundOutputValues()
	if err != nil {
		return nil, nil, nil, err
	}
	if len(outs) < 3 {
		for _, o := range outs {
			o.Close()
		}
		return nil, nil, nil, fmt.Errorf("gpt_decode_gpu expected 3 outputs, got %d", len(outs))
	}
	logits, _, err := outs[0].Float32Data()
	outs[0].Close()
	if err != nil {
		outs[1].Close()
		outs[2].Close()
		return nil, nil, nil, err
	}
	return logits, outs[1], outs[2], nil
}

func (e *Engine) runSoVITSEncp(codes []int64, textIDs []int64, ge []float32) ([]float32, []int64, error) {
	tc, err := e.api.NewInt64Tensor(e.mem, codes, []int64{1, 1, int64(len(codes))})
	if err != nil {
		return nil, nil, err
	}
	defer tc.Close()
	tt, err := e.api.NewInt64Tensor(e.mem, textIDs, []int64{1, int64(len(textIDs))})
	if err != nil {
		return nil, nil, err
	}
	defer tt.Close()
	tg, err := e.api.NewFloat32Tensor(e.mem, ge, []int64{1, 512, 1})
	if err != nil {
		return nil, nil, err
	}
	defer tg.Close()

	outs, err := e.sessEncp.Run(nil, []string{"codes", "text", "ge"}, []*ort.Value{tc, tt, tg}, []string{"fea"})
	if err != nil {
		return nil, nil, err
	}
	defer outs[0].Close()
	return outs[0].Float32Data()
}

func (e *Engine) runCFMStep(x, promptX, mu []float32, seqLen int, t, d float32) ([]float32, error) {
	L := int64(seqLen)
	tx, err := e.api.NewFloat32Tensor(e.mem, x, []int64{1, 100, L})
	if err != nil {
		return nil, err
	}
	defer tx.Close()
	tp, err := e.api.NewFloat32Tensor(e.mem, promptX, []int64{1, 100, L})
	if err != nil {
		return nil, err
	}
	defer tp.Close()
	tm, err := e.api.NewFloat32Tensor(e.mem, mu, []int64{1, 512, L})
	if err != nil {
		return nil, err
	}
	defer tm.Close()
	tt, err := e.api.NewFloat32Tensor(e.mem, []float32{t}, []int64{1})
	if err != nil {
		return nil, err
	}
	defer tt.Close()
	td, err := e.api.NewFloat32Tensor(e.mem, []float32{d}, []int64{1})
	if err != nil {
		return nil, err
	}
	defer td.Close()

	outs, err := e.sessCFM.Run(nil, []string{"x", "prompt_x", "mu", "t", "d"}, []*ort.Value{tx, tp, tm, tt, td}, []string{"v_pred"})
	if err != nil {
		return nil, err
	}
	defer outs[0].Close()
	vPred, _, err := outs[0].Float32Data()
	return vPred, err
}

func (e *Engine) runHifiGAN(mel []float32, melLen int) ([]float32, error) {
	tm, err := e.api.NewFloat32Tensor(e.mem, mel, []int64{1, 100, int64(melLen)})
	if err != nil {
		return nil, err
	}
	defer tm.Close()
	outs, err := e.sessHifiGAN.Run(nil, []string{"mel"}, []*ort.Value{tm}, []string{"wav"})
	if err != nil {
		return nil, err
	}
	defer outs[0].Close()
	wav, _, err := outs[0].Float32Data()
	return wav, err
}

func splitClauses(s string) []string {
	s = strings.TrimSpace(s)
	if s == "" {
		return nil
	}
	var out []string
	var cur strings.Builder
	for _, r := range s {
		cur.WriteRune(r)
		if r == '。' || r == '！' || r == '？' || r == '\n' || r == '!' || r == '?' {
			part := strings.TrimSpace(cur.String())
			if part != "" {
				out = append(out, part)
			}
			cur.Reset()
		}
	}
	if rem := strings.TrimSpace(cur.String()); rem != "" {
		out = append(out, rem)
	}
	return out
}

func resampleLinear(in []float32, rate float64) []float32 {
	if len(in) < 2 || rate <= 0 {
		return in
	}
	outLen := int(float64(len(in)) / rate)
	if outLen < 1 {
		outLen = 1
	}
	out := make([]float32, outLen)
	for i := 0; i < outLen; i++ {
		pos := float64(i) * rate
		idx := int(pos)
		frac := float32(pos - float64(idx))
		if idx+1 < len(in) {
			out[i] = in[idx]*(1-frac) + in[idx+1]*frac
		} else {
			out[i] = in[len(in)-1]
		}
	}
	return out
}
