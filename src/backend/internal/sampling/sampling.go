package sampling

import (
	"math"
	"math/rand"
	"sort"
)

type Params struct {
	TopK              int
	TopP              float64
	Temperature       float64
	RepetitionPenalty float64
	EOSToken          int64
}

func DefaultParams() Params {
	return Params{
		TopK:              15,
		TopP:              0.8,
		Temperature:       0.8,
		RepetitionPenalty: 1.35,
		EOSToken:          1024,
	}
}

// SampleNext mirrors GPT-SoVITS AR/models/utils.py::sample + t2s_model.py EOS handling.
// Returns (nextToken, shouldStop).
func SampleNext(rawLogits []float32, prevTokens []int64, step int, p Params, rng *rand.Rand) (int64, bool) {
	n := len(rawLogits)
	if step < 11 && int(p.EOSToken) < n {
		// Suppress EOS for first 11 steps (idx < 11)
		n = n - 1
	}
	logits := make([]float64, n)
	for i := 0; i < n; i++ {
		logits[i] = float64(rawLogits[i])
	}

	// 1. Repetition penalty (unique tokens, applied once like gather+scatter_)
	if len(prevTokens) > 0 && p.RepetitionPenalty != 1.0 && p.RepetitionPenalty > 0 {
		seen := make(map[int64]struct{}, len(prevTokens))
		for _, tok := range prevTokens {
			if tok < 0 || int(tok) >= n {
				continue
			}
			if _, ok := seen[tok]; ok {
				continue
			}
			seen[tok] = struct{}{}
			if logits[tok] < 0 {
				logits[tok] *= p.RepetitionPenalty
			} else {
				logits[tok] /= p.RepetitionPenalty
			}
		}
	}

	// Argmax after repetition penalty (matches in-place scatter_ in utils.py)
	argmaxIdx := 0
	argmaxVal := logits[0]
	for i := 1; i < n; i++ {
		if logits[i] > argmaxVal {
			argmaxVal = logits[i]
			argmaxIdx = i
		}
	}

	// 2. Top-P filtering
	if p.TopP > 0 && p.TopP < 1.0 {
		idx := make([]int, n)
		for i := range idx {
			idx[i] = i
		}
		sort.Slice(idx, func(i, j int) bool {
			return logits[idx[i]] > logits[idx[j]]
		})
		maxL := logits[idx[0]]
		exps := make([]float64, n)
		sumExp := 0.0
		for i, k := range idx {
			e := math.Exp(logits[k] - maxL)
			exps[i] = e
			sumExp += e
		}
		cum := 0.0
		for i, k := range idx {
			cum += exps[i] / sumExp
			if i > 0 && cum > p.TopP {
				logits[k] = math.Inf(-1)
			}
		}
	}

	// 3. Temperature
	temp := p.Temperature
	if temp < 1e-5 {
		temp = 1e-5
	}
	for i := range logits {
		if !math.IsInf(logits[i], -1) {
			logits[i] /= temp
		}
	}

	// 4. Top-K filtering
	if p.TopK > 0 && p.TopK < n {
		vals := make([]float64, n)
		copy(vals, logits)
		sort.Slice(vals, func(i, j int) bool { return vals[i] > vals[j] })
		pivot := vals[p.TopK-1]
		for i := range logits {
			if logits[i] < pivot {
				logits[i] = math.Inf(-1)
			}
		}
	}

	// 5. Softmax & multinomial draw
	maxL := math.Inf(-1)
	for _, v := range logits {
		if v > maxL {
			maxL = v
		}
	}
	probs := make([]float64, n)
	sumP := 0.0
	for i, v := range logits {
		if !math.IsInf(v, -1) {
			e := math.Exp(v - maxL)
			probs[i] = e
			sumP += e
		}
	}

	sampled := int64(argmaxIdx)
	if sumP > 0 && !math.IsNaN(sumP) {
		r := rng.Float64() * sumP
		acc := 0.0
		for i, pr := range probs {
			acc += pr
			if acc >= r {
				sampled = int64(i)
				break
			}
		}
	}

	stop := int64(argmaxIdx) == p.EOSToken || sampled == p.EOSToken
	return sampled, stop
}
