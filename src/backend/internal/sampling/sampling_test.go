package sampling

import (
	"math/rand"
	"testing"
)

func TestEOSSuppressionFirst11Steps(t *testing.T) {
	logits := make([]float32, 1025)
	logits[1024] = 100.0
	logits[7] = 20.0
	rng := rand.New(rand.NewSource(1))
	tok, stop := SampleNext(logits, nil, 0, DefaultParams(), rng)
	if stop || tok != 7 {
		t.Fatalf("expected EOS suppressed at step 0, got tok=%d stop=%v", tok, stop)
	}
	tok2, stop2 := SampleNext(logits, nil, 11, DefaultParams(), rng)
	if !stop2 || tok2 != 1024 {
		t.Fatalf("expected EOS stop at step 11, got tok=%d stop=%v", tok2, stop2)
	}
}

func TestRepetitionPenaltyUniqueOnce(t *testing.T) {
	logits := make([]float32, 10)
	logits[2] = 4.0
	logits[3] = 3.5
	p := Params{TopK: 1, TopP: 1.0, Temperature: 1.0, RepetitionPenalty: 1.35, EOSToken: 9}
	rng := rand.New(rand.NewSource(1))
	// Token 2 repeated 5 times -> penalized once: 4.0/1.35 = 2.96 < 3.5 -> picks 3
	tok, _ := SampleNext(logits, []int64{2, 2, 2, 2, 2}, 15, p, rng)
	if tok != 3 {
		t.Fatalf("expected token 3, got %d", tok)
	}
}

