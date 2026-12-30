package text

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestFrontendZHAndMixedAndEN(t *testing.T) {
	packDir := os.Getenv("MAMBO_ASSETS_DIR")
	if packDir == "" {
		packDir = filepath.Join("..", "..", "..", "..", "models", "shared-v4")
	}
	if _, err := os.Stat(packDir); err != nil {
		t.Skip("model assets not found")
	}
	fe, err := Load(packDir)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}

	// 1. Pure English with punctuation MUST stay single EN segment (never split punctuation to ZH!)
	en1 := fe.Process("Hello, world! How are you?")
	if len(en1) != 1 || en1[0].Lang != "en" {
		t.Fatalf("expected 1 EN segment, got %d: %+v", len(en1), en1)
	}
	t.Logf("EN1: %v", en1[0].Phones)

	// 2. Pure English with digits -> English number words
	en2 := fe.Process("I have 2 cats and 15 dogs.")
	if len(en2) != 1 || en2[0].Lang != "en" {
		t.Fatalf("expected 1 EN segment for EN+digits, got %d", len(en2))
	}
	t.Logf("EN2: %v", en2[0].Phones)

	// 3. ALL-CAPS real words (STOP, GAME) pronounced as words, NOT spelled out; acronyms (AI, FPS, UE) spelled out!
	en3 := fe.Process("STOP the GAME, FPS is low!")
	joined3 := strings.Join(en3[0].Phones, " ")
	if !strings.Contains(joined3, "S T AA1 P") || !strings.Contains(joined3, "G EY1 M") {
		t.Fatalf("ALL-CAPS words STOP/GAME should be pronounced as words, got: %s", joined3)
	}
	if !strings.Contains(joined3, "EH1 F P IY1 EH1 S") {
		t.Fatalf("FPS should be spelled out, got: %s", joined3)
	}
	t.Logf("EN3: %v", en3[0].Phones)

	// 4. CamelCase, Compound words, and OOV proper nouns (Mambo, Minecraft, ChatGPT, Genshin, Nvidia)
	for _, w := range []string{"Mambo", "Minecraft", "ChatGPT", "SteamDeck", "Genshin", "Nvidia", "Antigravity"} {
		seg := fe.Process(w)
		t.Logf("Word %-12s -> %v", w, seg[0].Phones)
		if len(seg[0].Phones) == 0 {
			t.Fatalf("empty phones for %s", w)
		}
	}

	// 5. Mixed CN+EN
	mix := fe.Process("今天用 UE5 做第 3 个测试。")
	if len(mix) != 3 || mix[1].Lang != "en" {
		t.Fatalf("expected 3 segments (zh, en, zh), got %d", len(mix))
	}
	t.Logf("MIX: zh0=%v en1=%v zh2=%v", mix[0].Phones, mix[1].Phones, mix[2].Phones)
}
