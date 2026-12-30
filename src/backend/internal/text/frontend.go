package text

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"unicode"
)

type Segment struct {
	Lang     string   // "zh" or "en"
	NormText string   // normalized text for this segment
	Phones   []string // phoneme symbols
	PhoneIDs []int64  // mapped to symbols_v2
	Word2Ph  []int    // only for "zh": len == len([]rune(NormText)), sum == len(Phones)
	InputIDs []int64  // only for "zh": RoBERTa [CLS] + char tokens + [SEP]
}

type Frontend struct {
	symbols   map[string]int64
	vocab     map[string]int64
	opencpop  map[string][]string
	pyChars   map[string]string
	pyPhrases map[string][]string
	cmudict   map[string][]string
	maxPhrase int
}

var letterPhones = map[rune][]string{
	'a': {"EY1"}, 'b': {"B", "IY1"}, 'c': {"S", "IY1"}, 'd': {"D", "IY1"},
	'e': {"IY1"}, 'f': {"EH1", "F"}, 'g': {"JH", "IY1"}, 'h': {"EY1", "CH"},
	'i': {"AY1"}, 'j': {"JH", "EY1"}, 'k': {"K", "EY1"}, 'l': {"EH1", "L"},
	'm': {"EH1", "M"}, 'n': {"EH1", "N"}, 'o': {"OW1"}, 'p': {"P", "IY1"},
	'q': {"K", "Y", "UW1"}, 'r': {"AA1", "R"}, 's': {"EH1", "S"}, 't': {"T", "IY1"},
	'u': {"Y", "UW1"}, 'v': {"V", "IY1"}, 'w': {"D", "AH1", "B", "AH0", "L", "Y", "UW0"},
	'x': {"EH1", "K", "S"}, 'y': {"W", "AY1"}, 'z': {"Z", "IY1"},
}

// Common tech/gaming acronyms that should be spelled letter-by-letter even if short or in CMUdict
var explicitAcronyms = map[string]bool{
	"ai": true, "ui": true, "ue": true, "ux": true, "api": true, "sdk": true,
	"cpu": true, "gpu": true, "fps": true, "npc": true, "rtx": true, "gtx": true,
	"vpn": true, "vip": true, "bgm": true, "dlc": true, "gg": true, "qq": true,
	"pc": true, "vr": true, "ar": true, "os": true, "id": true, "ip": true,
	"url": true, "usb": true, "ssd": true, "hdd": true, "pdf": true, "pcm": true,
	"tts": true, "ok": true, "vs": true, "tv": true, "dj": true, "mv": true,
	"op": true, "hp": true, "mp": true, "xp": true, "kd": true, "kda": true,
	"pvp": true, "pve": true, "afk": true, "brb": true, "omg": true, "wtf": true,
	"rpg": true, "mmo": true, "ios": true, "gpt": true, "llm": true, "onnx": true,
	"dpi": true, "hdr": true, "lcd": true, "oled": true, "hdmi": true, "wifi": true,
}

var puncMap = map[rune]rune{
	'，': ',', '：': ',', '；': ',', '、': ',', '·': ',', '/': ',',
	'。': '.', '\n': '.', '$': '.',
	'！': '!', '？': '?', '—': '-',
	'~': '…', '～': '…',
	',': ',', '.': '.', '!': '!', '?': '?', '-': '-', '…': '…',
}

func Load(packDir string) (*Frontend, error) {
	f := &Frontend{
		symbols:   make(map[string]int64),
		vocab:     make(map[string]int64),
		opencpop:  make(map[string][]string),
		pyChars:   make(map[string]string),
		pyPhrases: make(map[string][]string),
		cmudict:   make(map[string][]string),
	}
	if err := readJSON(filepath.Join(packDir, "symbols_v2.json"), &f.symbols); err != nil {
		return nil, fmt.Errorf("load symbols_v2.json: %w", err)
	}
	if err := readJSON(filepath.Join(packDir, "lexicon", "opencpop_strict.json"), &f.opencpop); err != nil {
		return nil, fmt.Errorf("load opencpop_strict.json: %w", err)
	}
	if err := readJSON(filepath.Join(packDir, "lexicon", "pinyin_chars.json"), &f.pyChars); err != nil {
		return nil, fmt.Errorf("load pinyin_chars.json: %w", err)
	}
	if err := readJSON(filepath.Join(packDir, "lexicon", "pinyin_phrases.json"), &f.pyPhrases); err != nil {
		return nil, fmt.Errorf("load pinyin_phrases.json: %w", err)
	}
	for k := range f.pyPhrases {
		if l := len([]rune(k)); l > f.maxPhrase {
			f.maxPhrase = l
		}
	}
	if f.maxPhrase > 8 {
		f.maxPhrase = 8
	}
	if err := readJSON(filepath.Join(packDir, "lexicon", "cmudict.json"), &f.cmudict); err != nil {
		return nil, fmt.Errorf("load cmudict.json: %w", err)
	}
	if err := f.loadVocab(filepath.Join(packDir, "vocab.txt")); err != nil {
		return nil, fmt.Errorf("load vocab.txt: %w", err)
	}
	return f, nil
}

func (f *Frontend) loadVocab(path string) error {
	file, err := os.Open(path)
	if err != nil {
		return err
	}
	defer file.Close()
	sc := bufio.NewScanner(file)
	var idx int64
	for sc.Scan() {
		f.vocab[sc.Text()] = idx
		idx++
	}
	return sc.Err()
}

func readJSON(path string, dst any) error {
	b, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	return json.Unmarshal(b, dst)
}

func hasHan(s string) bool {
	for _, r := range s {
		if unicode.Is(unicode.Han, r) {
			return true
		}
	}
	return false
}

// Process converts Chinese, English, or mixed text into Segments ready for RoBERTa + GPT + SoVITS.
func (f *Frontend) Process(raw string) []Segment {
	s := strings.TrimSpace(raw)
	if s == "" {
		return nil
	}
	pureEN := !hasHan(s)
	runesAll := []rune(s)
	last := runesAll[len(runesAll)-1]
	if _, ok := puncMap[last]; !ok {
		if pureEN {
			s += "."
		} else {
			s += "。"
		}
	}

	if pureEN {
		seg := f.processEN(s, true)
		if len(seg.PhoneIDs) == 0 {
			return nil
		}
		// Match api.py short-utterance pause padding
		if len(seg.Phones) < 6 {
			seg.Phones = append([]string{"."}, seg.Phones...)
			seg.PhoneIDs = f.phonesToIDs(seg.Phones)
		}
		return []Segment{seg}
	}

	// Mixed Chinese + English: keep spaces & English punctuation attached to English runs
	type rawChunk struct {
		lang string
		text string
	}
	var chunks []rawChunk
	var cur strings.Builder
	curLang := ""
	flush := func() {
		if cur.Len() > 0 && curLang != "" {
			chunks = append(chunks, rawChunk{lang: curLang, text: cur.String()})
			cur.Reset()
		}
	}

	runes := []rune(s)
	for i := 0; i < len(runes); i++ {
		r := runes[i]
		if isASCIILetter(r) {
			if curLang != "en" {
				flush()
				curLang = "en"
			}
			cur.WriteRune(r)
		} else if curLang == "en" && (r == 39 || r == '-' || r == ' ') {
			// Stay in EN if followed (after optional spaces) by another ASCII letter
			j := i + 1
			for j < len(runes) && runes[j] == ' ' {
				j++
			}
			if j < len(runes) && isASCIILetter(runes[j]) {
				cur.WriteRune(r)
			} else if r != ' ' {
				flush()
				curLang = "zh"
				cur.WriteRune(r)
			}
		} else if unicode.IsSpace(r) {
			if curLang == "en" {
				cur.WriteRune(' ')
			}
		} else {
			if curLang != "zh" {
				flush()
				curLang = "zh"
			}
			cur.WriteRune(r)
		}
	}
	flush()

	var segs []Segment
	totalPhones := 0
	for _, ch := range chunks {
		if ch.lang == "en" {
			seg := f.processEN(ch.text, false)
			if len(seg.PhoneIDs) > 0 {
				segs = append(segs, seg)
				totalPhones += len(seg.PhoneIDs)
			}
		} else {
			seg := f.processZH(ch.text)
			if len(seg.PhoneIDs) > 0 {
				segs = append(segs, seg)
				totalPhones += len(seg.PhoneIDs)
			}
		}
	}

	if totalPhones > 0 && totalPhones < 6 && len(segs) > 0 {
		// Prepend pause phoneme to avoid short-utterance acoustic collapse (api.py line 608)
		dotID := f.symbols["."]
		if segs[0].Lang == "en" {
			segs[0].Phones = append([]string{"."}, segs[0].Phones...)
			segs[0].PhoneIDs = append([]int64{dotID}, segs[0].PhoneIDs...)
		}
	}
	return segs
}

func (f *Frontend) processEN(raw string, standalone bool) Segment {
	// Normalize smart quotes & Chinese punctuation inside EN segments
	s := strings.ReplaceAll(raw, "’", "'")
	s = strings.ReplaceAll(s, "‘", "'")
	s = strings.ReplaceAll(s, "，", ",")
	s = strings.ReplaceAll(s, "。", ".")
	s = strings.ReplaceAll(s, "！", "!")
	s = strings.ReplaceAll(s, "？", "?")
	s = strings.ReplaceAll(s, "：", ",")
	s = strings.ReplaceAll(s, "；", ",")

	// Tokenize into words, numbers, and punctuation
	var tokens []string
	var cur strings.Builder
	curKind := 0 // 1=word, 2=digits
	flushTok := func() {
		if cur.Len() > 0 {
			tokens = append(tokens, cur.String())
			cur.Reset()
		}
		curKind = 0
	}

	runes := []rune(s)
	for i := 0; i < len(runes); i++ {
		r := runes[i]
		if isASCIILetter(r) || (r == 39 && curKind == 1 && i+1 < len(runes) && isASCIILetter(runes[i+1])) {
			if curKind != 1 {
				flushTok()
				curKind = 1
			}
			cur.WriteRune(r)
		} else if r >= '0' && r <= '9' {
			if curKind != 2 {
				flushTok()
				curKind = 2
			}
			cur.WriteRune(r)
		} else {
			flushTok()
			if m, ok := puncMap[r]; ok && m != '-' {
				tokens = append(tokens, string(m))
			}
		}
	}
	flushTok()

	var phones []string
	for _, tok := range tokens {
		if len(tok) == 1 {
			r := rune(tok[0])
			if r == ',' || r == '.' || r == '!' || r == '?' || r == '…' {
				phones = append(phones, tok)
				continue
			}
		}
		if tok[0] >= '0' && tok[0] <= '9' {
			for _, nw := range digitsToENWords(tok) {
				phones = append(phones, f.lookupENWord(nw)...)
			}
			continue
		}
		// Split CamelCase words (e.g. ChatGPT -> Chat + GPT, SteamDeck -> Steam + Deck, iPhone -> i + Phone)
		for _, sub := range splitCamelCase(tok) {
			phones = append(phones, f.lookupENWord(sub)...)
		}
	}

	// Match cleaner.py: short EN segments get leading comma pause
	if standalone && len(phones) > 0 && len(phones) < 4 {
		phones = append([]string{","}, phones...)
	}

	return Segment{
		Lang:     "en",
		NormText: strings.TrimSpace(raw),
		Phones:   phones,
		PhoneIDs: f.phonesToIDs(phones),
	}
}

func (f *Frontend) lookupENWord(word string) []string {
	lw := strings.ToLower(word)
	if lw == "" {
		return nil
	}

	// 1. Explicit tech/gaming acronyms (AI, UE, FPS, GG, OK, RTX, etc.)
	if explicitAcronyms[lw] {
		if lw == "ok" {
			return []string{"OW1", "K", "EY1"}
		}
		if lw == "wifi" {
			return []string{"W", "AY1", "F", "AY1"}
		}
		if lw == "onnx" {
			return []string{"AA1", "N", "IH0", "K", "S"}
		}
		return spellLetters(lw)
	}

	// 2. Direct CMUdict lookup (works for normal words AND ALL-CAPS words like HELLO, STOP, GAME!)
	if phs, ok := f.cmudict[lw]; ok {
		return phs
	}

	// 3. Common contractions fallback (e.g. it's, don't, we're, I'm, won't)
	if idx := strings.IndexByte(lw, 39); idx > 0 {
		base := lw[:idx]
		suf := lw[idx+1:]
		if bPh, ok := f.cmudict[base]; ok {
			out := append([]string(nil), bPh...)
			switch suf {
			case "s":
				out = append(out, pluralSuffixPhone(bPh))
				return out
			case "m":
				return append(out, "M")
			case "re":
				return append(out, "ER0")
			case "ve":
				return append(out, "V")
			case "ll":
				return append(out, "L")
			case "d":
				return append(out, "D")
			}
		}
	}

	// 4. All-consonant / no-vowel short token -> spell letters (e.g. GSV, CRT, BGM, KTV)
	if !hasEnglishVowel(lw) && len(lw) <= 6 {
		return spellLetters(lw)
	}

	// 5. Inflection stripping (-s, -es, -ed, -ing, -er, -ly)
	if phs := f.tryInflectionLookup(lw); len(phs) > 0 {
		return phs
	}

	// 6. Compound word splitting against CMUdict (e.g. minecraft -> mine+craft, deepseek -> deep+seek, antigravity -> anti+gravity)
	if phs := f.tryCompoundSplit(lw); len(phs) > 0 {
		return phs
	}

	// 7. Rule-based English Letter-to-Sound (LTS) for pronounceable OOV words (Mambo, Genshin, Valorant, Nvidia, Bilibili)
	return englishRuleG2P(lw)
}

func (f *Frontend) tryInflectionLookup(lw string) []string {
	if len(lw) > 4 && strings.HasSuffix(lw, "ing") {
		stem := lw[:len(lw)-3]
		for _, cand := range []string{stem, stem + "e", trimDoubleLast(stem)} {
			if phs, ok := f.cmudict[cand]; ok {
				return append(append([]string(nil), phs...), "IH0", "NG")
			}
		}
	}
	if len(lw) > 3 && strings.HasSuffix(lw, "ed") {
		stem := lw[:len(lw)-2]
		for _, cand := range []string{stem, stem + "e", trimDoubleLast(stem)} {
			if phs, ok := f.cmudict[cand]; ok {
				return append(append([]string(nil), phs...), pastSuffixPhone(phs))
			}
		}
	}
	if len(lw) > 3 && strings.HasSuffix(lw, "es") {
		stem := lw[:len(lw)-2]
		if phs, ok := f.cmudict[stem]; ok {
			return append(append([]string(nil), phs...), "IH0", "Z")
		}
	}
	if len(lw) > 3 && strings.HasSuffix(lw, "s") && !strings.HasSuffix(lw, "ss") {
		stem := lw[:len(lw)-1]
		if phs, ok := f.cmudict[stem]; ok {
			return append(append([]string(nil), phs...), pluralSuffixPhone(phs))
		}
	}
	if len(lw) > 4 && strings.HasSuffix(lw, "ly") {
		stem := lw[:len(lw)-2]
		if phs, ok := f.cmudict[stem]; ok {
			return append(append([]string(nil), phs...), "L", "IY0")
		}
	}
	if len(lw) > 4 && strings.HasSuffix(lw, "er") {
		stem := lw[:len(lw)-2]
		for _, cand := range []string{stem, stem + "e", trimDoubleLast(stem)} {
			if phs, ok := f.cmudict[cand]; ok {
				return append(append([]string(nil), phs...), "ER0")
			}
		}
	}
	return nil
}

func (f *Frontend) tryCompoundSplit(lw string) []string {
	if len(lw) < 5 {
		return nil
	}
	for split := len(lw) - 2; split >= 2; split-- {
		left, right := lw[:split], lw[split:]
		lp, lok := f.cmudict[left]
		rp, rok := f.cmudict[right]
		if lok && rok {
			out := make([]string, 0, len(lp)+len(rp))
			out = append(out, lp...)
			out = append(out, rp...)
			return out
		}
	}
	return nil
}

func trimDoubleLast(s string) string {
	if len(s) >= 2 && s[len(s)-1] == s[len(s)-2] {
		return s[:len(s)-1]
	}
	return s
}

func pluralSuffixPhone(phs []string) string {
	if len(phs) == 0 {
		return "Z"
	}
	switch phs[len(phs)-1] {
	case "P", "T", "K", "F", "TH":
		return "S"
	default:
		return "Z"
	}
}

func pastSuffixPhone(phs []string) string {
	if len(phs) == 0 {
		return "D"
	}
	switch phs[len(phs)-1] {
	case "P", "K", "F", "S", "SH", "CH", "TH":
		return "T"
	default:
		return "D"
	}
}

// englishRuleG2P provides clean ARPAbet approximations for pronounceable OOV words (e.g. Mambo, Genshin, Valorant, Nvidia).
func englishRuleG2P(w string) []string {
	var out []string
	n := len(w)
	stressed := false
	addVowel := func(base string) {
		if !stressed {
			out = append(out, base+"1")
			stressed = true
		} else {
			out = append(out, base+"0")
		}
	}

	for i := 0; i < n; {
		rem := w[i:]
		// Common multi-letter suffixes & digraphs
		switch {
		case strings.HasPrefix(rem, "tion"):
			out = append(out, "SH", "AH0", "N")
			i += 4
		case strings.HasPrefix(rem, "sion"):
			out = append(out, "ZH", "AH0", "N")
			i += 4
		case strings.HasPrefix(rem, "tch"):
			out = append(out, "CH")
			i += 3
		case strings.HasPrefix(rem, "igh"):
			addVowel("AY")
			i += 3
		case strings.HasPrefix(rem, "sh"):
			out = append(out, "SH")
			i += 2
		case strings.HasPrefix(rem, "ch"):
			out = append(out, "CH")
			i += 2
		case strings.HasPrefix(rem, "th"):
			out = append(out, "TH")
			i += 2
		case strings.HasPrefix(rem, "ph"):
			out = append(out, "F")
			i += 2
		case strings.HasPrefix(rem, "wh"):
			out = append(out, "W")
			i += 2
		case strings.HasPrefix(rem, "ng"):
			out = append(out, "NG")
			i += 2
		case strings.HasPrefix(rem, "ck"):
			out = append(out, "K")
			i += 2
		case strings.HasPrefix(rem, "qu"):
			out = append(out, "K", "W")
			i += 2
		case strings.HasPrefix(rem, "ee") || strings.HasPrefix(rem, "ea"):
			addVowel("IY")
			i += 2
		case strings.HasPrefix(rem, "oo"):
			addVowel("UW")
			i += 2
		case strings.HasPrefix(rem, "ou") || strings.HasPrefix(rem, "ow"):
			addVowel("AW")
			i += 2
		case strings.HasPrefix(rem, "ai") || strings.HasPrefix(rem, "ay"):
			addVowel("EY")
			i += 2
		case strings.HasPrefix(rem, "oi") || strings.HasPrefix(rem, "oy"):
			addVowel("OY")
			i += 2
		case strings.HasPrefix(rem, "au") || strings.HasPrefix(rem, "aw"):
			addVowel("AO")
			i += 2
		case strings.HasPrefix(rem, "oa"):
			addVowel("OW")
			i += 2
		case strings.HasPrefix(rem, "ar"):
			addVowel("AA")
			out = append(out, "R")
			i += 2
		case strings.HasPrefix(rem, "er") || strings.HasPrefix(rem, "ir") || strings.HasPrefix(rem, "ur"):
			addVowel("ER")
			i += 2
		case strings.HasPrefix(rem, "or"):
			addVowel("AO")
			out = append(out, "R")
			i += 2
		default:
			c := w[i]
			// Skip doubled consonant
			if i+1 < n && w[i+1] == c && !isVowelByte(c) {
				i++
			}
			switch c {
			case 'a':
				if i+2 < n && w[n-1] == 'e' && i == n-3 {
					addVowel("EY")
				} else if i+1 < n && (w[i+1] == 'm' || w[i+1] == 'n' || w[i+1] == 'l') {
					addVowel("AA")
				} else {
					addVowel("AE")
				}
			case 'e':
				if i == n-1 && n > 2 && stressed {
					// silent final e
				} else {
					addVowel("EH")
				}
			case 'i':
				if i == n-1 {
					addVowel("IY")
				} else {
					addVowel("IH")
				}
			case 'o':
				if i == n-1 {
					addVowel("OW")
				} else {
					addVowel("AA")
				}
			case 'u':
				addVowel("AH")
			case 'y':
				if i == 0 {
					out = append(out, "Y")
				} else {
					addVowel("IY")
				}
			case 'b':
				out = append(out, "B")
			case 'c':
				if i+1 < n && (w[i+1] == 'e' || w[i+1] == 'i' || w[i+1] == 'y') {
					out = append(out, "S")
				} else {
					out = append(out, "K")
				}
			case 'd':
				out = append(out, "D")
			case 'f':
				out = append(out, "F")
			case 'g':
				if i+1 < n && (w[i+1] == 'e' || w[i+1] == 'i' || w[i+1] == 'y') {
					out = append(out, "JH")
				} else {
					out = append(out, "G")
				}
			case 'h':
				out = append(out, "HH")
			case 'j':
				out = append(out, "JH")
			case 'k':
				out = append(out, "K")
			case 'l':
				out = append(out, "L")
			case 'm':
				out = append(out, "M")
			case 'n':
				out = append(out, "N")
			case 'p':
				out = append(out, "P")
			case 'q':
				out = append(out, "K")
			case 'r':
				out = append(out, "R")
			case 's':
				out = append(out, "S")
			case 't':
				out = append(out, "T")
			case 'v':
				out = append(out, "V")
			case 'w':
				out = append(out, "W")
			case 'x':
				out = append(out, "K", "S")
			case 'z':
				out = append(out, "Z")
			}
			i++
		}
	}
	if len(out) == 0 {
		return spellLetters(w)
	}
	return out
}

func spellLetters(lw string) []string {
	var phones []string
	for _, r := range lw {
		if lp, ok := letterPhones[r]; ok {
			phones = append(phones, lp...)
		}
	}
	return phones
}

func splitCamelCase(w string) []string {
	if len(w) <= 2 {
		return []string{w}
	}
	var parts []string
	start := 0
	for i := 1; i < len(w); i++ {
		prev := w[i-1]
		curr := w[i]
		var next byte
		if i+1 < len(w) {
			next = w[i+1]
		}
		// lower -> UPPER (e.g. iPhone, SteamDeck, ChatGPT)
		isLowerToUpper := prev >= 'a' && prev <= 'z' && curr >= 'A' && curr <= 'Z'
		// UPPER -> UPPER+lower (e.g. WinUI -> Win + UI, HTTPServer -> HTTP + Server)
		isAcronymEnd := prev >= 'A' && prev <= 'Z' && curr >= 'A' && curr <= 'Z' && next >= 'a' && next <= 'z'
		if isLowerToUpper || isAcronymEnd {
			parts = append(parts, w[start:i])
			start = i
		}
	}
	parts = append(parts, w[start:])
	return parts
}

func isVowelByte(c byte) bool {
	return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u' || c == 'y'
}

func hasEnglishVowel(lw string) bool {
	for i := 0; i < len(lw); i++ {
		if isVowelByte(lw[i]) {
			return true
		}
	}
	return false
}

var enOnes = []string{"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
	"ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"}
var enTens = []string{"", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"}

func digitsToENWords(num string) []string {
	if len(num) == 1 {
		return []string{enOnes[num[0]-'0']}
	}
	if len(num) == 2 {
		v := int(num[0]-'0')*10 + int(num[1]-'0')
		if v < 20 {
			return []string{enOnes[v]}
		}
		t, o := v/10, v%10
		if o == 0 {
			return []string{enTens[t]}
		}
		return []string{enTens[t], enOnes[o]}
	}
	if num == "100" {
		return []string{"one", "hundred"}
	}
	out := make([]string, 0, len(num))
	for i := 0; i < len(num); i++ {
		out = append(out, enOnes[num[i]-'0'])
	}
	return out
}

func (f *Frontend) processZH(raw string) Segment {
	norm := normalizeZH(raw)
	runes := []rune(norm)
	if len(runes) == 0 {
		return Segment{}
	}

	pinyins := make([]string, len(runes))
	isPunc := make([]bool, len(runes))
	for i := 0; i < len(runes); {
		r := runes[i]
		if _, ok := puncMap[r]; ok {
			pinyins[i] = string(r)
			isPunc[i] = true
			i++
			continue
		}
		matched := false
		maxL := f.maxPhrase
		if i+maxL > len(runes) {
			maxL = len(runes) - i
		}
		for l := maxL; l >= 2; l-- {
			sub := string(runes[i : i+l])
			if pys, ok := f.pyPhrases[sub]; ok && len(pys) == l {
				copy(pinyins[i:i+l], pys)
				i += l
				matched = true
				break
			}
		}
		if !matched {
			if py, ok := f.pyChars[string(r)]; ok {
				pinyins[i] = py
			} else {
				pinyins[i] = "UNK"
			}
			i++
		}
	}

	for i := 0; i+1 < len(pinyins); i++ {
		if !isPunc[i] && !isPunc[i+1] && strings.HasSuffix(pinyins[i], "3") && strings.HasSuffix(pinyins[i+1], "3") {
			pinyins[i] = pinyins[i][:len(pinyins[i])-1] + "2"
		}
	}

	var phones []string
	word2ph := make([]int, len(runes))
	for i, py := range pinyins {
		if isPunc[i] {
			phones = append(phones, py)
			word2ph[i] = 1
			continue
		}
		if syms := f.pinyinToOpencpop(py); len(syms) > 0 {
			phones = append(phones, syms...)
			word2ph[i] = len(syms)
		} else {
			phones = append(phones, "UNK")
			word2ph[i] = 1
		}
	}

	inputIDs := make([]int64, 0, len(runes)+2)
	clsID := f.vocab["[CLS]"]
	sepID := f.vocab["[SEP]"]
	unkID := f.vocab["[UNK]"]
	inputIDs = append(inputIDs, clsID)
	for _, r := range runes {
		if id, ok := f.vocab[string(r)]; ok {
			inputIDs = append(inputIDs, id)
		} else {
			inputIDs = append(inputIDs, unkID)
		}
	}
	inputIDs = append(inputIDs, sepID)

	return Segment{
		Lang:     "zh",
		NormText: norm,
		Phones:   phones,
		PhoneIDs: f.phonesToIDs(phones),
		Word2Ph:  word2ph,
		InputIDs: inputIDs,
	}
}

func (f *Frontend) pinyinToOpencpop(py string) []string {
	if py == "" || py == "UNK" {
		return nil
	}
	tone := "5"
	base := py
	last := py[len(py)-1]
	if last >= '1' && last <= '5' {
		tone = string(last)
		base = py[:len(py)-1]
	}
	base = strings.ReplaceAll(base, "ü", "v")
	base = strings.ReplaceAll(base, "u:", "v")
	if syms, ok := f.opencpop[base]; ok && len(syms) > 0 {
		out := make([]string, len(syms))
		copy(out, syms)
		out[len(out)-1] = out[len(out)-1] + tone
		return out
	}
	return nil
}

func (f *Frontend) phonesToIDs(phones []string) []int64 {
	unkID := f.symbols["UNK"]
	ids := make([]int64, len(phones))
	for i, ph := range phones {
		if id, ok := f.symbols[ph]; ok {
			ids[i] = id
		} else {
			ids[i] = unkID
		}
	}
	return ids
}

func normalizeZH(raw string) string {
	s := strings.ReplaceAll(raw, "嗯", "恩")
	s = strings.ReplaceAll(s, "呣", "母")
	s = strings.ReplaceAll(s, "...", "…")
	s = replaceDigitsWithChinese(s)
	var b strings.Builder
	for _, r := range s {
		if m, ok := puncMap[r]; ok {
			b.WriteRune(m)
		} else if unicode.Is(unicode.Han, r) {
			b.WriteRune(r)
		}
	}
	return b.String()
}

func replaceDigitsWithChinese(s string) string {
	var b strings.Builder
	runes := []rune(s)
	for i := 0; i < len(runes); {
		if runes[i] >= '0' && runes[i] <= '9' {
			j := i
			for j < len(runes) && runes[j] >= '0' && runes[j] <= '9' {
				j++
			}
			b.WriteString(digitsToZH(string(runes[i:j])))
			i = j
		} else {
			b.WriteRune(runes[i])
			i++
		}
	}
	return b.String()
}

var zhDigits = []rune{'零', '一', '二', '三', '四', '五', '六', '七', '八', '九'}

func digitsToZH(num string) string {
	if len(num) == 1 {
		return string(zhDigits[num[0]-'0'])
	}
	if len(num) == 2 {
		d1, d2 := num[0]-'0', num[1]-'0'
		if d1 == 1 {
			if d2 == 0 {
				return "十"
			}
			return "十" + string(zhDigits[d2])
		}
		if d2 == 0 {
			return string(zhDigits[d1]) + "十"
		}
		return string(zhDigits[d1]) + "十" + string(zhDigits[d2])
	}
	if num == "100" {
		return "一百"
	}
	var b strings.Builder
	for i := 0; i < len(num); i++ {
		b.WriteRune(zhDigits[num[i]-'0'])
	}
	return b.String()
}

func isASCIILetter(r rune) bool {
	return (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z')
}

