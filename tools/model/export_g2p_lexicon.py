import json
import os
import sys
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parents[2]
ORIG_ROOT = Path(os.environ.get("MAMBO_ORIG_DIR", "./reference/MamboTTS"))
GSV_TEXT = ORIG_ROOT / "GPT-SoVITS" / "GPT_SoVITS" / "text"
OUT_DIR = REPO_ROOT / "models" / "shared-v4" / "lexicon"
OUT_DIR.mkdir(parents=True, exist_ok=True)

from pypinyin.pinyin_dict import pinyin_dict
from pypinyin.phrases_dict import phrases_dict
from pypinyin.contrib.tone_convert import to_tone3, to_initials, to_finals_tone3

# 1. opencpop-strict.txt
opencpop = {}
for line in (GSV_TEXT / "opencpop-strict.txt").read_text(encoding="utf-8").splitlines():
    parts = line.strip().split("\t")
    if len(parts) == 2:
        opencpop[parts[0]] = parts[1].split()
(OUT_DIR / "opencpop_strict.json").write_text(json.dumps(opencpop, ensure_ascii=False), encoding="utf-8")

# 2. Chinese single-char -> tone3 pinyin (e.g. "ni3")
chars = {}
for code, py_str in pinyin_dict.items():
    ch = chr(code)
    first_py = py_str.split(",")[0].strip()
    t3 = to_tone3(first_py, neutral_tone_with_five=True)
    if t3:
        chars[ch] = t3
(OUT_DIR / "pinyin_chars.json").write_text(json.dumps(chars, ensure_ascii=False), encoding="utf-8")

# 3. Chinese polyphone phrases -> list of tone3 pinyin
phrases = {}
for word, py_list in phrases_dict.items():
    if len(word) >= 2 and len(py_list) == len(word):
        t3_list = [to_tone3(p[0], neutral_tone_with_five=True) for p in py_list]
        # Only store if it differs from single-char default (saves huge space & load time!)
        default_list = [chars.get(c, "") for c in word]
        if t3_list != default_list:
            phrases[word] = t3_list
(OUT_DIR / "pinyin_phrases.json").write_text(json.dumps(phrases, ensure_ascii=False), encoding="utf-8")

# 4. English CMUdict (cmudict-fast.rep / cmudict.rep + engdict-hot.rep)
en_dict = {}
for fname in ["cmudict.rep", "engdict-hot.rep"]:
    p = GSV_TEXT / fname
    if not p.exists():
        continue
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith(";;;"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        w = parts[0].lower()
        if "(" in w:
            continue  # skip alternate pronunciations like word(2)
        en_dict[w] = parts[1:]
(OUT_DIR / "cmudict.json").write_text(json.dumps(en_dict, ensure_ascii=False), encoding="utf-8")

print(f"Exported lexicon: opencpop={len(opencpop)}, chars={len(chars)}, poly_phrases={len(phrases)}, cmudict={len(en_dict)}")
