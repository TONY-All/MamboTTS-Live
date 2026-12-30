"""Pack MamboTTS Live Phase-1 split model directories into uploadable ZIPs + SHA-256 + manifest.

Outputs to <repo>/artifacts/release/resources/:
  - mambotts-shared-v4.zip (+ .sha256)
  - mambotts-voice-manbo-v4.zip (+ .sha256)
  - resource_manifest.json (populated with real HF / HF-Mirror / ModelScope URLs when repo IDs provided)
  - README.md (model card for Hugging Face & ModelScope)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SHARED_DIR = ROOT / "models" / "shared-v4"
VOICE_DIR = ROOT / "models" / "voices" / "manbo"
OUT_DIR = ROOT / "artifacts" / "release" / "resources"


def zip_dir(src_dir: Path, zip_path: Path) -> tuple[int, str]:
    print(f"Packing {src_dir} -> {zip_path.name} ...")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as zf:
        for p in sorted(src_dir.rglob("*")):
            if p.is_file():
                rel = p.relative_to(src_dir).as_posix()
                zf.write(p, arcname=rel)
    h = hashlib.sha256()
    with zip_path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    digest = h.hexdigest().upper()
    size = zip_path.stat().st_size
    (zip_path.with_suffix(zip_path.suffix + ".sha256")).write_text(f"{digest}  {zip_path.name}\n", encoding="ascii")
    print(f"  done: {size / 1048576:.2f} MB | SHA256={digest}")
    return size, digest


def build_readme(hf_repo: str, ms_repo: str, shared_sz: int, shared_sha: str, voice_sz: int, voice_sha: str) -> str:
    return f"""---
license: mit
language:
- zh
- en
tags:
- tts
- onnx
- gpt-sovits
- mambotts
---

# MamboTTS Live Models (v4 ONNX)

Pre-exported ONNX model packs for **MamboTTS Live** (pure Go + ONNX Runtime CUDA real-time TTS desktop app, zero Python required).

## Files

| File | Size | SHA-256 | Target Directory |
| :--- | :---: | :--- | :--- |
| `mambotts-shared-v4.zip` | {shared_sz / 1048576:.1f} MB | `{shared_sha[:16]}...` | `models/shared-v4/` |
| `mambotts-voice-manbo-v4.zip` | {voice_sz / 1048576:.1f} MB | `{voice_sha[:16]}...` | `models/voices/manbo/` |
| `resource_manifest.json` | — | — | Paste URL into MamboTTS Live First-Run Setup |

## Download Mirrors

- **ModelScope**: `https://www.modelscope.cn/models/{ms_repo}`
- **Hugging Face**: `https://huggingface.co/{hf_repo}`
- **HF-Mirror (CN)**: `https://hf-mirror.com/{hf_repo}`

## Layout (Phase 1 Split)

- `mambotts-shared-v4.zip`: shared base models (`roberta.onnx`, `sovits_encp.onnx`, `hifigan.onnx`, `vocab.txt`, `symbols_v2.json`, `lexicon/`) shared across all v4 voices.
- `mambotts-voice-manbo-v4.zip`: Manbo voice pack (`cfm_step.onnx`, deduplicated FP16 `gpt_weights.bin` + `gpt_prefill.onnx` + `gpt_decode.onnx`, `ref/`, `manifest.json`).
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-repo", default="tony-all/MamboTTS-Live-Models")
    ap.add_argument("--ms-repo", default="tony-all/MamboTTS-Live-Models")
    ap.add_argument("--skip-zip", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    shared_zip = OUT_DIR / "mambotts-shared-v4.zip"
    voice_zip = OUT_DIR / "mambotts-voice-manbo-v4.zip"

    if args.skip_zip and shared_zip.exists() and voice_zip.exists():
        shared_sz = shared_zip.stat().st_size
        shared_sha = (OUT_DIR / "mambotts-shared-v4.zip.sha256").read_text(encoding="ascii").split()[0]
        voice_sz = voice_zip.stat().st_size
        voice_sha = (OUT_DIR / "mambotts-voice-manbo-v4.zip.sha256").read_text(encoding="ascii").split()[0]
    else:
        shared_sz, shared_sha = zip_dir(SHARED_DIR, shared_zip)
        voice_sz, voice_sha = zip_dir(VOICE_DIR, voice_zip)

    def make_urls(filename: str) -> list[str]:
        return [
            f"https://www.modelscope.cn/models/{args.ms_repo}/resolve/master/{filename}",
            f"https://hf-mirror.com/{args.hf_repo}/resolve/main/{filename}?download=true",
            f"https://huggingface.co/{args.hf_repo}/resolve/main/{filename}?download=true",
        ]

    manifest = {
        "schema_version": 2,
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "shared_base": {
            "id": "shared-v4",
            "version": "1.0.0",
            "target_subdir": "models/shared-v4",
            "size_bytes": shared_sz,
            "sha256": shared_sha,
            "url": make_urls("mambotts-shared-v4.zip")[0],
            "mirrors": make_urls("mambotts-shared-v4.zip"),
        },
        "model_pack": {
            "id": "manbo-v4-split-p1",
            "voice_id": "manbo",
            "version": "1.0.0",
            "target_subdir": "models/voices/manbo",
            "size_bytes": voice_sz,
            "sha256": voice_sha,
            "url": make_urls("mambotts-voice-manbo-v4.zip")[0],
            "mirrors": make_urls("mambotts-voice-manbo-v4.zip"),
        },
    }
    (OUT_DIR / "resource_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT_DIR / "README.md").write_text(build_readme(args.hf_repo, args.ms_repo, shared_sz, shared_sha, voice_sz, voice_sha), encoding="utf-8")
    print(f"All release resources ready in: {OUT_DIR}")


if __name__ == "__main__":
    main()
