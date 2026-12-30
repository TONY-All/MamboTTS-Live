"""Upload packed MamboTTS Live model resources to Hugging Face and/or ModelScope."""
from __future__ import annotations

import argparse
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parents[2] / "artifacts" / "release" / "resources"


def upload_hf(repo_id: str) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    me = api.whoami()
    print(f"[HF] Logged in as: {me.get('name')}")
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
    print(f"[HF] Uploading folder {OUT_DIR} -> https://huggingface.co/{repo_id} ...")
    api.upload_folder(
        folder_path=str(OUT_DIR),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload MamboTTS Live v4 Phase-1 split ONNX model packs (shared-v4 + voice-manbo)",
    )
    print(f"[HF] Upload complete: https://huggingface.co/{repo_id}")


def upload_ms(repo_id: str) -> None:
    from modelscope.hub.api import HubApi, ModelScopeConfig

    cookies = ModelScopeConfig.get_cookies()
    if not cookies:
        raise RuntimeError("ModelScope credentials not found. Please log in first.")
    api = HubApi()
    try:
        api.create_model(model_id=repo_id, visibility=5, license="MIT", chinese_name="MamboTTS Live 语音合成模型包")
    except Exception as e:
        print(f"[MS] create_model note (may already exist): {e}")
    print(f"[MS] Uploading folder {OUT_DIR} -> https://www.modelscope.cn/models/{repo_id} ...")
    api.upload_folder(
        repo_id=repo_id,
        folder_path=str(OUT_DIR),
        repo_type="model",
        commit_message="Upload MamboTTS Live v4 Phase-1 split ONNX model packs (shared-v4 + voice-manbo)",
    )
    print(f"[MS] Upload complete: https://www.modelscope.cn/models/{repo_id}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--ms", action="store_true")
    ap.add_argument("--hf-repo", default="tony-all/MamboTTS-Live-Models")
    ap.add_argument("--ms-repo", default="tony-all/MamboTTS-Live-Models")
    args = ap.parse_args()

    if args.hf:
        upload_hf(args.hf_repo)
    if args.ms:
        upload_ms(args.ms_repo)


if __name__ == "__main__":
    main()
