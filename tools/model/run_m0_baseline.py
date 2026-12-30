import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parents[2]
ORIG_ROOT = Path(os.environ.get("MAMBO_ORIG_DIR", "./reference/MamboTTS"))
GSV_ROOT = ORIG_ROOT / "GPT-SoVITS"
MODELS_ROOT = ORIG_ROOT / "models"
OUT_DIR = REPO_ROOT / "artifacts" / "m0"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(GSV_ROOT))
sys.path.insert(0, str(GSV_ROOT / "GPT_SoVITS"))
os.chdir(str(GSV_ROOT))

import numpy as np
import soundfile as sf
import torch
import torchaudio
import librosa
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForMaskedLM, AutoTokenizer

from feature_extractor import cnhubert
from module.models import SynthesizerTrnV3
from module.mel_processing import mel_spectrogram_torch, spectrogram_torch
from AR.models.t2s_lightning_module import Text2SemanticLightningModule
from text import cleaned_text_to_sequence
from text.cleaner import clean_text
from process_ckpt import get_sovits_version_from_path_fast, load_sovits_new
from BigVGAN import bigvgan
from GPT_SoVITS.module.models import Generator

class DictToAttrRecursive(dict):
    def __init__(self, input_dict):
        super().__init__(input_dict)
        for key, value in input_dict.items():
            if isinstance(value, dict):
                value = DictToAttrRecursive(value)
            self[key] = value
            setattr(self, key, value)
    def __getattr__(self, item):
        try:
            return self[item]
        except KeyError:
            raise AttributeError(f"Attribute {item} not found")

def tensor_sha256(t: torch.Tensor) -> str:
    arr = t.detach().cpu().contiguous().numpy()
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]

def norm_spec(x):
    return (x - (-12)) / (2 - (-12)) * 2 - 1

def denorm_spec(x):
    return (x + 1) / 2 * (2 - (-12)) + (-12)

mel_fn_v4 = lambda x: mel_spectrogram_torch(
    x,
    n_fft=1280,
    num_mels=100,
    sampling_rate=32000,
    hop_size=320,
    win_size=1280,
    fmin=0,
    fmax=None,
    center=False,
)

def main():
    device = torch.device("cpu")
    dtype = torch.float32
    torch.manual_seed(42)
    np.random.seed(42)

    sovits_path = str(MODELS_ROOT / "manbo_e8_s168.pth")
    gpt_path = str(MODELS_ROOT / "manbo-e10.ckpt")
    ref_wav_path = str(MODELS_ROOT / "refer.wav")
    prompt_text = (MODELS_ROOT / "refer.txt").read_text(encoding="utf-8").strip()
    if prompt_text[-1] not in "。！？.!?":
        prompt_text += "。"

    t0 = time.perf_counter()
    version, model_version, if_lora_v3 = get_sovits_version_from_path_fast(sovits_path)
    print(f"SoVITS detected: version={version}, model_version={model_version}, if_lora_v3={if_lora_v3}")

    # Load HuBERT
    cnhubert.cnhubert_base_path = str(GSV_ROOT / "GPT_SoVITS/pretrained_models/chinese-hubert-base")
    ssl_model = cnhubert.get_model().to(device).eval()

    # Load RoBERTa
    bert_path = str(GSV_ROOT / "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large")
    tokenizer = AutoTokenizer.from_pretrained(bert_path)
    bert_model = AutoModelForMaskedLM.from_pretrained(bert_path).to(device).eval()

    # Load SoVITS v4 + LoRA
    dict_s2 = load_sovits_new(sovits_path)
    hps = DictToAttrRecursive(dict_s2["config"])
    hps.model.semantic_frame_rate = "25hz"
    hps.model.version = model_version
    vq_model = SynthesizerTrnV3(
        hps.data.filter_length // 2 + 1,
        hps.train.segment_size // hps.data.hop_length,
        n_speakers=hps.data.n_speakers,
        **hps.model,
    )
    vq_model.eval()
    base_path = str(GSV_ROOT / "GPT_SoVITS/pretrained_models/gsv-v4-pretrained/s2Gv4.pth")
    vq_model.load_state_dict(load_sovits_new(base_path)["weight"], strict=False)
    lora_rank = int(dict_s2["lora_rank"])
    lora_config = LoraConfig(
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
        r=lora_rank,
        lora_alpha=lora_rank,
        init_lora_weights=True,
    )
    vq_model.cfm = get_peft_model(vq_model.cfm, lora_config)
    vq_model.load_state_dict(dict_s2["weight"], strict=False)
    vq_model.cfm = vq_model.cfm.merge_and_unload()
    vq_model = vq_model.to(device).eval()
    print(f"SoVITS v4 + LoRA (rank={lora_rank}) merged successfully.")

    # Load HiFi-GAN v4 vocoder
    hifigan = Generator(
        initial_channel=100,
        resblock="1",
        resblock_kernel_sizes=[3, 7, 11],
        resblock_dilation_sizes=[[1, 3, 5], [1, 3, 5], [1, 3, 5]],
        upsample_rates=[10, 6, 2, 2, 2],
        upsample_initial_channel=512,
        upsample_kernel_sizes=[20, 12, 4, 4, 4],
        gin_channels=0,
        is_bias=True,
    )
    hifigan.eval()
    hifigan.remove_weight_norm()
    vocoder_path = str(GSV_ROOT / "GPT_SoVITS/pretrained_models/gsv-v4-pretrained/vocoder.pth")
    hifigan.load_state_dict(torch.load(vocoder_path, map_location="cpu", weights_only=False))
    hifigan = hifigan.to(device).eval()

    # Load GPT
    dict_s1 = torch.load(gpt_path, map_location="cpu", weights_only=False)
    config_s1 = dict_s1["config"]
    t2s_model = Text2SemanticLightningModule(config_s1, "****", is_train=False)
    t2s_model.load_state_dict(dict_s1["weight"])
    t2s_model = t2s_model.to(device).eval()
    print(f"All models loaded on CPU FP32 in {time.perf_counter()-t0:.2f}s")

    def get_bert_feature(text, word2ph):
        with torch.no_grad():
            inputs = tokenizer(text, return_tensors="pt")
            for i in inputs:
                inputs[i] = inputs[i].to(device)
            res = bert_model(**inputs, output_hidden_states=True)
            res = torch.cat(res["hidden_states"][-3:-2], -1)[0].cpu()[1:-1]
        assert len(word2ph) == len(text), f"{len(word2ph)} != {len(text)}"
        phone_level_feature = []
        for i in range(len(word2ph)):
            phone_level_feature.append(res[i].repeat(word2ph[i], 1))
        return torch.cat(phone_level_feature, dim=0).T

    # Reference features
    zero_wav = np.zeros(int(hps.data.sampling_rate * 0.3), dtype=np.float32)
    with torch.no_grad():
        wav16k, _ = librosa.load(ref_wav_path, sr=16000)
        wav16k = torch.cat([torch.from_numpy(wav16k), torch.from_numpy(zero_wav)]).to(device)
        ssl_content = ssl_model.model(wav16k.unsqueeze(0))["last_hidden_state"].transpose(1, 2)
        codes = vq_model.extract_latent(ssl_content)
        prompt = codes[0, 0].unsqueeze(0).to(device)

        ref_audio, sr = torchaudio.load(ref_wav_path)
        ref_audio = ref_audio.to(device).float()
        if ref_audio.shape[0] == 2:
            ref_audio = ref_audio.mean(0).unsqueeze(0)
        if sr != 32000:
            ref_audio_32k = torchaudio.functional.resample(ref_audio, sr, 32000)
        else:
            ref_audio_32k = ref_audio
        spec = spectrogram_torch(
            ref_audio_32k,
            hps.data.filter_length,
            hps.data.sampling_rate,
            hps.data.hop_length,
            hps.data.win_length,
            center=False,
        ).to(device)

        phones1, word2ph1, norm_text1 = clean_text(prompt_text, "zh", version)
        phones1_ids = cleaned_text_to_sequence(phones1, version)
        bert1 = get_bert_feature(norm_text1, word2ph1)
        phoneme_ids0 = torch.LongTensor(phones1_ids).to(device).unsqueeze(0)
        fea_ref, ge = vq_model.decode_encp(prompt.unsqueeze(0), phoneme_ids0, spec)
        mel2 = norm_spec(mel_fn_v4(ref_audio_32k))
        T_min = min(mel2.shape[2], fea_ref.shape[2])
        mel2 = mel2[:, :, :T_min]
        fea_ref = fea_ref[:, :, :T_min]
        Tref = 500
        Tchunk = 1000
        if T_min > Tref:
            mel2 = mel2[:, :, -Tref:]
            fea_ref = fea_ref[:, :, -Tref:]
            T_min = Tref

    report = {
        "mode": "pytorch_cpu_fp32_reference",
        "version": version,
        "model_version": model_version,
        "lora_rank": lora_rank,
        "sampling_rate": 48000,
        "params": {"top_k": 15, "top_p": 0.8, "temperature": 0.8, "repetition_penalty": 1.35, "sample_steps": 32, "speed": 1.0},
        "reference": {
            "prompt_text": prompt_text,
            "norm_text1": norm_text1,
            "phones1_len": len(phones1_ids),
            "prompt_semantic_shape": list(prompt.shape),
            "bert1_shape": list(bert1.shape),
            "fea_ref_shape": list(fea_ref.shape),
            "ge_shape": list(ge.shape),
            "mel2_shape": list(mel2.shape),
            "T_min": T_min,
            "prompt_sha": tensor_sha256(prompt),
            "fea_ref_sha": tensor_sha256(fea_ref),
            "ge_sha": tensor_sha256(ge),
            "mel2_sha": tensor_sha256(mel2),
        },
        "samples": [],
    }

    corpus = [
        ("S1", "你好，这是一条曼波语音测试。"),
        ("S2", "今天用 UE5 做第 3 个测试。"),
    ]

    for sid, text in corpus:
        ts = time.perf_counter()
        torch.manual_seed(1234)
        phones2, word2ph2, norm_text2 = clean_text(text, "zh", version)
        phones2_ids = cleaned_text_to_sequence(phones2, version)
        bert2 = get_bert_feature(norm_text2, word2ph2)
        bert = torch.cat([bert1, bert2], 1).unsqueeze(0).to(device)
        all_phoneme_ids = torch.LongTensor(phones1_ids + phones2_ids).to(device).unsqueeze(0)
        all_phoneme_len = torch.tensor([all_phoneme_ids.shape[-1]]).to(device)

        with torch.no_grad():
            pred_semantic, idx = t2s_model.model.infer_panel(
                all_phoneme_ids,
                all_phoneme_len,
                prompt,
                bert,
                top_k=15,
                top_p=0.8,
                temperature=0.8,
                early_stop_num=50 * 54,
                repetition_penalty=1.35,
            )
            pred_semantic = pred_semantic[:, -idx:].unsqueeze(0)
            phoneme_ids1 = torch.LongTensor(phones2_ids).to(device).unsqueeze(0)
            fea_todo, _ = vq_model.decode_encp(pred_semantic, phoneme_ids1, spec, ge, 1.0)

            chunk_len = Tchunk - T_min
            cfm_resss = []
            cur_mel2 = mel2.clone()
            cur_fea_ref = fea_ref.clone()
            c_idx = 0
            while True:
                fea_todo_chunk = fea_todo[:, :, c_idx : c_idx + chunk_len]
                if fea_todo_chunk.shape[-1] == 0:
                    break
                c_idx += chunk_len
                fea = torch.cat([cur_fea_ref, fea_todo_chunk], 2).transpose(2, 1)
                cfm_res = vq_model.cfm.inference(
                    fea, torch.LongTensor([fea.size(1)]).to(device), cur_mel2, 32, inference_cfg_rate=0
                )
                cfm_res = cfm_res[:, :, cur_mel2.shape[2]:]
                cur_mel2 = cfm_res[:, :, -T_min:]
                cur_fea_ref = fea_todo_chunk[:, :, -T_min:]
                cfm_resss.append(cfm_res)
            cfm_res = denorm_spec(torch.cat(cfm_resss, 2))
            wav_gen = hifigan(cfm_res)
            audio = wav_gen[0][0].cpu().numpy()
            max_audio = np.abs(audio).max()
            if max_audio > 1:
                audio /= max_audio

        wav_path = OUT_DIR / f"{sid}_fp32_cpu.wav"
        sf.write(str(wav_path), audio, 48000, subtype="PCM_16")
        dur = len(audio) / 48000.0
        elapsed = time.perf_counter() - ts
        rec = {
            "id": sid,
            "text": text,
            "norm_text2": norm_text2,
            "phones2": phones2,
            "phones2_ids": phones2_ids,
            "word2ph2": word2ph2,
            "pred_semantic_len": int(idx),
            "fea_todo_shape": list(fea_todo.shape),
            "cfm_res_shape": list(cfm_res.shape),
            "audio_samples": int(len(audio)),
            "audio_duration_sec": round(dur, 3),
            "elapsed_sec": round(elapsed, 3),
            "wav_path": str(wav_path),
        }
        report["samples"].append(rec)
        print(f"[{sid}] dur={dur:.2f}s, elapsed={elapsed:.2f}s, sem_len={idx}, phones={len(phones2_ids)}")

    (OUT_DIR / "m0_baseline_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved M0 baseline report successfully.")

if __name__ == "__main__":
    main()
