import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parents[2]
ORIG_ROOT = Path(os.environ.get("MAMBO_ORIG_DIR", "./reference/MamboTTS"))
GSV_ROOT = ORIG_ROOT / "GPT-SoVITS"
MODELS_ROOT = ORIG_ROOT / "models"
OUT_DIR = REPO_ROOT / "models" / "manbo-v4"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(GSV_ROOT))
sys.path.insert(0, str(GSV_ROOT / "GPT_SoVITS"))
os.chdir(str(GSV_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import librosa
import onnx
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForMaskedLM, AutoTokenizer

from feature_extractor import cnhubert
from module.models import SynthesizerTrnV3, Generator
from module.mel_processing import mel_spectrogram_torch, spectrogram_torch
from AR.models.t2s_lightning_module import Text2SemanticLightningModule
from text import cleaned_text_to_sequence, symbols2
from text.cleaner import clean_text
from process_ckpt import get_sovits_version_from_path_fast, load_sovits_new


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


def norm_spec(x):
    return (x - (-12)) / (2 - (-12)) * 2 - 1


mel_fn_v4 = lambda x: mel_spectrogram_torch(
    x, n_fft=1280, num_mels=100, sampling_rate=32000,
    hop_size=320, win_size=1280, fmin=0, fmax=None, center=False,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---- ONNX Wrapper Modules ----

class RobertaWrapper(nn.Module):
    def __init__(self, bert_model):
        super().__init__()
        self.bert = bert_model.bert

    def forward(self, input_ids, attention_mask, token_type_ids):
        out = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            output_hidden_states=True,
            return_dict=True,
        )
        # Matches api.py: torch.cat(res["hidden_states"][-3:-2], -1)
        return out.hidden_states[-3]


class GPTPrefillWrapper(nn.Module):
    def __init__(self, t2s):
        super().__init__()
        self.ar_text_embedding = t2s.ar_text_embedding
        self.bert_proj = t2s.bert_proj
        self.ar_text_position = t2s.ar_text_position
        self.ar_audio_embedding = t2s.ar_audio_embedding
        self.ar_audio_position = t2s.ar_audio_position
        self.ar_predict_layer = t2s.ar_predict_layer
        self.num_head = t2s.num_head
        self.num_layers = t2s.num_layers
        self.blocks = t2s.t2s_transformer.blocks

    def forward(self, x, bert_feature, y_prompt):
        # x: [1, Tx], bert_feature: [1, 1024, Tx], y_prompt: [1, Ty]
        x_emb = self.ar_text_embedding(x)
        x_emb = x_emb + self.bert_proj(bert_feature.transpose(1, 2))
        x_emb = self.ar_text_position(x_emb)

        y_emb = self.ar_audio_embedding(y_prompt)
        y_pos = self.ar_audio_position(y_emb)
        xy_pos = torch.cat([x_emb, y_pos], dim=1)

        x_len = x_emb.shape[1]
        y_len = y_pos.shape[1]
        src_len = x_len + y_len

        x_attn_mask = torch.zeros((x_len, x_len), dtype=torch.bool, device=x.device)
        x_attn_mask_pad = F.pad(x_attn_mask, (0, y_len), value=True)
        y_triu = torch.triu(torch.ones((y_len, y_len), dtype=torch.bool, device=x.device), diagonal=1)
        y_attn_mask = F.pad(y_triu, (x_len, 0), value=False)
        xy_attn_mask = torch.cat([x_attn_mask_pad, y_attn_mask], dim=0)
        # Convert bool mask (True=masked) to float additive mask for clean ONNX SDPA
        attn_bias = torch.zeros((1, 1, src_len, src_len), dtype=xy_pos.dtype, device=x.device)
        attn_bias = attn_bias.masked_fill(xy_attn_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        h = xy_pos
        k_list = []
        v_list = []
        for blk in self.blocks:
            qkv = F.linear(h, blk.qkv_w, blk.qkv_b)
            q, k, v = qkv.chunk(3, dim=-1)
            k_list.append(k)
            v_list.append(v)
            bsz, seqlen, _ = q.shape
            qh = q.view(bsz, seqlen, blk.num_heads, -1).transpose(1, 2)
            kh = k.view(bsz, seqlen, blk.num_heads, -1).transpose(1, 2)
            vh = v.view(bsz, seqlen, blk.num_heads, -1).transpose(1, 2)
            scale = float(qh.shape[-1]) ** -0.5
            scores = torch.matmul(qh, kh.transpose(-2, -1)) * scale + attn_bias
            probs = F.softmax(scores, dim=-1)
            attn = torch.matmul(probs, vh).transpose(1, 2).reshape(bsz, seqlen, -1)
            attn = F.linear(attn, blk.out_w, blk.out_b)
            h = h + attn
            h = F.layer_norm(h, [blk.hidden_dim], blk.norm_w1, blk.norm_b1, blk.norm_eps1)
            h = h + blk.mlp.forward(h)
            h = F.layer_norm(h, [blk.hidden_dim], blk.norm_w2, blk.norm_b2, blk.norm_eps2)

        logits = self.ar_predict_layer(h[:, -1])
        k_cache = torch.stack(k_list, dim=0)  # [24, 1, src_len, 512]
        v_cache = torch.stack(v_list, dim=0)  # [24, 1, src_len, 512]
        return logits, k_cache, v_cache


class GPTDecodeWrapper(nn.Module):
    def __init__(self, t2s):
        super().__init__()
        self.ar_audio_embedding = t2s.ar_audio_embedding
        self.ar_audio_position = t2s.ar_audio_position
        self.ar_predict_layer = t2s.ar_predict_layer
        self.blocks = t2s.t2s_transformer.blocks
        self.register_buffer("pe", t2s.ar_audio_position.pe.clone())
        self.x_scale = float(t2s.ar_audio_position.x_scale)
        self.alpha = t2s.ar_audio_position.alpha

    def forward(self, y_token, pos_idx, k_cache, v_cache):
        # y_token: [1, 1], pos_idx: [1] (int64), k_cache/v_cache: [24, 1, T_kv, 512]
        y_emb = self.ar_audio_embedding(y_token)
        pe_slice = self.pe.index_select(1, pos_idx)  # [1, 1, 512]
        h = y_emb * self.x_scale + self.alpha * pe_slice

        k_out = []
        v_out = []
        for i, blk in enumerate(self.blocks):
            qkv = F.linear(h, blk.qkv_w, blk.qkv_b)
            q, k, v = qkv.chunk(3, dim=-1)
            kc = torch.cat([k_cache[i], k], dim=1)
            vc = torch.cat([v_cache[i], v], dim=1)
            k_out.append(kc)
            v_out.append(vc)
            bsz, kv_len, _ = kc.shape
            qh = q.view(bsz, 1, blk.num_heads, -1).transpose(1, 2)
            kh = kc.view(bsz, kv_len, blk.num_heads, -1).transpose(1, 2)
            vh = vc.view(bsz, kv_len, blk.num_heads, -1).transpose(1, 2)
            scale = float(qh.shape[-1]) ** -0.5
            scores = torch.matmul(qh, kh.transpose(-2, -1)) * scale
            probs = F.softmax(scores, dim=-1)
            attn = torch.matmul(probs, vh).transpose(1, 2).reshape(bsz, 1, -1)
            attn = F.linear(attn, blk.out_w, blk.out_b)
            h = h + attn
            h = F.layer_norm(h, [blk.hidden_dim], blk.norm_w1, blk.norm_b1, blk.norm_eps1)
            h = h + blk.mlp.forward(h)
            h = F.layer_norm(h, [blk.hidden_dim], blk.norm_w2, blk.norm_b2, blk.norm_eps2)

        logits = self.ar_predict_layer(h[:, -1])
        return logits, torch.stack(k_out, dim=0), torch.stack(v_out, dim=0)


class SoVITSEncpWrapper(nn.Module):
    def __init__(self, vq_model):
        super().__init__()
        self.vq_model = vq_model

    def forward(self, codes, text, ge):
        # Fixed speed=1.0 for v4 (or resample/speed handled cleanly); codes: [1, 1, T_sem], text: [1, T_ph], ge: [1, 512, 1]
        y_lengths = torch.tensor([codes.shape[2] * 2], dtype=torch.long, device=codes.device)
        y_lengths1 = torch.tensor([codes.shape[2] * 4], dtype=torch.long, device=codes.device)
        text_lengths = torch.tensor([text.shape[1]], dtype=torch.long, device=codes.device)
        quantized = self.vq_model.quantizer.decode(codes)
        quantized = F.interpolate(quantized, scale_factor=2, mode="nearest")
        x, _, _, _, _, _ = self.vq_model.enc_p(quantized, y_lengths, text, text_lengths, ge, 1)
        fea = self.vq_model.bridge(x)
        fea = F.interpolate(fea, scale_factor=2, mode="nearest")
        fea, _ = self.vq_model.wns1(fea, y_lengths1, ge)
        return fea


class CFMStepWrapper(nn.Module):
    def __init__(self, dit):
        super().__init__()
        self.dit = dit

    def forward(self, x, prompt_x, mu, t, d):
        # x: [1, 100, T], prompt_x: [1, 100, T], mu: [1, 512, T], t: [1], d: [1]
        x_lens = torch.tensor([x.shape[2]], dtype=torch.long, device=x.device)
        v_pred, _, _ = self.dit(
            x,
            prompt_x,
            x_lens,
            t,
            dt_base_bootstrap=d,
            text0=mu,
            use_grad_ckpt=False,
            drop_audio_cond=False,
            drop_text=False,
            infer=True,
        )
        return v_pred.transpose(2, 1)  # [1, 100, T]


def export_onnx(module, args, path: Path, input_names, output_names, dynamic_axes, opset=17):
    if path.exists() and path.stat().st_size > 1000000:
        print(f"Skipping existing {path.name} ({path.stat().st_size / 1e6:.1f} MB)")
        return
    t0 = time.perf_counter()
    module.eval()
    for param in module.parameters():
        param.requires_grad_(False)
    print(f"Exporting {path.name} ...")
    torch.onnx.export(
        module,
        args,
        str(path),
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"  -> {path.name} exported in {time.perf_counter()-t0:.2f}s ({path.stat().st_size / 1e6:.1f} MB)")


def main():
    device = torch.device("cpu")
    sovits_path = str(MODELS_ROOT / "manbo_e8_s168.pth")
    gpt_path = str(MODELS_ROOT / "manbo-e10.ckpt")
    ref_wav_path = str(MODELS_ROOT / "refer.wav")
    prompt_text = (MODELS_ROOT / "refer.txt").read_text(encoding="utf-8").strip()
    if prompt_text[-1] not in "。！？.!?":
        prompt_text += "。"

    version, model_version, if_lora_v3 = get_sovits_version_from_path_fast(sovits_path)
    assert model_version == "v4" and if_lora_v3, f"Unexpected version: {version}/{model_version}/{if_lora_v3}"

    # 1. Load & export RoBERTa
    bert_path = GSV_ROOT / "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large"
    tokenizer = AutoTokenizer.from_pretrained(str(bert_path))
    bert_model = AutoModelForMaskedLM.from_pretrained(str(bert_path)).to(device).eval()
    tokenizer.save_vocabulary(str(OUT_DIR))

    roberta_wrap = RobertaWrapper(bert_model).eval()
    dummy_ids = torch.tensor([[101, 872, 1962, 102]], dtype=torch.long)
    dummy_mask = torch.ones_like(dummy_ids)
    dummy_type = torch.zeros_like(dummy_ids)
    export_onnx(
        roberta_wrap,
        (dummy_ids, dummy_mask, dummy_type),
        OUT_DIR / "roberta.onnx",
        ["input_ids", "attention_mask", "token_type_ids"],
        ["hidden_state"],
        {
            "input_ids": {1: "seq_len"},
            "attention_mask": {1: "seq_len"},
            "token_type_ids": {1: "seq_len"},
            "hidden_state": {1: "seq_len"},
        },
    )

    # 2. Load & export GPT Prefill + Decode
    dict_s1 = torch.load(gpt_path, map_location="cpu", weights_only=False)
    t2s_lt = Text2SemanticLightningModule(dict_s1["config"], "****", is_train=False)
    t2s_lt.load_state_dict(dict_s1["weight"])
    t2s = t2s_lt.model.to(device).eval()
    for p_ in t2s.parameters():
        p_.requires_grad_(False)
    for blk in t2s.t2s_transformer.blocks:
        for attr in ["qkv_w", "qkv_b", "out_w", "out_b", "norm_w1", "norm_b1", "norm_w2", "norm_b2"]:
            setattr(blk, attr, getattr(blk, attr).detach().requires_grad_(False))
        blk.mlp.w1 = blk.mlp.w1.detach().requires_grad_(False)
        blk.mlp.b1 = blk.mlp.b1.detach().requires_grad_(False)
        blk.mlp.w2 = blk.mlp.w2.detach().requires_grad_(False)
        blk.mlp.b2 = blk.mlp.b2.detach().requires_grad_(False)

    gpt_prefill = GPTPrefillWrapper(t2s).eval()
    dummy_x = torch.randint(0, 100, (1, 40), dtype=torch.long)
    dummy_bert = torch.randn(1, 1024, 40, dtype=torch.float32)
    dummy_y = torch.randint(0, 1000, (1, 90), dtype=torch.long)
    export_onnx(
        gpt_prefill,
        (dummy_x, dummy_bert, dummy_y),
        OUT_DIR / "gpt_prefill.onnx",
        ["x", "bert_feature", "y_prompt"],
        ["logits", "k_cache", "v_cache"],
        {
            "x": {1: "x_len"},
            "bert_feature": {2: "x_len"},
            "y_prompt": {1: "y_len"},
            "k_cache": {2: "kv_len"},
            "v_cache": {2: "kv_len"},
        },
    )

    gpt_decode = GPTDecodeWrapper(t2s).eval()
    dummy_tok = torch.tensor([[42]], dtype=torch.long)
    dummy_pos = torch.tensor([90], dtype=torch.long)
    dummy_k = torch.randn(24, 1, 130, 512, dtype=torch.float32)
    dummy_v = torch.randn(24, 1, 130, 512, dtype=torch.float32)
    export_onnx(
        gpt_decode,
        (dummy_tok, dummy_pos, dummy_k, dummy_v),
        OUT_DIR / "gpt_decode.onnx",
        ["y_token", "pos_idx", "k_cache", "v_cache"],
        ["logits", "k_cache_out", "v_cache_out"],
        {
            "k_cache": {2: "kv_len"},
            "v_cache": {2: "kv_len"},
            "k_cache_out": {2: "kv_len_out"},
            "v_cache_out": {2: "kv_len_out"},
        },
    )

    # 3. Load SoVITS v4 + merge LoRA
    dict_s2 = load_sovits_new(sovits_path)
    hps = DictToAttrRecursive(dict_s2["config"])
    hps.model.semantic_frame_rate = "25hz"
    hps.model.version = model_version
    vq_model = SynthesizerTrnV3(
        hps.data.filter_length // 2 + 1,
        hps.train.segment_size // hps.data.hop_length,
        n_speakers=hps.data.n_speakers,
        **hps.model,
    ).eval()
    base_path = str(GSV_ROOT / "GPT_SoVITS/pretrained_models/gsv-v4-pretrained/s2Gv4.pth")
    vq_model.load_state_dict(load_sovits_new(base_path)["weight"], strict=False)
    lora_rank = int(dict_s2["lora_rank"])
    lora_config = LoraConfig(
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
        r=lora_rank, lora_alpha=lora_rank, init_lora_weights=True,
    )
    vq_model.cfm = get_peft_model(vq_model.cfm, lora_config)
    vq_model.load_state_dict(dict_s2["weight"], strict=False)
    vq_model.cfm = vq_model.cfm.merge_and_unload()
    vq_model = vq_model.to(device).eval()

    # Export SoVITS encp
    encp_wrap = SoVITSEncpWrapper(vq_model).eval()
    dummy_codes = torch.randint(0, 1024, (1, 1, 50), dtype=torch.long)
    dummy_text = torch.randint(0, 300, (1, 20), dtype=torch.long)
    dummy_ge = torch.randn(1, 512, 1, dtype=torch.float32)
    export_onnx(
        encp_wrap,
        (dummy_codes, dummy_text, dummy_ge),
        OUT_DIR / "sovits_encp.onnx",
        ["codes", "text", "ge"],
        ["fea"],
        {
            "codes": {2: "sem_len"},
            "text": {1: "text_len"},
            "fea": {2: "fea_len"},
        },
    )

    # Export CFM step (with merged LoRA!)
    cfm_wrap = CFMStepWrapper(vq_model.cfm.estimator).eval()
    dummy_x_cfm = torch.randn(1, 100, 400, dtype=torch.float32)
    dummy_px = torch.randn(1, 100, 400, dtype=torch.float32)
    dummy_mu = torch.randn(1, 512, 400, dtype=torch.float32)
    dummy_t = torch.tensor([0.0], dtype=torch.float32)
    dummy_d = torch.tensor([1.0 / 32.0], dtype=torch.float32)
    export_onnx(
        cfm_wrap,
        (dummy_x_cfm, dummy_px, dummy_mu, dummy_t, dummy_d),
        OUT_DIR / "cfm_step.onnx",
        ["x", "prompt_x", "mu", "t", "d"],
        ["v_pred"],
        {
            "x": {2: "seq_len"},
            "prompt_x": {2: "seq_len"},
            "mu": {2: "seq_len"},
            "v_pred": {2: "seq_len"},
        },
    )

    # 4. Load & export HiFi-GAN v4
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
    ).eval()
    hifigan.remove_weight_norm()
    vocoder_path = str(GSV_ROOT / "GPT_SoVITS/pretrained_models/gsv-v4-pretrained/vocoder.pth")
    hifigan.load_state_dict(torch.load(vocoder_path, map_location="cpu", weights_only=False))
    hifigan = hifigan.to(device).eval()

    dummy_mel = torch.randn(1, 100, 200, dtype=torch.float32)
    export_onnx(
        hifigan,
        (dummy_mel,),
        OUT_DIR / "hifigan.onnx",
        ["mel"],
        ["wav"],
        {"mel": {2: "mel_len"}, "wav": {2: "wav_len"}},
    )

    # 5. Precompute & save static reference tensors
    cnhubert.cnhubert_base_path = str(GSV_ROOT / "GPT_SoVITS/pretrained_models/chinese-hubert-base")
    ssl_model = cnhubert.get_model().to(device).eval()
    zero_wav = np.zeros(int(hps.data.sampling_rate * 0.3), dtype=np.float32)
    with torch.no_grad():
        wav16k, _ = librosa.load(ref_wav_path, sr=16000)
        wav16k = torch.cat([torch.from_numpy(wav16k), torch.from_numpy(zero_wav)]).to(device)
        ssl_content = ssl_model.model(wav16k.unsqueeze(0))["last_hidden_state"].transpose(1, 2)
        codes = vq_model.extract_latent(ssl_content)
        prompt = codes[0, 0].unsqueeze(0)  # [1, 90]

        ref_audio, sr = torchaudio.load(ref_wav_path)
        ref_audio = ref_audio.float()
        if ref_audio.shape[0] == 2:
            ref_audio = ref_audio.mean(0).unsqueeze(0)
        if sr != 32000:
            ref_audio_32k = torchaudio.functional.resample(ref_audio, sr, 32000)
        else:
            ref_audio_32k = ref_audio
        spec = spectrogram_torch(
            ref_audio_32k, hps.data.filter_length, hps.data.sampling_rate,
            hps.data.hop_length, hps.data.win_length, center=False,
        )

        phones1, word2ph1, norm_text1 = clean_text(prompt_text, "zh", version)
        phones1_ids = cleaned_text_to_sequence(phones1, version)
        inputs = tokenizer(norm_text1, return_tensors="pt")
        hs = roberta_wrap(inputs["input_ids"], inputs["attention_mask"], inputs["token_type_ids"])[0][1:-1]
        bert1 = torch.cat([hs[i].repeat(word2ph1[i], 1) for i in range(len(word2ph1))], dim=0).T  # [1024, T_ph1]

        phoneme_ids0 = torch.LongTensor(phones1_ids).unsqueeze(0)
        fea_ref, ge = vq_model.decode_encp(prompt.unsqueeze(0), phoneme_ids0, spec)
        mel2 = norm_spec(mel_fn_v4(ref_audio_32k))
        T_min = min(mel2.shape[2], fea_ref.shape[2])
        mel2 = mel2[:, :, :T_min]
        fea_ref = fea_ref[:, :, :T_min]
        if T_min > 500:
            mel2 = mel2[:, :, -500:]
            fea_ref = fea_ref[:, :, -500:]
            T_min = 500

    ref_dir = OUT_DIR / "ref"
    ref_dir.mkdir(exist_ok=True)
    ref_tensors = {
        "prompt_semantic": prompt.contiguous().numpy().astype("<i8"),
        "phones1": np.array(phones1_ids, dtype="<i8"),
        "bert1": bert1.contiguous().numpy().astype("<f4"),
        "fea_ref": fea_ref.contiguous().numpy().astype("<f4"),
        "ge": ge.contiguous().numpy().astype("<f4"),
        "mel2": mel2.contiguous().numpy().astype("<f4"),
    }
    ref_meta = {}
    for name, arr in ref_tensors.items():
        p = ref_dir / f"{name}.bin"
        arr.tofile(str(p))
        ref_meta[name] = {
            "file": f"ref/{name}.bin",
            "dtype": "int64" if arr.dtype == np.int64 else "float32",
            "shape": list(arr.shape),
            "sha256": sha256_file(p),
        }

    # Export symbols_v2
    sym_map = {s: i for i, s in enumerate(symbols2.symbols)}
    (OUT_DIR / "symbols_v2.json").write_text(json.dumps(sym_map, ensure_ascii=False, indent=2), encoding="utf-8")

    # Export manifest.json
    onnx_files = ["roberta.onnx", "gpt_prefill.onnx", "gpt_decode.onnx", "sovits_encp.onnx", "cfm_step.onnx", "hifigan.onnx"]
    manifest = {
        "schema_version": 1,
        "pack_id": "manbo-v4-fp32",
        "model_version": "v4",
        "sample_rate": 48000,
        "t_ref": 500,
        "t_chunk": 1000,
        "t_min": int(T_min),
        "eos_token": 1024,
        "default_params": {
            "top_k": 15,
            "top_p": 0.8,
            "temperature": 0.8,
            "repetition_penalty": 1.35,
            "sample_steps": 32,
            "speed": 1.0,
        },
        "models": {
            name: {
                "file": name,
                "size_bytes": (OUT_DIR / name).stat().st_size,
                "sha256": sha256_file(OUT_DIR / name),
            }
            for name in onnx_files
        },
        "reference": ref_meta,
        "assets": {
            "vocab": "vocab.txt",
            "symbols": "symbols_v2.json",
        },
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("ALL 6 ONNX MODELS + REFERENCE PACK EXPORTED SUCCESSFULLY!")

if __name__ == "__main__":
    main()


