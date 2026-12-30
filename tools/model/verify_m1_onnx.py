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
PACK_DIR = REPO_ROOT / "models" / "voices" / "manbo"
OUT_DIR = REPO_ROOT / "artifacts" / "m1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(GSV_ROOT))
sys.path.insert(0, str(GSV_ROOT / "GPT_SoVITS"))
os.chdir(str(GSV_ROOT))

import numpy as np
import soundfile as sf
import torch
import onnxruntime as ort
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForMaskedLM, AutoTokenizer

from module.models import SynthesizerTrnV3, Generator
from AR.models.t2s_lightning_module import Text2SemanticLightningModule
from text import cleaned_text_to_sequence
from text.cleaner import clean_text
from process_ckpt import load_sovits_new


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


def diff_stats(name, pt_arr, ort_arr):
    pt_np = pt_arr.detach().cpu().numpy() if isinstance(pt_arr, torch.Tensor) else np.asarray(pt_arr)
    ort_np = np.asarray(ort_arr)
    assert pt_np.shape == ort_np.shape, f"{name} shape mismatch: PT={pt_np.shape} vs ORT={ort_np.shape}"
    abs_d = np.abs(pt_np.astype(np.float64) - ort_np.astype(np.float64))
    stats = {
        "stage": name,
        "shape": list(pt_np.shape),
        "max_abs_diff": float(abs_d.max()),
        "mean_abs_diff": float(abs_d.mean()),
        "pt_non_finite": bool(not np.isfinite(pt_np).all()),
        "ort_non_finite": bool(not np.isfinite(ort_np).all()),
    }
    print(f"[{name}] shape={stats['shape']} max_abs={stats['max_abs_diff']:.3e} mean_abs={stats['mean_abs_diff']:.3e} finite={not stats['ort_non_finite']}")
    return stats


def load_ref(manifest):
    ref = {}
    for k, meta in manifest["reference"].items():
        dtype = np.int64 if meta["dtype"] == "int64" else np.float32
        arr = np.fromfile(str(PACK_DIR / meta["file"]), dtype=dtype).reshape(meta["shape"])
        ref[k] = arr
    return ref


def main():
    manifest = json.loads((PACK_DIR / "manifest.json").read_text(encoding="utf-8"))
    ref = load_ref(manifest)

    providers = ["CPUExecutionProvider"]
    sess_roberta = ort.InferenceSession(str(PACK_DIR / "roberta.onnx"), providers=providers)
    sess_prefill = ort.InferenceSession(str(PACK_DIR / "gpt_prefill.onnx"), providers=providers)
    sess_decode = ort.InferenceSession(str(PACK_DIR / "gpt_decode.onnx"), providers=providers)
    sess_encp = ort.InferenceSession(str(PACK_DIR / "sovits_encp.onnx"), providers=providers)
    sess_cfm = ort.InferenceSession(str(PACK_DIR / "cfm_step.onnx"), providers=providers)
    sess_hifigan = ort.InferenceSession(str(PACK_DIR / "hifigan.onnx"), providers=providers)

    # Load PyTorch reference models
    bert_path = GSV_ROOT / "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large"
    tokenizer = AutoTokenizer.from_pretrained(str(bert_path))
    bert_model = AutoModelForMaskedLM.from_pretrained(str(bert_path)).eval()

    dict_s1 = torch.load(str(MODELS_ROOT / "manbo-e10.ckpt"), map_location="cpu", weights_only=False)
    t2s = Text2SemanticLightningModule(dict_s1["config"], "****", is_train=False)
    t2s.load_state_dict(dict_s1["weight"])
    t2s = t2s.model.eval()

    dict_s2 = load_sovits_new(str(MODELS_ROOT / "manbo_e8_s168.pth"))
    hps = DictToAttrRecursive(dict_s2["config"])
    hps.model.semantic_frame_rate = "25hz"
    hps.model.version = "v4"
    vq_model = SynthesizerTrnV3(
        hps.data.filter_length // 2 + 1,
        hps.train.segment_size // hps.data.hop_length,
        n_speakers=hps.data.n_speakers,
        **hps.model,
    ).eval()
    vq_model.load_state_dict(load_sovits_new(str(GSV_ROOT / "GPT_SoVITS/pretrained_models/gsv-v4-pretrained/s2Gv4.pth"))["weight"], strict=False)
    lora_rank = int(dict_s2["lora_rank"])
    vq_model.cfm = get_peft_model(vq_model.cfm, LoraConfig(target_modules=["to_k", "to_q", "to_v", "to_out.0"], r=lora_rank, lora_alpha=lora_rank, init_lora_weights=True))
    vq_model.load_state_dict(dict_s2["weight"], strict=False)
    vq_model.cfm = vq_model.cfm.merge_and_unload().eval()

    hifigan = Generator(
        initial_channel=100, resblock="1",
        resblock_kernel_sizes=[3, 7, 11],
        resblock_dilation_sizes=[[1, 3, 5], [1, 3, 5], [1, 3, 5]],
        upsample_rates=[10, 6, 2, 2, 2], upsample_initial_channel=512,
        upsample_kernel_sizes=[20, 12, 4, 4, 4], gin_channels=0, is_bias=True,
    ).eval()
    hifigan.remove_weight_norm()
    hifigan.load_state_dict(torch.load(str(GSV_ROOT / "GPT_SoVITS/pretrained_models/gsv-v4-pretrained/vocoder.pth"), map_location="cpu", weights_only=False))

    text = "你好，这是一条曼波语音测试。"
    phones2, word2ph2, norm_text2 = clean_text(text, "zh", "v2")
    phones2_ids = cleaned_text_to_sequence(phones2, "v2")

    results = []

    # Stage 1: RoBERTa
    tok = tokenizer(norm_text2, return_tensors="pt")
    with torch.no_grad():
        pt_hs = bert_model(**tok, output_hidden_states=True)["hidden_states"][-3]
    ort_hs = sess_roberta.run(None, {
        "input_ids": tok["input_ids"].numpy().astype(np.int64),
        "attention_mask": tok["attention_mask"].numpy().astype(np.int64),
        "token_type_ids": tok["token_type_ids"].numpy().astype(np.int64),
    })[0]
    results.append(diff_stats("1_roberta", pt_hs, ort_hs))

    # Build bert2 & combined inputs
    hs_trim = ort_hs[0, 1:-1]
    bert2_list = [np.repeat(hs_trim[i:i+1], word2ph2[i], axis=0) for i in range(len(word2ph2))]
    bert2 = np.concatenate(bert2_list, axis=0).T.astype(np.float32)  # [1024, T_ph2]
    bert_all = np.concatenate([ref["bert1"], bert2], axis=1)[None, :, :]  # [1, 1024, T_all]
    all_phones = np.concatenate([ref["phones1"], np.array(phones2_ids, dtype=np.int64)])[None, :]  # [1, T_all]
    prompt_sem = ref["prompt_semantic"]  # [1, 90]

    # Stage 2: GPT Prefill
    with torch.no_grad():
        x_pt = torch.from_numpy(all_phones)
        b_pt = torch.from_numpy(bert_all)
        y_pt = torch.from_numpy(prompt_sem)
        x_emb = t2s.ar_text_position(t2s.ar_text_embedding(x_pt) + t2s.bert_proj(b_pt.transpose(1, 2)))
        y_pos = t2s.ar_audio_position(t2s.ar_audio_embedding(y_pt))
        xy_pos = torch.cat([x_emb, y_pos], dim=1)
        x_len, y_len = x_emb.shape[1], y_pos.shape[1]
        src_len = x_len + y_len
        x_m = torch.nn.functional.pad(torch.zeros((x_len, x_len), dtype=torch.bool), (0, y_len), value=True)
        y_m = torch.nn.functional.pad(torch.triu(torch.ones((y_len, y_len), dtype=torch.bool), diagonal=1), (x_len, 0), value=False)
        xy_m = torch.cat([x_m, y_m], dim=0).unsqueeze(0).expand(t2s.num_head, -1, -1).view(1, t2s.num_head, src_len, src_len)
        xy_dec, pt_k, pt_v = t2s.t2s_transformer.process_prompt(xy_pos, xy_m, None)
        pt_logits0 = t2s.ar_predict_layer(xy_dec[:, -1])

    ort_logits0, ort_k, ort_v = sess_prefill.run(None, {
        "x": all_phones,
        "bert_feature": bert_all,
        "y_prompt": prompt_sem,
    })
    results.append(diff_stats("2_gpt_prefill_logits", pt_logits0, ort_logits0))

    # Stage 3: GPT Decode (5 fixed token steps)
    fixed_tokens = [int(np.argmax(ort_logits0[0, :-1]))]
    cur_k, cur_v = ort_k, ort_v
    cur_pt_k, cur_pt_v = pt_k, pt_v
    y_len_int = prompt_sem.shape[1]
    for step in range(5):
        tok_id = fixed_tokens[-1]
        with torch.no_grad():
            y_e = t2s.ar_audio_embedding(torch.tensor([[tok_id]], dtype=torch.long))
            xy_p = y_e * t2s.ar_audio_position.x_scale + t2s.ar_audio_position.alpha * t2s.ar_audio_position.pe[:, y_len_int + step]
            xy_d, cur_pt_k, cur_pt_v = t2s.t2s_transformer.decode_next_token(xy_p, cur_pt_k, cur_pt_v)
            pt_log = t2s.ar_predict_layer(xy_d[:, -1])
        ort_log, cur_k, cur_v = sess_decode.run(None, {
            "y_token": np.array([[tok_id]], dtype=np.int64),
            "pos_idx": np.array([y_len_int + step], dtype=np.int64),
            "k_cache": cur_k,
            "v_cache": cur_v,
        })
        if step in (0, 4):
            results.append(diff_stats(f"3_gpt_decode_step{step}", pt_log, ort_log))
        fixed_tokens.append(int(np.argmax(ort_log[0, :-1])))

    # Generate full semantic sequence with ORT greedy/sampling for Stages 4-6
    sem_tokens = list(fixed_tokens)
    for step in range(5, 80):
        tok_id = sem_tokens[-1]
        ort_log, cur_k, cur_v = sess_decode.run(None, {
            "y_token": np.array([[tok_id]], dtype=np.int64),
            "pos_idx": np.array([y_len_int + step], dtype=np.int64),
            "k_cache": cur_k,
            "v_cache": cur_v,
        })
        next_tok = int(np.argmax(ort_log[0, :-1] if step < 11 else ort_log[0]))
        if next_tok == 1024:
            break
        sem_tokens.append(next_tok)
    pred_sem = np.array(sem_tokens, dtype=np.int64).reshape(1, 1, -1)
    phones2_arr = np.array(phones2_ids, dtype=np.int64).reshape(1, -1)

    # Stage 4: SoVITS encp
    with torch.no_grad():
        pt_fea, _ = vq_model.decode_encp(torch.from_numpy(pred_sem), torch.from_numpy(phones2_arr), None, torch.from_numpy(ref["ge"]), 1)
    ort_fea = sess_encp.run(None, {"codes": pred_sem, "text": phones2_arr, "ge": ref["ge"]})[0]
    results.append(diff_stats("4_sovits_encp", pt_fea, ort_fea))

    # Stage 5: CFM Step (single step + full 32-step Euler with fixed noise!)
    fea_ref = ref["fea_ref"]
    mel2 = ref["mel2"]
    T_min = mel2.shape[2]
    fea_cat = np.concatenate([fea_ref, ort_fea], axis=2).astype(np.float32)  # [1, 512, T]
    T_total = fea_cat.shape[2]
    rng = np.random.default_rng(42)
    x_init = rng.standard_normal((1, 100, T_total)).astype(np.float32)
    x_init[:, :, :T_min] = 0.0
    prompt_x = np.zeros((1, 100, T_total), dtype=np.float32)
    prompt_x[:, :, :T_min] = mel2

    with torch.no_grad():
        pt_v, _, _ = vq_model.cfm.estimator(
            torch.from_numpy(x_init),
            torch.from_numpy(prompt_x),
            torch.tensor([T_total], dtype=torch.long),
            torch.tensor([0.0], dtype=torch.float32),
            dt_base_bootstrap=torch.tensor([1.0 / 32.0], dtype=torch.float32),
            text0=torch.from_numpy(fea_cat),
            use_grad_ckpt=False, drop_audio_cond=False, drop_text=False, infer=True,
        )
        pt_v = pt_v.transpose(2, 1)
    ort_v = sess_cfm.run(None, {
        "x": x_init, "prompt_x": prompt_x, "mu": fea_cat,
        "t": np.array([0.0], dtype=np.float32),
        "d": np.array([1.0 / 32.0], dtype=np.float32),
    })[0]
    results.append(diff_stats("5_cfm_step0", pt_v, ort_v))

    # Full 32-step ORT CFM loop
    x_cur = x_init.copy()
    d_val = np.array([1.0 / 32.0], dtype=np.float32)
    for j in range(32):
        t_val = np.array([j / 32.0], dtype=np.float32)
        v_p = sess_cfm.run(None, {"x": x_cur, "prompt_x": prompt_x, "mu": fea_cat, "t": t_val, "d": d_val})[0]
        x_cur = x_cur + (1.0 / 32.0) * v_p
        x_cur[:, :, :T_min] = 0.0
    cfm_res = x_cur[:, :, T_min:]
    cfm_denorm = (cfm_res + 1.0) / 2.0 * (2.0 - (-12.0)) + (-12.0)

    # Stage 6: HiFi-GAN
    with torch.no_grad():
        pt_wav = hifigan(torch.from_numpy(cfm_denorm))
    ort_wav = sess_hifigan.run(None, {"mel": cfm_denorm})[0]
    results.append(diff_stats("6_hifigan", pt_wav, ort_wav))

    audio = ort_wav[0, 0]
    mx = np.abs(audio).max()
    if mx > 1.0:
        audio = audio / mx
    sf.write(str(OUT_DIR / "S1_ort_fp32.wav"), audio, 48000, subtype="PCM_16")
    (OUT_DIR / "m1_parity_report.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"M1 VERIFICATION DONE! Saved {OUT_DIR / 'S1_ort_fp32.wav'} ({len(audio)/48000:.2f}s)")

if __name__ == "__main__":
    main()

