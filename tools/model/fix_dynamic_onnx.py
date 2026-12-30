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
OUT_DIR = REPO_ROOT / "models" / "manbo-v4"

sys.path.insert(0, str(GSV_ROOT))
sys.path.insert(0, str(GSV_ROOT / "GPT_SoVITS"))
os.chdir(str(GSV_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import onnxruntime as ort
from peft import LoraConfig, get_peft_model

from module.models import SynthesizerTrnV3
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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class SoVITSEncpDynamic(nn.Module):
    def __init__(self, vq_model):
        super().__init__()
        self.vq_model = vq_model

    def forward(self, codes, text, ge):
        # Use dynamic shape_as_tensor so lengths are NEVER constant-folded!
        t_sem = torch.onnx.operators.shape_as_tensor(codes)[2:3]
        t_txt = torch.onnx.operators.shape_as_tensor(text)[1:2]
        y_lengths = t_sem * 2
        y_lengths1 = t_sem * 4
        text_lengths = t_txt

        quantized = self.vq_model.quantizer.decode(codes)
        quantized = F.interpolate(quantized, scale_factor=2, mode="nearest")
        x, _, _, _, _, _ = self.vq_model.enc_p(quantized, y_lengths, text, text_lengths, ge, 1)
        fea = self.vq_model.bridge(x)
        fea = F.interpolate(fea, scale_factor=2, mode="nearest")
        fea, _ = self.vq_model.wns1(fea, y_lengths1, ge)
        return fea


class CFMStepDynamic(nn.Module):
    def __init__(self, dit):
        super().__init__()
        self.dit = dit

    def forward(self, x, prompt_x, mu, t, d):
        # Dynamic x_lens via shape_as_tensor!
        x_lens = torch.onnx.operators.shape_as_tensor(x)[2:3]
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
        return v_pred.transpose(2, 1)


def main():
    dict_s2 = load_sovits_new(str(MODELS_ROOT / "manbo_e8_s168.pth"))
    hps = DictToAttrRecursive(dict_s2["config"])
    hps.model.semantic_frame_rate = "25hz"
    hps.model.version = "v4"
    vq = SynthesizerTrnV3(
        hps.data.filter_length // 2 + 1,
        hps.train.segment_size // hps.data.hop_length,
        n_speakers=hps.data.n_speakers,
        **hps.model,
    ).eval()
    vq.load_state_dict(load_sovits_new(str(GSV_ROOT / "GPT_SoVITS/pretrained_models/gsv-v4-pretrained/s2Gv4.pth"))["weight"], strict=False)
    lora_rank = int(dict_s2["lora_rank"])
    vq.cfm = get_peft_model(vq.cfm, LoraConfig(target_modules=["to_k", "to_q", "to_v", "to_out.0"], r=lora_rank, lora_alpha=lora_rank, init_lora_weights=True))
    vq.load_state_dict(dict_s2["weight"], strict=False)
    vq.cfm = vq.cfm.merge_and_unload().eval()
    for p in vq.parameters():
        p.requires_grad_(False)

    # Re-export sovits_encp.onnx
    encp = SoVITSEncpDynamic(vq).eval()
    encp_path = OUT_DIR / "sovits_encp.onnx"
    torch.onnx.export(
        encp,
        (torch.randint(0, 1024, (1, 1, 50), dtype=torch.long), torch.randint(0, 300, (1, 20), dtype=torch.long), torch.randn(1, 512, 1)),
        str(encp_path),
        input_names=["codes", "text", "ge"],
        output_names=["fea"],
        dynamic_axes={"codes": {2: "sem_len"}, "text": {1: "text_len"}, "fea": {2: "fea_len"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"Re-exported sovits_encp.onnx ({encp_path.stat().st_size/1e6:.1f} MB)")

    # Re-export cfm_step.onnx
    cfm = CFMStepDynamic(vq.cfm.estimator).eval()
    cfm_path = OUT_DIR / "cfm_step.onnx"
    torch.onnx.export(
        cfm,
        (torch.randn(1, 100, 400), torch.randn(1, 100, 400), torch.randn(1, 512, 400), torch.tensor([0.0]), torch.tensor([1.0/32.0])),
        str(cfm_path),
        input_names=["x", "prompt_x", "mu", "t", "d"],
        output_names=["v_pred"],
        dynamic_axes={"x": {2: "seq_len"}, "prompt_x": {2: "seq_len"}, "mu": {2: "seq_len"}, "v_pred": {2: "seq_len"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"Re-exported cfm_step.onnx ({cfm_path.stat().st_size/1e6:.1f} MB)")

    # Verify BOTH at multiple shapes!
    se = ort.InferenceSession(str(encp_path), providers=["CPUExecutionProvider"])
    for (sl, tl) in [(50, 20), (75, 26), (120, 40)]:
        c = torch.randint(0, 1024, (1, 1, sl), dtype=torch.long)
        tx = torch.randint(0, 300, (1, tl), dtype=torch.long)
        ge = torch.randn(1, 512, 1)
        with torch.no_grad():
            pt, _ = vq.decode_encp(c, tx, None, ge, 1)
        o = se.run(None, {"codes": c.numpy(), "text": tx.numpy(), "ge": ge.numpy()})[0]
        print(f"VERIFY encp ({sl},{tl}): max_diff={np.abs(pt.numpy()-o).max():.3e}")

    sc = ort.InferenceSession(str(cfm_path), providers=["CPUExecutionProvider"])
    for L in [400, 604, 850]:
        x = torch.randn(1, 100, L); px = torch.randn(1, 100, L); mu = torch.randn(1, 512, L)
        t = torch.tensor([0.25]); d = torch.tensor([1.0/32.0])
        with torch.no_grad():
            pt, _, _ = vq.cfm.estimator(x, px, torch.tensor([L]), t, dt_base_bootstrap=d, text0=mu, use_grad_ckpt=False, drop_audio_cond=False, drop_text=False, infer=True)
            pt = pt.transpose(2, 1)
        o = sc.run(None, {"x": x.numpy(), "prompt_x": px.numpy(), "mu": mu.numpy(), "t": t.numpy(), "d": d.numpy()})[0]
        print(f"VERIFY cfm (L={L}): max_diff={np.abs(pt.numpy()-o).max():.3e}")

    # Update manifest.json hashes & sizes
    mpath = OUT_DIR / "manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    for name in ["sovits_encp.onnx", "cfm_step.onnx"]:
        p = OUT_DIR / name
        manifest["models"][name]["size_bytes"] = p.stat().st_size
        manifest["models"][name]["sha256"] = sha256_file(p)
    mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Updated manifest.json successfully.")

if __name__ == "__main__":
    main()
