"""Phase 1 Model Pack Splitter & GPT External-Data FP16 Deduplicator.

Splits flat `models/manbo-v4/` into:
  - `models/shared-v4/`      (roberta, sovits_encp, hifigan, vocab, symbols_v2, lexicon)
  - `models/voices/manbo/`   (cfm_step, ref/, deduplicated FP16 gpt_weights.bin + gpt_prefill/decode.onnx, manifest.json)

All graph I/O remains FP32 so Go inference requires zero dtype changes.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[2] / "models"
SRC_DIR = ROOT / "manbo-v4"
SHARED_DIR = ROOT / "shared-v4"
VOICE_DIR = ROOT / "voices" / "manbo"

MIN_EXTERNAL_BYTES = 4096
ALIGN = 64


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


class SharedWeightBinWriter:
    def __init__(self, bin_path: Path):
        self.bin_path = bin_path
        self.fp = bin_path.open("wb")
        self.offset = 0
        self.index: dict[str, tuple[int, int]] = {}  # sha256 -> (offset, length)
        self.dedup_hits = 0

    def add_bytes(self, raw: bytes) -> tuple[int, int]:
        key = hashlib.sha256(raw).hexdigest()
        if key in self.index:
            self.dedup_hits += 1
            return self.index[key]
        pad = (ALIGN - (self.offset % ALIGN)) % ALIGN
        if pad:
            self.fp.write(b"\x00" * pad)
            self.offset += pad
        start = self.offset
        self.fp.write(raw)
        length = len(raw)
        self.offset += length
        self.index[key] = (start, length)
        return start, length

    def close(self):
        self.fp.close()


def make_external_tensor(name: str, data_type: int, dims: list[int], location: str, offset: int, length: int) -> TensorProto:
    t = TensorProto()
    t.name = name
    t.data_type = data_type
    t.dims.extend(dims)
    t.data_location = TensorProto.EXTERNAL
    for k, v in (("location", location), ("offset", str(offset)), ("length", str(length))):
        entry = t.external_data.add()
        entry.key = k
        entry.value = v
    return t


def convert_gpt_to_shared_fp16(src_path: Path, dst_path: Path, writer: SharedWeightBinWriter, bin_name: str) -> None:
    model = onnx.load(str(src_path))
    graph = model.graph

    # 1. Lift large Constant nodes into graph initializers
    new_nodes = []
    lifted = 0
    for node in graph.node:
        if node.op_type == "Constant" and len(node.output) == 1:
            t_attr = None
            for a in node.attribute:
                if a.name == "value" and a.HasField("t"):
                    t_attr = a.t
                    break
            if t_attr is not None:
                arr = numpy_helper.to_array(t_attr)
                if arr.nbytes >= MIN_EXTERNAL_BYTES:
                    t_copy = TensorProto()
                    t_copy.CopyFrom(t_attr)
                    t_copy.name = node.output[0]
                    graph.initializer.append(t_copy)
                    lifted += 1
                    continue
        new_nodes.append(node)
    del graph.node[:]
    graph.node.extend(new_nodes)

    # 2. Externalize & FP16-quantize large FLOAT initializers, inserting Cast(to=FLOAT)
    old_inits = list(graph.initializer)
    del graph.initializer[:]
    cast_nodes = []
    fp16_count = 0
    ext_count = 0

    for init in old_inits:
        arr = numpy_helper.to_array(init)
        if arr.nbytes < MIN_EXTERNAL_BYTES:
            graph.initializer.append(init)
            continue

        if init.data_type == TensorProto.FLOAT:
            # Quantize weight to FP16 for 2x storage reduction; Cast back to FP32 at graph boundary
            arr16 = arr.astype(np.float16)
            raw = arr16.tobytes()
            off, length = writer.add_bytes(raw)
            fp16_name = init.name + "__fp16"
            ext_t = make_external_tensor(fp16_name, TensorProto.FLOAT16, list(arr16.shape), bin_name, off, length)
            graph.initializer.append(ext_t)
            cast_nodes.append(helper.make_node("Cast", [fp16_name], [init.name], to=TensorProto.FLOAT))
            fp16_count += 1
            ext_count += 1
        else:
            raw = arr.tobytes()
            off, length = writer.add_bytes(raw)
            ext_t = make_external_tensor(init.name, init.data_type, list(arr.shape), bin_name, off, length)
            graph.initializer.append(ext_t)
            ext_count += 1

    # Prepend Cast nodes so all downstream nodes receive the exact original FP32 tensor names
    existing_nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(cast_nodes)
    graph.node.extend(existing_nodes)

    onnx.save(model, str(dst_path))
    print(f"  {dst_path.name}: lifted={lifted}, external={ext_count}, fp16={fp16_count}, graph_size={dst_path.stat().st_size / 1024:.1f} KB")


def main() -> None:
    SHARED_DIR.mkdir(parents=True, exist_ok=True)
    VOICE_DIR.mkdir(parents=True, exist_ok=True)
    (VOICE_DIR / "ref").mkdir(parents=True, exist_ok=True)

    print("[1/4] Populating models/shared-v4/ ...")
    for name in ("roberta.onnx", "sovits_encp.onnx", "hifigan.onnx", "vocab.txt", "symbols_v2.json"):
        src = SRC_DIR / name
        dst = SHARED_DIR / name
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)
            print(f"  copied {name} ({dst.stat().st_size / 1048576:.2f} MB)")
        else:
            print(f"  kept existing {name}")

    lex_dst = SHARED_DIR / "lexicon"
    if lex_dst.exists():
        shutil.rmtree(lex_dst)
    shutil.copytree(SRC_DIR / "lexicon", lex_dst)
    print("  copied lexicon/")

    print("[2/4] Populating models/voices/manbo/ (cfm_step + ref) ...")
    cfm_src = SRC_DIR / "cfm_step.onnx"
    cfm_dst = VOICE_DIR / "cfm_step.onnx"
    if not cfm_dst.exists() or cfm_dst.stat().st_size != cfm_src.stat().st_size:
        shutil.copy2(cfm_src, cfm_dst)
        print(f"  copied cfm_step.onnx ({cfm_dst.stat().st_size / 1048576:.2f} MB)")
    for rf in (SRC_DIR / "ref").glob("*.bin"):
        shutil.copy2(rf, VOICE_DIR / "ref" / rf.name)

    print("[3/4] Deduplicating & FP16-externalizing GPT weights into gpt_weights.bin ...")
    bin_name = "gpt_weights.bin"
    bin_path = VOICE_DIR / bin_name
    writer = SharedWeightBinWriter(bin_path)
    try:
        convert_gpt_to_shared_fp16(SRC_DIR / "gpt_prefill.onnx", VOICE_DIR / "gpt_prefill.onnx", writer, bin_name)
        convert_gpt_to_shared_fp16(SRC_DIR / "gpt_decode.onnx", VOICE_DIR / "gpt_decode.onnx", writer, bin_name)
    finally:
        writer.close()
    print(f"  gpt_weights.bin: {bin_path.stat().st_size / 1048576:.2f} MB (dedup hits: {writer.dedup_hits})")

    print("[4/4] Writing manifests ...")
    old_manifest = json.loads((SRC_DIR / "manifest.json").read_text(encoding="utf-8"))
    gpt_bin_sha = sha256_file(bin_path)
    gpt_bin_size = bin_path.stat().st_size

    new_manifest = {
        "schema_version": 1,
        "pack_id": "manbo-v4-split-p1",
        "voice_id": "manbo",
        "voice_name": "曼波",
        "model_version": "v4",
        "shared_dir": "../../shared-v4",
        "sample_rate": old_manifest["sample_rate"],
        "t_ref": old_manifest["t_ref"],
        "t_chunk": old_manifest["t_chunk"],
        "t_min": old_manifest["t_min"],
        "eos_token": old_manifest["eos_token"],
        "default_params": old_manifest["default_params"],
        "models": {
            "roberta.onnx": {
                "file": "../../shared-v4/roberta.onnx",
                "size_bytes": (SHARED_DIR / "roberta.onnx").stat().st_size,
                "sha256": old_manifest["models"]["roberta.onnx"]["sha256"],
            },
            "sovits_encp.onnx": {
                "file": "../../shared-v4/sovits_encp.onnx",
                "size_bytes": (SHARED_DIR / "sovits_encp.onnx").stat().st_size,
                "sha256": old_manifest["models"]["sovits_encp.onnx"]["sha256"],
            },
            "hifigan.onnx": {
                "file": "../../shared-v4/hifigan.onnx",
                "size_bytes": (SHARED_DIR / "hifigan.onnx").stat().st_size,
                "sha256": old_manifest["models"]["hifigan.onnx"]["sha256"],
            },
            "cfm_step.onnx": {
                "file": "cfm_step.onnx",
                "size_bytes": cfm_dst.stat().st_size,
                "sha256": old_manifest["models"]["cfm_step.onnx"]["sha256"],
            },
            "gpt_prefill.onnx": {
                "file": "gpt_prefill.onnx",
                "size_bytes": (VOICE_DIR / "gpt_prefill.onnx").stat().st_size,
                "sha256": sha256_file(VOICE_DIR / "gpt_prefill.onnx"),
                "external_data": bin_name,
            },
            "gpt_decode.onnx": {
                "file": "gpt_decode.onnx",
                "size_bytes": (VOICE_DIR / "gpt_decode.onnx").stat().st_size,
                "sha256": sha256_file(VOICE_DIR / "gpt_decode.onnx"),
                "external_data": bin_name,
            },
        },
        "external_weights": {
            bin_name: {
                "file": bin_name,
                "size_bytes": gpt_bin_size,
                "sha256": gpt_bin_sha,
            }
        },
        "reference": old_manifest["reference"],
        "assets": {
            "vocab": "../../shared-v4/vocab.txt",
            "symbols": "../../shared-v4/symbols_v2.json",
        },
    }
    (VOICE_DIR / "manifest.json").write_text(json.dumps(new_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    shared_manifest = {
        "schema_version": 1,
        "shared_id": "shared-v4",
        "model_version": "v4",
        "files": {
            "roberta.onnx": new_manifest["models"]["roberta.onnx"]["sha256"],
            "sovits_encp.onnx": new_manifest["models"]["sovits_encp.onnx"]["sha256"],
            "hifigan.onnx": new_manifest["models"]["hifigan.onnx"]["sha256"],
        },
    }
    (SHARED_DIR / "shared_manifest.json").write_text(json.dumps(shared_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Done! Phase 1 split complete.")


if __name__ == "__main__":
    main()
