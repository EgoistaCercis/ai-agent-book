"""
Convert BGE-M3 pytorch_model.bin to model.safetensors.

Why: transformers>=4.57 forbids torch.load on torch<2.6 (CVE-2025-32434),
but bge-m3 only ships .bin weights. Loading via native torch.load(weights_only=True)
works fine on torch 2.5.x, so we convert the checkpoint to safetensors format,
which transformers can load without touching torch.load.

Usage:
    python convert_bge_m3_to_safetensors.py
"""

import os
import shutil
import torch
from safetensors.torch import save_file
from transformers import AutoConfig

# Source: HF cache snapshot of BAAI/bge-m3 (already downloaded)
SNAP = os.getenv(
    "BGE3_SNAP",
    "/root/autodl-tmp/model/hf_models/hub/models--BAAI--bge-m3/snapshots/5617a9f61b028005a4858fdac845db406aefb181",
)
# Target local model dir (sits next to the project code)
OUT = "/autodl-fs/data/AI_Work/ai-agent-book/chapter3/dense-embedding/bge-m3-local"

# Files that make up the model besides the main checkpoint.
# onnx/ and imgs/ are skipped (not needed for BGEM3FlagModel inference).
COPY_FILES = [
    "config.json",
    "config_sentence_transformers.json",
    "sentence_bert_config.json",
    "modules.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "sentencepiece.bpe.model",
    "colbert_linear.pt",  # multi-vector weights, still loaded via torch.load (unaffected)
    "sparse_linear.pt",
]


def main():
    os.makedirs(OUT, exist_ok=True)

    # 1. Convert main checkpoint to safetensors
    bin_path = os.path.join(SNAP, "pytorch_model.bin")
    out_st = os.path.join(OUT, "model.safetensors")
    if not os.path.exists(out_st):
        print("Loading", bin_path, "...")
        state_dict = torch.load(bin_path, map_location="cpu", weights_only=True)
        print(f"Converting {len(state_dict)} tensors -> {out_st}")
        save_file(state_dict, out_st)
        del state_dict
    else:
        print("model.safetensors already exists, skipping conversion")

    # 2. Copy supporting files (resolves symlinks to real blobs)
    for name in COPY_FILES:
        src = os.path.join(SNAP, name)
        dst = os.path.join(OUT, name)
        if os.path.isdir(src):  # e.g. 1_Pooling (handled separately if needed)
            continue
        if not os.path.exists(src):
            print(f"  [skip] {name} not in snapshot")
            continue
        shutil.copy2(src, dst)
        print(f"  [copy] {name}")

    # Copy pooling module dir if present
    pooling_src = os.path.join(SNAP, "1_Pooling")
    if os.path.isdir(pooling_src):
        shutil.copytree(pooling_src, os.path.join(OUT, "1_Pooling"), dirs_exist_ok=True)
        print("  [copy] 1_Pooling/")

    # Remove the old .bin if present so transformers picks safetensors first
    old_bin = os.path.join(OUT, "pytorch_model.bin")
    if os.path.exists(old_bin):
        os.remove(old_bin)
        print("  [rm] pytorch_model.bin")

    # 3. Confirm config is intact
    cfg = AutoConfig.from_pretrained(OUT)
    print(f"Config ok: hidden_size={cfg.hidden_size}, model_type={cfg.model_type}")
    print("Done. Local model:", OUT)


if __name__ == "__main__":
    main()
