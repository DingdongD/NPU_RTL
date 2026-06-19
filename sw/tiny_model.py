#!/usr/bin/env python3
"""Generate a tiny random Qwen2-shaped model (same npz layout as extract_qwen)
for end-to-end RTL bring-up of npu_top in iverilog."""
import argparse
import json
import os
import numpy as np
from gen_matmul import quantize_per_channel

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SCRIPT_DIR, "..", "model")

CFG = dict(hidden_size=8, intermediate_size=16, num_hidden_layers=2,
           num_attention_heads=2, num_key_value_heads=1, head_dim=4,
           vocab_size=16, rms_norm_eps=1e-6, rope_theta=1e6,
           hidden_act="silu", tie_word_embeddings=True, has_qkv_bias=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-bias", action="store_true", help="Llama-style: no QKV bias")
    has_bias = not ap.parse_args().no_bias
    CFG["has_qkv_bias"] = has_bias
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(0)
    H = CFG["hidden_size"]; FF = CFG["intermediate_size"]; V = CFG["vocab_size"]
    Hq = CFG["num_attention_heads"]; Hkv = CFG["num_key_value_heads"]; hd = CFG["head_dim"]
    arr = {}

    def quant(key, shape, bias=False):
        W = (0.3 * rng.standard_normal(shape)).astype(np.float32)
        q, s = quantize_per_channel(W)
        arr[key + ".q"] = q; arr[key + ".s"] = s
        if bias:
            arr[key + ".b"] = (0.1 * rng.standard_normal(shape[0])).astype(np.float32)

    for l in range(CFG["num_hidden_layers"]):
        p = "L%d." % l
        quant(p + "q_proj", (Hq*hd, H), bias=has_bias)
        quant(p + "k_proj", (Hkv*hd, H), bias=has_bias)
        quant(p + "v_proj", (Hkv*hd, H), bias=has_bias)
        quant(p + "o_proj", (H, H))
        quant(p + "gate_proj", (FF, H))
        quant(p + "up_proj", (FF, H))
        quant(p + "down_proj", (H, FF))
        arr[p + "input_ln"] = (1 + 0.1*rng.standard_normal(H)).astype(np.float16)
        arr[p + "post_ln"]  = (1 + 0.1*rng.standard_normal(H)).astype(np.float16)

    arr["final_norm"] = (1 + 0.1*rng.standard_normal(H)).astype(np.float16)
    embed = (0.3 * rng.standard_normal((V, H))).astype(np.float32)
    arr["embed_f16"] = embed.astype(np.float16)
    lmq, lms = quantize_per_channel(embed)
    arr["lm_head.q"] = lmq; arr["lm_head.s"] = lms

    np.savez(os.path.join(OUT, "tiny_int8.npz"), **arr)
    with open(os.path.join(OUT, "tiny_config.json"), "w") as f:
        json.dump(CFG, f, indent=2)
    print("tiny model -> model/tiny_int8.npz  (%s)" % CFG)


if __name__ == "__main__":
    main()
