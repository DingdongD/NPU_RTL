#!/usr/bin/env python3
"""Tiny random GPT-2-shaped model (same npz layout as extract_gpt2) for fast
end-to-end RTL bring-up of the GPT-2 frontend (LayerNorm/GELU/learned-pos/MHA)."""
import json
import os
import numpy as np
from gen_matmul import quantize_per_channel

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SCRIPT_DIR, "..", "model")

CFG = dict(arch="gpt2", hidden_size=8, intermediate_size=32, num_hidden_layers=2,
           num_attention_heads=2, num_key_value_heads=2, head_dim=4,
           vocab_size=16, n_positions=16, layer_norm_epsilon=1e-5,
           tie_word_embeddings=True, has_qkv_bias=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(0)
    H, FF, V = CFG["hidden_size"], CFG["intermediate_size"], CFG["vocab_size"]
    P = CFG["n_positions"]
    arr = {}

    def quant(key, shape):
        W = (0.3 * rng.standard_normal(shape)).astype(np.float32)
        q, s = quantize_per_channel(W)
        arr[key + ".q"] = q; arr[key + ".s"] = s
        arr[key + ".b"] = (0.1 * rng.standard_normal(shape[0])).astype(np.float32)

    for l in range(CFG["num_hidden_layers"]):
        quant("L%d.q" % l, (H, H)); quant("L%d.k" % l, (H, H)); quant("L%d.v" % l, (H, H))
        quant("L%d.o" % l, (H, H))
        quant("L%d.fc" % l, (FF, H)); quant("L%d.proj" % l, (H, FF))
        arr["L%d.ln1" % l]   = (1 + 0.1 * rng.standard_normal(H)).astype(np.float16)
        arr["L%d.ln1_b" % l] = (0.05 * rng.standard_normal(H)).astype(np.float16)
        arr["L%d.ln2" % l]   = (1 + 0.1 * rng.standard_normal(H)).astype(np.float16)
        arr["L%d.ln2_b" % l] = (0.05 * rng.standard_normal(H)).astype(np.float16)

    arr["lnf"]   = (1 + 0.1 * rng.standard_normal(H)).astype(np.float16)
    arr["lnf_b"] = (0.05 * rng.standard_normal(H)).astype(np.float16)
    wte = (0.3 * rng.standard_normal((V, H))).astype(np.float16)
    wpe = (0.1 * rng.standard_normal((P, H))).astype(np.float16)
    arr["wte_f16"] = wte; arr["wpe_f16"] = wpe
    lmq, lms = quantize_per_channel(wte.astype(np.float32))
    arr["lm_head.q"] = lmq; arr["lm_head.s"] = lms

    np.savez(os.path.join(OUT, "gpt2tiny_int8.npz"), **arr)
    with open(os.path.join(OUT, "gpt2tiny_config.json"), "w") as f:
        json.dump(CFG, f, indent=2)
    print("tiny gpt2 -> model/gpt2tiny_int8.npz  (%s)" % CFG)


if __name__ == "__main__":
    main()
