#!/usr/bin/env python3
"""Extract + INT8-quantize HuggingFace GPT-2 (LayerNorm + learned position
embeddings + MHA + GELU MLP). GPT-2 stores linear layers as Conv1D with weight
shape [in, out]; we transpose to [out, in], quantize per-output-channel INT8, and
split the fused c_attn into Q/K/V. LM head ties wte. Writes model npz + config
(arch=gpt2) for the compiler's GPT-2 frontend.

  python sw/extract_gpt2.py [--model-id gpt2] [--out model/gpt2_int8.npz]
"""
import argparse
import json
import os
import numpy as np
import torch
from transformers import AutoModelForCausalLM

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(SCRIPT_DIR, "..", "model")


def quantize_per_channel(W):
    amax = np.max(np.abs(W), axis=1)
    amax = np.where(amax == 0, np.float32(1.0), amax).astype(np.float32)
    scale = (amax / np.float32(127.0)).astype(np.float32)
    q = np.clip(np.round(W / scale[:, None]), -127, 127).astype(np.int8)
    return q, scale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="gpt2")
    ap.add_argument("--out", default=os.path.join(OUTDIR, "gpt2_int8.npz"))
    ap.add_argument("--config-out", default=os.path.join(OUTDIR, "gpt2_config.json"))
    a = ap.parse_args()
    os.makedirs(OUTDIR, exist_ok=True)

    print("loading", a.model_id, "...")
    model = AutoModelForCausalLM.from_pretrained(a.model_id, torch_dtype=torch.float32)
    sd = model.state_dict()
    cfg = model.config
    L, H = cfg.n_layer, cfg.n_embd
    arr = {}

    def w32(name):
        return sd[name].detach().numpy().astype(np.float32)

    def conv_T(name):                      # Conv1D weight [in,out] -> Linear [out,in]
        return np.ascontiguousarray(w32(name + ".weight").T)

    def add_q(key, Wlin, bias_vec):
        q, s = quantize_per_channel(Wlin)
        arr[key + ".q"] = q
        arr[key + ".s"] = s
        arr[key + ".b"] = bias_vec.astype(np.float32)

    for l in range(L):
        p = "transformer.h.%d." % l
        Wc = conv_T(p + "attn.c_attn")     # [3H, H]; rows are [Q;K;V]
        bc = w32(p + "attn.c_attn.bias")   # [3H]
        add_q("L%d.q" % l, Wc[0:H],       bc[0:H])
        add_q("L%d.k" % l, Wc[H:2*H],     bc[H:2*H])
        add_q("L%d.v" % l, Wc[2*H:3*H],   bc[2*H:3*H])
        add_q("L%d.o" % l, conv_T(p + "attn.c_proj"), w32(p + "attn.c_proj.bias"))
        add_q("L%d.fc" % l, conv_T(p + "mlp.c_fc"),   w32(p + "mlp.c_fc.bias"))
        add_q("L%d.proj" % l, conv_T(p + "mlp.c_proj"), w32(p + "mlp.c_proj.bias"))
        arr["L%d.ln1" % l]   = sd[p + "ln_1.weight"].numpy().astype(np.float16)
        arr["L%d.ln1_b" % l] = sd[p + "ln_1.bias"].numpy().astype(np.float16)
        arr["L%d.ln2" % l]   = sd[p + "ln_2.weight"].numpy().astype(np.float16)
        arr["L%d.ln2_b" % l] = sd[p + "ln_2.bias"].numpy().astype(np.float16)

    arr["lnf"]   = sd["transformer.ln_f.weight"].numpy().astype(np.float16)
    arr["lnf_b"] = sd["transformer.ln_f.bias"].numpy().astype(np.float16)
    wte = sd["transformer.wte.weight"].detach().numpy()
    arr["wte_f16"] = wte.astype(np.float16)
    arr["wpe_f16"] = sd["transformer.wpe.weight"].detach().numpy().astype(np.float16)
    lm_q, lm_s = quantize_per_channel(wte.astype(np.float32))     # tied lm_head
    arr["lm_head.q"] = lm_q
    arr["lm_head.s"] = lm_s

    np.savez(a.out, **arr)
    cfgd = {"arch": "gpt2",
            "hidden_size": H, "intermediate_size": 4 * H, "num_hidden_layers": L,
            "num_attention_heads": cfg.n_head, "num_key_value_heads": cfg.n_head,
            "head_dim": H // cfg.n_head, "vocab_size": cfg.vocab_size,
            "n_positions": cfg.n_positions, "layer_norm_epsilon": float(cfg.layer_norm_epsilon),
            "tie_word_embeddings": True, "has_qkv_bias": True}
    with open(a.config_out, "w") as f:
        json.dump(cfgd, f, indent=2)
    total = sum(v.size for k, v in arr.items() if k.endswith(".q"))
    print("done. %s: %.1fM int8 weights, L=%d H=%d vocab=%d"
          % (a.model_id, total / 1e6, L, H, cfg.vocab_size))
    print("config:", json.dumps(cfgd))


if __name__ == "__main__":
    main()
