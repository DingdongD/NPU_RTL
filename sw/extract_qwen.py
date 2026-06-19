#!/usr/bin/env python3
"""Extract + INT8-quantize any HuggingFace Llama/Qwen-family causal LM
(RMSNorm + RoPE + GQA/MHA + SwiGLU). Config-driven: detects QKV bias presence
(Qwen2 has it, Llama/Mistral don't) and tied vs. separate LM head.

  python sw/extract_qwen.py [--model-id Qwen/Qwen2-0.5B] [--out model/qwen2_int8.npz]

Per-output-channel symmetric INT8 for every matmul weight; biases/gammas fp16;
embedding fp16 for lookup. Writes the npz + a config.json (incl. has_qkv_bias).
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
    ap.add_argument("--model-id", default="Qwen/Qwen2-0.5B")
    ap.add_argument("--out", default=os.path.join(OUTDIR, "qwen2_int8.npz"))
    ap.add_argument("--config-out", default=os.path.join(OUTDIR, "config.json"))
    a = ap.parse_args()
    os.makedirs(OUTDIR, exist_ok=True)

    print("loading", a.model_id, "...")
    model = AutoModelForCausalLM.from_pretrained(a.model_id, torch_dtype=torch.float32)
    sd = model.state_dict()
    cfg = model.config
    Ln = cfg.num_hidden_layers
    has_bias = "model.layers.0.self_attn.q_proj.bias" in sd     # Qwen2: True, Llama: False
    arr = {}

    def w32(name):
        return sd[name].detach().numpy().astype(np.float32)

    def add_quant(key, name, bias=False):
        q, s = quantize_per_channel(w32(name + ".weight"))
        arr[key + ".q"] = q; arr[key + ".s"] = s
        if bias:
            arr[key + ".b"] = sd[name + ".bias"].detach().numpy().astype(np.float32)

    for l in range(Ln):
        p = "model.layers.%d." % l
        add_quant("L%d.q_proj" % l, p + "self_attn.q_proj", bias=has_bias)
        add_quant("L%d.k_proj" % l, p + "self_attn.k_proj", bias=has_bias)
        add_quant("L%d.v_proj" % l, p + "self_attn.v_proj", bias=has_bias)
        add_quant("L%d.o_proj" % l, p + "self_attn.o_proj", bias=False)
        add_quant("L%d.gate_proj" % l, p + "mlp.gate_proj", bias=False)
        add_quant("L%d.up_proj" % l, p + "mlp.up_proj", bias=False)
        add_quant("L%d.down_proj" % l, p + "mlp.down_proj", bias=False)
        arr["L%d.input_ln" % l] = sd[p + "input_layernorm.weight"].numpy().astype(np.float16)
        arr["L%d.post_ln" % l] = sd[p + "post_attention_layernorm.weight"].numpy().astype(np.float16)

    arr["final_norm"] = sd["model.norm.weight"].numpy().astype(np.float16)
    embed = sd["model.embed_tokens.weight"].detach().numpy()
    arr["embed_f16"] = embed.astype(np.float16)
    lm_w = embed if cfg.tie_word_embeddings else sd["lm_head.weight"].detach().numpy()
    lm_q, lm_s = quantize_per_channel(lm_w.astype(np.float32))
    arr["lm_head.q"] = lm_q; arr["lm_head.s"] = lm_s

    np.savez(a.out, **arr)
    cfgd = {k: getattr(cfg, k) for k in
            ["hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
             "num_key_value_heads", "vocab_size", "rms_norm_eps", "rope_theta",
             "hidden_act", "tie_word_embeddings"]}
    cfgd["head_dim"] = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    cfgd["has_qkv_bias"] = bool(has_bias)
    with open(a.config_out, "w") as f:
        json.dump(cfgd, f, indent=2)

    total_int8 = sum(v.size for k, v in arr.items() if k.endswith(".q"))
    print("done. %s: %.1f M int8 weights, has_qkv_bias=%s, tied=%s"
          % (a.model_id, total_int8 / 1e6, has_bias, cfg.tie_word_embeddings))
    print("config:", json.dumps(cfgd))


if __name__ == "__main__":
    main()
