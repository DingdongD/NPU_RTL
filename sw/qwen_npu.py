#!/usr/bin/env python3
"""Bit-accurate instruction-set simulator of the NPU running Qwen2-0.5B.

Every operation uses the hardware's numeric approach: INT8 weights widened to
fp16, fp16 activations narrowed (with FTZ) between ops, FP32 accumulation, and
FP16 LUTs for SiLU/exp. This predicts what the RTL produces for the full model
(infeasible to cycle-simulate) and is checked against the HuggingFace golden.
"""
import json
import os
import numpy as np
import npu_fp as fp
from npu_fp import ftz16, to_fp16
from gen_silu import build_silu_lut
from gen_attention import build_exp_lut

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(SCRIPT_DIR, "..")


def load_model():
    npz = np.load(os.path.join(ROOT, "model", "qwen2_int8.npz"))
    W = {k: npz[k] for k in npz.files}                 # into RAM (~760 MB)
    cfg = json.load(open(os.path.join(ROOT, "model", "config.json")))
    silu = build_silu_lut().view(np.float16)           # [65536] fp16
    expl = build_exp_lut().view(np.float16)
    return W, cfg, silu, expl


ACC_FP16 = True   # systolic-array architecture: FP16 multiply + FP16 accumulate


def matmul(X16, q, s, b):
    """W8A16 matmul. FP16 path (ACC_FP16): dequantize weights to fp16 and do the
    FP16 systolic accumulation (what the hardware computes). FP32 path kept for
    comparison."""
    if ACC_FP16:
        Wf16 = fp.dequant_f16(q, s)                    # [N,K] fp16 (q*scale)
        b16 = b.astype(np.float16) if b is not None else None
        return fp.matmul_f16(X16, Wf16, b16)           # sequential fp16 accumulate
    Xf = ftz16(X16).astype(np.float32)
    acc = Xf @ q.astype(np.float32).T
    out = (s[None, :] * acc).astype(np.float32)
    if b is not None:
        out = (out + b[None, :]).astype(np.float32)
    return to_fp16(out)


def rmsnorm(X16, g16, eps):
    Xf = ftz16(X16).astype(np.float32)
    var = np.mean(Xf * Xf, axis=-1, keepdims=True).astype(np.float32)
    r = (np.float32(1.0) / np.sqrt(var + np.float32(eps))).astype(np.float32)
    xn16 = to_fp16(Xf * r)
    return to_fp16(xn16.astype(np.float32) * g16.astype(np.float32))


def rope(x16, cos16, sin16):
    HD = x16.shape[-1]
    half = HD // 2
    cf = np.concatenate([cos16, cos16], axis=-1)[:, None, :].astype(np.float32)
    sf = np.concatenate([sin16, sin16], axis=-1)[:, None, :].astype(np.float32)
    rot = np.concatenate([-x16[..., half:], x16[..., :half]], axis=-1)
    return to_fp16(x16.astype(np.float32) * cf + rot.astype(np.float32) * sf)


def silu_apply(x16, silu_vals):
    idx = np.ascontiguousarray(x16).view(np.uint16)
    return silu_vals[idx]


def attention(q, k, v, expl):
    seq, Hq, HD = q.shape
    Hkv = k.shape[1]
    grp = Hq // Hkv
    inv = np.float32(1.0 / np.sqrt(HD))
    mask = np.triu(np.ones((seq, seq), bool), 1)       # key j > query t
    out = np.zeros((seq, Hq, HD), np.float16)
    for i in range(Hq):
        kvh = i // grp
        scores = (q[:, i, :].astype(np.float32) @ k[:, kvh, :].astype(np.float32).T) * inv
        scores[mask] = -np.inf
        d = scores - scores.max(axis=1, keepdims=True)
        e = expl[np.ascontiguousarray(to_fp16(d)).view(np.uint16)].astype(np.float32)
        out[:, i, :] = to_fp16((e @ v[:, kvh, :].astype(np.float32)) / e.sum(axis=1, keepdims=True))
    return out


def forward(ids, W, cfg, silu_vals, expl, collect=False):
    H, L = cfg["hidden_size"], cfg["num_hidden_layers"]
    Hq, Hkv, HD = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    eps, theta = cfg["rms_norm_eps"], cfg["rope_theta"]
    seq = len(ids)

    hidden = ftz16(W["embed_f16"][ids])                # [seq,H] fp16
    inv_freq = 1.0 / (theta ** (np.arange(0, HD, 2) / HD))
    ang = np.outer(np.arange(seq), inv_freq)
    cos16, sin16 = np.cos(ang).astype(np.float16), np.sin(ang).astype(np.float16)

    hids = [hidden.copy()] if collect else None
    for l in range(L):
        p = "L%d." % l
        xn = rmsnorm(hidden, W[p + "input_ln"], eps)
        qh = rope(matmul(xn, W[p+"q_proj.q"], W[p+"q_proj.s"], W[p+"q_proj.b"]).reshape(seq, Hq, HD), cos16, sin16)
        kh = rope(matmul(xn, W[p+"k_proj.q"], W[p+"k_proj.s"], W[p+"k_proj.b"]).reshape(seq, Hkv, HD), cos16, sin16)
        vh = matmul(xn, W[p+"v_proj.q"], W[p+"v_proj.s"], W[p+"v_proj.b"]).reshape(seq, Hkv, HD)
        ao = attention(qh, kh, vh, expl).reshape(seq, Hq * HD)
        ap = matmul(ao, W[p+"o_proj.q"], W[p+"o_proj.s"], None)
        hidden = to_fp16(ftz16(hidden).astype(np.float32) + ftz16(ap).astype(np.float32))

        xn2 = rmsnorm(hidden, W[p + "post_ln"], eps)
        gate = silu_apply(matmul(xn2, W[p+"gate_proj.q"], W[p+"gate_proj.s"], None), silu_vals)
        up = matmul(xn2, W[p+"up_proj.q"], W[p+"up_proj.s"], None)
        act = to_fp16(ftz16(gate).astype(np.float32) * ftz16(up).astype(np.float32))
        down = matmul(act, W[p+"down_proj.q"], W[p+"down_proj.s"], None)
        hidden = to_fp16(ftz16(hidden).astype(np.float32) + ftz16(down).astype(np.float32))
        if collect:
            hids.append(hidden.copy())

    xf = rmsnorm(hidden, W["final_norm"], eps)
    logits = matmul(xf[-1:, :], W["lm_head.q"], W["lm_head.s"], None)[0]
    return logits.astype(np.float32), hids


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", type=int, default=0, help="greedy-generate N tokens and diff vs golden")
    ap.add_argument("--acc", choices=["fp16", "fp32"], default="fp16",
                    help="matmul accumulation precision (fp16 = systolic array)")
    a = ap.parse_args()
    global ACC_FP16
    ACC_FP16 = (a.acc == "fp16")
    print("matmul accumulation: %s" % a.acc.upper())

    W, cfg, silu_vals, expl = load_model()
    golden = np.load(os.path.join(ROOT, "golden", "golden.npz"))
    ids = list(golden["input_ids"])

    logits, hids = forward(ids, W, cfg, silu_vals, expl, collect=True)
    hf_last = golden["logits_last"].astype(np.float32)
    hf_hs = golden["hidden_states"].astype(np.float32)

    print("=== per-layer hidden-state cosine vs HF (last position) ===")
    for l in range(0, len(hids), 4):
        a_ = hids[l][-1].astype(np.float32)
        b_ = hf_hs[l][-1]
        cos = float(a_ @ b_ / (np.linalg.norm(a_) * np.linalg.norm(b_) + 1e-9))
        print("  layer %2d: cos=%.5f  max|Δ|=%.4f" % (l, cos, float(np.max(np.abs(a_ - b_)))))

    cos = float(logits @ hf_last / (np.linalg.norm(logits) * np.linalg.norm(hf_last) + 1e-9))
    print("=== logits ===")
    print("  cosine(NPU, HF)      = %.5f" % cos)
    print("  NPU argmax = %d   HF argmax = %d   %s"
          % (int(logits.argmax()), int(hf_last.argmax()),
             "MATCH" if logits.argmax() == hf_last.argmax() else "DIFFER"))
    npu_top = np.argsort(logits)[-5:][::-1]
    hf_top = np.argsort(hf_last)[-5:][::-1]
    print("  NPU top-5 ids =", npu_top.tolist())
    print("  HF  top-5 ids =", hf_top.tolist())
    print("  top-5 overlap = %d/5" % len(set(npu_top.tolist()) & set(hf_top.tolist())))

    if a.gen:
        seq = list(ids)
        for _ in range(a.gen):
            lg, _ = forward(seq, W, cfg, silu_vals, expl)
            seq.append(int(lg.argmax()))
        gen_ids = seq
        hf_gen = list(golden["gen_ids"])
        match = sum(1 for x, y in zip(gen_ids, hf_gen) if x == y)
        print("=== greedy generation (%d tokens) ===" % a.gen)
        print("  NPU:", gen_ids)
        print("  HF :", hf_gen)
        print("  matching tokens: %d/%d" % (match, min(len(gen_ids), len(hf_gen))))


if __name__ == "__main__":
    main()
