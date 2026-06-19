#!/usr/bin/env python3
"""Build the exp FP16 LUT (exp_lut.hex) + stimulus/golden for one attention head
(mirrors rtl/sfu/attention.v exactly)."""
import argparse
import os
import numpy as np
import npu_fp as fp
from npu_fp import u16, u32, f16_from_bits

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SCRIPT_DIR, "..", "test_vectors")


def build_exp_lut():
    bits = np.arange(65536, dtype=np.uint16)
    x = bits.view(np.float16)
    with np.errstate(over="ignore"):
        y = np.exp(x.astype(np.float64))      # +inf for large x, 0 for -inf, nan->nan
    return y.astype(np.float16).view(np.uint16)


def attn_model(q16, K16, V16, L, HD, inv_sqrt, exp_lut):
    scores, maxv = [], np.float32(-np.inf)
    for j in range(L):
        acc = np.float32(0.0)
        for d in range(HD):
            acc = fp.fp32_add(acc, fp.fp16_mul(q16[d], K16[j, d]))
        s = fp.fp32_mul(acc, inv_sqrt)
        scores.append(s)
        if s > maxv:
            maxv = s
    denom = np.float32(0.0)
    numer = [np.float32(0.0)] * HD
    for j in range(L):
        dsub = fp.fp32_add(scores[j], fp.negate_f32(maxv))
        d16 = fp.fp32_to_fp16(dsub)
        e = f16_from_bits(int(exp_lut[u16(d16)]))
        denom = fp.fp32_add(denom, fp.fp16_to_fp32(e))
        for d in range(HD):
            numer[d] = fp.fp32_add(numer[d], fp.fp16_mul(e, V16[j, d]))
    recip = fp.fp32_mul(fp.rsqrt(denom), fp.rsqrt(denom))
    out = np.zeros(HD, np.float16)
    for d in range(HD):
        out[d] = fp.fp32_to_fp16(fp.fp32_mul(numer[d], recip))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--HD", type=int, default=64)
    ap.add_argument("--L", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    HD, L = a.HD, a.L
    rng = np.random.default_rng(a.seed)
    inv_sqrt = np.float32(1.0 / np.sqrt(HD))
    q16 = rng.standard_normal(HD).astype(np.float16)
    K16 = rng.standard_normal((L, HD)).astype(np.float16)
    V16 = rng.standard_normal((L, HD)).astype(np.float16)
    exp_lut = build_exp_lut()
    out = attn_model(q16, K16, V16, L, HD, inv_sqrt, exp_lut)

    os.makedirs(OUT, exist_ok=True)

    def dump(name, it):
        with open(os.path.join(OUT, name), "w") as f:
            f.write("\n".join(it) + "\n")

    dump("attn_q.hex", ("%04x" % u16(q16[d]) for d in range(HD)))
    dump("attn_k.hex", ("%04x" % u16(K16[j, d]) for j in range(L) for d in range(HD)))
    dump("attn_v.hex", ("%04x" % u16(V16[j, d]) for j in range(L) for d in range(HD)))
    dump("exp_lut.hex", ("%04x" % int(v) for v in exp_lut))
    dump("attn_o.hex", ("%04x" % u16(out[d]) for d in range(HD)))
    with open(os.path.join(OUT, "attn_params.vh"), "w") as f:
        f.write("`define ATTN_HD %d\n`define ATTN_L %d\n`define ATTN_INVSQRT 32'h%08x\n"
                % (HD, L, u32(inv_sqrt)))
    print("attention vectors: HD=%d L=%d (+64K exp LUT) -> %s" % (HD, L, os.path.relpath(OUT)))


if __name__ == "__main__":
    main()
