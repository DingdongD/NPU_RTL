#!/usr/bin/env python3
"""Stimulus + bit-exact golden for the layernorm SFU (mirrors the RTL datapath)."""
import argparse
import os
import numpy as np
import npu_fp as fp
from npu_fp import u16, u32

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SCRIPT_DIR, "..", "test_vectors")


def layernorm_model(x16, g16, b16, K, eps=1e-5, lanes=1):
    invK = np.float32(1.0 / K)
    if lanes <= 1:
        sumx = np.float32(0.0)
        sumsq = np.float32(0.0)
        for k in range(K):
            sumx = fp.fp32_add(sumx, fp.fp16_to_fp32(x16[k]))
            sumsq = fp.fp32_add(sumsq, fp.fp16_mul(x16[k], x16[k]))
    else:
        sumx_part = [np.float32(0.0) for _ in range(lanes)]
        sumsq_part = [np.float32(0.0) for _ in range(lanes)]
        for k in range(K):
            lane = k % lanes
            sumx_part[lane] = fp.fp32_add(sumx_part[lane], fp.fp16_to_fp32(x16[k]))
            sumsq_part[lane] = fp.fp32_add(sumsq_part[lane], fp.fp16_mul(x16[k], x16[k]))
        sumx = np.float32(0.0)
        sumsq = np.float32(0.0)
        for lane in range(lanes):
            sumx = fp.fp32_add(sumx, sumx_part[lane])
            sumsq = fp.fp32_add(sumsq, sumsq_part[lane])
    meanx = fp.fp32_mul(sumx, invK)
    meansq = fp.fp32_mul(sumsq, invK)
    mean2 = fp.fp32_mul(meanx, meanx)
    var = fp.fp32_add(meansq, -mean2)                       # E[x^2] - E[x]^2
    r = fp.rsqrt(fp.fp32_add(var, np.float32(eps)))
    gx = np.zeros(K, np.float16)
    for k in range(K):
        xc = fp.fp32_add(fp.fp16_to_fp32(x16[k]), -meanx)   # x - mean
        xn16 = fp.fp32_to_fp16(fp.fp32_mul(xc, r))
        gx[k] = fp.fp32_to_fp16(fp.fp16_mul(g16[k], xn16))
    y = fp.f16_add(gx, b16).astype(np.float16)              # + beta (vectorized fp16 add)
    return y, invK, np.float32(eps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=768)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lanes", type=int, default=1,
                    help="partial-accumulator lanes for alternate reduction order")
    a = ap.parse_args()
    K = a.K
    rng = np.random.default_rng(a.seed)
    x16 = rng.standard_normal(K).astype(np.float16)
    g16 = (1.0 + 0.1 * rng.standard_normal(K)).astype(np.float16)
    b16 = (0.1 * rng.standard_normal(K)).astype(np.float16)
    y, invK, eps = layernorm_model(x16, g16, b16, K, lanes=a.lanes)

    os.makedirs(OUT, exist_ok=True)

    def dump(name, it):
        with open(os.path.join(OUT, name), "w") as f:
            for s in it:
                f.write(s + "\n")

    dump("ln_x.hex", ("%04x" % u16(x16[k]) for k in range(K)))
    dump("ln_g.hex", ("%04x" % u16(g16[k]) for k in range(K)))
    dump("ln_b.hex", ("%04x" % u16(b16[k]) for k in range(K)))
    dump("ln_y.hex", ("%04x" % u16(y[k]) for k in range(K)))
    with open(os.path.join(OUT, "ln_params.vh"), "w") as f:
        f.write("`define LN_K %d\n`define LN_INVK 32'h%08x\n`define LN_EPS 32'h%08x\n"
                % (K, u32(invK), u32(eps)))
    print("layernorm vectors: K=%d -> %s" % (K, os.path.relpath(OUT)))


if __name__ == "__main__":
    main()
