#!/usr/bin/env python3
"""Stimulus + bit-exact golden for the rmsnorm SFU (mirrors the RTL datapath)."""
import argparse
import os
import numpy as np
import npu_fp as fp
from npu_fp import u16, u32

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SCRIPT_DIR, "..", "test_vectors")


def rmsnorm_model(x16, g16, K, lanes=1):
    invK, eps = np.float32(1.0 / K), np.float32(1e-6)
    if lanes <= 1:
        acc = np.float32(0.0)
        for k in range(K):
            acc = fp.fp32_add(acc, fp.fp16_mul(x16[k], x16[k]))
    else:
        partial = [np.float32(0.0) for _ in range(lanes)]
        for k in range(K):
            lane = k % lanes
            partial[lane] = fp.fp32_add(partial[lane], fp.fp16_mul(x16[k], x16[k]))
        acc = np.float32(0.0)
        for lane in range(lanes):
            acc = fp.fp32_add(acc, partial[lane])
    r = fp.rsqrt(fp.fp32_add(fp.fp32_mul(acc, invK), eps))
    y = np.zeros(K, np.float16)
    for k in range(K):
        xn16 = fp.fp32_to_fp16(fp.fp32_mul(fp.fp16_to_fp32(x16[k]), r))
        y[k] = fp.fp32_to_fp16(fp.fp16_mul(g16[k], xn16))
    return y, invK, eps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=896)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lanes", type=int, default=1,
                    help="partial-accumulator lanes for alternate reduction order")
    a = ap.parse_args()
    K = a.K
    rng = np.random.default_rng(a.seed)
    x16 = rng.standard_normal(K).astype(np.float16)
    g16 = (1.0 + 0.1 * rng.standard_normal(K)).astype(np.float16)
    y, invK, eps = rmsnorm_model(x16, g16, K, a.lanes)

    os.makedirs(OUT, exist_ok=True)

    def dump(name, it):
        with open(os.path.join(OUT, name), "w") as f:
            for s in it:
                f.write(s + "\n")

    dump("rms_x.hex", ("%04x" % u16(x16[k]) for k in range(K)))
    dump("rms_g.hex", ("%04x" % u16(g16[k]) for k in range(K)))
    dump("rms_y.hex", ("%04x" % u16(y[k]) for k in range(K)))
    with open(os.path.join(OUT, "rms_params.vh"), "w") as f:
        f.write("`define RMS_K %d\n`define RMS_INVK 32'h%08x\n`define RMS_EPS 32'h%08x\n"
                % (K, u32(invK), u32(eps)))
    print("rmsnorm vectors: K=%d -> %s" % (K, os.path.relpath(OUT)))


if __name__ == "__main__":
    main()
