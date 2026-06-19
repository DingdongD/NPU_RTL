#!/usr/bin/env python3
"""Stimulus + bit-exact golden for systolic_matmul (FP16 systolic W8A16 engine).
Weights INT8 + fp16 per-channel scale; golden = fp16 matmul of dequantized
weights (same as the hardware)."""
import argparse
import os
import numpy as np
import npu_fp as fp
from npu_fp import u16
from gen_matmul import quantize_per_channel

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SCRIPT_DIR, "..", "test_vectors")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", type=int, default=3)
    ap.add_argument("--N", type=int, default=6)
    ap.add_argument("--K", type=int, default=10)
    ap.add_argument("--bias", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    M, N, K = a.M, a.N, a.K
    rng = np.random.default_rng(a.seed)

    X16 = rng.standard_normal((M, K)).astype(np.float16)
    W = rng.standard_normal((N, K)).astype(np.float32)
    q, scale = quantize_per_channel(W)
    scale16 = fp.to_fp16(scale)                       # fp16 scale (what HW reads)
    bias16 = (rng.standard_normal(N) * 0.5).astype(np.float16) if a.bias \
        else np.zeros(N, np.float16)
    Wf16 = fp.dequant_f16(q, scale)                   # to_fp16(q * fp16(scale))
    Y = fp.matmul_f16(X16, Wf16, bias16 if a.bias else None)

    os.makedirs(OUT, exist_ok=True)

    def dump(name, it):
        with open(os.path.join(OUT, name), "w") as f:
            f.write("\n".join(it) + "\n")

    dump("smm_x.hex", ("%04x" % u16(X16[m, k]) for m in range(M) for k in range(K)))
    dump("smm_w.hex", ("%02x" % (int(q[n, k]) & 0xFF) for n in range(N) for k in range(K)))
    dump("smm_s.hex", ("%04x" % u16(scale16[n]) for n in range(N)))
    dump("smm_b.hex", ("%04x" % u16(bias16[n]) for n in range(N)))
    dump("smm_y.hex", ("%04x" % u16(Y[m, n]) for m in range(M) for n in range(N)))
    with open(os.path.join(OUT, "smm_params.vh"), "w") as f:
        f.write("`define SMM_M %d\n`define SMM_N %d\n`define SMM_K %d\n"
                "`define SMM_HAS_BIAS 1'b%d\n" % (M, N, K, 1 if a.bias else 0))
    print("systolic_matmul vectors: M=%d N=%d K=%d bias=%d -> %s"
          % (M, N, K, a.bias, os.path.relpath(OUT)))


if __name__ == "__main__":
    main()
