#!/usr/bin/env python3
"""Generate matmul_engine stimulus + a bit-exact golden output.

The reference mirrors the RTL datapath term-for-term: fp16*int8 products are
exact in fp32, accumulation is SEQUENTIAL fp32 (matching the one-MAC/cycle
engine), epilogue scales in fp32 then narrows to fp16. Writes mm_*.hex and
mm_params.vh into test_vectors/.
"""
import argparse
import os
import numpy as np
import npu_fp as fp
from npu_fp import u16, u32

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SCRIPT_DIR, "..", "test_vectors")


def quantize_per_channel(W):
    """W:[N,K] float32 -> int8 q[N,K], scale[N] float32 (symmetric per row)."""
    amax = np.max(np.abs(W), axis=1)
    amax = np.where(amax == 0, np.float32(1.0), amax).astype(np.float32)
    scale = (amax / np.float32(127.0)).astype(np.float32)
    q = np.clip(np.round(W / scale[:, None]), -127, 127).astype(np.int8)
    return q, scale


def matmul_ref(X16, q, scale, bias, has_bias):
    M, K = X16.shape
    N = q.shape[0]
    Y = np.zeros((M, N), dtype=np.float16)
    for n in range(N):
        for m in range(M):
            acc = np.float32(0.0)
            for k in range(K):
                acc = fp.fp32_add(acc, fp.fp16_mul(X16[m, k], fp.int8_to_fp16(q[n, k])))
            scaled = fp.fp32_mul(scale[n], acc)
            val = fp.fp32_add(scaled, bias[n]) if has_bias else scaled
            Y[m, n] = fp.fp32_to_fp16(val)
    return Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", type=int, default=4)
    ap.add_argument("--N", type=int, default=6)
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--bias", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    M, N, K = a.M, a.N, a.K
    rng = np.random.default_rng(a.seed)

    X16 = rng.standard_normal((M, K)).astype(np.float16)
    W = rng.standard_normal((N, K)).astype(np.float32)
    q, scale = quantize_per_channel(W)
    bias = (rng.standard_normal(N) * 0.5).astype(np.float32) if a.bias \
        else np.zeros(N, np.float32)
    Y = matmul_ref(X16, q, scale, bias, a.bias)

    os.makedirs(OUT, exist_ok=True)

    def dump(name, it):
        with open(os.path.join(OUT, name), "w") as f:
            for s in it:
                f.write(s + "\n")

    dump("mm_x.hex", ("%04x" % u16(X16[m, k]) for m in range(M) for k in range(K)))
    dump("mm_w.hex", ("%02x" % (int(q[n, k]) & 0xFF) for n in range(N) for k in range(K)))
    dump("mm_s.hex", ("%08x" % u32(scale[n]) for n in range(N)))
    dump("mm_b.hex", ("%08x" % u32(bias[n]) for n in range(N)))
    dump("mm_y.hex", ("%04x" % u16(Y[m, n]) for m in range(M) for n in range(N)))
    with open(os.path.join(OUT, "mm_params.vh"), "w") as f:
        f.write("`define MM_M %d\n`define MM_N %d\n`define MM_K %d\n"
                "`define MM_HAS_BIAS 1'b%d\n" % (M, N, K, 1 if a.bias else 0))

    print("matmul vectors: M=%d N=%d K=%d bias=%d -> %s"
          % (M, N, K, a.bias, os.path.relpath(OUT)))


if __name__ == "__main__":
    main()
