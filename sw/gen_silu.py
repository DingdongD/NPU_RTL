#!/usr/bin/env python3
"""Build the SiLU FP16 LUT (silu_lut.hex) + stimulus/golden for the silu SFU."""
import argparse
import os
import numpy as np
from npu_fp import u16, f16_from_bits

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SCRIPT_DIR, "..", "test_vectors")


def build_silu_lut():
    """65536-entry fp16 table: lut[b] = round_fp16( silu(f16_from_bits(b)) )."""
    bits = np.arange(65536, dtype=np.uint16)
    x = bits.view(np.float16)
    with np.errstate(over="ignore", invalid="ignore"):
        xf = x.astype(np.float64)
        y = xf / (1.0 + np.exp(-xf))          # silu; very-neg x -> finite/inf -> 0
    y16 = y.astype(np.float16)
    y16[np.isneginf(x)] = np.float16(0.0)     # silu(-inf) = 0 (limit), avoid nan
    # nan -> nan and +inf -> +inf fall out naturally
    return y16.view(np.uint16)


def build_gelu_lut():
    """65536-entry fp16 table for GPT-2 'gelu_new' (tanh approximation):
    gelu(x) = 0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3)))."""
    bits = np.arange(65536, dtype=np.uint16)
    x = bits.view(np.float16)
    with np.errstate(over="ignore", invalid="ignore"):
        xf = x.astype(np.float64)
        y = 0.5 * xf * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (xf + 0.044715 * xf**3)))
    y16 = y.astype(np.float16)
    y16[np.isneginf(x)] = np.float16(0.0)     # gelu(-inf)=0 (inf*0 -> nan otherwise)
    # +inf -> +inf and nan -> nan fall out naturally
    return y16.view(np.uint16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=4864)        # Qwen2 intermediate size
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--act", choices=["silu", "gelu"], default="silu")
    a = ap.parse_args()
    K = a.K
    rng = np.random.default_rng(a.seed)
    lut = build_gelu_lut() if a.act == "gelu" else build_silu_lut()

    # spread inputs across the active SiLU range plus a few edge values
    x16 = (rng.standard_normal(K) * 4.0).astype(np.float16)
    for i, v in enumerate([0.0, -0.0, 8.0, -8.0, 20.0, -20.0, 1.0, -1.0]):
        if i < K:
            x16[i] = np.float16(v)
    y = np.array([f16_from_bits(int(lut[u16(x16[k])])) for k in range(K)], np.float16)

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "silu_lut.hex"), "w") as f:
        f.write("\n".join("%04x" % int(v) for v in lut) + "\n")
    with open(os.path.join(OUT, "silu_x.hex"), "w") as f:
        f.write("\n".join("%04x" % u16(x16[k]) for k in range(K)) + "\n")
    with open(os.path.join(OUT, "silu_y.hex"), "w") as f:
        f.write("\n".join("%04x" % u16(y[k]) for k in range(K)) + "\n")
    with open(os.path.join(OUT, "silu_params.vh"), "w") as f:
        f.write("`define SILU_K %d\n" % K)
    print("silu vectors: K=%d (+64K LUT) -> %s" % (K, os.path.relpath(OUT)))


if __name__ == "__main__":
    main()
