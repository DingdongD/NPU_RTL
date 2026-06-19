#!/usr/bin/env python3
"""Stimulus + bit-exact golden for the eltwise SFU (residual add / SwiGLU mul)."""
import argparse
import os
import numpy as np
import npu_fp as fp
from npu_fp import u16

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SCRIPT_DIR, "..", "test_vectors")


def elt_model(a16, b16, mode):
    if mode:                                   # multiply (SwiGLU)
        return fp.fp32_to_fp16(fp.fp16_mul(a16, b16))
    return fp.fp32_to_fp16(fp.fp32_add(fp.fp16_to_fp32(a16), fp.fp16_to_fp32(b16)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=896)
    ap.add_argument("--mode", type=int, default=0)   # 0=add, 1=mul
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    K, mode = a.K, a.mode
    rng = np.random.default_rng(a.seed)
    a16 = rng.standard_normal(K).astype(np.float16)
    b16 = rng.standard_normal(K).astype(np.float16)
    y = np.array([elt_model(a16[k], b16[k], mode) for k in range(K)], np.float16)

    os.makedirs(OUT, exist_ok=True)

    def dump(name, arr):
        with open(os.path.join(OUT, name), "w") as f:
            f.write("\n".join("%04x" % u16(v) for v in arr) + "\n")

    dump("elt_a.hex", a16)
    dump("elt_b.hex", b16)
    dump("elt_y.hex", y)
    with open(os.path.join(OUT, "elt_params.vh"), "w") as f:
        f.write("`define ELT_K %d\n`define ELT_MODE 1'b%d\n" % (K, mode))
    print("eltwise vectors: K=%d mode=%s -> %s"
          % (K, "mul" if mode else "add", os.path.relpath(OUT)))


if __name__ == "__main__":
    main()
