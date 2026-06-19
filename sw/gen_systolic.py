#!/usr/bin/env python3
"""Stimulus + bit-exact golden for the FP16 systolic array (one R×C tile).
Golden = fp16 sequential-accumulate matmul (same order as the PEs)."""
import argparse
import os
import numpy as np
import npu_fp as fp
from npu_fp import u16

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SCRIPT_DIR, "..", "test_vectors")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--R", type=int, default=4)
    ap.add_argument("--C", type=int, default=4)
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    R, C, K = a.R, a.C, a.K
    rng = np.random.default_rng(a.seed)
    X16 = rng.standard_normal((R, K)).astype(np.float16)
    Wf16 = (0.1 * rng.standard_normal((C, K))).astype(np.float16)   # dequantized magnitude
    acc = fp.matmul_f16(X16, Wf16)                                  # [R,C] fp16

    os.makedirs(OUT, exist_ok=True)

    def dump(name, it):
        with open(os.path.join(OUT, name), "w") as f:
            f.write("\n".join(it) + "\n")

    dump("syst_x.hex", ("%04x" % u16(X16[i, k]) for i in range(R) for k in range(K)))
    dump("syst_w.hex", ("%04x" % u16(Wf16[j, k]) for j in range(C) for k in range(K)))
    dump("syst_acc.hex", ("%04x" % u16(acc[i, j]) for i in range(R) for j in range(C)))
    with open(os.path.join(OUT, "syst_params.vh"), "w") as f:
        f.write("`define SYST_R %d\n`define SYST_C %d\n`define SYST_K %d\n" % (R, C, K))
    print("systolic vectors: R=%d C=%d K=%d -> %s" % (R, C, K, os.path.relpath(OUT)))


if __name__ == "__main__":
    main()
