#!/usr/bin/env python3
"""Stimulus + bit-exact golden for the rope SFU. cos/sin precomputed for a
position with theta=1e6 (Qwen2), cast to fp16; rotation mirrors the RTL."""
import argparse
import os
import numpy as np
import npu_fp as fp
from npu_fp import u16

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SCRIPT_DIR, "..", "test_vectors")


def cos_sin(p, HD, theta=1e6):
    inv_freq = 1.0 / (theta ** (np.arange(0, HD, 2) / HD))   # length HD/2
    freqs = p * inv_freq
    return np.cos(freqs).astype(np.float16), np.sin(freqs).astype(np.float16)


def rope_model(q16, cos16, sin16, HD):
    half = HD // 2
    y = np.zeros(HD, np.float16)
    for idx in range(HD):
        i = idx if idx < half else idx - half
        partner = idx + half if idx < half else idx - half
        main = fp.fp16_mul(q16[idx], cos16[i])
        cross = fp.fp16_mul(q16[partner], sin16[i])
        val = fp.fp32_add(main, fp.negate_f32(cross)) if idx < half \
            else fp.fp32_add(main, cross)
        y[idx] = fp.fp32_to_fp16(val)
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--HD", type=int, default=64)
    ap.add_argument("--pos", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    HD = a.HD
    rng = np.random.default_rng(a.seed)
    q16 = rng.standard_normal(HD).astype(np.float16)
    cos16, sin16 = cos_sin(a.pos, HD)
    y = rope_model(q16, cos16, sin16, HD)

    os.makedirs(OUT, exist_ok=True)

    def dump(name, it):
        with open(os.path.join(OUT, name), "w") as f:
            for s in it:
                f.write(s + "\n")

    dump("rope_q.hex", ("%04x" % u16(q16[k]) for k in range(HD)))
    dump("rope_cos.hex", ("%04x" % u16(cos16[k]) for k in range(HD // 2)))
    dump("rope_sin.hex", ("%04x" % u16(sin16[k]) for k in range(HD // 2)))
    dump("rope_y.hex", ("%04x" % u16(y[k]) for k in range(HD)))
    with open(os.path.join(OUT, "rope_params.vh"), "w") as f:
        f.write("`define ROPE_HD %d\n" % HD)
    print("rope vectors: HD=%d pos=%d -> %s" % (HD, a.pos, os.path.relpath(OUT)))


if __name__ == "__main__":
    main()
