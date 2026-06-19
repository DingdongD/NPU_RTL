#!/usr/bin/env python3
"""Generate vectors for rtl/sfu/softmax.v."""
import argparse
import os
import numpy as np
import npu_fp as fp
from npu_fp import u16, f16_from_bits

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SCRIPT_DIR, "..", "test_vectors")


def build_exp_lut():
    bits = np.arange(65536, dtype=np.uint16)
    x = bits.view(np.float16)
    with np.errstate(over="ignore", invalid="ignore"):
        y = np.exp(x.astype(np.float64))
    return y.astype(np.float16).view(np.uint16)


def softmax_model(x16, exp_lut, lanes=1):
    maxv = np.float32(-np.inf)
    for x in x16:
        xf = fp.fp16_to_fp32(x)
        if xf > maxv:
            maxv = xf

    if lanes <= 1:
        denom = np.float32(0.0)
        for x in x16:
            dsub = fp.fp32_add(fp.fp16_to_fp32(x), fp.negate_f32(maxv))
            d16 = fp.fp32_to_fp16(dsub)
            ew = fp.fp16_to_fp32(f16_from_bits(int(exp_lut[u16(d16)])))
            denom = fp.fp32_add(denom, ew)
    else:
        partial = [np.float32(0.0) for _ in range(lanes)]
        for k, x in enumerate(x16):
            dsub = fp.fp32_add(fp.fp16_to_fp32(x), fp.negate_f32(maxv))
            d16 = fp.fp32_to_fp16(dsub)
            ew = fp.fp16_to_fp32(f16_from_bits(int(exp_lut[u16(d16)])))
            lane = k % lanes
            partial[lane] = fp.fp32_add(partial[lane], ew)
        denom = np.float32(0.0)
        for lane in range(lanes):
            denom = fp.fp32_add(denom, partial[lane])

    recip = fp.fp32_mul(fp.rsqrt(denom), fp.rsqrt(denom))
    out = []
    for x in x16:
        dsub = fp.fp32_add(fp.fp16_to_fp32(x), fp.negate_f32(maxv))
        d16 = fp.fp32_to_fp16(dsub)
        ew = fp.fp16_to_fp32(f16_from_bits(int(exp_lut[u16(d16)])))
        out.append(fp.fp32_to_fp16(fp.fp32_mul(ew, recip)))
    return np.asarray(out, dtype=np.float16)


def fp32_recip_nr(xf):
    xb = int(np.frombuffer(np.float32(xf).tobytes(), dtype=np.uint32)[0])
    exp = (xb >> 23) & 0xFF
    frac = xb & 0x7FFFFF
    if (xb & 0x7FFFFFFF) == 0:
        return np.frombuffer(np.uint32(0x7F800000).tobytes(), dtype=np.float32)[0]
    if exp == 0xFF:
        return np.float32(0.0) if frac == 0 and ((xb >> 31) == 0) else \
               np.frombuffer(np.uint32(0x7FC00000).tobytes(), dtype=np.float32)[0]
    if (xb >> 31) != 0:
        return np.frombuffer(np.uint32(0x7FC00000).tobytes(), dtype=np.float32)[0]

    d_norm = np.frombuffer(np.uint32((126 << 23) | frac).tobytes(), dtype=np.float32)[0]
    scale = np.frombuffer(np.uint32(((253 - exp) & 0xFF) << 23).tobytes(), dtype=np.float32)[0]
    c1 = np.frombuffer(np.uint32(0x4034B4B5).tobytes(), dtype=np.float32)[0]
    c2n = np.frombuffer(np.uint32(0xBFF0F0F1).tobytes(), dtype=np.float32)[0]
    two = np.frombuffer(np.uint32(0x40000000).tobytes(), dtype=np.float32)[0]
    y = np.float32(c1 + np.float32(c2n * d_norm))
    for _ in range(4):
        dx = np.float32(d_norm * y)
        y = np.float32(y * np.float32(two + fp.negate_f32(dx)))
    return np.float32(y * scale)


def softmax_pool_model(x16, v16, exp_lut, lanes=8):
    maxv = np.float32(-np.inf)
    for x in x16:
        xf = fp.fp16_to_fp32(x)
        if xf > maxv:
            maxv = xf

    den_part = [np.float32(0.0) for _ in range(lanes)]
    num_part = [np.float32(0.0) for _ in range(lanes)]
    for k, (x, v) in enumerate(zip(x16, v16)):
        dsub = fp.fp32_add(fp.fp16_to_fp32(x), fp.negate_f32(maxv))
        d16 = fp.fp32_to_fp16(dsub)
        ew = fp.fp16_to_fp32(f16_from_bits(int(exp_lut[u16(d16)])))
        vf = fp.fp16_to_fp32(v)
        lane = k % lanes
        den_part[lane] = fp.fp32_add(den_part[lane], ew)
        num_part[lane] = fp.fp32_add(num_part[lane], fp.fp32_mul(ew, vf))

    denom = np.float32(0.0)
    numer = np.float32(0.0)
    for lane in range(lanes):
        denom = fp.fp32_add(denom, den_part[lane])
        numer = fp.fp32_add(numer, num_part[lane])

    recip = fp32_recip_nr(denom)
    return fp.fp32_to_fp16(fp.fp32_mul(numer, recip))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lanes", type=int, default=1,
                    help="partial-accumulator lanes for alternate denominator reduction order")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    x16 = rng.normal(0.0, 2.0, a.K).astype(np.float16)
    v16 = rng.normal(0.0, 1.5, a.K).astype(np.float16)
    if a.K >= 8:
        x16[0] = np.float16(0.0)
        x16[1] = np.float16(-10.0)
        x16[2] = np.float16(8.0)
        x16[3] = np.float16(8.0)
        v16[0] = np.float16(1.0)
        v16[1] = np.float16(-2.0)
        v16[2] = np.float16(0.5)
        v16[3] = np.float16(-0.25)
    exp_lut = build_exp_lut()
    y16 = softmax_model(x16, exp_lut, a.lanes)
    pool16 = softmax_pool_model(x16, v16, exp_lut, max(1, a.lanes))

    os.makedirs(OUT, exist_ok=True)

    def dump(name, it):
        with open(os.path.join(OUT, name), "w") as f:
            f.write("\n".join(it) + "\n")

    dump("softmax_x.hex", ("%04x" % u16(v) for v in x16))
    dump("softmax_v.hex", ("%04x" % u16(v) for v in v16))
    dump("softmax_y.hex", ("%04x" % u16(v) for v in y16))
    dump("softmax_pool_y.hex", ("%04x" % u16(pool16),))
    dump("exp_lut.hex", ("%04x" % int(v) for v in exp_lut))
    with open(os.path.join(OUT, "softmax_params.vh"), "w") as f:
        f.write("`define SOFTMAX_K %d\n" % a.K)
    print("softmax vectors: K=%d -> %s" % (a.K, os.path.relpath(OUT)))


if __name__ == "__main__":
    main()
