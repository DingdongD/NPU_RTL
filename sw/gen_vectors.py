#!/usr/bin/env python3
"""Generate self-checking test vectors for RTL primitives.

Usage:  python sw/gen_vectors.py <module>
Writes test_vectors/<module>.hex (paths resolved relative to this file, so the
working directory does not matter).
"""
import os
import sys
import numpy as np
import npu_fp

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(SCRIPT_DIR, "..", "test_vectors")


def u16(x):  # np.float16 / python float -> 16-bit pattern (int)
    return int(np.frombuffer(np.float16(x).tobytes(), dtype=np.uint16)[0])


def u32(x):  # np.float32 / python float -> 32-bit pattern (int)
    return int(np.frombuffer(np.float32(x).tobytes(), dtype=np.uint32)[0])


def f16_from_bits(u):
    return np.frombuffer(np.uint16(u & 0xFFFF).tobytes(), dtype=np.float16)[0]


def ftz_to_f32(bits):
    """Decode fp16 bits to fp32 with FTZ (denormal/zero exp field -> signed 0)."""
    exp = (bits >> 10) & 0x1F
    sign = -1.0 if (bits >> 15) & 1 else 1.0
    if exp == 0:
        return np.float32(np.copysign(np.float32(0.0), sign))
    return np.float32(f16_from_bits(bits))


def gen_fp16_mul(n=8000, seed=0):
    rng = np.random.default_rng(seed)
    cases = []
    # directed cases
    for av, bv in [(1.0, 1.0), (2.0, 3.0), (-2.0, 3.0), (0.5, 0.5), (1.5, 1.5),
                   (0.0, 5.0), (-0.0, 5.0), (65504.0, 1.0), (-1.0, -1.0),
                   (0.1, 10.0), (1024.0, 0.03125), (3.14159, 2.71828)]:
        cases.append((u16(av), u16(bv)))

    # random NORMAL fp16 operands (exp field in [1,30]) -> exact fp32 product
    def rand_normal():
        while True:
            u = int(rng.integers(0, 1 << 16))
            if 1 <= ((u >> 10) & 0x1F) <= 30:
                return u
    for _ in range(n):
        cases.append((rand_normal(), rand_normal()))

    lines = []
    for ab, bb in cases:
        af = ftz_to_f32(ab)
        bf = ftz_to_f32(bb)
        prod = np.float32(af) * np.float32(bf)   # exact for normal fp16 operands
        lines.append("%04x %04x %08x" % (ab & 0xFFFF, bb & 0xFFFF, u32(prod)))
    return lines


def f32_from_bits(u):
    return np.frombuffer(np.uint32(u & 0xFFFFFFFF).tobytes(), dtype=np.float32)[0]


def rand_fp32_band(rng):
    """Random fp32 with exp field in [96,152] -> values ~2^-31..2^25, so sums
    stay in the normal range (no denormal/inf) and FTZ never triggers."""
    sign = int(rng.integers(0, 2))
    exp = int(rng.integers(96, 153))
    frac = int(rng.integers(0, 1 << 23))
    return (sign << 31) | (exp << 23) | frac


def gen_fp32_add(n=20000, seed=1):
    rng = np.random.default_rng(seed)
    cases = []
    for av, bv in [(1.0, 1.0), (1.0, -1.0), (1.0, 2.0 ** -20), (1e7, 1.0),
                   (3.5, -3.5), (1.0000001, -1.0), (123456.0, 0.0078125),
                   (-2.0, -3.0), (1.5, 0.25), (100.0, -99.9)]:
        cases.append((u32(av), u32(bv)))
    # random normal-band pairs
    for _ in range(n):
        cases.append((rand_fp32_band(rng), rand_fp32_band(rng)))
    # near-cancellation: b ~ -a with low mantissa bits perturbed (stress normalize)
    for _ in range(n // 4):
        ab = rand_fp32_band(rng)
        pert = int(rng.integers(0, 65)) - 32
        fb = ((ab & 0x7FFFFF) + pert) & 0x7FFFFF
        bb = ((ab ^ (1 << 31)) & 0xFF800000) | fb
        cases.append((ab, bb))

    lines = []
    for ab, bb in cases:
        s = np.float32(f32_from_bits(ab)) + np.float32(f32_from_bits(bb))
        lines.append("%08x %08x %08x" % (ab & 0xFFFFFFFF, bb & 0xFFFFFFFF, u32(s)))
    return lines


def is_norm16(u):
    e = (u >> 10) & 0x1F
    return 1 <= e <= 30


def _rand_f16_band(rng, lo, hi):
    while True:
        u = int(rng.integers(0, 1 << 16))
        if lo <= ((u >> 10) & 0x1F) <= hi:
            return u


def gen_fp16_add(n=40000, seed=10):
    rng = np.random.default_rng(seed)
    ab, bb = [], []
    for av, bv in [(1.0, 1.0), (1.0, -1.0), (1.5, 0.25), (2.0, 3.0), (-2.0, -3.0),
                   (10.0, -9.5), (0.5, 0.5), (100.0, 0.1), (-7.0, 7.5)]:
        ab.append(u16(av)); bb.append(u16(bv))
    for _ in range(n):
        ab.append(_rand_f16_band(rng, 1, 30)); bb.append(_rand_f16_band(rng, 1, 30))
    for _ in range(n // 4):                                   # near-cancellation
        x = _rand_f16_band(rng, 1, 30)
        fb = (((x & 0x3FF) + int(rng.integers(0, 9)) - 4) & 0x3FF)
        ab.append(x); bb.append(((x ^ 0x8000) & 0xFC00) | fb)
    a = np.array([f16_from_bits(v) for v in ab], np.float16)
    b = np.array([f16_from_bits(v) for v in bb], np.float16)
    y = (a + b).astype(np.float16)
    lines = []
    for i in range(len(ab)):
        yb = u16(y[i])
        if is_norm16(ab[i]) and is_norm16(bb[i]) and is_norm16(yb):
            lines.append("%04x %04x %04x" % (ab[i], bb[i], yb))
    return lines


def gen_fp16_mul_f16(n=40000, seed=11):
    # golden = bit-accurate npu_fp.f16_mul (incl. FTZ); cover full normal range
    # AND small exponents [0,12] so the denormal/FTZ boundary is regression-tested.
    rng = np.random.default_rng(seed)
    ab, bb = [], []
    for av, bv in [(1.0, 1.0), (2.0, 3.0), (-2.0, 3.0), (1.5, 1.5), (0.5, 0.5),
                   (10.0, 10.0), (0.1, 0.1), (3.14159, 2.71828)]:
        ab.append(u16(av)); bb.append(u16(bv))
    for _ in range(n):
        ab.append(_rand_f16_band(rng, 1, 30)); bb.append(_rand_f16_band(rng, 1, 30))
    for _ in range(n // 2):                                # FTZ/denormal boundary
        ab.append(_rand_f16_band(rng, 0, 12)); bb.append(_rand_f16_band(rng, 0, 12))
    a = np.array([f16_from_bits(v) for v in ab], np.float16)
    b = np.array([f16_from_bits(v) for v in bb], np.float16)
    y = npu_fp.f16_mul(a, b)
    return ["%04x %04x %04x" % (ab[i], bb[i], u16(y[i])) for i in range(len(ab))]


def gen_int8_to_fp16():
    # exhaustive over all 256 int8 values
    lines = []
    for x in range(-128, 128):
        lines.append("%02x %04x" % (x & 0xFF, u16(np.float16(x))))
    return lines


def gen_fp16_to_fp32(n=6000, seed=2):
    rng = np.random.default_rng(seed)
    lines = []
    for _ in range(n):
        while True:
            u = int(rng.integers(0, 1 << 16))
            if 1 <= ((u >> 10) & 0x1F) <= 30:          # normal fp16 only
                break
        lines.append("%04x %08x" % (u & 0xFFFF, u32(np.float32(f16_from_bits(u)))))
    return lines


def gen_fp32_to_fp16(n=20000, seed=3):
    rng = np.random.default_rng(seed)
    lines = []
    for _ in range(n):
        sign = int(rng.integers(0, 2))
        e = int(rng.integers(113, 142))   # -> fp16 normal range, no overflow/denorm
        f = int(rng.integers(0, 1 << 23))
        bits = (sign << 31) | (e << 23) | f
        lines.append("%08x %04x" % (bits & 0xFFFFFFFF, u16(np.float16(f32_from_bits(bits)))))
    return lines


def gen_fp32_mul(n=20000, seed=4):
    rng = np.random.default_rng(seed)
    cases = []
    for av, bv in [(1.0, 1.0), (2.0, 3.0), (-2.0, 3.0), (0.5, 0.5), (1.5, 1.5),
                   (0.0, 5.0), (-0.0, 5.0), (1.0 / 127, 100.0), (3.14159, 2.71828),
                   (1234.5, 0.001), (-7.0, -8.0)]:
        cases.append((u32(av), u32(bv)))
    for _ in range(n):
        cases.append((rand_fp32_band(rng), rand_fp32_band(rng)))
    lines = []
    for ab, bb in cases:
        p = np.float32(f32_from_bits(ab)) * np.float32(f32_from_bits(bb))
        lines.append("%08x %08x %08x" % (ab & 0xFFFFFFFF, bb & 0xFFFFFFFF, u32(p)))
    return lines


def recip_model(xf):
    xb = u32(xf)
    sign = (xb >> 31) & 1
    exp = (xb >> 23) & 0xFF
    frac = xb & 0x7FFFFF
    if (xb & 0x7FFFFFFF) == 0:
        return f32_from_bits(0x7F800000)
    if exp == 0xFF and frac == 0:
        return np.float32(0.0) if sign == 0 else f32_from_bits(0x7FC00000)
    if exp == 0xFF and frac != 0:
        return f32_from_bits(0x7FC00000)
    if sign:
        return f32_from_bits(0x7FC00000)

    d_norm = f32_from_bits((126 << 23) | frac)
    scale = f32_from_bits(((253 - exp) & 0xFF) << 23)
    y = np.float32(f32_from_bits(0x4034B4B5) + np.float32(f32_from_bits(0xBFF0F0F1) * d_norm))
    for _ in range(4):
        dx = np.float32(d_norm * y)
        term = np.float32(f32_from_bits(0x40000000) + npu_fp.negate_f32(dx))
        y = np.float32(y * term)
    return np.float32(y * scale)


def gen_fp32_recip(n=20000, seed=13):
    rng = np.random.default_rng(seed)
    xs = [np.float32(v) for v in [0.0, np.inf, 0.25, 0.5, 1.0, 2.0, 3.0,
                                  10.0, 1024.0, 1e-3, 1e5]]
    for _ in range(n):
        exp = int(rng.integers(80, 170))
        frac = int(rng.integers(0, 1 << 23))
        xs.append(f32_from_bits((exp << 23) | frac))
    lines, max_rel = [], 0.0
    for xf in xs:
        ym = recip_model(xf)
        if np.isfinite(xf) and xf > 0:
            true = np.float32(1.0 / xf)
            if true != 0:
                max_rel = max(max_rel, abs(float(ym - true) / float(true)))
        lines.append("%08x %08x" % (u32(xf), u32(ym)))
    print("  recip accuracy: max rel err vs true 1/x = %.3e" % max_rel)
    return lines


def rsqrt_model(xf):
    """Bit-exact software model of rtl/common/rsqrt_fp32.v (magic seed + 3 NR)."""
    xb = u32(xf)
    y = f32_from_bits((0x5f3759df - (xb >> 1)) & 0xFFFFFFFF)
    half, three = np.float32(0.5), np.float32(1.5)
    half_x = np.float32(half * np.float32(xf))
    for _ in range(3):
        y2 = np.float32(y * y)
        t = np.float32(half_x * y2)
        s = np.float32(three - t)          # == fp32_add(1.5, -t)
        y = np.float32(y * s)
    return np.float32(y)


def gen_rsqrt_fp32(n=20000, seed=5):
    rng = np.random.default_rng(seed)
    xs = [np.float32(10.0 ** rng.uniform(-3, 4)) for _ in range(n)]
    xs += [np.float32(v) for v in [1.0, 4.0, 0.25, 100.0, 896.0, 1e-3, 1e4, 0.0100009]]
    lines, max_rel = [], 0.0
    for xf in xs:
        ym = rsqrt_model(xf)
        true = 1.0 / np.sqrt(np.float64(xf))
        max_rel = max(max_rel, abs(float(ym) - true) / true)
        lines.append("%08x %08x" % (u32(xf), u32(ym)))
    print("  rsqrt accuracy: max rel err vs true 1/sqrt = %.3e" % max_rel)
    return lines


GENERATORS = {
    "fp16_mul": gen_fp16_mul,
    "fp16_add": gen_fp16_add,
    "fp16_mul_f16": gen_fp16_mul_f16,
    "fp32_add": gen_fp32_add,
    "fp32_mul": gen_fp32_mul,
    "fp32_recip": gen_fp32_recip,
    "rsqrt_fp32": gen_rsqrt_fp32,
    "int8_to_fp16": gen_int8_to_fp16,
    "fp16_to_fp32": gen_fp16_to_fp32,
    "fp32_to_fp16": gen_fp32_to_fp16,
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in GENERATORS:
        print("usage: gen_vectors.py [%s]" % "|".join(GENERATORS))
        sys.exit(1)
    name = sys.argv[1]
    os.makedirs(OUT_DIR, exist_ok=True)
    lines = GENERATORS[name]()
    path = os.path.join(OUT_DIR, name + ".hex")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote %d vectors -> %s" % (len(lines), os.path.relpath(path)))


if __name__ == "__main__":
    main()
