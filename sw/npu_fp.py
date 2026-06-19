"""Canonical bit-accurate software models of the NPU's FP primitives.

These mirror the RTL in rtl/common/ exactly -- crucially including FTZ at the
FP16 boundary (denormal fp16 operands/results flush to signed zero). All op-level
golden generators (matmul, rmsnorm, rope, attention, ...) must build their
references from THESE functions so the RTL is verified bit-exact against a model
that shares the hardware's rounding/flushing semantics.
"""
import numpy as np


def u16(x):
    return int(np.frombuffer(np.float16(x).tobytes(), dtype=np.uint16)[0])


def u32(x):
    return int(np.frombuffer(np.float32(x).tobytes(), dtype=np.uint32)[0])


def f16_from_bits(u):
    return np.frombuffer(np.uint16(u & 0xFFFF).tobytes(), dtype=np.float16)[0]


def f32_from_bits(u):
    return np.frombuffer(np.uint32(u & 0xFFFFFFFF).tobytes(), dtype=np.float32)[0]


def negate_f32(x):
    return f32_from_bits(u32(x) ^ 0x80000000)


def _f16_ftz_f32(x):
    """fp16 value -> fp32, flushing fp16 denormals (exp field 0) to signed zero
    (mirrors int8/fp16 widening and the fp16_mul input handling)."""
    b = u16(x)
    if ((b >> 10) & 0x1F) == 0:
        return np.float32(-0.0) if (b >> 15) & 1 else np.float32(0.0)
    return np.float32(np.float16(x))


def fp16_mul(a, b):
    """fp16 x fp16 -> EXACT fp32 product, FTZ denormal inputs (fp16_mul.v)."""
    return np.float32(_f16_ftz_f32(a) * _f16_ftz_f32(b))


def fp16_to_fp32(a):
    """exact widen, FTZ denormals (fp16_to_fp32.v)."""
    return _f16_ftz_f32(a)


def fp32_to_fp16(x):
    """RNE narrow, FTZ underflow, overflow->inf (fp32_to_fp16.v)."""
    v = np.float16(np.float32(x))
    b = u16(v)
    if ((b >> 10) & 0x1F) == 0 and (b & 0x3FF) != 0:        # fp16 denormal -> FTZ
        return np.float16(-0.0) if (b >> 15) & 1 else np.float16(0.0)
    return v


def fp32_add(a, b):
    """fp32 add, RNE (fp32_add.v). fp32 denormals don't arise in this workload."""
    return np.float32(np.float32(a) + np.float32(b))


def fp32_mul(a, b):
    return np.float32(np.float32(a) * np.float32(b))


def int8_to_fp16(q):
    """exact: |q| <= 127 is representable in fp16 (int8_to_fp16.v)."""
    return np.float16(int(q))


def ftz16(a):
    """Flush fp16 denormals (exp field 0) to signed zero, vectorized."""
    h = np.ascontiguousarray(np.asarray(a, dtype=np.float16))
    b = h.view(np.uint16).copy()
    den = ((b >> 10) & 0x1F) == 0
    b = np.where(den, b & np.uint16(0x8000), b).astype(np.uint16)
    return b.view(np.float16)


def to_fp16(x):
    """fp32(-ish) array -> fp16 with FTZ + overflow->inf (mirrors fp32_to_fp16)."""
    return ftz16(np.asarray(x, dtype=np.float32).astype(np.float16))


def f16_mul(a, b):
    """fp16 x fp16 -> fp16, bit-accurate replica of rtl/common/fp16_mul_f16.v
    (incl. its strict FTZ: results with biased exp <=0 flush to signed zero,
    even ones RNE would round up to the smallest normal). Vectorized."""
    a, b = np.broadcast_arrays(np.asarray(a, np.float16), np.asarray(b, np.float16))
    ua = np.ascontiguousarray(a).view(np.uint16).astype(np.uint32)
    ub = np.ascontiguousarray(b).view(np.uint16).astype(np.uint32)
    sa, ea, fa = (ua >> 15) & 1, (ua >> 10) & 0x1F, ua & 0x3FF
    sb, eb, fb = (ub >> 15) & 1, (ub >> 10) & 0x1F, ub & 0x3FF
    sy = sa ^ sb
    a_z, b_z = ea == 0, eb == 0
    a_inf, b_inf = (ea == 31) & (fa == 0), (eb == 31) & (fb == 0)
    a_nan, b_nan = (ea == 31) & (fa != 0), (eb == 31) & (fb != 0)
    P = ((1 << 10) | fa) * ((1 << 10) | fb)               # 22-bit product
    lead21 = (P >> 21) & 1
    sigr_pre = np.where(lead21 == 1, (P >> 11) & 0x7FF, (P >> 10) & 0x7FF)
    guard = np.where(lead21 == 1, (P >> 10) & 1, (P >> 9) & 1)
    rbit = np.where(lead21 == 1, (P >> 9) & 1, (P >> 8) & 1)
    sticky = np.where(lead21 == 1, (P & 0x1FF) != 0, (P & 0xFF) != 0).astype(np.uint32)
    round_up = guard & (rbit | sticky | (sigr_pre & 1))
    sigr = sigr_pre + round_up
    E0 = ea.astype(np.int64) + eb.astype(np.int64) + np.where(lead21 == 1, -14, -15)
    ovf = (sigr >> 11) & 1
    E = np.where(ovf == 1, E0 + 1, E0)
    frac = np.where(ovf == 1, (sigr >> 1) & 0x3FF, sigr & 0x3FF).astype(np.uint32)
    normal = (sy << 15) | ((E.astype(np.uint32) & 0x1F) << 10) | frac
    out = np.select(
        [a_nan | b_nan | (a_inf & b_z) | (b_inf & a_z), a_inf | b_inf,
         a_z | b_z, E >= 31, E <= 0],
        [(sy << 15) | (0x1F << 10) | 0x200, (sy << 15) | (0x1F << 10),
         (sy << 15), (sy << 15) | (0x1F << 10), (sy << 15)],
        default=normal)
    return out.astype(np.uint16).view(np.float16)


def f16_add(a, b):
    """fp16 + fp16 -> fp16 (RNE, FTZ) -- matches fp16_add.v (verified incl. denormals)."""
    return to_fp16(ftz16(a).astype(np.float32) + ftz16(b).astype(np.float32))


def dequant_f16(q, scale_fp32):
    """per-output-channel INT8->FP16 dequant: wf16[n,k] = f16_mul(fp16(q[n,k]), fp16(scale[n])).
    Chunked over output channels to bound peak memory for large matrices (lm_head)."""
    s16 = to_fp16(scale_fp32)
    N, K = q.shape
    out = np.empty((N, K), np.float16)
    for i in range(0, N, 8192):
        out[i:i+8192] = f16_mul(q[i:i+8192].astype(np.float16), s16[i:i+8192, None])
    return out


def matmul_f16(X16, Wf16, bias16=None):
    """FP16 systolic matmul: Y[M,N] = sum_k X[m,k]*W[n,k], sequential FP16 accumulate
    (k=0..K-1, matching the PE), products via the bit-accurate f16_mul."""
    X = ftz16(X16)
    W = ftz16(Wf16)
    M, K = X.shape
    N = W.shape[0]
    acc = np.zeros((M, N), np.float16)
    for k in range(K):
        acc = f16_add(acc, f16_mul(X[:, k:k+1], W[:, k][None, :]))
    if bias16 is not None:
        acc = f16_add(acc, np.broadcast_to(bias16.astype(np.float16), acc.shape))
    return acc


def matmul_seq(X16, q, s, b):
    """W8A16 matmul, accumulating k=0..K-1 in fp32 -- bit-exact to matmul_engine.v
    (vectorized over M,N but same summation order). X16:[M,K] fp16, q:[N,K] int8."""
    Xf = ftz16(X16).astype(np.float32)
    qf = q.astype(np.float32)
    M, K = Xf.shape
    N = qf.shape[0]
    acc = np.zeros((M, N), np.float32)
    for k in range(K):
        acc = (acc + np.outer(Xf[:, k], qf[:, k])).astype(np.float32)
    out = (s[None, :] * acc).astype(np.float32)
    if b is not None:
        out = (out + b[None, :]).astype(np.float32)
    return to_fp16(out)


def rsqrt(xf):
    """fast-inverse-sqrt seed + 3 Newton steps (rsqrt_fp32.v)."""
    y = f32_from_bits((0x5f3759df - (u32(xf) >> 1)) & 0xFFFFFFFF)
    half, three = np.float32(0.5), np.float32(1.5)
    half_x = np.float32(half * np.float32(xf))
    for _ in range(3):
        y2 = np.float32(y * y)
        t = np.float32(half_x * y2)
        s = np.float32(three - t)
        y = np.float32(y * s)
    return np.float32(y)
