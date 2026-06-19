"""
Golden model for FP16 non-linear operators.
Tests: exp, reciprocal, SiLU, RoPE, softmax (basic vectors)
Generates .mem files for Verilog testbench comparison.
"""
import numpy as np
import os

def fp16_hex(val):
    return format(np.float16(val).view(np.uint16), '04x')

def hex_to_fp16(h):
    return np.uint16(h).view(np.float16)

def write_vec_mem(path, vec):
    with open(path, 'w') as f:
        for v in vec:
            f.write(fp16_hex(v) + '\n')

def main():
    outdir = os.path.join(os.path.dirname(__file__), '..', 'mem')
    os.makedirs(outdir, exist_ok=True)

    # ============ Test 1: exp ============
    print("=" * 60)
    print("Test 1: FP16 exp(x)")
    print("=" * 60)

    exp_inputs = np.array([0.0, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0, -3.0,
                           0.25, -4.0, 3.0, -5.0, 0.1, -0.1, 5.0, -8.0],
                          dtype=np.float16)
    exp_golden = np.array([np.float16(np.exp(float(x))) for x in exp_inputs],
                          dtype=np.float16)

    for i, (x, y) in enumerate(zip(exp_inputs, exp_golden)):
        print(f"  exp({float(x):7.3f}) = {float(y):10.4f}  (0x{fp16_hex(y)})")

    write_vec_mem(os.path.join(outdir, 'nl_exp_in.mem'), exp_inputs)
    write_vec_mem(os.path.join(outdir, 'nl_exp_out.mem'), exp_golden)

    # ============ Test 2: reciprocal ============
    print("\n" + "=" * 60)
    print("Test 2: FP16 1/x")
    print("=" * 60)

    recip_inputs = np.array([1.0, 2.0, 0.5, 4.0, 0.25, 3.0, 8.0, 0.125,
                             1.5, 10.0, 0.1, 5.0, 0.75, 6.0, 100.0, 0.01],
                            dtype=np.float16)
    recip_golden = np.array([np.float16(1.0 / float(x)) for x in recip_inputs],
                            dtype=np.float16)

    for i, (x, y) in enumerate(zip(recip_inputs, recip_golden)):
        print(f"  1/{float(x):8.4f} = {float(y):10.4f}  (0x{fp16_hex(y)})")

    write_vec_mem(os.path.join(outdir, 'nl_recip_in.mem'), recip_inputs)
    write_vec_mem(os.path.join(outdir, 'nl_recip_out.mem'), recip_golden)

    # ============ Test 3: SiLU ============
    print("\n" + "=" * 60)
    print("Test 3: FP16 SiLU(x) = x * sigmoid(x)")
    print("=" * 60)

    silu_inputs = np.array([0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 3.0],
                           dtype=np.float16)
    silu_golden = []
    for x in silu_inputs:
        xf = float(x)
        sig = 1.0 / (1.0 + np.exp(-xf))
        silu_golden.append(np.float16(xf * sig))
    silu_golden = np.array(silu_golden, dtype=np.float16)

    for i, (x, y) in enumerate(zip(silu_inputs, silu_golden)):
        print(f"  SiLU({float(x):6.2f}) = {float(y):8.4f}  (0x{fp16_hex(y)})")

    write_vec_mem(os.path.join(outdir, 'nl_silu_in.mem'), silu_inputs)
    write_vec_mem(os.path.join(outdir, 'nl_silu_out.mem'), silu_golden)

    # ============ Test 4: RoPE ============
    print("\n" + "=" * 60)
    print("Test 4: FP16 RoPE (4 pairs)")
    print("=" * 60)

    # 4 pairs of (even, odd) values
    x_rope = np.array([1.0, 0.5, -1.0, 2.0, 0.25, -0.5, 1.5, -1.0],
                       dtype=np.float16)
    # cos/sin for 4 pairs (precomputed for position=1, d=8, base=10000)
    # theta_i = 1.0 * 10000^(-2i/8) for i=0..3
    thetas = [1.0 * (10000.0 ** (-2*i/8.0)) for i in range(4)]
    cos_vals = np.array([np.float16(np.cos(t)) for t in thetas], dtype=np.float16)
    sin_vals = np.array([np.float16(np.sin(t)) for t in thetas], dtype=np.float16)

    y_rope = np.zeros(8, dtype=np.float16)
    for i in range(4):
        xe = x_rope[2*i]
        xo = x_rope[2*i+1]
        c = cos_vals[i]
        s = sin_vals[i]
        y_rope[2*i]   = np.float16(np.float16(xe * c) - np.float16(xo * s))
        y_rope[2*i+1] = np.float16(np.float16(xe * s) + np.float16(xo * c))

    print(f"  x     = {[float(v) for v in x_rope]}")
    print(f"  cos   = {[float(v) for v in cos_vals]}")
    print(f"  sin   = {[float(v) for v in sin_vals]}")
    print(f"  y     = {[float(v) for v in y_rope]}")
    print(f"  y hex = {[fp16_hex(v) for v in y_rope]}")

    write_vec_mem(os.path.join(outdir, 'nl_rope_x.mem'), x_rope)
    write_vec_mem(os.path.join(outdir, 'nl_rope_cos.mem'), cos_vals)
    write_vec_mem(os.path.join(outdir, 'nl_rope_sin.mem'), sin_vals)
    write_vec_mem(os.path.join(outdir, 'nl_rope_y.mem'), y_rope)

    # ============ Test 5: Softmax (8 elements) ============
    print("\n" + "=" * 60)
    print("Test 5: FP16 Softmax (8 elements)")
    print("=" * 60)

    sm_inputs = np.array([1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0],
                         dtype=np.float16)
    # Safe softmax
    sm_max = np.max(sm_inputs)
    sm_shifted = sm_inputs - sm_max
    sm_exp = np.array([np.float16(np.exp(float(x))) for x in sm_shifted],
                      dtype=np.float16)
    sm_sum = np.float16(0)
    for e in sm_exp:
        sm_sum = np.float16(sm_sum + e)
    sm_golden = np.array([np.float16(e / float(sm_sum)) for e in sm_exp],
                         dtype=np.float16)

    print(f"  input  = {[float(v) for v in sm_inputs]}")
    print(f"  max    = {float(sm_max)}")
    print(f"  exp    = {[float(v) for v in sm_exp]}")
    print(f"  sum    = {float(sm_sum)}")
    print(f"  output = {[float(v) for v in sm_golden]}")
    print(f"  out hex= {[fp16_hex(v) for v in sm_golden]}")

    write_vec_mem(os.path.join(outdir, 'nl_softmax_in.mem'), sm_inputs)
    write_vec_mem(os.path.join(outdir, 'nl_softmax_out.mem'), sm_golden)

    print(f"\nAll .mem files written to {os.path.abspath(outdir)}")

if __name__ == '__main__':
    main()
