"""
Minimal end-to-end golden model for RTL verification.
K=16, N=1, W4A4 configuration.
Computes exact FP16 hex values for each pipeline stage.
"""
import numpy as np
import struct

def fp16_to_hex(val):
    """Convert a float to FP16 hex string."""
    return format(np.float16(val).view(np.uint16), '04x')

def hex_to_fp16(h):
    """Convert hex int to float16."""
    return np.uint16(h).view(np.float16)

def fp16_mul_exact(a, b):
    """FP16 multiply matching hardware."""
    return np.float16(np.float16(a) * np.float16(b))

def fp16_add_exact(a, b):
    """FP16 add matching hardware."""
    return np.float16(np.float16(a) + np.float16(b))

def main():
    # ============ Configuration ============
    K = 16
    A_IDX_W = 4
    W_IDX_W = 4
    CP_ENTRIES = 256  # 2^(4+4)

    # ============ Simple codebooks ============
    # Use small integer-ish values so we can trace by hand
    # Activation centroids: -2, -1.5, -1, -0.5, 0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4
    act_codebook = np.array([-2, -1.5, -1, -0.5, 0, 0.25, 0.5, 0.75,
                              1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4], dtype=np.float16)
    # Weight centroids: -1, -0.75, -0.5, -0.25, 0, 0.125, 0.25, 0.375,
    #                    0.5, 0.625, 0.75, 0.875, 1, 1.25, 1.5, 2
    wt_codebook = np.array([-1, -0.75, -0.5, -0.25, 0, 0.125, 0.25, 0.375,
                             0.5, 0.625, 0.75, 0.875, 1, 1.25, 1.5, 2], dtype=np.float16)

    # ============ Build CP LUT ============
    cp_lut = np.zeros(CP_ENTRIES, dtype=np.float16)
    for a in range(16):
        for w in range(16):
            cp_lut[(a << 4) | w] = fp16_mul_exact(act_codebook[a], wt_codebook[w])

    # ============ Test data ============
    # Activation indices (pre-quantized for this test)
    a_idx = np.array([8, 2, 13, 1, 9, 0, 5, 12, 3, 7, 14, 6, 10, 4, 11, 15], dtype=np.uint8)
    # Weight indices for output channel 0
    w_idx = np.array([12, 5, 8, 3, 15, 7, 2, 10, 1, 14, 6, 9, 11, 0, 4, 13], dtype=np.uint8)

    # ============ Stage 1: Concat ============
    concat_idx = ((a_idx.astype(np.int32) << W_IDX_W) | w_idx.astype(np.int32)).astype(np.uint8)

    print("=" * 60)
    print("STAGE 1: Concat Indices")
    print("=" * 60)
    print(f"a_idx = {list(a_idx)}")
    print(f"w_idx = {list(w_idx)}")
    print(f"concat_idx = {list(concat_idx)}")
    print(f"concat_hex = [{', '.join(f'0x{c:02x}' for c in concat_idx)}]")

    # ============ Stage 2: Index Counter (histogram) ============
    hist = np.bincount(concat_idx, minlength=CP_ENTRIES).astype(np.uint16)

    nonzero = [(j, int(hist[j])) for j in range(CP_ENTRIES) if hist[j] > 0]
    print(f"\nSTAGE 2: Histogram (non-zero entries)")
    print(f"{'Entry':>5} {'Count':>5} {'CP_LUT hex':>10} {'CP_LUT val':>10}")
    for j, cnt in nonzero:
        print(f"  {j:3d}   {cnt:3d}     0x{fp16_to_hex(cp_lut[j])}    {float(cp_lut[j]):8.4f}")

    # ============ Stage 3: Weighted-sum reduction ============
    # Process in 8 passes of 32 entries
    print(f"\nSTAGE 3: MAC Tree Reduction (8 passes of 32)")
    accumulator = np.float16(0.0)
    for p in range(8):
        base = p * 32
        pass_sum = np.float16(0.0)
        for lane in range(32):
            j = base + lane
            cnt_fp16 = np.float16(float(hist[j]))
            product = fp16_mul_exact(cnt_fp16, cp_lut[j])
            pass_sum = fp16_add_exact(pass_sum, product)
        accumulator = fp16_add_exact(accumulator, pass_sum)
        if float(pass_sum) != 0.0:
            print(f"  Pass {p}: tree_sum = {float(pass_sum):8.4f} (0x{fp16_to_hex(pass_sum)}), accum = {float(accumulator):8.4f} (0x{fp16_to_hex(accumulator)})")

    print(f"\n{'=' * 60}")
    print(f"FINAL Y*[0] = {float(accumulator):.4f} (0x{fp16_to_hex(accumulator)})")
    print(f"{'=' * 60}")

    # ============ Cross-check with direct FP16 dot product ============
    y_direct = np.float16(0.0)
    for k in range(K):
        val = fp16_mul_exact(act_codebook[a_idx[k]], wt_codebook[w_idx[k]])
        y_direct = fp16_add_exact(y_direct, val)
    print(f"\nDirect dot product check: {float(y_direct):.4f} (0x{fp16_to_hex(y_direct)})")
    print(f"Match: {fp16_to_hex(accumulator) == fp16_to_hex(y_direct)}")
    if fp16_to_hex(accumulator) != fp16_to_hex(y_direct):
        print(f"  (Difference due to FP16 reduction order - both are valid)")

    # ============ Print data for Verilog testbench ============
    print(f"\n{'=' * 60}")
    print("DATA FOR VERILOG TESTBENCH")
    print(f"{'=' * 60}")

    print("\n// Activation codebook (16 x FP16)")
    for i in range(16):
        print(f"//   [{i:2d}] = 0x{fp16_to_hex(act_codebook[i])}  // {float(act_codebook[i])}")

    print("\n// Weight codebook (16 x FP16)")
    for i in range(16):
        print(f"//   [{i:2d}] = 0x{fp16_to_hex(wt_codebook[i])}  // {float(wt_codebook[i])}")

    print(f"\n// CP LUT (256 x FP16) - non-zero histogram entries only")
    for j, cnt in nonzero:
        a_i = j >> 4
        w_i = j & 0xf
        print(f"//   [{j:3d}] (a={a_i:2d},w={w_i:2d}) = 0x{fp16_to_hex(cp_lut[j])} = {float(cp_lut[j]):8.4f}")

    print(f"\n// a_idx[0:15] packed (4-bit each)")
    print(f"//   = 0x", end="")
    for i in range(15, -1, -1):
        print(f"{a_idx[i]:x}", end="")
    print()

    print(f"\n// w_idx[0:15] packed (4-bit each)")
    print(f"//   = 0x", end="")
    for i in range(15, -1, -1):
        print(f"{w_idx[i]:x}", end="")
    print()

    print(f"\n// Golden output: Y* = 0x{fp16_to_hex(accumulator)} = {float(accumulator):.4f}")

    # Write mem files
    import os
    outdir = os.path.join(os.path.dirname(__file__), '..', 'mem')
    os.makedirs(outdir, exist_ok=True)

    with open(os.path.join(outdir, 'e2e_cp_lut.mem'), 'w') as f:
        for j in range(CP_ENTRIES):
            f.write(f"{np.float16(cp_lut[j]).view(np.uint16):04x}\n")

    with open(os.path.join(outdir, 'e2e_golden.mem'), 'w') as f:
        f.write(f"{np.float16(accumulator).view(np.uint16):04x}\n")

    return accumulator

if __name__ == '__main__':
    main()
