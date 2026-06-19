"""
Golden model for FP16 systolic array GEMM verification.
Generates test cases for:
  1. Small Linear (4x4 @ 4x4) - single tile
  2. Tiled Linear (8x8 @ 8x8) - multi-tile with 4x4 array
  3. CNN conv2d via im2col -> GEMM
All values stored as FP16 hex .mem files.
"""
import numpy as np
import os

def fp16_hex(val):
    return format(np.float16(val).view(np.uint16), '04x')

def write_matrix_mem(path, mat):
    """Write 2D FP16 matrix to .mem file (row-major, one hex per line)."""
    flat = mat.flatten()
    with open(path, 'w') as f:
        for v in flat:
            f.write(fp16_hex(v) + '\n')

def fp16_matmul(A, B):
    """Element-wise FP16 matmul matching hardware accumulation order."""
    M, K = A.shape
    K2, N = B.shape
    assert K == K2
    C = np.zeros((M, N), dtype=np.float16)
    for m in range(M):
        for n in range(N):
            acc = np.float16(0.0)
            for k in range(K):
                prod = np.float16(np.float16(A[m, k]) * np.float16(B[k, n]))
                acc = np.float16(acc + prod)
            C[m, n] = acc
    return C

def im2col(inp, kH, kW, stride=1, pad=0):
    """Convert input [C,H,W] to im2col matrix [out_h*out_w, C*kH*kW]."""
    C, H, W = inp.shape
    if pad > 0:
        inp_pad = np.zeros((C, H+2*pad, W+2*pad), dtype=inp.dtype)
        inp_pad[:, pad:pad+H, pad:pad+W] = inp
        inp = inp_pad
        H, W = H+2*pad, W+2*pad

    out_h = (H - kH) // stride + 1
    out_w = (W - kW) // stride + 1

    cols = np.zeros((out_h * out_w, C * kH * kW), dtype=inp.dtype)
    idx = 0
    for oh in range(out_h):
        for ow in range(out_w):
            patch = inp[:, oh*stride:oh*stride+kH, ow*stride:ow*stride+kW]
            cols[idx] = patch.flatten()
            idx += 1
    return cols, out_h, out_w

def main():
    outdir = os.path.join(os.path.dirname(__file__), '..', 'mem')
    os.makedirs(outdir, exist_ok=True)

    np.random.seed(42)

    # ============ Test 1: Small Linear 4x4 @ 4x4 ============
    print("=" * 60)
    print("Test 1: Linear 4x4 @ 4x4 (single tile)")
    print("=" * 60)

    # Use small values to keep FP16 precise
    A1 = np.array([
        [1.0,  0.5,  -0.5,  2.0],
        [0.25, 1.5,   0.0, -1.0],
        [2.0, -1.0,   1.0,  0.5],
        [0.0,  0.5,  -1.5,  1.0],
    ], dtype=np.float16)

    B1 = np.array([
        [ 1.0,  0.0,  0.5, -0.5],
        [ 0.5,  1.0, -1.0,  0.25],
        [-0.5,  0.5,  1.0,  1.5],
        [ 0.0,  0.25, 0.5,  0.0],
    ], dtype=np.float16)

    C1 = fp16_matmul(A1, B1)

    print("A =")
    for r in range(4):
        print("  ", [float(A1[r,c]) for c in range(4)])
    print("B =")
    for r in range(4):
        print("  ", [float(B1[r,c]) for c in range(4)])
    print("C = A @ B =")
    for r in range(4):
        print("  ", [float(C1[r,c]) for c in range(4)])
    print("C hex:")
    for r in range(4):
        print("  ", [fp16_hex(C1[r,c]) for c in range(4)])

    write_matrix_mem(os.path.join(outdir, 'gemm_t1_a.mem'), A1)
    write_matrix_mem(os.path.join(outdir, 'gemm_t1_b.mem'), B1)
    write_matrix_mem(os.path.join(outdir, 'gemm_t1_c.mem'), C1)

    # ============ Test 2: Tiled Linear 8x8 @ 8x4 ============
    print("\n" + "=" * 60)
    print("Test 2: Linear 8x8 @ 8x4 (tiled, M=8 K=8 N=4)")
    print("=" * 60)

    A2 = np.zeros((8, 8), dtype=np.float16)
    B2 = np.zeros((8, 4), dtype=np.float16)
    # Fill with small deterministic values
    for i in range(8):
        for j in range(8):
            A2[i, j] = np.float16((i - j) * 0.25)
    for i in range(8):
        for j in range(4):
            B2[i, j] = np.float16((i + j + 1) * 0.125)

    C2 = fp16_matmul(A2, B2)

    print(f"A shape: {A2.shape}, B shape: {B2.shape}, C shape: {C2.shape}")
    print("C[0,:] =", [float(C2[0,c]) for c in range(4)])
    print("C[7,:] =", [float(C2[7,c]) for c in range(4)])
    print("C hex (first row):", [fp16_hex(C2[0,c]) for c in range(4)])

    write_matrix_mem(os.path.join(outdir, 'gemm_t2_a.mem'), A2)
    write_matrix_mem(os.path.join(outdir, 'gemm_t2_b.mem'), B2)
    write_matrix_mem(os.path.join(outdir, 'gemm_t2_c.mem'), C2)

    # Write dimensions
    with open(os.path.join(outdir, 'gemm_t2_dims.mem'), 'w') as f:
        f.write(f"{8:04x}\n{8:04x}\n{4:04x}\n")  # M, K, N

    # ============ Test 3: CNN Conv2d via im2col ============
    print("\n" + "=" * 60)
    print("Test 3: Conv2d (1ch, 4x4 input, 2x2 kernel, stride=1) via im2col")
    print("=" * 60)

    # Input: 1 channel, 4x4
    inp = np.array([[[1.0, 0.5, -0.5, 2.0],
                     [0.25, 1.5, 0.0, -1.0],
                     [2.0, -1.0, 1.0, 0.5],
                     [0.0, 0.5, -1.5, 1.0]]], dtype=np.float16)

    # Kernel: 1 output channel, 1 input channel, 2x2
    kernel = np.array([[[[0.5, -0.25],
                         [1.0, 0.0]]]], dtype=np.float16)  # [OC, IC, kH, kW]

    OC, IC, kH, kW = kernel.shape
    C_in, H, W = inp.shape

    # im2col: input -> [out_h*out_w, IC*kH*kW]
    col_mat, out_h, out_w = im2col(inp, kH, kW)
    # Reshape kernel -> [OC, IC*kH*kW] -> transpose to [IC*kH*kW, OC]
    ker_mat = kernel.reshape(OC, -1).T.astype(np.float16)

    print(f"Input shape: {inp.shape} -> im2col: {col_mat.shape}")
    print(f"Kernel shape: {kernel.shape} -> reshaped: {ker_mat.shape}")
    print(f"Output shape: ({out_h}, {out_w}) = {out_h*out_w} pixels x {OC} channels")

    # GEMM: C = col_mat @ ker_mat  -> [out_h*out_w, OC]
    C3 = fp16_matmul(col_mat, ker_mat)

    # Reshape to spatial output
    out_spatial = C3.reshape(out_h, out_w, OC)

    print(f"Conv output ({out_h}x{out_w}):")
    for oh in range(out_h):
        print("  ", [float(out_spatial[oh, ow, 0]) for ow in range(out_w)])
    print("Output hex:")
    for oh in range(out_h):
        print("  ", [fp16_hex(out_spatial[oh, ow, 0]) for ow in range(out_w)])

    # Cross-check with direct convolution
    print("\nDirect conv2d check:")
    for oh in range(out_h):
        for ow in range(out_w):
            acc = np.float16(0.0)
            for ic in range(IC):
                for kh in range(kH):
                    for kw_i in range(kW):
                        acc = np.float16(acc + np.float16(
                            np.float16(inp[ic, oh+kh, ow+kw_i]) *
                            np.float16(kernel[0, ic, kh, kw_i])))
            print(f"  [{oh},{ow}] = {float(acc):.4f} (0x{fp16_hex(acc)})", end="")
            if fp16_hex(acc) != fp16_hex(out_spatial[oh, ow, 0]):
                print(f" MISMATCH (im2col: 0x{fp16_hex(out_spatial[oh, ow, 0])})")
            else:
                print(" OK")

    # For GEMM TB: pad col_mat to 4-row multiple, ker_mat to match
    # col_mat is [9, 4], ker_mat is [4, 1]
    # Pad to [12, 4] and [4, 4] for 4x4 systolic array
    M3 = col_mat.shape[0]  # 9
    K3 = col_mat.shape[1]  # 4
    N3 = ker_mat.shape[1]  # 1

    # Pad M to multiple of 4
    M3_pad = ((M3 + 3) // 4) * 4
    N3_pad = ((N3 + 3) // 4) * 4

    col_pad = np.zeros((M3_pad, K3), dtype=np.float16)
    col_pad[:M3, :] = col_mat
    ker_pad = np.zeros((K3, N3_pad), dtype=np.float16)
    ker_pad[:, :N3] = ker_mat

    C3_pad = fp16_matmul(col_pad, ker_pad)

    print(f"\nPadded: col_mat {col_pad.shape} x ker_mat {ker_pad.shape} -> C {C3_pad.shape}")

    write_matrix_mem(os.path.join(outdir, 'gemm_t3_a.mem'), col_pad)
    write_matrix_mem(os.path.join(outdir, 'gemm_t3_b.mem'), ker_pad)
    write_matrix_mem(os.path.join(outdir, 'gemm_t3_c.mem'), C3_pad)

    with open(os.path.join(outdir, 'gemm_t3_dims.mem'), 'w') as f:
        f.write(f"{M3_pad:04x}\n{K3:04x}\n{N3_pad:04x}\n")  # M_pad, K, N_pad
    with open(os.path.join(outdir, 'gemm_t3_actual_dims.mem'), 'w') as f:
        f.write(f"{M3:04x}\n{K3:04x}\n{N3:04x}\n")  # actual M, K, N

    print("\nAll .mem files written to", os.path.abspath(outdir))

if __name__ == '__main__':
    main()
