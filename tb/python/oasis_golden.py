"""
OASIS LUT-GEMM Golden Model
Implements the full OASIS dual-branch computation for verification.
"""
import numpy as np
from numpy import float16 as fp16


def build_cartesian_product_lut(act_codebook, wt_codebook):
    """Build CP_LUT[a,w] = C_A[a] * C_W[w]"""
    n_a = len(act_codebook)
    n_w = len(wt_codebook)
    lut = np.zeros(n_a * n_w, dtype=fp16)
    for a in range(n_a):
        for w in range(n_w):
            lut[(a << int(np.log2(n_w))) | w] = fp16(act_codebook[a] * wt_codebook[w])
    return lut


def quantize_activation(x, centroids):
    """Map FP16 activation to nearest centroid index using boundary comparison."""
    boundaries = [(centroids[i] + centroids[i+1]) / 2.0 for i in range(len(centroids)-1)]
    idx = 0
    for b in boundaries:
        if x >= b:
            idx += 1
    return idx


def main_branch(act_indices, wt_indices_row, cp_lut, cp_entries):
    """
    Main branch: histogram-based weighted sum.
    act_indices: [K] activation indices
    wt_indices_row: [K] weight indices for one output channel
    Returns Y* for one output channel.
    """
    concat_indices = (act_indices.astype(np.int32) << 4) | wt_indices_row.astype(np.int32)
    hist = np.bincount(concat_indices, minlength=cp_entries).astype(fp16)
    y_main = np.sum(hist * cp_lut[:cp_entries]).astype(fp16)
    return y_main


def outlier_branch(activations, act_indices, act_codebook, wt_indices, wt_codebook,
                   outlier_channels, scale=None):
    """
    Outlier branch: error compensation.
    Returns Y' for all output channels.
    """
    N = wt_indices.shape[1]
    y_err = np.zeros(N, dtype=fp16)

    for ch in outlier_channels:
        residual = fp16(activations[ch] - act_codebook[act_indices[ch]])
        for n in range(N):
            w_fp = fp16(wt_codebook[wt_indices[ch, n]])
            if scale is not None:
                w_fp = fp16(w_fp * scale[n])
            y_err[n] = fp16(y_err[n] + fp16(residual * w_fp))

    return y_err


def find_outliers(activations, k_each_side):
    """Find top-k max and bottom-k min outlier channel indices."""
    n = len(activations)
    if k_each_side == 0:
        return np.array([], dtype=int)

    sorted_idx = np.argsort(activations)
    # bottom-k (smallest)
    min_outliers = sorted_idx[:k_each_side]
    # top-k (largest)
    max_outliers = sorted_idx[-k_each_side:]

    return np.unique(np.concatenate([min_outliers, max_outliers]))


def oasis_gemm(activations, wt_indices, act_codebook, wt_codebook,
               outlier_pct=0.01, scale=None):
    """
    Full OASIS GEMM for one token.
    activations: [K] FP16 activation values
    wt_indices: [K, N] weight index matrix
    act_codebook: [16] activation centroids
    wt_codebook: [16] weight centroids
    Returns: [N] output values
    """
    K, N = wt_indices.shape
    cp_lut = build_cartesian_product_lut(act_codebook, wt_codebook)
    cp_entries = len(act_codebook) * len(wt_codebook)

    # Quantize activations
    act_indices = np.array([quantize_activation(activations[k], act_codebook) for k in range(K)])

    # Main branch
    y_main = np.zeros(N, dtype=fp16)
    for n in range(N):
        y_main[n] = main_branch(act_indices, wt_indices[:, n], cp_lut, cp_entries)

    # Outlier branch
    k_each_side = int(np.ceil(K * outlier_pct / 2))
    outlier_channels = find_outliers(activations, k_each_side)
    y_err = outlier_branch(activations, act_indices, act_codebook, wt_indices,
                           wt_codebook, outlier_channels, scale)

    # Merge
    y_out = (y_main.astype(np.float32) + y_err.astype(np.float32)).astype(fp16)
    return y_out, act_indices, outlier_channels


def generate_test_vectors(K=64, N=8, seed=42):
    """Generate test vectors for RTL verification."""
    rng = np.random.RandomState(seed)

    # Codebooks (sorted)
    act_codebook = np.sort(rng.randn(16).astype(fp16))
    wt_codebook = np.sort(rng.randn(16).astype(fp16))

    # Activations
    activations = rng.randn(K).astype(fp16)

    # Weight indices
    wt_indices = rng.randint(0, 16, size=(K, N)).astype(np.uint8)

    # Run golden
    y_out, act_indices, outlier_channels = oasis_gemm(
        activations, wt_indices, act_codebook, wt_codebook, outlier_pct=0.01
    )

    return {
        'activations': activations,
        'act_codebook': act_codebook,
        'wt_codebook': wt_codebook,
        'wt_indices': wt_indices,
        'act_indices': act_indices,
        'outlier_channels': outlier_channels,
        'y_out': y_out,
    }


def write_mem_file(filename, data_array, width_bits=16):
    """Write a .mem file for $readmemh."""
    fmt = f"{{:0{width_bits//4}x}}"
    with open(filename, 'w') as f:
        for val in data_array.flat:
            if isinstance(val, (np.float16, float)):
                bits = int(np.float16(val).view(np.uint16))
            else:
                bits = int(val)
            f.write(fmt.format(bits & ((1 << width_bits) - 1)) + '\n')


if __name__ == '__main__':
    import os

    tv = generate_test_vectors(K=64, N=8)
    print(f"Output Y[0:8] = {tv['y_out']}")
    print(f"Outlier channels: {tv['outlier_channels']}")
    print(f"Act indices sample: {tv['act_indices'][:16]}")

    # Write mem files for RTL testbenches
    outdir = os.path.join(os.path.dirname(__file__), '..', 'mem')
    os.makedirs(outdir, exist_ok=True)

    write_mem_file(os.path.join(outdir, 'activations.mem'), tv['activations'])
    write_mem_file(os.path.join(outdir, 'act_codebook.mem'), tv['act_codebook'])
    write_mem_file(os.path.join(outdir, 'wt_codebook.mem'), tv['wt_codebook'])
    write_mem_file(os.path.join(outdir, 'wt_indices.mem'), tv['wt_indices'], width_bits=4)
    write_mem_file(os.path.join(outdir, 'act_indices.mem'), tv['act_indices'], width_bits=4)
    write_mem_file(os.path.join(outdir, 'golden_output.mem'), tv['y_out'])

    # Build and write CP LUT
    cp_lut = build_cartesian_product_lut(tv['act_codebook'], tv['wt_codebook'])
    write_mem_file(os.path.join(outdir, 'cp_lut.mem'), cp_lut)

    print(f"Mem files written to {outdir}")
