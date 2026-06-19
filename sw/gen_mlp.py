#!/usr/bin/env python3
"""Stimulus + bit-exact golden for the MLP-block RTL integration, using REAL
Qwen2-0.5B layer-0 MLP weights. The golden composes the verified op-models, so
the integrated RTL must match it bit-for-bit.

  xn   = rmsnorm(hidden, post_ln)
  gate = silu( xn @ Wgate^T )
  up   =        xn @ Wup^T
  act  = gate * up                      (SwiGLU)
  out  = hidden + (act @ Wdown^T)       (residual)
"""
import argparse
import os
import numpy as np
from npu_fp import u16, u32, to_fp16, ftz16, matmul_seq
from gen_rmsnorm import rmsnorm_model
from gen_silu import build_silu_lut
from gen_matmul import quantize_per_channel

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(SCRIPT_DIR, "..")
OUT = os.path.join(ROOT, "test_vectors")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true",
                    help="random small-dims weights (fast TB debug) instead of real Qwen layer-0")
    ap.add_argument("--H", type=int, default=16)
    ap.add_argument("--FF", type=int, default=32)
    a = ap.parse_args()
    rng = np.random.default_rng(0)

    if a.synthetic:
        H, FF = a.H, a.FF
        post_ln = (1.0 + 0.1 * rng.standard_normal(H)).astype(np.float16)
        Wg_q, Wg_s = quantize_per_channel(rng.standard_normal((FF, H)).astype(np.float32))
        Wu_q, Wu_s = quantize_per_channel(rng.standard_normal((FF, H)).astype(np.float32))
        Wd_q, Wd_s = quantize_per_channel(rng.standard_normal((H, FF)).astype(np.float32))
    else:
        npz = np.load(os.path.join(ROOT, "model", "qwen2_int8.npz"))
        H, FF = 896, 4864
        post_ln = npz["L0.post_ln"]
        Wg_q, Wg_s = npz["L0.gate_proj.q"], npz["L0.gate_proj.s"]
        Wu_q, Wu_s = npz["L0.up_proj.q"], npz["L0.up_proj.s"]
        Wd_q, Wd_s = npz["L0.down_proj.q"], npz["L0.down_proj.s"]

    hidden = rng.standard_normal(H).astype(np.float16)

    y_rms, invK, eps = rmsnorm_model(hidden, post_ln, H)
    gate = matmul_seq(y_rms[None], Wg_q, Wg_s, None)[0]
    silu_lut = build_silu_lut().view(np.float16)
    gate_s = silu_lut[np.ascontiguousarray(gate).view(np.uint16)]
    up = matmul_seq(y_rms[None], Wu_q, Wu_s, None)[0]
    act = to_fp16(ftz16(gate_s).astype(np.float32) * ftz16(up).astype(np.float32))
    down = matmul_seq(act[None], Wd_q, Wd_s, None)[0]
    out = to_fp16(ftz16(hidden).astype(np.float32) + ftz16(down).astype(np.float32))

    os.makedirs(OUT, exist_ok=True)

    def dump(name, arr, fmt, conv):
        with open(os.path.join(OUT, name), "w") as f:
            f.write("\n".join(fmt % conv(v) for v in np.asarray(arr).ravel()) + "\n")

    dump("mlp_hidden.hex", hidden, "%04x", u16)
    dump("mlp_postln.hex", post_ln, "%04x", u16)
    dump("mlp_wgate.hex", Wg_q, "%02x", lambda v: int(v) & 0xFF)
    dump("mlp_sgate.hex", Wg_s, "%08x", u32)
    dump("mlp_wup.hex", Wu_q, "%02x", lambda v: int(v) & 0xFF)
    dump("mlp_sup.hex", Wu_s, "%08x", u32)
    dump("mlp_wdown.hex", Wd_q, "%02x", lambda v: int(v) & 0xFF)
    dump("mlp_sdown.hex", Wd_s, "%08x", u32)
    dump("mlp_silu_lut.hex", silu_lut.view(np.uint16), "%04x", int)
    dump("mlp_out.hex", out, "%04x", u16)
    with open(os.path.join(OUT, "mlp_params.vh"), "w") as f:
        f.write("`define MLP_H %d\n`define MLP_FF %d\n"
                "`define MLP_INVK 32'h%08x\n`define MLP_EPS 32'h%08x\n"
                % (H, FF, u32(invK), u32(eps)))
    print("mlp integration vectors (%s, H=%d FF=%d) -> %s"
          % ("synthetic" if a.synthetic else "real Qwen2 layer-0", H, FF, os.path.relpath(OUT)))


if __name__ == "__main__":
    main()
