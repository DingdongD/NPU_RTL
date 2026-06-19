#!/usr/bin/env python3
"""Run repeatable random golden regressions for the LUT-LLM RTL stack.

The individual Makefile targets all write shared files under test_vectors/, so
this runner executes them strictly sequentially. Each trial chooses dimensions
and seeds, invokes the existing bit-exact vector generators, builds the RTL, and
runs the self-checking testbench. Any non-zero exit stops the run immediately.
"""
import argparse
import os
import random
import subprocess
import sys


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SIM = os.path.join(ROOT, "sim")


def run(cmd, env=None):
    merged_env = os.environ.copy()
    if env:
        merged_env.update({k: str(v) for k, v in env.items()})
    label = " ".join(cmd)
    if env:
        label += " " + " ".join("%s=%s" % (k, v) for k, v in sorted(env.items()))
    print("\n[RUN] %s" % label, flush=True)
    subprocess.run(cmd, cwd=SIM, env=merged_env, check=True)


def make(target, **env):
    run(["make", target], env)


def strict_compile():
    cmd = [
        "iverilog", "-g2005", "-Wall", "-Itest_vectors", "-Irtl/common",
        "-tnull",
    ]
    for subdir in ("rtl/common", "rtl/sfu", "rtl/compute", "rtl/mem", "rtl/top"):
        for name in sorted(os.listdir(os.path.join(ROOT, subdir))):
            if name.endswith(".v"):
                cmd.append(os.path.join(subdir, name))
    print("\n[RUN] clean stack strict compile", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20260616)
    ap.add_argument("--skip-top", action="store_true")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    print("random golden regression: trials=%d seed=%d" % (args.trials, args.seed), flush=True)

    strict_compile()
    make("fp16_mul_pipe3")
    make("pipe_primitives")
    make("manager")
    make("argmax")
    make("embed")
    make("hilbert3d_pipe", HILBERT_BITS=10, HILBERT_N=512, HILBERT_SEED=args.seed + 77)
    make("hilbert3d_prefix_partition",
         HILBERT_BITS=10, HILBERT_PREFIX=6, HILBERT_N=256,
         HILBERT_SEED=args.seed + 88)

    for trial in range(args.trials):
        base = rng.randrange(1, 1_000_000)
        print("\n=== RANDOM TRIAL %d/%d base_seed=%d ===" %
              (trial + 1, args.trials, base), flush=True)

        rms_k = rng.choice([16, 31, 64, 127, 256, 896])
        ln_k = rng.choice([16, 32, 96, 192, 768])
        rope_hd = rng.choice([4, 8, 16, 32, 64])
        attn_hd = rng.choice([4, 8, 16, 32, 64])
        attn_l = rng.choice([1, 2, 3, 7, 8])
        softmax_k = rng.choice([1, 2, 7, 16, 33, 128])
        elt_k = rng.choice([1, 3, 16, 65, 257, 896])
        silu_k = rng.choice([1, 8, 31, 256, 1024])
        mm_m = rng.choice([1, 2, 3, 4])
        mm_n = rng.choice([1, 3, 6, 9])
        mm_k = rng.choice([1, 7, 16, 31, 64])
        syst_k = rng.choice([1, 5, 16, 33, 64])
        smm_m = rng.choice([1, 2, 3, 4])
        smm_n = rng.choice([1, 4, 6, 8])
        smm_k = rng.choice([8, 16, 24, 32])

        make("rmsnorm", RMS_K=rms_k, RMS_SEED=base + 1)
        make("rmsnorm_reduce8_stream", RMS_K=rms_k, RMS_SEED=base + 31)
        make("layernorm", LN_K=ln_k, LN_SEED=base + 2)
        make("layernorm_reduce8_stream", LN_K=ln_k, LN_SEED=base + 32)
        make("rope", ROPE_HD=rope_hd, ROPE_POS=rng.randrange(0, 4096), ROPE_SEED=base + 3)
        make("rope_stream", ROPE_HD=rope_hd, ROPE_POS=rng.randrange(0, 4096), ROPE_SEED=base + 33)
        make("attention", ATTN_HD=attn_hd, ATTN_L=attn_l, ATTN_SEED=base + 4)
        make("softmax", SOFTMAX_K=softmax_k, SOFTMAX_SEED=base + 5)
        make("softmax_stream", SOFTMAX_K=softmax_k, SOFTMAX_SEED=base + 35)
        make("softmax_reduce8_stream", SOFTMAX_K=softmax_k, SOFTMAX_SEED=base + 45)
        make("softmax_pool_reduce8_stream", SOFTMAX_K=softmax_k, SOFTMAX_SEED=base + 55)
        make("softmax_pool4_reduce32_stream", SOFTMAX_K=softmax_k, SOFTMAX_SEED=base + 65)
        make("silu", SILU_K=silu_k, SILU_ACT=rng.choice(["silu", "gelu"]),
             SILU_SEED=base + 11)
        make("eltwise", ELT_K=elt_k, ELT_MODE=0, ELT_SEED=base + 6)
        make("eltwise", ELT_K=elt_k, ELT_MODE=1, ELT_SEED=base + 7)
        make("matmul", MM_M=mm_m, MM_N=mm_n, MM_K=mm_k,
             MM_BIAS=rng.choice([0, 1]), MM_SEED=base + 8)
        make("systolic_array", SYST_R=4, SYST_C=4, SYST_K=syst_k,
             SYST_SEED=base + 9)
        make("systolic_matmul", SMM_M=smm_m, SMM_N=smm_n, SMM_K=smm_k,
             SMM_BIAS=rng.choice([0, 1]), SMM_SEED=base + 10)

    make("mlp", MLP_ARGS="--synthetic")
    if not args.skip_top:
        make("npu_top", NPU_MODEL="tiny", NPU_LAYERS=999, NPU_FULL=1)

    print("\nRANDOM GOLDEN REGRESSION PASS", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.CalledProcessError as exc:
        print("\nRANDOM GOLDEN REGRESSION FAIL: command exited %s" %
              exc.returncode, file=sys.stderr, flush=True)
        sys.exit(exc.returncode)
