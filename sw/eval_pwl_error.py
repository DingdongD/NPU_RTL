#!/usr/bin/env python3
"""Evaluate PWL approximation error against the true activation functions."""
import argparse
import os
import numpy as np

import gen_pwl
import gen_pwl_int


def summarize(err):
    ae = np.abs(err)
    return {
        "mse": float(np.mean(err * err)),
        "rmse": float(np.sqrt(np.mean(err * err))),
        "mae": float(np.mean(np.abs(err))),
        "p95_abs": float(np.percentile(ae, 95)),
        "p99_abs": float(np.percentile(ae, 99)),
        "max_abs": float(np.max(np.abs(err))),
    }


def eval_int(act, segments, power_bit, slope_frac, samples, seed):
    x_edge = np.arange(-128, 128, dtype=np.int16)
    if samples > 0:
        rng = np.random.default_rng(seed)
        x_rand = rng.integers(-128, 128, size=samples, dtype=np.int16)
        x_int = np.concatenate([x_edge, x_rand])
    else:
        x_int = x_edge

    params = {}
    for name in gen_pwl_int.ACT_IDS:
        bps, slopes, ints, src = gen_pwl_int.load_gqa_or_fit(name, segments, power_bit)
        params[name] = {
            "breakpoints": bps,
            "slopes": slopes,
            "intercepts": ints,
            "source": src,
        }
    qparams = gen_pwl_int.quantize_params(params, power_bit, slope_frac)
    yq = gen_pwl_int.eval_int_pwl(x_int, qparams[act]).astype(np.float64)
    y_hat = yq / float(1 << slope_frac) / float(1 << power_bit)
    x_real = x_int.astype(np.float64) / float(1 << power_bit)
    y_true = gen_pwl_int.act_func(act, x_real).astype(np.float64)
    out = summarize(y_hat - y_true)
    out["source"] = qparams[act]["source"]
    return out


def eval_fp(act, segments, samples):
    x = np.linspace(-8.0, 8.0, samples, dtype=np.float64)
    bps, slopes, ints, src = gen_pwl.load_gqa_or_fit(act, segments, 6)
    bps = np.asarray(bps, dtype=np.float64)
    slopes = np.asarray(slopes, dtype=np.float64)
    ints = np.asarray(ints, dtype=np.float64)
    idx = np.searchsorted(bps, x, side="right")
    y_hat = slopes[idx] * x + ints[idx]
    y_true = gen_pwl.act_func(act, x).astype(np.float64)
    out = summarize(y_hat - y_true)
    out["source"] = src
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=0,
                    help="extra random int8 samples; 0 means exact 256-point int8 sweep")
    ap.add_argument("--fp-samples", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--slope-frac", type=int, default=6)
    ap.add_argument("--markdown", default="")
    args = ap.parse_args()

    acts = ["silu", "gelu", "hswish"]
    lines = []
    lines.append("INT PWL error vs true activation")
    lines.append("act      seg pb mse            rmse           mae            p95_abs        p99_abs        max_abs        source")
    int_rows = []
    for act in acts:
        for seg in (8, 16):
            for pb in (4, 5, 6):
                r = eval_int(act, seg, pb, args.slope_frac, args.samples, args.seed)
                int_rows.append((act, seg, pb, r))
                lines.append("%-8s %3d %2d %.8e %.8e %.8e %.8e %.8e %.8e %s" %
                             (act, seg, pb, r["mse"], r["rmse"], r["mae"],
                              r["p95_abs"], r["p99_abs"], r["max_abs"], r["source"]))

    lines.append("")
    lines.append("FP coefficient PWL error over x in [-8, 8]")
    lines.append("act      seg mse            rmse           mae            p95_abs        p99_abs        max_abs        source")
    fp_rows = []
    for act in acts:
        for seg in (8, 16):
            r = eval_fp(act, seg, args.fp_samples)
            fp_rows.append((act, seg, r))
            lines.append("%-8s %3d %.8e %.8e %.8e %.8e %.8e %.8e %s" %
                         (act, seg, r["mse"], r["rmse"], r["mae"],
                          r["p95_abs"], r["p99_abs"], r["max_abs"], r["source"]))

    text = "\n".join(lines)
    print(text)

    if args.markdown:
        os.makedirs(os.path.dirname(os.path.abspath(args.markdown)), exist_ok=True)
        with open(args.markdown, "w") as f:
            f.write("# PWL Approximation Error\n\n")
            f.write("Error is measured against the true activation function in FP64/Numpy.\n\n")
            f.write("- INT PWL uses all 256 int8 inputs by default. Real input is `x_int * 2^-power_bit`.\n")
            f.write("- FP PWL uses a dense real grid over `[-8, 8]`.\n\n")
            f.write("## INT PWL\n\n")
            f.write("| act | segments | power_bit | MSE | RMSE | MAE | p95 abs | p99 abs | max abs | source |\n")
            f.write("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|\n")
            for act, seg, pb, r in int_rows:
                f.write("| %s | %d | %d | %.8e | %.8e | %.8e | %.8e | %.8e | %.8e | `%s` |\n" %
                        (act, seg, pb, r["mse"], r["rmse"], r["mae"],
                         r["p95_abs"], r["p99_abs"], r["max_abs"], r["source"]))
            f.write("\n## FP Coefficient PWL\n\n")
            f.write("| act | segments | MSE | RMSE | MAE | p95 abs | p99 abs | max abs | source |\n")
            f.write("|---|---:|---:|---:|---:|---:|---:|---:|---|\n")
            for act, seg, r in fp_rows:
                f.write("| %s | %d | %.8e | %.8e | %.8e | %.8e | %.8e | %.8e | `%s` |\n" %
                        (act, seg, r["mse"], r["rmse"], r["mae"],
                         r["p95_abs"], r["p99_abs"], r["max_abs"], r["source"]))


if __name__ == "__main__":
    main()
