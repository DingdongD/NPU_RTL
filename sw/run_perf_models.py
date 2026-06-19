#!/usr/bin/env python3
"""Run the unified perf harness and fit simple cycle models."""
import argparse
import os
import re
import subprocess
import sys


ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SIM = os.path.join(ROOT, "sim")
VVP = os.path.join(SIM, "build", "perf_sfu.vvp")

PERF_RE = re.compile(
    r"PERF op=(?P<op>\d+) K=(?P<K>\d+) HD=(?P<HD>\d+) mode=(?P<mode>\d+) "
    r"mem_model=(?P<mem>\S+) start_to_first_y=(?P<first>-?\d+) "
    r"start_to_last_y=(?P<last>-?\d+) start_to_done=(?P<done>-?\d+) y_count=(?P<count>\d+)"
)


def run(cmd, cwd):
    p = subprocess.run(cmd, cwd=cwd, text=True, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT)
    if p.returncode != 0:
        print(p.stdout)
        raise SystemExit("command failed: %s" % " ".join(cmd))
    return p.stdout


def run_case(op, k, hd, mode):
    out = run(["vvp", VVP, "+OP=%d" % op, "+K=%d" % k,
               "+HD=%d" % hd, "+MODE=%d" % mode], SIM)
    m = PERF_RE.search(out)
    if not m:
        print(out)
        raise SystemExit("PERF line not found")
    row = {key: int(val) if key not in ("mem",) else val
           for key, val in m.groupdict().items()}
    row["ii"] = 0.0
    if row["count"] > 1:
        row["ii"] = (row["last"] - row["first"]) / float(row["count"] - 1)
    return row


def fit_linear(rows, xkey, ykey):
    xs = [r[xkey] for r in rows]
    ys = [r[ykey] for r in rows]
    n = len(xs)
    sx = sum(xs)
    sy = sum(ys)
    sxx = sum(x * x for x in xs)
    sxy = sum(x * y for x, y in zip(xs, ys))
    den = n * sxx - sx * sx
    if den == 0:
        a = 0.0
        b = float(ys[0]) if ys else 0.0
    else:
        a = (n * sxy - sx * sy) / float(den)
        b = (sy - a * sx) / float(n)
    exact = all(abs((a * x + b) - y) < 1e-6 for x, y in zip(xs, ys))
    return a, b, exact


def fmt_model(a, b, var):
    ar = round(a)
    br = round(b)
    if abs(a - ar) < 1e-9 and abs(b - br) < 1e-9:
        if ar == 0:
            return "%d" % br
        coeff = var if ar == 1 else "%d*%s" % (ar, var)
        if br == 0:
            return coeff
        if br > 0:
            return "%s + %d" % (coeff, br)
        return "%s - %d" % (coeff, -br)
    return "%.3f*%s + %.3f" % (a, var, b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--markdown", default=os.path.join(ROOT, "docs", "perf_cycle_models.md"))
    args = ap.parse_args()

    run(["make", "perf_sfu_build"], SIM)

    specs = [
        ("silu", 0, 0, "K", [8, 16, 32, 64, 128]),
        ("embed", 6, 0, "K", [8, 16, 32, 64, 128]),
        ("argmax", 7, 0, "K", [8, 16, 32, 64, 128]),
        ("eltwise_add", 3, 0, "K", [8, 16, 32, 64]),
        ("eltwise_mul", 3, 1, "K", [8, 16, 32, 64]),
        ("eltwise_add_stream", 13, 0, "K", [8, 16, 32, 64, 128]),
        ("eltwise_mul_stream", 13, 1, "K", [8, 16, 32, 64, 128]),
        ("rope", 4, 0, "HD", [16, 32, 64, 128]),
        ("rope_stream", 14, 0, "HD", [16, 32, 64, 128]),
        ("rmsnorm", 1, 0, "K", [8, 16, 32, 64]),
        ("rmsnorm_stream", 11, 0, "K", [8, 16, 32, 64]),
        ("rmsnorm_reduce8_stream", 16, 0, "K", [8, 16, 32, 64]),
        ("layernorm", 2, 0, "K", [8, 16, 32, 64]),
        ("layernorm_stream", 12, 0, "K", [8, 16, 32, 64]),
        ("layernorm_reduce8_stream", 17, 0, "K", [8, 16, 32, 64]),
        ("softmax", 5, 0, "K", [8, 16, 32, 64]),
        ("softmax_stream", 15, 0, "K", [8, 16, 32, 64]),
        ("softmax_reduce8_stream", 18, 0, "K", [8, 16, 32, 64]),
        ("softmax_pool_reduce8_stream", 19, 0, "K", [8, 16, 32, 64]),
        ("softmax_pool4_reduce32_stream", 20, 0, "K", [8, 16, 32, 64, 128]),
        ("pwl_fp", 8, 0, "K", [8, 16, 32, 64]),
        ("pwl_int", 9, 2, "K", [8, 16, 32, 64, 128]),
        ("pwl_fp_stream", 10, 0, "K", [8, 16, 32, 64, 128]),
    ]

    groups = []
    for name, op, mode, xkey, values in specs:
        rows = []
        for v in values:
            k = v if xkey == "K" else 128
            hd = v if xkey == "HD" else 64
            rows.append(run_case(op, k, hd, mode))
        done_a, done_b, done_exact = fit_linear(rows, xkey, "done")
        first_a, first_b, first_exact = fit_linear(rows, xkey, "first")
        last_a, last_b, last_exact = fit_linear(rows, xkey, "last")
        groups.append((name, xkey, done_a, done_b, done_exact,
                       first_a, first_b, first_exact,
                       last_a, last_b, last_exact, rows))

    lines = []
    lines.append("# Perf Cycle Models")
    lines.append("")
    lines.append("Measured with `tb/perf/perf_sfu_tb.v` using combinational testbench memories.")
    lines.append("Cycle deltas are from accepted `start` to observed event.")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append("| module | variable | first event model | last event model | done model | exact done fit | steady result II | notes |")
    lines.append("|---|---|---:|---:|---:|---|---:|---|")
    for name, xkey, done_a, done_b, done_exact, first_a, first_b, first_exact, last_a, last_b, last_exact, rows in groups:
        ii = rows[-1]["ii"]
        notes = "streaming writes" if rows[-1]["count"] > 1 else "single result at done"
        lines.append("| `%s` | `%s` | `%s` | `%s` | `%s` | %s | %.3f | %s |" %
                     (name, xkey, fmt_model(first_a, first_b, xkey),
                      fmt_model(last_a, last_b, xkey), fmt_model(done_a, done_b, xkey),
                      "yes" if done_exact else "no", ii, notes))
    lines.append("")
    lines.append("## Raw Measurements")
    lines.append("")
    for name, xkey, done_a, done_b, done_exact, first_a, first_b, first_exact, last_a, last_b, last_exact, rows in groups:
        lines.append("### `%s`" % name)
        lines.append("")
        lines.append("| K | HD | mode | first | last | done | result_count | II |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            lines.append("| %(K)d | %(HD)d | %(mode)d | %(first)d | %(last)d | %(done)d | %(count)d | %(ii).3f |" % r)
        lines.append("")

    os.makedirs(os.path.dirname(args.markdown), exist_ok=True)
    with open(args.markdown, "w") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))


if __name__ == "__main__":
    main()
