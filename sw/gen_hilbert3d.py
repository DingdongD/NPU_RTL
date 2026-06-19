#!/usr/bin/env python3
"""Generate bit-exact golden vectors for rtl/compute/hilbert3d_pipe.v."""
import argparse
import os
import random


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SCRIPT_DIR, "..", "test_vectors")


def hilbert3d_code(x, y, z, bits):
    mask = (1 << bits) - 1
    a0 = x & mask
    a1 = y & mask
    a2 = z & mask

    for qidx in range(bits - 1, 0, -1):
        q_mask = 1 << qidx
        p_mask = q_mask - 1

        if a0 & q_mask:
            a0 ^= p_mask

        if a1 & q_mask:
            a0 ^= p_mask
        else:
            t = (a0 ^ a1) & p_mask
            a0 ^= t
            a1 ^= t

        if a2 & q_mask:
            a0 ^= p_mask
        else:
            t = (a0 ^ a2) & p_mask
            a0 ^= t
            a2 ^= t

    g0 = a0
    g1 = a1 ^ g0
    g2 = a2 ^ g1

    corr = 0
    for i in range(bits):
        parity = 0
        for j in range(i + 1, bits):
            parity ^= (g2 >> j) & 1
        corr |= parity << i

    f0 = g0 ^ corr
    f1 = g1 ^ corr
    f2 = g2 ^ corr

    h = 0
    for i in range(bits):
        h |= ((f0 >> i) & 1) << (3 * i + 2)
        h |= ((f1 >> i) & 1) << (3 * i + 1)
        h |= ((f2 >> i) & 1) << (3 * i)
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, default=10)
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.bits < 2 or args.bits > 20:
        raise SystemExit("bits must be in [2, 20]")

    rng = random.Random(args.seed)
    maxv = (1 << args.bits) - 1
    cases = [
        (0, 0, 0),
        (maxv, maxv, maxv),
        (maxv, 0, 0),
        (0, maxv, 0),
        (0, 0, maxv),
        (1, 2, 3),
        (maxv >> 1, maxv >> 2, maxv >> 3),
        (maxv, maxv >> 1, 1),
    ]
    for _ in range(args.n):
        cases.append((rng.randrange(maxv + 1),
                      rng.randrange(maxv + 1),
                      rng.randrange(maxv + 1)))

    os.makedirs(OUT, exist_ok=True)
    vec_path = os.path.join(OUT, "hilbert3d.hex")
    with open(vec_path, "w") as f:
        for idx, (x, y, z) in enumerate(cases):
            h = hilbert3d_code(x, y, z, args.bits)
            f.write("%x %x %x %x %x\n" % (x, y, z, idx & 0xFFFF, h))

    vh_path = os.path.join(OUT, "hilbert3d_params.vh")
    with open(vh_path, "w") as f:
        f.write("`define HILBERT3D_BITS %d\n" % args.bits)
        f.write("`define HILBERT3D_N %d\n" % len(cases))

    print("hilbert3d vectors: bits=%d n=%d -> %s" %
          (args.bits, len(cases), os.path.relpath(vec_path)))


if __name__ == "__main__":
    main()
