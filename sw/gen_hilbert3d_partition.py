#!/usr/bin/env python3
"""Generate golden vectors for hilbert3d_prefix_partition_top."""
import argparse
import math
import os
import random

from gen_hilbert3d import hilbert3d_code


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SCRIPT_DIR, "..", "test_vectors")


def ceil_log2_at_least_one(n):
    return max(1, int(math.ceil(math.log2(max(1, n)))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, default=10)
    ap.add_argument("--prefix", type=int, default=6)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--addr-w", type=int, default=0)
    args = ap.parse_args()

    if args.bits < 2 or args.bits > 20:
        raise SystemExit("bits must be in [2, 20]")
    key_w = 3 * args.bits
    if args.prefix < 1 or args.prefix > key_w:
        raise SystemExit("prefix must be in [1, 3*bits]")
    if args.n < 1:
        raise SystemExit("n must be positive")

    addr_w = args.addr_w if args.addr_w > 0 else ceil_log2_at_least_one(args.n)
    if args.n > (1 << addr_w):
        raise SystemExit("n does not fit addr_w")

    rng = random.Random(args.seed)
    maxv = (1 << args.bits) - 1
    fixed = [
        (0, 0, 0),
        (maxv, maxv, maxv),
        (maxv, 0, 0),
        (0, maxv, 0),
        (0, 0, maxv),
        (1, 2, 3),
        (maxv >> 1, maxv >> 2, maxv >> 3),
        (maxv, maxv >> 1, 1),
    ]

    points = []
    for i in range(args.n):
        if i < len(fixed):
            x, y, z = fixed[i]
        else:
            x = rng.randrange(maxv + 1)
            y = rng.randrange(maxv + 1)
            z = rng.randrange(maxv + 1)
        key = hilbert3d_code(x, y, z, args.bits)
        prefix = key >> (key_w - args.prefix)
        points.append({
            "x": x,
            "y": y,
            "z": z,
            "payload": i & 0xFFFF,
            "key": key,
            "prefix": prefix,
        })

    nbkt = 1 << args.prefix
    buckets = [[] for _ in range(nbkt)]
    for p in points:
        buckets[p["prefix"]].append(p)

    base = []
    end = []
    count = []
    partitioned = []
    cursor = 0
    for b in range(nbkt):
        base.append(cursor)
        count.append(len(buckets[b]))
        partitioned.extend(buckets[b])
        cursor += len(buckets[b])
        end.append(cursor)

    # Independent sorted reference for the partition boundary property.
    sorted_points = sorted(points, key=lambda p: (p["key"], p["payload"]))
    sorted_counts = [0 for _ in range(nbkt)]
    for p in sorted_points:
        sorted_counts[p["prefix"]] += 1
    if sorted_counts != count:
        raise RuntimeError("internal sorted partition count mismatch")

    os.makedirs(OUT, exist_ok=True)

    vec_path = os.path.join(OUT, "hilbert3d_part_input.hex")
    with open(vec_path, "w") as f:
        for p in points:
            f.write("%x %x %x %x %x %x\n" %
                    (p["x"], p["y"], p["z"], p["payload"], p["key"], p["prefix"]))

    pkt_path = os.path.join(OUT, "hilbert3d_part_packets.hex")
    with open(pkt_path, "w") as f:
        for p in partitioned:
            f.write("%x %x %x\n" % (p["key"], p["payload"], p["prefix"]))

    bucket_path = os.path.join(OUT, "hilbert3d_part_buckets.hex")
    with open(bucket_path, "w") as f:
        for b in range(nbkt):
            f.write("%x %x %x\n" % (base[b], end[b], count[b]))

    vh_path = os.path.join(OUT, "hilbert3d_part_params.vh")
    with open(vh_path, "w") as f:
        f.write("`define HILBERT3D_PART_BITS %d\n" % args.bits)
        f.write("`define HILBERT3D_PART_KEY_W %d\n" % key_w)
        f.write("`define HILBERT3D_PART_PREFIX %d\n" % args.prefix)
        f.write("`define HILBERT3D_PART_N %d\n" % args.n)
        f.write("`define HILBERT3D_PART_ADDR_W %d\n" % addr_w)
        f.write("`define HILBERT3D_PART_NBKT %d\n" % nbkt)

    print("hilbert3d partition vectors: bits=%d prefix=%d n=%d addr_w=%d -> %s" %
          (args.bits, args.prefix, args.n, addr_w, os.path.relpath(vec_path)))


if __name__ == "__main__":
    main()
