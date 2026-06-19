# 3D Hilbert Encoder Analysis

## Purpose

`rtl/compute/hilbert3d_pipe.v` maps quantized 3D point-cloud coordinates
`(x, y, z)` into a scalar Hilbert code. Sorting or bucketing points by this
code improves spatial locality compared with raw lexicographic order, which is
useful before neighborhood grouping, sparse point-cloud kernels, cache tiling,
or memory-coalesced feature gathering.

## RTL Structure

The encoder is a fully registered pipeline:

1. Input register stage for `x/y/z/meta/valid`.
2. `BITS-1` q-level `hilbert3d_qstage` modules.
3. Final Gray/correction/interleave logic.
4. Output register stage for stable `valid_o/h_o/meta_o`.

Current latency is `BITS + 2` cycles when `ce=1`.
Throughput is one point per cycle when `ce=1`.
When `ce=0`, all pipeline registers hold state and the consumer should not
count a new output.

## Golden Method

`sw/gen_hilbert3d.py` independently implements the same Axes-to-Transpose
Hilbert transform in Python:

- q-level exchange/invert from `q=BITS-1` down to `1`;
- Gray encode;
- correction mask from upper bits of the third transpose axis;
- bit-plane interleave into a `3*BITS` Hilbert code.

The self-checking TB `tb/hilbert3d_pipe_tb.v` checks boundary vectors and
random point-cloud coordinates. It also inserts periodic `ce=0` stalls to
verify valid/meta/data alignment under backpressure.

## Validation

Commands run:

```text
make hilbert3d_pipe HILBERT_BITS=4  HILBERT_N=512  HILBERT_SEED=11
make hilbert3d_pipe HILBERT_BITS=10 HILBERT_N=4096 HILBERT_SEED=20260619
make hilbert3d_pipe HILBERT_BITS=12 HILBERT_N=2048 HILBERT_SEED=12345
iverilog -g2005 -Wall -Itest_vectors -tnull rtl/compute/hilbert3d_pipe.v tb/hilbert3d_pipe_tb.v
python3 synth/run_yosys.py hilbert3d_pipe
python3 synth/run_yosys.py --sky130 --abc hilbert3d_pipe
```

Results:

| Test | Result |
|---|---|
| 4-bit, 520 vectors | PASS, 0 errors |
| 10-bit, 4104 vectors | PASS, 0 errors |
| 12-bit, 2056 vectors | PASS, 0 errors |
| Strict Verilog-2005 elaboration | PASS |
| Generic Yosys | PASS, 1,867 cells, 3,647 wire bits |
| Sky130 mapped snapshot | PASS, 1,472 cells, area 22,131.225600 |

## Prefix Partition Extension

`rtl/compute/hilbert3d_prefix_partition.v` adds a streaming partition stage
around the encoder:

1. `hilbert3d_pipe` converts each accepted `(x,y,z,payload)` point into
   `{hilbert_key,payload}`.
2. `hilbert_prefix_partitioner` ingests the key stream into buffer A and
   increments `histogram[prefix]`, where `prefix` is the `PREFIX` MSBs of the
   Hilbert key.
3. A prefix-sum pass converts histogram counts into `base[prefix]` and running
   write pointers.
4. A scatter pass reads buffer A and writes buffer B at the bucket write
   pointer.
5. After `done_o`, buffer B is bucket-contiguous in increasing Hilbert prefix
   order and `bucket_base/end/count` describe each bucket range.

This is a prefix partition, not a full Hilbert total-order sorter. It is
equivalent to full Hilbert-key sorting only at the bucket-boundary level:
every point is assigned to the same prefix interval and all buckets appear in
the same order. Within a bucket, the current RTL preserves input stream order.
Full ordering inside each bucket would require additional radix passes over
the lower Hilbert-key bits.

The current cycle shape for continuous input is approximately:

```text
clear histogram/base      : 2^PREFIX cycles
input Hilbert stream      : N + BITS + 2 cycles
prefix-sum buckets        : 2^PREFIX cycles
scatter A -> B            : N + sync-read drain cycles
```

So the frame-level model is roughly:

```text
2N + 2*2^PREFIX + BITS + O(1)
```

The added testbench intentionally inserts input valid bubbles, so its measured
cycle count includes those stalls.

## Prefix Partition Validation

Commands run:

```text
make hilbert3d_prefix_partition HILBERT_BITS=4  HILBERT_PREFIX=3 HILBERT_N=64  HILBERT_SEED=101
make hilbert3d_prefix_partition HILBERT_BITS=10 HILBERT_PREFIX=6 HILBERT_N=256 HILBERT_SEED=20260622
iverilog -g2005 -Wall -Itest_vectors -tnull rtl/compute/hilbert3d_pipe.v rtl/compute/hilbert3d_prefix_partition.v tb/hilbert3d_prefix_partition_tb.v
python3 synth/run_yosys.py hilbert3d_prefix_partition
python3 synth/run_yosys.py --sky130 --abc hilbert3d_prefix_partition
make random_golden RANDOM_TRIALS=1 RANDOM_SEED=20260623 RANDOM_ARGS=--skip-top
```

Results:

| Test | Result |
|---|---|
| 4-bit, prefix 3, 64 points | PASS, 0 errors |
| 10-bit, prefix 6, 256 points | PASS, 0 errors, 1008 TB cycles with injected input bubbles |
| Strict Verilog-2005 elaboration | PASS |
| Generic Yosys, `BITS=10,PREFIX=6,ADDR_W=8` | PASS, 25,294 cells, 28,141 wire bits |
| Sky130 mapped snapshot, same small config | PASS, 10,110 cells, area 102,026.601600 |
| Random golden regression preflight | PASS |

## Synthesis Notes

- The design is register-heavy but small; no memories are inferred.
- The qstage combinational logic is mostly XOR/mux/select on lower bit masks.
- `hilbert3d_finish` contains a triangular XOR correction network. For
  moderate coordinate widths such as 10-12 bits this is small. For much larger
  widths, consider pipelining the correction tree or using prefix-XOR structure.
- The current interface is suitable for ASIC: explicit `ce`, registered input,
  registered output, and `valid` propagation.
- The prefix partitioner uses simple behavioral SDP RAMs for buffers A/B.
  Yosys snapshots with small `ADDR_W` expand them structurally; a production
  ASIC integration should map these buffers and the bucket tables to SRAM or
  latch/register-file macros according to frame size and process constraints.
