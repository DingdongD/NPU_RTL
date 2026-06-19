# FPGA Synthesis Readiness

How to take this functionally-verified RTL to a real FPGA, what it maps to, and
the known gaps. Target families: Xilinx UltraScale+ / Versal, Intel Agilex.

## 1. Synthesizability

All `rtl/` is plain synthesizable Verilog (no `initial`-state, no delays, no
system tasks outside `tb/`):

- **FP units** (`fp16_mul`, `fp32_add/mul`, converters, `rsqrt_fp32`) are pure
  combinational logic over explicit sign/exp/mant fields → infer LUTs + DSPs.
- **Compute/SFU** modules are clean two-/multi-state FSMs with sync registers.
- **Memories** are simple `reg [W-1:0] mem [0:D-1]` with synchronous write and
  (currently) asynchronous read → see §3 for the BRAM mapping change.

Lint/elaborate: `verilator --lint-only -I rtl/common <rtl files>` (used during
bring-up), or `yosys -p "read_verilog ...; synth"` for a generic-gate check.

## 2. Resource mapping (per block)

| RTL | FPGA primitive | Notes |
|---|---|---|
| `fp16_mul` (11×11 mant mul) | 1 DSP48E2 / DSP58 | exact fp32 product, no rounding |
| `fp32_add` | LUT logic (align+normalize) | long path — pipeline (§4) |
| `fp32_mul` (24×24) | 1–2 DSP | epilogue scaling |
| `pe` / `systolic_array` (FP16 MAC) | 1 DSP + LUT per PE | R×C output-stationary; scale array size for throughput. `matmul_engine` (FP32-acc) kept as alt |
| `rsqrt_fp32` | ~9 DSP + LUT | 3 Newton iters, combinational chain — pipeline |
| activation / param / embed SRAM | BRAM | KB-scale (KV no longer on-chip) |
| **KV cache** | **DRAM (AXI)** | evicted/prefetched over AXI; on-chip is just one head's prefetch buffer |
| **SiLU / GELU / exp LUT** (128 KB each) | URAM or BRAM | ROM init from `*_lut.hex` (large — consider piecewise-poly) |
| weights (~488 MB INT8) | **external DDR4/HBM** | AXI4 (`axi_wmem`) → MIG; prefetched per tile (§5) |
| AXI4 subsystem (`axi_reader`/`axi_writer`/`axi_dram`) | maps to AXI interconnect + MIG | burst masters/slaves; behavioral slaves replaced by the DDR controller |

A 0.5B-class NPU comfortably fits a mid UltraScale+ (e.g. ZU7EV/ZU9, or
Alveo U50/U55C with HBM). Embedding/LM-head (137M params) dominate weight memory.

## 3. Memory: async → sync read

Unit tests model backing RAMs with **asynchronous** read (combinational
`assign data = mem[addr]`). Real BRAM/URAM is **synchronous** (1-cycle read
latency). To deploy:
- make read registered (`always @(posedge clk) data <= mem[addr];`), and
- add one wait state in each consuming FSM (the MAC loop issues `addr` one cycle
  before consuming `data`). This is a localized FSM edit per block; the datapath
  math is unchanged (and already proven bit-exact).

## 4. Timing / pipelining (the main gap)

The design is **functionally** verified but **not yet timing-pipelined**: each op
does one combinational FP computation per cycle, and `fp32_add` / `rsqrt_fp32`
are long combinational chains that will cap Fmax (~100–150 MHz as-is on
UltraScale+, rough estimate).

For high Fmax:
- Pipeline `fp32_add` (align | add | normalize | round → 3–4 stages) and
  `fp32_mul`, and unroll `rsqrt_fp32`'s Newton iterations into pipeline stages.
- Scale the systolic array (`R×C`) and/or pipeline the PE MAC (DSP cascade); mirror
  the array's accumulation order in `npu_fp` so the software model stays bit-exact.
- Add valid/ready handshakes through the SFU FSMs.
This is mechanical (insert registers + stall logic) and does not change results.

## 5. Weight streaming & bandwidth (decode is memory-bound)

Autoregressive **decode** reads every weight once per token (GEMV):
`488 MB / token`. So tokens/s is set by external memory bandwidth, not compute:

| Memory | BW | ~ms/token | ~tok/s |
|---|---|---|---|
| DDR4-3200 x64 | 25.6 GB/s | ~19 | ~52 |
| HBM2 (Alveo U280) | 460 GB/s | ~1.1 | ~940 |

The matmul prefetches each weight tile over AXI (`axi_reader` → on-chip `wbuf`,
overlapping the activation load) so the systolic array sees low-latency local reads;
on FPGA `axi_wmem` is replaced by the MIG/HBM controller. For **prefill** (GEMM,
M=seqlen) each weight tile is reused across the M rows, so prefill is compute-bound
and scales with the array size. INT8 storage is the key bandwidth win (4× vs fp16).
(A double-buffered, latency-hiding `weight_streamer` req/ack variant is also kept.)

## 6. Bring-up checklist

1. Vivado/Quartus project: add `rtl/**`, set `npu_top` as top.
2. Switch RAMs to sync read (§3); size the systolic array (R×C) for your DSP budget.
3. Pipeline FP units (§4) to hit target Fmax.
4. Init SiLU/GELU/exp LUT BRAMs from `test_vectors/*_lut.hex`.
5. Connect the AXI4 masters (`axi_reader`/`axi_writer`) to a MIG/HBM controller in
   place of the behavioral `axi_wmem`/`axi_dram` slaves; place weights + KV in DDR.
6. Re-run the `make -C sim` unit + integration tests after any RTL edit — they
   are the regression suite and must stay bit-exact to `sw/npu_fp.py`.
