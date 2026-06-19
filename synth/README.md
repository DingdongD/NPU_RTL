# Yosys Synthesis Snapshot

This directory contains repeatable open-source synthesis snapshots for the
active RTL.

## Usage

```sh
python3 synth/run_yosys.py argmax oasis_index_counter16 oasis_mac_tree32
python3 synth/run_yosys.py --abc --sky130 oasis_index_counter16 oasis_histogram oasis_mac_tree32
python3 synth/run_yosys.py --abc --liberty /path/to/cells.lib oasis_index_counter16
python3 synth/run_yosys.py --list
```

The script writes per-target logs under `synth/out`.

## Library Notes

The installed Yosys package provides `/usr/share/yosys/cells.lib`, but that
library does not include real cell `area` or timing arcs. Generic reports are
therefore cell-count and wire-bit proxies only.

For ASIC-oriented snapshots, `--sky130` uses:

```text
synth/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
```

This provides mapped standard-cell area through Yosys/ABC. It is still not a
replacement for placed-and-routed timing, clock-tree, congestion, SRAM macro,
or signoff analysis.

## Snapshot Notes

- `rtl/archive` is reference-only and is intentionally excluded from the active
  synthesis target groups.
- Active target groups can be listed with:
  ```sh
  python3 synth/run_yosys.py --list
  ```
- Useful group runs:
  ```sh
  python3 synth/run_yosys.py @clean_common @clean_sfu @clean_compute @mem @oasis_common @oasis_compute
  python3 synth/run_yosys.py --abc --sky130 attention softmax rmsnorm layernorm oasis_histogram oasis_mac_tree32
  ```
- `argmax` synthesizes quickly and is small.
- `oasis_mac_tree32` is large because it instantiates 32 FP16 multipliers and
  a 32-input pipelined FP16 adder tree.
- `oasis_index_counter16` is now a sparse event-stream generator. It accepts
  one packed 16-lane index vector and emits `(bin_idx, count)` events with
  ready/valid backpressure.
- `histogram_accumulator` now consumes sparse events and no longer has the old
  packed 256-bin local-count input. The remaining area hotspot is the 256-entry
  counter storage plus 32-lane readout mux/register structure.
- Current Sky130 baseline:
  - `oasis_index_counter16`: 368 mapped cells, area 6042.044800.
  - `oasis_histogram`: 24681 mapped cells, area 212935.472000.
  - `oasis_mac_tree32`: 61484 mapped cells, area 503510.406400.

## Top-Level Caveat

The clean `npu_top` and OASIS `oasis_top` compile/elaborate with Icarus, but
quick monolithic Yosys synthesis is not a good area baseline yet. Even with
tiny memory parameters, full top synthesis enters very large flatten/optimize
work because memories, LUTs, FP units, histogram banks, and PE arrays are all
expanded together. Use block-level Sky130 snapshots until the top flow has
explicit black boxes or a hierarchical synthesis script.
