# RTL Categorization and Archive Manifest

The active RTL is now categorized instead of leaving compatibility modules loose
under `rtl/`.

- Clean LLM stack: `rtl/common`, `rtl/sfu`, `rtl/compute`, `rtl/mem`, `rtl/top`.
- OASIS compatibility stack: `rtl/common/oasis`, `rtl/compute/oasis`,
  `rtl/top/oasis`.
- Historical/reference RTL: `rtl/archive`.

Files under `rtl/archive` are not part of the active compile lists.

## Active OASIS Compatibility RTL

These files compile cleanly with strict Verilog and remain active for the
OASIS compatibility path.

| File | Status | Notes |
| --- | --- | --- |
| `common/oasis/fp16_adder.v` | active | Includes `fp16_adder_pipe4_ftz`; pipeline TB passed. |
| `common/oasis/fp16_minmax_cmp.v` | active | Comparator TB passed. |
| `common/oasis/fp16_mul.v` | active | Includes `fp16_mul_pipe3_ftz`; arithmetic/pipeline TBs passed. |
| `common/oasis/int_to_fp16.v` | active | Shared OASIS helper for histogram/count conversion. |
| `compute/oasis/cartesian_product_lut.v` | active | OASIS codebook product LUT. |
| `compute/oasis/clustering_unit.v` | active | OASIS clustering path. |
| `compute/oasis/concat_unit.v` | active | Exhaustive TB passed. |
| `compute/oasis/dequant_unit.v` | active | Includes pipelined `dequant_unit_pipe`; pipeline TB passed. |
| `compute/oasis/error_calc_unit.v` | active | Error/reconstruction helper. |
| `compute/oasis/fp16_error_mac.v` | active | Used by `pe_line`. |
| `compute/oasis/fp16_systolic_array.v` | active | Propagates PE readiness/result valid. |
| `compute/oasis/fp16_ws_pe.v` | active | Pipelined FP16 MAC PE; focused TB passed. |
| `compute/oasis/gemm_ctrl.v` | active syntax-only | Strict compile passes; still MVP/TB-oriented memory scheduling. |
| `compute/oasis/histogram_accumulator.v` | active | Registered accumulation/read path; strict compile passes. |
| `compute/oasis/index_counter_16.v` | active | Focused TB passed. |
| `compute/oasis/mac_tree32.v` | active | Multi-stage valid pipeline; focused and e2e TBs passed. |
| `compute/oasis/merge_unit.v` | active | Used by `pe_line`. |
| `compute/oasis/orizuru16.v` | active | Smoke TB passed with comparator dependency. |
| `compute/oasis/orizuru_forest.v` | active | Vector-reduction done tracking; strict compile passes. |
| `compute/oasis/pe_line.v` | active | Stages weight-buffer read, concat, and index-count valid; gates MAC batches on `in_ready`; top smoke passes. |
| `top/oasis/oasis_top.v` | active main-branch | Main-branch config/quantize/hist/reduction/writeback smoke passes; outlier and read-side memory scheduling remain incomplete. |

## Intentional Same-Name Separation

`fp16_mul.v` exists in two active categorized locations:

- `rtl/common/fp16_mul.v`: clean LLM FP16-to-FP32 multiplier.
- `rtl/common/oasis/fp16_mul.v`: OASIS FP16-to-FP16 arithmetic package with
  the `fp16_mul_pipe3_ftz` module.

These files have different interfaces and semantics. They should not be placed
in the same compile list.

## Archived RTL

| Archived File | Reason |
| --- | --- |
| `archive/legacy_snapshots/fp16_rmsnorm_pipelined_v2.sv` | Historical monolithic duplicate. It redefined active module names and should not be compiled with active RTL. |
| `archive/legacy_nonlinear/fp16_rmsnorm.v` | Superseded for LLM inference by `rtl/sfu/rmsnorm.v`; not used by active OASIS top. |
| `archive/legacy_nonlinear/fp16_rope.v` | Superseded for LLM inference by `rtl/sfu/rope.v`; not used by active OASIS top. |
| `archive/legacy_nonlinear/fp16_silu.v` | Superseded for LLM inference by `rtl/sfu/silu.v`; not used by active OASIS top. |
| `archive/legacy_nonlinear/fp16_softmax.v` | Superseded for LLM inference by `rtl/sfu/softmax.v`; not used by active OASIS top. |
| `archive/legacy_nonlinear/fp16_exp.v` | Helper for archived nonlinear modules. Clean LLM softmax/attention use LUT-based exp. |
| `archive/legacy_nonlinear/fp16_reciprocal.v` | Helper for archived nonlinear modules. Clean LLM softmax uses pipelined rsqrt reciprocal. |

## Verification Snapshot

- OASIS compatibility strict compile: `make oasis_strict`: PASS.
- OASIS compatibility smoke suite: `make oasis_smoke`: PASS, including
  `tb_oasis_top_main_smoke`.
- Clean LLM strict compile:
  `iverilog -g2005 -Wall -Itest_vectors -Irtl/common -tnull rtl/common/*.v rtl/sfu/*.v rtl/compute/*.v rtl/mem/*.v rtl/top/*.v`:
  PASS.
- Clean random golden smoke:
  `make random_golden RANDOM_TRIALS=1 RANDOM_SEED=424242 RANDOM_ARGS=--skip-top`:
  PASS.
