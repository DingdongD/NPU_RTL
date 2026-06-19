# Task Plan: Integrate Atom-NPU Style LLM RTL

## Goal
Integrate a complete, reusable LLM inference RTL stack into `LUT-LLM`, including common FP operators, SFU operators, compute, memory, top-level modules, and golden/self-checking tests.

## Current Phase
Complete

## Phases

### Phase 1: Requirements & Discovery
- [x] Confirm whether previous work had golden verification
- [x] Inspect local `LUT-LLM` RTL/test layout
- [x] Inspect `AlwaysAtNeu/atom-npu` RTL/test layout
- [x] Decide integration structure
- **Status:** complete

### Phase 2: Import & Structure
- [x] Create `rtl/common`, `rtl/sfu`, `rtl/compute`, `rtl/mem`, `rtl/top` layout
- [x] Integrate matching `tb`, `sw`, `sim`, and `test_vectors` support
- [x] Avoid conflicts with legacy root-level `rtl/fp16_*` modules
- **Status:** complete

### Phase 3: Syntax & Elaboration
- [x] Run Verilog syntax checks for imported groups
- [x] Fix strict Verilog/SystemVerilog issues
- [x] Document any intentionally unsupported legacy conflicts
- **Status:** complete

### Phase 4: Golden Tests
- [x] Run primitive golden tests
- [x] Run SFU golden tests (`rmsnorm`, `layernorm`, `rope`, `silu`)
- [x] Run compute/memory/top tests as feasible
- [x] Log all failures and fixes
- **Status:** complete

### Phase 5: Delivery
- [x] Summarize what was integrated
- [x] Report golden test status clearly
- [x] Note remaining synthesis/performance caveats
- **Status:** complete

### Phase 6: Implementation Optimization
- [x] Remove synthesis-hostile large-array combinational reads in `systolic_matmul`
- [x] Re-run strict compile and golden regressions
- [x] Record remaining optimization opportunities
- **Status:** complete

### Phase 7: ASIC Pipeline Primitives
- [x] Add multi-stage pipelined FP32 add/mul primitives with valid propagation
- [x] Add pipelined rsqrt sequencer using the pipelined primitives
- [x] Add golden tests for the pipelined primitives
- [x] Re-run strict compile and relevant golden regressions
- **Status:** complete

### Phase 8: Softmax & Legacy RTL Audit
- [x] Inspect `SumitSengar47/Softmax-Hardware-Accelerator` locally and extract applicable ideas
- [x] Audit root-level legacy RTL strict Verilog compilation
- [x] Fix low-risk strict syntax / synthesis issues in `orizuru`, `pe_line`, `mac_tree32`, and related modules
- [x] Add or run focused compile/simulation checks
- [x] Record remaining optimization work
- **Status:** complete

### Phase 9: Legacy MAC Pipeline
- [x] Convert `mac_tree32` from combinational FP16 tree to multi-stage valid pipeline
- [x] Convert `fp16_ws_pe` to use pipelined FP16 mul/add with result valid
- [x] Propagate MAC latency through `pe_line` and `oasis_top`
- [x] Run strict compile and focused legacy smoke tests
- [x] Record remaining Norm/Attention FSM migration work
- **Status:** complete

### Phase 10: Pipelined Norm SFUs
- [x] Migrate `rtl/sfu/rmsnorm.v` to explicit pipelined FP32/rsqrt valid waits
- [x] Migrate `rtl/sfu/layernorm.v` to explicit pipelined FP32/rsqrt valid waits
- [x] Migrate `rtl/sfu/attention.v` to explicit pipelined FP32/rsqrt valid waits
- [x] Migrate `rtl/sfu/softmax.v` to explicit pipelined FP32/rsqrt valid waits
- [x] Update sim sources for pipelined common primitives
- [x] Run golden regressions and strict compile
- **Status:** complete

### Phase 11: Tensor-Core Management Unit
- [x] Inspect `MarkZwolinski/tensor_accelerator` core VPU/systolic/DMA organization
- [x] Add a strict-Verilog management unit that dispatches LLM matmul/VPU/DMA/SFU commands through ready/done handshakes
- [x] Add a focused self-checking management-unit test
- [x] Re-run strict compile and relevant golden regressions
- [x] Record remaining integration/performance work
- **Status:** complete

### Phase 12: SFU/VPU Pipeline Cleanup
- [x] Add clean-stack `fp16_mul_pipe3` matching `fp16_mul` FP16-to-FP32 semantics
- [x] Convert `rtl/sfu/eltwise.v` to explicit valid waits for pipelined add/mul
- [x] Convert `rtl/sfu/rope.v` to explicit valid waits for two FP16 mul pipelines plus FP32 add pipeline
- [x] Update sim dependencies and run golden/integration regressions
- [x] Record remaining VPU/SFU throughput opportunities
- **Status:** complete

### Phase 13: Random Golden Regression
- [x] Add a repeatable random golden regression driver
- [x] Cover SFU, matmul, systolic, MLP, manager, and top-level smoke paths
- [x] Run randomized trials and strict compile checks
- [x] Fix any random-trial failures
- [x] Record commands and results
- **Status:** complete

### Phase 14: Root RTL Archive Audit
- [x] Inventory root-level `rtl/*.v` and `rtl/*.sv` files not under categorized subdirectories
- [x] Re-run strict root/OASIS compilation and focused tests
- [x] Identify stale duplicate or non-recommended modules
- [x] Create an archive manifest documenting status, dependencies, and recommended replacement paths
- [x] Move clearly stale non-build duplicate RTL into an archive area if safe
- [x] Re-run strict compile and random/golden smoke after archival
- **Status:** complete

### Phase 15: Root Duplicate Replacement Cleanup
- [x] Confirm named OASIS root modules are optimized active modules, not stale duplicates
- [x] Identify root files with clean LLM replacements under subdirectories
- [x] Archive safe legacy nonlinear duplicates
- [x] Re-run root/OASIS strict compile and clean random golden smoke
- [x] Update archive manifests and planning logs
- **Status:** complete

### Phase 16: OASIS Categorization Cleanup
- [x] Re-scan same-name RTL files after cleanup
- [x] Move active OASIS compatibility RTL out of `rtl/` root into categorized `oasis` subdirectories
- [x] Keep only optimized active versions in compile paths and leave archived files reference-only
- [x] Add `oasis_strict` and `oasis_smoke` Makefile targets
- [x] Re-run clean LLM strict compile, OASIS strict compile, OASIS smoke tests, and clean random golden smoke
- **Status:** complete

### Phase 17: OASIS Top Main-Branch Closure
- [x] Add real top-level weight-index buffer configuration path
- [x] Feed configured activation codebook, activation boundaries, and weight codebook into `oasis_top`
- [x] Fix `pe_line` synchronous weight-buffer read / concat / index-count valid alignment
- [x] Align LUT batch base with histogram batch base during reduction
- [x] Add minimal `oasis_top` main-branch writeback smoke test
- [x] Re-run OASIS smoke and clean random golden smoke
- **Status:** complete

### Phase 18: Argmax Robustness
- [x] Clarify `argmax` FP16 comparison semantics
- [x] Handle N=0 without counter underflow
- [x] Preserve first index on ties, including +0/-0
- [x] Ignore NaNs instead of letting payload/sign bits win the compare
- [x] Add direct self-checking edge/random testbench
- [x] Include `argmax` in random golden preflight
- **Status:** complete

### Phase 19: OASIS Top Boundary and Handshake Cleanup
- [x] Analyze current `oasis_top` main-branch dataflow and incomplete paths
- [x] Fix activation CU round-robin advance to use accepted handshakes only
- [x] Reject unsupported nonzero outlier, invalid K, and unsupported N tiling explicitly
- [x] Extend `oasis_top` smoke test for unsupported command status paths
- [x] Re-run OASIS strict/smoke and clean random golden smoke
- **Status:** complete

### Phase 20: Yosys Synthesis Snapshot and OASIS Area Cleanup
- [x] Install Yosys/ABC in the workspace environment
- [x] Add repeatable `synth/run_yosys.py` flow and synthesis notes
- [x] Run generic-cell synthesis snapshots for representative modules
- [x] Convert OASIS `index_counter_16` from full parallel compare/popcount to ready/valid sequential counting
- [x] Propagate index-counter backpressure through `pe_line` and `oasis_top`
- [x] Convert OASIS histogram to area-oriented sequential clear/accumulate with banked read layout
- [x] Re-run OASIS strict/smoke and clean random golden smoke
- **Status:** complete

### Phase 21: Sparse Histogram Event Stream and Sky130 Baseline
- [x] Replace `index_counter_16 -> histogram_accumulator` packed 256-bin local-count interface with sparse `(bin_idx, count)` events
- [x] Add ready/valid backpressure between `index_counter_16`, `pe_line`, and `histogram_accumulator`
- [x] Ensure `pe_line` uses the full 32-bank histogram readout for `mac_tree32` reduction
- [x] Optimize histogram bank/row decode with static bit slicing for 256-bin/32-lane ASIC mapping
- [x] Download a Sky130 HD liberty file into `synth/lib`
- [x] Extend `synth/run_yosys.py` with `--sky130` and `--liberty`
- [x] Run direct sparse index-counter TB, OASIS top smoke TB, and Sky130 Yosys snapshots
- **Status:** complete

### Phase 22: Full Active RTL Synthesis Audit
- [x] Extend synthesis target coverage across active `rtl/common`, `rtl/sfu`, `rtl/compute`, `rtl/mem`, and selected `rtl/top` modules
- [x] Run strict elaboration for active clean/OASIS RTL compile sets
- [x] Run generic Yosys synthesis over all added active targets and record failures/hotspots
- [x] Run Sky130 Yosys/ABC area snapshots for representative compute/SFU/OASIS hotspots
- [x] Explain histogram static bank/row decode versus dynamic `%`/`/`
- **Status:** complete

### Phase 23: Automated Perf Harness
- [x] Add a reusable simulation-only perf harness for SFU start/done/y_we cycle measurement
- [x] Add Makefile targets to generate vectors, build the harness, and sweep representative operators
- [x] Run perf measurements for current RTL and record precise cycle definitions
- [x] Document SiLU async-LUT assumption versus ASIC synchronous SRAM/ROM timing
- **Status:** complete

### Phase 24: Unified PWL Nonlinear SFU
- [x] Inspect `/home/GQA-LUT` PWL parameter format and import useful pretrained coefficients
- [x] Add a reusable pipelined PWL activation RTL framework for SiLU/GELU/HardSwish
- [x] Add coefficient/vector generator and self-checking PWL TB
- [x] Add Makefile targets and run golden/perf checks
- [x] Document LUT-vs-PWL ASIC tradeoffs
- **Status:** complete

### Phase 25: GQA-LUT Integer PWL Path
- [x] Add integer/fixed-point PWL coefficient generator matching GQA-LUT int8+scale semantics
- [x] Add a pipelined integer PWL RTL module
- [x] Add self-checking golden TB and Makefile targets
- [x] Run golden tests for SiLU/GELU/HardSwish integer PWL
- [x] Document FP32-PWL versus INT-PWL tradeoffs
- **Status:** complete

### Phase 26: Unified Perf Cycle Models
- [x] Extend the simulation perf harness to cover additional SFU/nonlinear ops
- [x] Add an automated sweep/parser that fits cycle models from measured results
- [x] Run representative sweeps and record measured cycle formulas
- [x] Document model limits, especially combinational memory assumptions
- **Status:** complete

### Phase 27: High-Throughput SFU Stream Variants
- [x] Add `layernorm_stream` with II=1 output pass and two-stage sideband tagging
- [x] Add `eltwise_stream` with registered operands and II=1 add/mul output
- [x] Add `rope_stream` with registered operands, parallel FP16 mul pipes, and streamed FP32 add
- [x] Add `softmax_stream` with II=1 final output pass and bit-identical reductions
- [x] Add `rmsnorm_reduce8_stream` with 8-way interleaved FP32 reduction and matching golden model
- [x] Add `layernorm_reduce8_stream` with parallel 8-way `sum(x)` / `sum(x^2)` reductions

### Phase 28: Fused Softmax Pooling
- [x] Locate and analyze old `/home/PointAcc/softmax/spool.v`
- [x] Add stable `softmax_pool_reduce8_stream` for fused softmax/value pooling
- [x] Add bit-exact generator output and self-checking golden TB
- [x] Add perf/Yosys/random-regression coverage
- [x] Document why fused pooling is `2K + fixed` while standalone softmax is `3K + fixed`
- **Status:** complete

### Phase 29: Multi-Lane Fused Pool Scheduling
- [x] Analyze provided `op_spool` and `op_layer_norm` cycle formulas
- [x] Add `docs/provided_impl_cycle_analysis.md`
- [x] Implement stable 4-lane fused softmax-pool prototype
- [x] Fix partial-accumulator reuse hazard by moving from 16 to 32 partial sums
- [x] Add golden TB, Makefile target, perf harness, random regression, and Yosys target
- [x] Measure cycle and area tradeoff
- **Status:** complete
- [x] Add `softmax_reduce8_stream` with 8-way denominator accumulation
- [x] Add self-checking golden tests and Makefile targets
- [x] Extend perf harness/model sweep and regenerate docs
- [x] Re-run active RTL strict elaboration
- **Status:** complete

### Phase 30: Direct Reciprocal for Softmax Pooling
- [x] Add Newton-Raphson `fp32_recip_pipe` for positive FP32 denominators
- [x] Add bit-exact reciprocal vector generator and self-checking TB
- [x] Replace softmax-pool `rsqrt(denom)^2` with direct reciprocal
- [x] Regenerate softmax-pool golden model and perf models
- [x] Run strict Verilog, Yosys, and random golden regression
- **Status:** complete

### Phase 32: 3D Point-Cloud Hilbert Encoder
- [x] Integrate user-provided 3D Hilbert pipeline into `rtl/compute`
- [x] Add independent Python golden generator for quantized point-cloud coordinates
- [x] Add self-checking Verilog TB with valid/meta checking and `ce` stall coverage
- [x] Run multi-width random/boundary golden tests
- [x] Run strict Verilog and Yosys/Sky130 synthesis snapshots
- [x] Add Hilbert encoder to random golden preflight and cycle/golden docs
- **Status:** complete

### Phase 33: Hilbert Prefix Partition Pipeline
- [x] Add a streaming Hilbert encoder plus exact prefix partitioner wrapper
- [x] Add Python sorted-prefix partition golden vectors
- [x] Add self-checking testbench for bucket ranges and partitioned packets
- [x] Run random golden tests and synthesis snapshots
- [x] Document cycle/area behavior and limitations
- **Status:** complete

## Key Questions
1. Should the new LLM stack replace legacy root-level RTL immediately, or coexist in subdirectories first?
2. Which tests can run in the current environment without external Python packages or simulators beyond Icarus?
3. Which modules require pipelining before high-frequency synthesis?

## Decisions Made
| Decision | Rationale |
|----------|-----------|
| Use file-based plan | Integration spans many files and tests. |
| Keep legacy RTL separate during import | Root-level legacy modules have incompatible names/interfaces and existing generated artifacts. |

## Errors Encountered
| Error | Attempt | Resolution |
|-------|---------|------------|
| No golden test run for prior `qwen_ops`/`llm_ops` smoke-only work | 1 | User asked directly; update plan and run golden flow now. |
| `make mlp` missing `model/qwen2_int8.npz` | 1 | Used `make mlp MLP_ARGS=--synthetic`, which is supported by upstream generator and passed. |
| `systolic_matmul` strict compile warning for large array combinational reads | 1 | Recorded as synthesis caveat; golden test passes, but high-Fmax implementation should use explicit SRAM/register read staging. |
| `systolic_matmul_tb` width/readmemh warnings | 1 | Extended `N` to 32 bits and limited `$readmemh` to the generated weight count. |
| First pipelined FP32 TBs showed shifted outputs | 1 | Fixed TB drive/capture discipline and added output shadow registers so `out_valid` only asserts with stable registered data. |
| Root legacy `gemm_ctrl.v` had an illegal dummy label in module item context | 1 | Removed the label and unused registers. |
| Root legacy `fp16_softmax.v` used stale `fp16_minmax_cmp` port names | 1 | Rewired to the current comparator interface. |
| `mac_tree32.v` duplicated `int_to_fp16` | 1 | Removed the local duplicate and kept the shared module. |
| New `fp16_mul_pipe3` was only indirectly covered | 1 | Added direct golden TB over `fp16_mul.hex` and included it in random regression. |
| Root nonlinear/orizuru test commands initially missed dependencies | 1 | Added missing `int_to_fp16.v` / `fp16_minmax_cmp.v` to the compile command and tests passed. |
| `tb_e2e_main_branch` referenced old `mac_tree32` internals | 1 | Updated the TB to use public `in_ready/out_valid/sum_o` handshakes. |
| `tb_e2e_main_branch` could not find `tb/mem/e2e_cp_lut.mem` when run from `sim/` | 1 | Added a `+CP_LUT=...` plusarg with a `../tb/mem/e2e_cp_lut.mem` default and made mismatch fatal. |
| `oasis_top` reduction used the current `cycle_cnt` for histogram reads while LUT data was one cycle delayed | 1 | Registered `reduction_base_q` on `reduction_fire` and fed that delayed base to `pe_line`. |
| `oasis_top` sampled `mac_tree32.sum_o` in the same cycle as `out_valid` | 1 | Delayed the all-PE result valid by one cycle before writeback capture. |
| `argmax` treated +0 as greater than -0 and could run forever for `N=0` | 1 | Added explicit FP16 compare helpers, first-valid tracking, NaN ignore, and zero-length completion. |
| `oasis_top` advanced `cu_sel` on `act_valid` even when `act_ready` was low | 1 | Added `act_fire = act_valid & act_ready` and only advance CU selection on accepted activations. |
| `oasis_top` accepted unsupported `N > PE_LINES` even though no output-channel tiling exists | 1 | Added explicit `32'h8000_0004` unsupported status instead of pretending to complete a larger N. |
| Yosys could not produce real area/timing from `/usr/share/yosys/cells.lib` | 1 | Added a generic-cell count flow and documented that a real Liberty/PDK is needed for area/Fmax. |
| OASIS `index_counter_16` synthesized as a very large 256-bin x 16-input compare/popcount mesh | 1 | Rebuilt it as a sequential ready/valid counter; OASIS smoke still passes. |
| OASIS histogram generated very large mux structures from packed 256-bin update/read interfaces | 1 | Changed clear/accumulate to sequential and reorganized storage as 32 read banks; remaining packed-interface caveat documented. |
| Old OASIS index-counter/histogram packed 256-bin interface still dominated area | 1 | Replaced it with sparse `(bin_idx, count)` events and validated with direct/OASIS smoke tests plus Sky130 Yosys snapshots. |
| `mac_tree32` Sky130 area was initially under-reported by the Yosys parser | 1 | Updated the parser to prefer `Chip area for top module`, giving the full hierarchy area. |
| Full `npu_top_tiny` and `oasis_top_small` monolithic Yosys runs timed out | 1 | Recorded as a flow limitation; use strict elaboration plus block-level synthesis until hierarchical/black-box synthesis is added. |
| Sky130 ABC for `cartesian_product_lut` and `pe_line` timed out at 300s | 1 | Restored generic logs and recorded these as macro/hierarchy candidates. |

## Notes
- Previous smoke test only proved elaboration/basic simulation, not numerical correctness.
- Need avoid claiming high-efficiency synthesis without synthesis reports; can improve structure and flag long combinational FP chains.
