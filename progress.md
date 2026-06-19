# Progress Log

## Session: 2026-06-19

### Phase 33: Hilbert Prefix Partition Pipeline
- **Status:** complete
- Actions taken:
  - Added `rtl/compute/hilbert3d_prefix_partition.v`, including a small
    synchronous SDP RAM, an exact Hilbert-prefix partitioner, and a wrapper
    from quantized xyz stream to partitioned packet buffer.
  - Added `sw/gen_hilbert3d_partition.py` to generate independent Python
    Hilbert-key and prefix-partition golden vectors.
  - Added `tb/hilbert3d_prefix_partition_tb.v` to verify bucket
    `base/end/count` and partitioned packet readback while injecting input
    valid bubbles.
  - Integrated the target into `sim/Makefile`, `sw/run_random_golden.py`, and
    `synth/run_yosys.py`.
  - Updated Hilbert analysis and cycle/golden coverage docs.
- Test results:
  - `make hilbert3d_prefix_partition HILBERT_BITS=4 HILBERT_PREFIX=3 HILBERT_N=64 HILBERT_SEED=101`: PASS, 0 errors.
  - `make hilbert3d_prefix_partition HILBERT_BITS=10 HILBERT_PREFIX=6 HILBERT_N=256 HILBERT_SEED=20260622`: PASS, 0 errors, 1008 TB cycles with injected input bubbles.
  - `iverilog -g2005 -Wall -Itest_vectors -tnull rtl/compute/hilbert3d_pipe.v rtl/compute/hilbert3d_prefix_partition.v tb/hilbert3d_prefix_partition_tb.v`: PASS.
  - `python3 synth/run_yosys.py hilbert3d_prefix_partition`: PASS, 25,294 generic cells, 28,141 wire bits.
  - `python3 synth/run_yosys.py --sky130 --abc hilbert3d_prefix_partition`: PASS, 10,110 cells, area 102,026.601600.
  - `make random_golden RANDOM_TRIALS=1 RANDOM_SEED=20260623 RANDOM_ARGS=--skip-top`: PASS.
- Notes:
  - The implementation is an exact Hilbert-prefix partitioner, not a full
    low-bit sorter inside each bucket. Full total ordering would require
    additional radix passes or a bucket-local sorter.
  - The current Yosys snapshot uses small behavioral memories that are expanded
    structurally; production ASIC integration should bind the packet buffers
    and larger bucket tables to SRAM/register-file macros.

## Session: 2026-06-18

### Phase 29: Multi-Lane Fused Pool Scheduling
- **Status:** complete
- Actions taken:
  - Added `docs/provided_impl_cycle_analysis.md` to estimate the provided
    `op_spool` and `op_layer_norm` cycle models under one-cycle and pipelined
    FP assumptions.
  - Added `rtl/sfu/softmax_pool4_reduce32_stream.v`.
  - Added `tb/softmax_pool4_reduce32_stream_tb.v`.
  - Integrated the new module into `sim/Makefile`, `tb/perf/perf_sfu_tb.v`,
    `sw/run_perf_models.py`, `sw/run_random_golden.py`, and
    `synth/run_yosys.py`.
  - Updated perf docs with the measured cycle model and crossover point.
- Test results:
  - `make softmax_pool4_reduce32_stream SOFTMAX_K=33 SOFTMAX_SEED=20260629`: PASS.
  - Direct golden checks for K=24, K=33, K=128: PASS after switching to
    32 partial accumulators and `--lanes 32` golden order.
  - `make perf_models`: PASS; measured
    `softmax_pool4_reduce32_stream = 0.5K + 337`.
  - Strict active RTL compile with `iverilog -g2005 -Wall`: PASS.
  - `python3 synth/run_yosys.py softmax_pool4_reduce32_stream`: PASS,
    132,239 generic cells, 165,792 wire bits.
  - `make random_golden RANDOM_TRIALS=1 RANDOM_SEED=20260701 RANDOM_ARGS=--skip-top`: PASS.
- Notes:
  - Initial 16-partial attempt was not safe: at 4-lane issue rate, the same
    partial accumulator could be reused before FP32 add writeback. The final
    version uses 32 partials, giving an 8-cycle reuse distance.
  - This improves long-K throughput but raises fixed latency due to serial
    32-way folding. The next optimization should parallelize the fold stage.

### Phase 28: Fused Softmax Pooling
- **Status:** complete
- Actions taken:
  - Found and inspected legacy `/home/PointAcc/softmax/spool.v`.
  - Confirmed it computes a softmax-style pooled scalar
    `sum(exp(A)*B)/sum(exp(A))`, not a full K-output softmax vector.
  - Added `rtl/sfu/softmax_pool_reduce8_stream.v` as a stable ASIC-oriented
    fused primitive:
    `sum(exp(x-max)*v)/sum(exp(x-max))`.
  - Extended `sw/gen_softmax.py` to emit `softmax_v.hex` and
    `softmax_pool_y.hex` with matching 8-lane FP32 reduction order.
  - Added `tb/softmax_pool_reduce8_stream_tb.v`.
  - Integrated the module into `sim/Makefile`, `tb/perf/perf_sfu_tb.v`,
    `sw/run_perf_models.py`, `sw/run_random_golden.py`, and
    `synth/run_yosys.py`.
  - Updated perf docs to explain standalone softmax versus fused pooling.
- Test results:
  - `make softmax_pool_reduce8_stream SOFTMAX_K=7/16/33/128`: PASS, 0 errors.
  - `make perf_models`: PASS; measured `softmax_pool_reduce8_stream = 2K + 169`.
  - Strict active RTL compile with `iverilog -g2005 -Wall`: PASS.
  - `python3 synth/run_yosys.py softmax_pool_reduce8_stream`: PASS,
    33,304 generic cells, 43,860 wire bits.
  - `make random_golden RANDOM_TRIALS=1 RANDOM_SEED=20260627 RANDOM_ARGS=--skip-top`: PASS.
- Notes:
  - Compared to `softmax_reduce8_stream = 3K + 169`, the fused module removes
    the final probability output pass. It is intended for attention/value
    pooling, not for workloads that require materialized probabilities.

## Session: 2026-06-16

### Phase 23: Automated Perf Harness
- **Status:** complete
- Actions taken:
  - Added `tb/perf/perf_sfu_tb.v`.
  - Added `perf_sfu` and `perf_sfu_sweep` targets to `sim/Makefile`.
  - Fixed the monitor to sample after nonblocking assignment settlement so
    registered 1-cycle `done` pulses are counted.
  - Added `docs/perf_harness.md` with measurement definitions and SiLU memory
    assumptions.
- Test results:
  - `make perf_sfu_sweep`: PASS.
  - SiLU measured with async-combinational LUT model:
    - `K=16`: first_y=1, last_y=16, done=17, y_count=16.
    - `K=128`: first_y=1, last_y=128, done=129, y_count=128.
- Error log:
  - Running two `make perf_sfu` commands in parallel corrupted the shared
    `build/perf_sfu.vvp` output. Re-ran via sequential `perf_sfu_sweep`.

### Phase 24: Unified PWL Nonlinear SFU
- **Status:** complete
- Actions taken:
  - Inspected `/home/GQA-LUT` PWL trainer/operator and pretrained JSON files.
  - Added `sw/gen_pwl.py`.
  - Added `rtl/sfu/pwl_activation.v`.
  - Added `tb/pwl_activation_tb.v`.
  - Added `pwl_activation` and `pwl_sweep` targets to `sim/Makefile`.
  - Added `docs/pwl_activation.md`.
- Test results:
  - `make pwl_sweep`: PASS for SiLU, HardSwish, GELU, each `K=1024`,
    `segments=16`, 0 errors.
  - Clean stack strict compile with `iverilog -g2005 -Wall`: PASS.
  - `make silu`: PASS, exact LUT path still works.
  - Direct Yosys generic hierarchy synthesis for `pwl_activation`: PASS,
    738 generic cells including child FP units.
- Errors/fixes:
  - Initial II=1 streaming PWL prototype had valid/data alignment errors between
    the FP32 multiplier and adder pipelines. Replaced it with explicit issue/wait
    states first, matching the existing SFU style, and recorded II=1 as follow-up.
  - Python golden initially used double-precision fused PWL math and showed a
    1-LSB mismatch. Fixed by generating golden with NPU FP32 mul/add/narrow
    ordering.

### Phase 1: Requirements & Discovery
- **Status:** complete
- **Started:** 2026-06-16
- Actions taken:
  - Confirmed prior work only ran smoke/elaboration tests, not golden numerical tests.
  - Cloned `AlwaysAtNeu/atom-npu` to `/tmp/atom-npu`.
  - Inspected atom-npu RTL/test structure and found full common/compute/mem/sfu/top/golden flow.
  - Created file-based planning files.
- Files created/modified:
  - `task_plan.md`
  - `findings.md`
  - `progress.md`

### Phase 2: Import & Structure
- **Status:** complete
- Actions taken:
  - Imported Atom-NPU style RTL directories: `rtl/common`, `rtl/sfu`, `rtl/compute`, `rtl/mem`, `rtl/top`.
  - Imported golden/self-checking infrastructure: `tb`, `sw`, `sim`, `test_vectors`.
  - Modified `sim/Makefile` to use `python3` instead of a missing upstream `.venv` Python path.
- Files created/modified:
  - `rtl/common/*`
  - `rtl/sfu/*`
  - `rtl/compute/*`
  - `rtl/mem/*`
  - `rtl/top/*`
  - `tb/*`
  - `sw/*`
  - `sim/Makefile`
  - `test_vectors/*`

### Phase 3: Syntax & Elaboration
- **Status:** complete
- Actions taken:
  - Ran strict RTL-only elaboration with `iverilog -g2005 -Wall -tnull` over imported common/SFU/compute/mem/top RTL.
  - Removed earlier temporary monolithic `rtl/llm/llm_ops.v` path to avoid duplicate module definitions.
- Files created/modified:
  - Removed `rtl/llm/llm_ops.v`
  - Removed `rtl/llm/README.md`
  - Removed `tb/llm/tb_llm_ops_smoke.v`
  - Removed `tb/llm/Makefile`

### Phase 4: Golden Tests
- **Status:** complete
- Actions taken:
  - Ran primitive golden tests with `make primitives`.
  - Ran `make rsqrt_fp32 rmsnorm layernorm rope silu`.
  - Ran compute/memory tests: `fp16_add`, `fp16_mul_f16`, `matmul`, `eltwise`, `attention`, `systolic_array`, `systolic_matmul`, `axi_reader`, `axi_writer`, `weight_streamer`.
  - Ran `make mlp MLP_ARGS=--synthetic`.
  - Ran `make npu_top NPU_MODEL=tiny NPU_LAYERS=999 NPU_FULL=1`.
- Files created/modified:
  - Generated files under `test_vectors/`
  - Generated files under `sim/build/`

### Phase 5: Delivery
- **Status:** complete
- Actions taken:
  - Prepared final summary for user.
  - Marked plan complete.
- Files created/modified:
  - `task_plan.md`
  - `progress.md`

### Phase 6: Implementation Optimization
- **Status:** complete
- Actions taken:
  - Starting with `rtl/compute/systolic_matmul.v`, targeting `xbuf/wbuf` combinational read warning.
  - Added `FPREP` state and registered FEED inputs (`a_left/w_top`) before enabling the systolic array.
  - Updated `tb/systolic_matmul_tb.v` to pass a 32-bit `N` and only read `N*K` generated weight bytes.
  - Re-ran `make systolic_matmul`: 0 errors, no width/readmemh warnings.
  - Re-ran `make npu_top NPU_MODEL=tiny NPU_LAYERS=999 NPU_FULL=1`: bit-exact pass.
  - Re-ran strict RTL-only `iverilog -g2005 -Wall -tnull`: passed with no warnings.
- Files created/modified:
  - `rtl/compute/systolic_matmul.v`
  - `tb/systolic_matmul_tb.v`

## Test Results
| Test | Input | Expected | Actual | Status |
|------|-------|----------|--------|--------|
| Prior smoke | `make smoke` in `tb/llm` | Elaborates/runs basic instances | Passed before this plan | Informational |
| Primitives | `make primitives` | 0 errors | 0 errors for fp16_mul/fp32_add/fp32_mul/int8_to_fp16/fp16_to_fp32/fp32_to_fp16 | Pass |
| rsqrt/SFU | `make rsqrt_fp32 rmsnorm layernorm rope silu` | 0 errors | 0 errors for all targets | Pass |
| Compute/memory | `make fp16_add fp16_mul_f16 matmul eltwise attention systolic_array systolic_matmul axi_reader axi_writer weight_streamer` | 0 errors | 0 errors for all targets; one width warning and one readmemh short-file warning in systolic_matmul TB | Pass |
| MLP synthetic | `make mlp MLP_ARGS=--synthetic` | 0 errors | 0 errors | Pass |
| npu_top tiny | `make npu_top NPU_MODEL=tiny NPU_LAYERS=999 NPU_FULL=1` | Bit-exact tiny model | 0 bit-mismatches; token got=8 exp=8 | Pass |
| Strict RTL compile | `iverilog -g2005 -Wall -tnull ...` | Elaborates RTL | Passed; warnings for `systolic_matmul` large array reads | Pass with caveat |
| Optimized systolic_matmul | `make systolic_matmul` | 0 errors, clean warnings | 0 errors, no previous warnings | Pass |
| Optimized npu_top tiny | `make npu_top NPU_MODEL=tiny NPU_LAYERS=999 NPU_FULL=1` | Bit-exact tiny model | 0 bit-mismatches; token got=8 exp=8 | Pass |
| Optimized strict compile | `iverilog -g2005 -Wall -tnull ...` | No warnings | Passed with no warnings | Pass |

## Error Log
| Timestamp | Error | Attempt | Resolution |
|-----------|-------|---------|------------|
| 2026-06-16 | Prior answer implied readiness without golden tests | 1 | Corrected scope and began golden integration. |
| 2026-06-16 | `make mlp` default missing `model/qwen2_int8.npz` | 1 | Ran supported synthetic mode: `make mlp MLP_ARGS=--synthetic`, passed. |
| 2026-06-16 | `systolic_matmul` warning: `@*` sensitive to all words in `xbuf/wbuf` | 1 | Recorded synthesis caveat; test still passes. |
| 2026-06-16 | `systolic_matmul_tb` warning: 32-bit `N` port got 16 bits | 1 | Passed `{16'd0, N[15:0]}`. |
| 2026-06-16 | `systolic_matmul_tb` warning: `$readmemh` short file for 64K RAM | 1 | Limited `$readmemh` range to `N*K` generated bytes. |

## 5-Question Reboot Check
| Question | Answer |
|----------|--------|
| Where am I? | Phase 6 complete. |
| Where am I going? | Ready for next optimization target or synthesis flow setup. |
| What's the goal? | Complete reusable LLM inference RTL stack with golden verification. |
| What have I learned? | See findings.md. |
| What have I done? | Imported stack, ran golden tests, optimized systolic_matmul FEED path, reran regressions. |

### Phase 7: ASIC Pipeline Primitives
- **Status:** complete
- Actions taken:
  - Added `rtl/common/fp32_mul_pipe3.v`.
  - Added `rtl/common/fp32_add_pipe4.v`.
  - Added `rtl/common/rsqrt_fp32_pipe.v`.
  - Added self-checking golden TBs for all three pipelined modules.
  - Added `pipe_primitives`, `fp32_mul_pipe3`, `fp32_add_pipe4`, and `rsqrt_fp32_pipe` targets to `sim/Makefile`.
  - Fixed TB drive/capture timing to avoid file-read races on DUT inputs.
  - Added registered output shadowing so `out_valid` is asserted only when `y` is stable for synchronous downstream consumers.
- Test results:
  - `make pipe_primitives`: PASS.
  - `fp32_mul_pipe3`: 20011 vectors, 0 errors.
  - `fp32_add_pipe4`: 25010 vectors, 0 errors.
  - `rsqrt_fp32_pipe`: 20008 vectors, 0 errors.
  - `make primitives rsqrt_fp32 rmsnorm layernorm attention npu_top NPU_MODEL=tiny NPU_LAYERS=999 NPU_FULL=1`: PASS.
  - Strict compile including new modules: PASS with no warnings.

### Phase 8: Softmax & Legacy RTL Audit
- **Status:** complete
- Actions taken:
  - Cloned `SumitSengar47/Softmax-Hardware-Accelerator` to `/tmp/Softmax-Hardware-Accelerator` and inspected its staged fixed-point softmax architecture.
  - Added `rtl/sfu/softmax.v` as a reusable LLM softmax using FP16 inputs, FP32 reductions, exp LUT, and `rsqrt(denom)^2`.
  - Added `sw/gen_softmax.py`, `tb/softmax_tb.v`, and Makefile target `softmax`.
  - Added `rtl/sfu/softmax.v` to the `NPU_RTL` source list.
  - Fixed root legacy strict compilation issues in `gemm_ctrl.v`, `index_counter_16.v`, `histogram_accumulator.v`, `orizuru_forest.v`, `fp16_softmax.v`, `int_to_fp16.v`, `mac_tree32.v`, and `fp16_rmsnorm.v`.
- Test results:
  - `make softmax`: PASS, K=128, 0 errors.
  - `make softmax attention npu_top NPU_MODEL=tiny NPU_LAYERS=999 NPU_FULL=1`: PASS.
  - Clean LLM stack strict compile with `iverilog -g2005 -Wall`: PASS.
  - Root legacy/OASIS strict compile with `iverilog -g2005 -Wall`: PASS, no warnings.
  - Rebuilt and ran `tb/sv/tb_index_counter_16.v`: PASS.
  - Rebuilt and ran `tb/sv/tb_orizuru16.v`: smoke PASS.
- Remaining concerns:
  - Root `mac_tree32`, `fp16_ws_pe`, and old nonlinear units still contain long combinational FP16 paths.
  - Root `gemm_ctrl` is syntactically strict but still not a production memory controller.
  - New `rtl/sfu/softmax.v` is the recommended path for LLM inference; root `fp16_softmax.v` is legacy compatibility only.

### Phase 9: Legacy MAC Pipeline
- **Status:** complete
- Actions taken:
  - Rebuilt `rtl/mac_tree32.v` as a multi-stage FP16 MAC reduction pipeline using `fp16_mul_pipe3_ftz` and `fp16_adder_pipe4_ftz`.
  - Added `in_ready` to `mac_tree32` so accumulator feedback is explicit.
  - Rebuilt `rtl/fp16_ws_pe.v` with pipelined FP16 multiply/add and `in_ready/result_valid`.
  - Updated `rtl/fp16_systolic_array.v` to aggregate PE readiness and result validity.
  - Updated `rtl/pe_line.v` to gate main-branch reads with MAC readiness and align LUT data with histogram output latency.
  - Updated `rtl/oasis_top.v` so reduction advances only when all PE lines are ready.
  - Added `tb/sv/tb_mac_tree32_pipe.v`.
  - Added `tb/sv/tb_fp16_ws_pe_pipe.v`.
- Test results:
  - Root legacy/OASIS strict compile with `iverilog -g2005 -Wall`: PASS, no warnings.
  - Clean LLM strict compile with `iverilog -g2005 -Wall`: PASS, no warnings.
  - `tb_mac_tree32_pipe`: PASS, expected `0x4200`.
  - `tb_fp16_ws_pe_pipe`: PASS, expected `0x3a00`.
  - `tb_index_counter_16`: PASS.
  - `tb_orizuru16`: smoke PASS.
  - `make softmax attention npu_top NPU_MODEL=tiny NPU_LAYERS=999 NPU_FULL=1`: PASS.
- Remaining concerns:
  - Clean `rtl/sfu/rmsnorm.v`, `rtl/sfu/layernorm.v`, and `rtl/sfu/attention.v` still need FSM migration to the pipelined FP32/rsqrt primitives.
  - `rtl/gemm_ctrl.v` remains MVP/TB-oriented and needs real synchronous memory scheduling.

### Phase 10: Pipelined Norm/Attention/Softmax SFUs
- **Status:** complete
- Actions taken:
  - Rebuilt `rtl/sfu/rmsnorm.v` with explicit waits for `fp32_add_pipe4`, `fp32_mul_pipe3`, and `rsqrt_fp32_pipe`.
  - Rebuilt `rtl/sfu/layernorm.v` with explicit waits for pipelined FP32 add/mul/rsqrt operations.
  - Rebuilt `rtl/sfu/attention.v` with explicit waits in score, scale, softmax denom/numer, reciprocal, and output phases.
  - Rebuilt `rtl/sfu/softmax.v` with explicit waits in denom, reciprocal, and output phases.
  - Updated `sim/Makefile` targets to include the pipelined common primitives.
- Test results:
  - Clean LLM strict compile with `iverilog -g2005 -Wall`: PASS, no warnings.
  - `make rmsnorm`: PASS, K=896, 0 errors.
  - `make layernorm`: PASS, K=768, 0 errors.
  - `make attention`: PASS, HD=64 L=8, 0 errors.
  - `make softmax`: PASS, K=128, 0 errors.
  - `make mlp MLP_ARGS=--synthetic`: PASS, 0 errors.
  - `make npu_top NPU_MODEL=tiny NPU_LAYERS=999 NPU_FULL=1`: PASS, 0 bit-mismatches.
- Remaining concerns:
  - The new SFU implementations are latency-safe and more ASIC-friendly, but throughput is conservative because dependent reductions issue one FP operation at a time.
  - Further optimization should add multi-accumulator or tree reductions for large K/HD once the memory schedule is fixed.

### Phase 11: Tensor-Core Management Unit
- **Status:** complete
- Actions taken:
  - Inspected `/tmp/tensor_accelerator/rtl/core/{dma_engine,mac_pe,systolic_array,vector_unit}.v`.
  - Added `rtl/top/llm_core_manager.v` as a ready/done dispatcher for matmul, VPU/SFU, and DMA execution domains.
  - Added `OP_SOFTMAX` and `OP_DMA` to `rtl/common/npu_isa.vh`.
  - Added `tb/llm_core_manager_tb.v` and `sim/Makefile` target `manager`.
- Test results:
  - `make manager`: PASS.
  - Clean LLM strict compile: PASS.
  - `make npu_top NPU_MODEL=tiny NPU_LAYERS=999 NPU_FULL=1`: PASS, bit-exact.

### Phase 12: SFU/VPU Pipeline Cleanup
- **Status:** complete
- Actions taken:
  - Added `rtl/common/fp16_mul_pipe3.v`.
  - Rebuilt `rtl/sfu/eltwise.v` around valid waits for `fp32_add_pipe4` and `fp16_mul_pipe3`.
  - Rebuilt `rtl/sfu/rope.v` around two parallel `fp16_mul_pipe3` instances plus `fp32_add_pipe4`.
  - Updated `sim/Makefile` dependencies for `rope`, `eltwise`, `mlp`, and `npu_top`.
- Test results:
  - `make rope`: PASS, HD=64, 0 errors.
  - `make eltwise ELT_MODE=0`: PASS, K=896, 0 errors.
  - `make eltwise ELT_MODE=1`: PASS, K=896, 0 errors.
  - `make softmax`: PASS, K=128, 0 errors.
  - `make mlp MLP_ARGS=--synthetic`: PASS, 0 errors.
  - `make npu_top NPU_MODEL=tiny NPU_LAYERS=999 NPU_FULL=1`: PASS, bit-exact.
  - Clean LLM and root legacy/OASIS strict compiles: PASS.
- Remaining concerns:
  - The manager is a clean control-plane shell; a future step can wire it directly to shared SRAM/DMA arbiters instead of keeping `npu_top` as the monolithic integration top.
  - Throughput remains scalar for many SFU reductions; next optimization should be lane-parallel reductions and synchronous SRAM read staging.

### Phase 13: Random Golden Regression
- **Status:** complete
- Actions taken:
  - Added `sw/run_random_golden.py`, a sequential random golden regression driver.
  - Added Makefile target `random_golden`.
  - Added direct golden TB `tb/fp16_mul_pipe3_tb.v`.
  - Added Makefile target `fp16_mul_pipe3`.
  - Wired `SILU_SEED`, `ELT_SEED`, and `SYST_SEED` through `sim/Makefile`.
  - Included `fp16_mul_pipe3` and `pipe_primitives` in the random regression preflight.
- Test results:
  - `make random_golden RANDOM_TRIALS=1 RANDOM_SEED=12345 RANDOM_ARGS=--skip-top`: PASS.
  - `make random_golden RANDOM_TRIALS=2 RANDOM_SEED=20260616`: PASS, including tiny `npu_top`.
  - `make fp16_mul_pipe3`: PASS, 8012 vectors, 0 errors.
  - `make random_golden RANDOM_TRIALS=1 RANDOM_SEED=777 RANDOM_ARGS=--skip-top`: PASS.
  - `make random_golden RANDOM_TRIALS=1 RANDOM_SEED=20260617`: PASS, including tiny `npu_top`.
- Remaining concerns:
  - Random golden regression gives much stronger simulation confidence, but it does not replace ASIC synthesis timing reports or formal checks on handshakes.
  - Existing shared `test_vectors` output means random regressions must remain sequential unless the vector infrastructure is namespaced per run.

### Phase 14: Root RTL Archive Audit
- **Status:** complete
- Actions taken:
  - Inventoried root-level `rtl/*.v` and `rtl/*.sv`.
  - Moved stale duplicate `rtl/fp16_rmsnorm_pipelined_v2.sv` into `rtl/archive/legacy_snapshots/`.
  - Added `rtl/archive/README.md`.
  - Added `rtl/ROOT_RTL_ARCHIVE.md` with active/archived status for every root RTL file.
  - Updated `tb/sv/tb_e2e_main_branch.v` to use `mac_tree32` public `in_ready/out_valid` handshakes rather than old internal implementation signals.
- Test results:
  - Root/OASIS strict compile: PASS, no warnings.
  - Clean LLM strict compile: PASS, no warnings.
  - `tb_pipe_golden`: PASS.
  - `tb_nonlinear`: PASS.
  - `tb_mac_tree32_pipe`: PASS.
  - `tb_fp16_ws_pe_pipe`: PASS.
  - `tb_index_counter_16`: PASS.
  - `tb_orizuru16`: smoke PASS.
  - `tb_concat_unit`: PASS.

### Phase 15: Root Duplicate Replacement Cleanup
- **Status:** complete
- Actions taken:
  - Confirmed the named root/OASIS files (`mac_tree32`, `int_to_fp16`, `orizuru16`, `orizuru_forest`, `pe_line`, `index_counter_16`, `histogram_accumulator`) are optimized active compatibility modules, not stale duplicates.
  - Archived legacy root nonlinear modules that have clean LLM replacements under `rtl/sfu`.
  - Kept active OASIS infrastructure in place until the next categorization pass.
- Test results:
  - active root/OASIS strict compile: PASS.
  - clean LLM strict compile: PASS.
  - `make random_golden RANDOM_TRIALS=1 RANDOM_SEED=271828 RANDOM_ARGS=--skip-top`: PASS.
  - focused OASIS smoke tests: PASS.

### Phase 16: OASIS Categorization Cleanup
- **Status:** complete
- Actions taken:
  - Re-scanned duplicate basenames and module names.
  - Moved active OASIS files from `rtl/` root into:
    - `rtl/common/oasis`
    - `rtl/compute/oasis`
    - `rtl/top/oasis`
  - Added `oasis_strict` and `oasis_smoke` targets to `sim/Makefile`.
  - Updated `tb/sv/tb_e2e_main_branch.v` with a `+CP_LUT=...` path override, a `sim/`-safe default path, and fatal mismatch handling.
  - Updated archive and root RTL documentation for the categorized layout.
- Test results:
  - `make oasis_smoke`: PASS.
  - clean LLM strict compile with `iverilog -g2005 -Wall`: PASS.
  - `make random_golden RANDOM_TRIALS=1 RANDOM_SEED=161803 RANDOM_ARGS=--skip-top`: PASS.
- Remaining note:
  - The only intentional same-basename active duplicate is `fp16_mul.v`, separated as `rtl/common/fp16_mul.v` for clean LLM and `rtl/common/oasis/fp16_mul.v` for OASIS compatibility.
  - `tb_fp16_arith`: PASS.
  - `tb_fp16_minmax_cmp`: PASS.
  - `tb_e2e_main_branch`: PASS, final output `0x4b40`.
  - `make random_golden RANDOM_TRIALS=1 RANDOM_SEED=314159 RANDOM_ARGS=--skip-top`: PASS.
- Remaining concerns:
  - The active root-level `.v` files are kept for compatibility instead of moved into subdirectories. Moving them would require updating legacy TB include/source lists.
  - Root `gemm_ctrl.v` remains syntax-clean but MVP/TB-oriented.
  - Clean LLM stack remains the preferred path for LLM inference operators.

### Phase 15: Root Duplicate Replacement Cleanup
- **Status:** complete
- Actions taken:
  - Re-checked the user-named root modules: `mac_tree32`, `int_to_fp16`, `orizuru16`, `orizuru_forest`, `pe_line`, `index_counter_16`, and `histogram_accumulator`.
  - Confirmed those modules are active optimized OASIS/root modules and cannot be removed without breaking `pe_line` / `oasis_top` / focused root tests.
  - Archived root nonlinear files that have better clean LLM replacements:
    - `fp16_rmsnorm.v`
    - `fp16_rope.v`
    - `fp16_silu.v`
    - `fp16_softmax.v`
    - `fp16_exp.v`
    - `fp16_reciprocal.v`
  - Updated `rtl/ROOT_RTL_ARCHIVE.md` and `rtl/archive/README.md`.
- Test results:
  - active root/OASIS strict compile: PASS, no warnings.
  - clean LLM strict compile: PASS, no warnings.
  - `make random_golden RANDOM_TRIALS=1 RANDOM_SEED=271828 RANDOM_ARGS=--skip-top`: PASS.
  - `tb_pipe_golden`: PASS, 61 pass / 0 fail.
  - `tb_mac_tree32_pipe`: PASS.
  - `tb_index_counter_16`: PASS.
  - `tb_e2e_main_branch`: PASS, final `0x4b40`.
  - `tb_orizuru16`: smoke PASS.
- Remaining concerns:
  - `gemm_ctrl.v` is still MVP/TB-oriented.
  - Root/OASIS modules now have a cleaner active set, but clean LLM subdirectories remain the recommended inference stack.

### Phase 17: OASIS Top Main-Branch Closure
- **Status:** complete
- Actions taken:
  - Added top-level `wbuf_cfg_*` inputs to `rtl/top/oasis/oasis_top.v` and wired them into each categorized OASIS `pe_line`.
  - Stored `lut_cfg_*` activation centroid, activation boundary, and weight codebook writes in packed top-level registers for clustering/dequant use.
  - Changed nonzero `cmd_outlier_k` handling from silent ignore to explicit unsupported status.
  - Added main-branch writeback: all PE-line main results are packed into `mem_wr_data` after final reduction and held until `mem_wr_grant`.
  - Fixed `rtl/compute/oasis/pe_line.v` frontend timing so weight-buffer synchronous read, concat, and index counting have explicit valid staging.
  - Added `S_INDEX_COUNT` drain time in `oasis_top` before reduction.
  - Registered the reduction base to align delayed LUT batch data with histogram batch reads.
  - Delayed all-PE result valid before writeback capture so registered MAC outputs are sampled after they update.
  - Added `tb/sv/tb_oasis_top_main_smoke.v` and included it in `make oasis_smoke`.
- Test results:
  - `make oasis_smoke`: PASS, including the new `tb_oasis_top_main_smoke`.
  - `make random_golden RANDOM_TRIALS=1 RANDOM_SEED=424242 RANDOM_ARGS=--skip-top`: PASS.
- Remaining concerns:
  - `oasis_top` now has a working minimal main-branch path, but `mem_rd_*` scheduling and outlier compensation are still incomplete.
  - A randomized full top-level golden test against `tb/python/oasis_golden.py` is still needed for full OASIS confidence.

### Phase 18: Argmax Robustness
- **Status:** complete
- Actions taken:
  - Updated `rtl/sfu/argmax.v` with explicit FP16 helper functions for NaN, zero, and ordered greater-than comparison.
  - Added `max_valid` so leading NaNs do not prevent later valid values, including `-Inf`, from being selected.
  - Added `N=0` immediate completion behavior.
  - Added direct self-checking `tb/argmax_tb.v`.
  - Added `argmax` target to `sim/Makefile`.
  - Added `make argmax` to `sw/run_random_golden.py` preflight.
- Test results:
  - `make argmax`: PASS.
  - clean LLM strict compile with `iverilog -g2005 -Wall`: PASS.
  - `make random_golden RANDOM_TRIALS=1 RANDOM_SEED=515151 RANDOM_ARGS=--skip-top`: PASS.
- Remaining note:
  - The direct TB uses a combinational array read like `npu_top`; synchronous SRAM integration should add an address/data valid stage.

### Phase 19: OASIS Top Boundary and Handshake Cleanup
- **Status:** complete
- Actions taken:
  - Re-analyzed `rtl/top/oasis/oasis_top.v` as a single-tile OASIS main-branch controller.
  - Fixed activation dispatch so `cu_sel` advances only on `act_valid & act_ready`.
  - Kept the top honest about unsupported paths by rejecting:
    - nonzero `cmd_outlier_k` with `32'h8000_0002`;
    - invalid `cmd_K` with `32'h8000_0003`;
    - `cmd_N == 0` or `cmd_N > PE_LINES` with `32'h8000_0004`.
  - Extended `tb/sv/tb_oasis_top_main_smoke.v` to test unsupported outlier and unsupported N status paths.
- Test results:
  - `make oasis_strict`: PASS.
  - `make oasis_smoke`: PASS.
  - `make random_golden RANDOM_TRIALS=1 RANDOM_SEED=616161 RANDOM_ARGS=--skip-top`: PASS.
- Remaining concerns:
  - `oasis_top` still implements one output-channel tile only; multi-tile N scheduling, memory reads, and outlier compensation remain to be added.

### Phase 20: Yosys Synthesis Snapshot and OASIS Area Cleanup
- **Status:** complete
- Actions taken:
  - Installed Yosys/ABC through apt.
  - Added `synth/run_yosys.py` and `synth/README.md`.
  - Ran generic-cell synthesis snapshots for `argmax`, OASIS `index_counter_16`, OASIS `mac_tree32`, and scaled-down histogram/index-counter variants.
  - Rebuilt `rtl/compute/oasis/index_counter_16.v` as a ready/valid sequential counter instead of a full parallel compare/popcount mesh.
  - Updated `rtl/compute/oasis/pe_line.v` and `rtl/top/oasis/oasis_top.v` to propagate index-counter/histogram backpressure.
  - Rebuilt `rtl/compute/oasis/histogram_accumulator.v` with sequential clear/accumulate and 32-bank read organization.
- Synthesis snapshot:
  - `argmax`: 1,213 generic cells.
  - `oasis_index_counter16`: 29,987 generic cells after sequentialization.
  - `oasis_mac_tree32`: 94,598 generic cells.
  - `oasis_index_counter16_small`: 988 generic cells.
  - `oasis_histogram_small`: 1,348 generic cells.
- Test results:
  - `make oasis_strict`: PASS.
  - `make oasis_smoke`: PASS.
  - `make random_golden RANDOM_TRIALS=1 RANDOM_SEED=717171 RANDOM_ARGS=--skip-top`: PASS.
- Remaining concerns:
  - The installed generic Yosys library has no real area/timing arcs, so reports are cell-count proxies only.
  - Default histogram synthesis is still heavy due to the packed 256-bin interface; next step is a sparse event-stream or banked SRAM protocol.

### Phase 21: Sparse Histogram Event Stream and Sky130 Baseline
- **Status:** complete
- Actions taken:
  - Replaced the packed 256-bin `index_counter_16 -> histogram_accumulator` local-count bus with sparse `(bin_idx, count)` ready/valid events.
  - Updated `rtl/compute/oasis/pe_line.v` to propagate event/histogram backpressure.
  - Fixed `pe_line` to instantiate 32 histogram read banks for the `mac_tree32` reduction path, rather than the old single-bank MVP configuration.
  - Changed histogram bank/row decode from dynamic `%` and `/` to static bit slicing for the 256-bin/32-lane layout.
  - Downloaded `synth/lib/sky130_fd_sc_hd__tt_025C_1v80.lib`.
  - Added `--sky130` and `--liberty` to `synth/run_yosys.py`.
  - Fixed Yosys area parsing so full hierarchy area is reported for module-based designs such as `mac_tree32`.
- Test results:
  - `iverilog -g2012` sparse `tb_index_counter_16`: PASS.
  - `iverilog -g2012` `tb_oasis_top_main_smoke`: PASS.
  - Full OASIS RTL `iverilog -g2012 -Wall -tnull`: PASS.
  - small Yosys sanity: `oasis_index_counter16_small` PASS, `oasis_histogram_small` PASS.
- Sky130 Yosys baseline:
  - `oasis_index_counter16`: 368 mapped cells, area 6042.044800.
  - `oasis_histogram`: 24,681 mapped cells, area 212935.472000.
  - `oasis_mac_tree32`: 61,484 mapped cells, area 503510.406400.
- Remaining concerns:
  - These are liberty-mapped synthesis snapshots, not placed-and-routed timing closure.
  - Histogram is still flop/register-file based. A real ASIC backend should use banked SRAM/register-file macros or an explicitly slower reduction schedule if area is more important than one-batch-per-cycle readout.
  - Generic `oasis_pe_line/oasis_top_small` synthesis was interrupted after several minutes; split/constraint-aware top synthesis remains a follow-up.

### Phase 22: Full Active RTL Synthesis Audit
- **Status:** complete
- Actions taken:
  - Extended `synth/run_yosys.py` with target groups for clean common, SFU, compute, mem, OASIS common, OASIS compute, and top-control modules.
  - Added a tiny `npu_top_tiny` target for top-level hierarchy experiments.
  - Updated `synth/README.md` with group usage and top-level caveats.
  - Re-ran strict elaboration for clean and OASIS active RTL sets.
  - Ran generic Yosys synthesis for active child/block targets.
  - Ran Sky130 Yosys/ABC snapshots for representative common, SFU, compute, mem, and OASIS hotspots.
- Strict elaboration:
  - Clean stack with `npu_top`: PASS.
  - OASIS stack with `oasis_top`: PASS.
- Generic synthesis:
  - All active child/block targets pass.
  - Largest generic hotspots observed:
    - `oasis_orizuru_forest`: 1,781,327 cells.
    - `oasis_pe_line`: 356,323 cells.
    - `oasis_cartesian_product_lut`: 311,242 cells.
    - `attention`: 167,066 cells.
    - `oasis_mac_tree32`: 94,598 cells.
    - `oasis_histogram`: 52,038 cells.
- Sky130 snapshots:
  - `attention`: area 864211.347199.
  - `oasis_mac_tree32`: area 503510.406400.
  - `oasis_histogram`: area 212935.472000.
  - `systolic_matmul`: area 167529.424000.
  - `layernorm`: area 148921.577600.
  - `rmsnorm`: area 138659.235200.
  - `softmax`: area 128540.780800.
  - `rsqrt_fp32_pipe`: area 61431.417600.
- Histogram decode note:
  - Current decode is not dynamic `%`/`/`.
  - For 256 bins and 32 read banks, `bank=bin[4:0]`, `row=bin[7:5]`.
  - This keeps the decode as static wiring/mux selection and avoids synthesized divider/modulo logic.
- Remaining concerns:
  - `npu_top_tiny` and `oasis_top_small` monolithic Yosys runs timed out at 240 seconds, despite passing elaboration.
  - Sky130 ABC for `oasis_cartesian_product_lut` and `oasis_pe_line` timed out at 300 seconds. Generic synthesis passes, but Sky130 mapping should use hierarchy/black boxes or macro replacement.
  - `rtl/archive` remains excluded from active synthesis by design.

### Phase 25: GQA-LUT Integer PWL Path
- **Status:** complete
- Actions taken:
  - Added `sw/gen_pwl_int.py` for GQA-LUT-style int8 plus power-of-two scale PWL coefficients.
  - Added `rtl/sfu/pwl_activation_int.v`, a 3-stage valid-pipelined fixed-point PWL SFU with one signed multiply and one signed add.
  - Added `tb/pwl_activation_int_tb.v` and Makefile targets `pwl_int` / `pwl_int_sweep`.
  - Updated `docs/pwl_activation.md` with FP32-PWL versus INT-PWL semantics and synthesis notes.
- Golden tests:
  - `make pwl_int_sweep`: PASS.
  - Covered SiLU/GELU/HardSwish with random int8 vectors and edge values.
  - Additional `make pwl_int PWL_INT_ACT=gelu PWL_INT_K=257 PWL_INT_SEGMENTS=16 PWL_INT_POWER=5 PWL_INT_SEED=42`: PASS.
- Compile/synthesis:
  - `iverilog -g2012 -Wall -Itest_vectors -Irtl/common -tnull rtl/common/*.v rtl/sfu/*.v rtl/compute/*.v rtl/mem/*.v rtl/top/*.v`: PASS.
  - `iverilog -g2005 -Wall -Itest_vectors -tnull rtl/sfu/pwl_activation_int.v tb/pwl_activation_int_tb.v`: PASS.
  - Generic Yosys for `pwl_activation_int`: PASS, 160 generic cells, including 1 `$mul` and 24 `$adff`.
  - Sky130 ABC quick snapshot: PASS, 1709 mapped cells, reported combinational area `9983.324800`; DFF cells remain internal `$_DFF_*` in this quick flow, so the area is a proxy.
- Error evaluation:
  - Added `sw/eval_pwl_error.py` and `make pwl_error`.
  - Upgraded `make pwl_error` to use exact all-256 int8 points by default and emit `docs/pwl_error_analysis.md`.
  - `make pwl_error`: PASS.
  - Best INT 16-segment MSE among evaluated `power_bit` values: SiLU `5.80466540e-05` at `power_bit=5`, GELU `9.05540900e-06` at `power_bit=4`, HardSwish `9.12240810e-06` at `power_bit=4`.

### Phase 26: Unified Perf Cycle Models
- **Status:** complete
- Actions taken:
  - Extended `tb/perf/perf_sfu_tb.v` to cover `embed`, `argmax`, `pwl_activation`, and `pwl_activation_int`.
  - Added `sw/run_perf_models.py` and Makefile target `perf_models`.
  - Updated `docs/perf_harness.md` and generated `docs/perf_cycle_models.md`.
- Validation:
  - `make perf_sfu_sweep`: PASS.
  - `make perf_models`: PASS.
- Measured done-cycle models under the current combinational-memory testbench:
  - `silu`: `K + 1`.
  - `embed`: `K + 1`.
  - `argmax`: `K + 1`.
  - `eltwise_add`: `7K + 1`.
  - `eltwise_mul`: `5K + 1`.
  - `rope`: `12HD + 1`.
  - `rmsnorm`: `13K + 95`.
  - `layernorm`: `27K + 114`.
  - `softmax`: `28K + 88`.
  - `pwl_activation`: `13K + 1`.
  - `pwl_activation_int`: `K + 4`.

### High-Throughput PWL Stream Variant
- **Status:** complete
- Actions taken:
  - Added `rtl/sfu/pwl_activation_stream.v`, a tag-aligned streaming FP PWL variant.
  - Added `tb/pwl_activation_stream_tb.v` and Makefile target `pwl_activation_stream`.
  - Added perf harness OP=10 and included it in `make perf_models`.
- Validation:
  - `make pwl_activation_stream PWL_ACT=silu PWL_K=1024 PWL_SEGMENTS=16 PWL_SEED=0`: PASS.
  - `make pwl_activation_stream PWL_ACT=hswish PWL_K=1024 PWL_SEGMENTS=16 PWL_SEED=1`: PASS.
  - `make pwl_activation_stream PWL_ACT=gelu PWL_K=1024 PWL_SEGMENTS=16 PWL_SEED=2`: PASS.
  - Active RTL elaboration with `iverilog -g2012 -Wall -Itest_vectors -Irtl/top -Irtl/common -tnull ...`: PASS.
  - `make perf_models`: PASS.
- Measured cycle improvement:
  - Conservative FP PWL: `13K + 1`, II=13.
  - Streaming FP PWL: `K + 12`, II=1.

### High-Throughput RMSNorm Output Variant
- **Status:** complete
- Actions taken:
  - Added `rtl/sfu/rmsnorm_stream.v`, preserving reduction/scalar setup but streaming the output normalization pass.
  - Added `tb/rmsnorm_stream_tb.v` and Makefile target `rmsnorm_stream`.
  - Added perf harness OP=11 and included it in `make perf_models`.
- Validation:
  - `make rmsnorm_stream RMS_K=16 RMS_SEED=3`: PASS.
  - `make rmsnorm_stream RMS_K=64 RMS_SEED=4`: PASS.
  - Active RTL elaboration with `iverilog -g2012 -Wall -Itest_vectors -Irtl/top -Irtl/common -tnull ...`: PASS.
  - `make perf_models`: PASS.
- Measured cycle improvement:
  - Conservative RMSNorm: `13K + 95`, output II=6.
  - Streaming RMSNorm output: `8K + 100`, output II=1.
  - Remaining `7K` term is the serial sum-of-squares reduction pass.

### Phase 27: High-Throughput SFU Stream Variants
- **Status:** complete
- Actions taken:
  - Added `rtl/sfu/layernorm_stream.v`, preserving LayerNorm reduction/scalar setup while streaming the output subtract/normalize pass.
  - Added `tb/layernorm_stream_tb.v` and Makefile target `layernorm_stream`.
  - Added `rtl/sfu/eltwise_stream.v`, registering operands before the FP pipes so add/mul can issue one element per cycle.
  - Added `tb/eltwise_stream_tb.v` and Makefile target `eltwise_stream`.
  - Added `rtl/sfu/rope_stream.v`, registering RoPE operands and streaming two FP16 multiply pipes into one FP32 add pipe.
  - Added `tb/rope_stream_tb.v`, Makefile target `rope_stream`, and random golden coverage.
  - Added `rtl/sfu/softmax_stream.v`, preserving max/denominator/recriprocal ordering while streaming the final output pass.
  - Added `tb/softmax_stream_tb.v`, Makefile target `softmax_stream`, and random golden coverage.
  - Added `rtl/sfu/rmsnorm_reduce8_stream.v`, changing RMSNorm reduction to 8 interleaved FP32 partial accumulators.
  - Extended `sw/gen_rmsnorm.py` with `--lanes` so the alternate reduction order has its own bit-exact golden vectors.
  - Added `tb/rmsnorm_reduce8_stream_tb.v`, Makefile target `rmsnorm_reduce8_stream`, and random golden coverage.
  - Added `rtl/sfu/layernorm_reduce8_stream.v`, using two FP32 add pipes for 8-lane `sum(x)` and `sum(x^2)` reductions.
  - Extended `sw/gen_layernorm.py` with `--lanes` and added `tb/layernorm_reduce8_stream_tb.v`.
  - Added `rtl/sfu/softmax_reduce8_stream.v`, using 8 denominator partial sums plus streamed output.
  - Extended `sw/gen_softmax.py` with `--lanes` and added `tb/softmax_reduce8_stream_tb.v`.
  - Extended `tb/perf/perf_sfu_tb.v`, `sw/run_perf_models.py`, `docs/perf_harness.md`, and `docs/perf_cycle_breakdown.md`.
- Validation:
  - `make layernorm_stream LN_K=16 LN_SEED=5`: PASS.
  - `make layernorm_stream LN_K=64 LN_SEED=6`: PASS.
  - `make layernorm_stream LN_K=127 LN_SEED=7`: PASS.
  - `make eltwise_stream ELT_K=64 ELT_MODE=0 ELT_SEED=8`: PASS.
  - `make eltwise_stream ELT_K=64 ELT_MODE=1 ELT_SEED=9`: PASS.
  - `make eltwise_stream ELT_K=257 ELT_MODE=0 ELT_SEED=10`: PASS.
  - `make eltwise_stream ELT_K=257 ELT_MODE=1 ELT_SEED=11`: PASS.
  - `make rope_stream ROPE_HD=16 ROPE_POS=31 ROPE_SEED=12`: PASS.
  - `make rope_stream ROPE_HD=32 ROPE_POS=17 ROPE_SEED=13`: PASS.
  - `make rope_stream ROPE_HD=64 ROPE_POS=409 ROPE_SEED=14`: PASS.
  - `make rope_stream ROPE_HD=8 ROPE_POS=3 ROPE_SEED=15`: PASS.
  - `make softmax_stream SOFTMAX_K=8 SOFTMAX_SEED=16`: PASS.
  - `make softmax_stream SOFTMAX_K=16 SOFTMAX_SEED=17`: PASS.
  - `make softmax_stream SOFTMAX_K=33 SOFTMAX_SEED=18`: PASS.
  - `make softmax_stream SOFTMAX_K=64 SOFTMAX_SEED=19`: PASS.
  - `make rmsnorm_reduce8_stream RMS_K=16 RMS_SEED=20`: PASS.
  - `make rmsnorm_reduce8_stream RMS_K=64 RMS_SEED=21`: PASS.
  - `make rmsnorm_reduce8_stream RMS_K=257 RMS_SEED=22`: PASS.
  - `make rmsnorm_reduce8_stream RMS_K=896 RMS_SEED=23`: PASS.
  - `make layernorm_reduce8_stream LN_K=16 LN_SEED=24`: PASS.
  - `make layernorm_reduce8_stream LN_K=64 LN_SEED=25`: PASS.
  - `make layernorm_reduce8_stream LN_K=127 LN_SEED=26`: PASS.
  - `make layernorm_reduce8_stream LN_K=768 LN_SEED=27`: PASS.
  - `make softmax_reduce8_stream SOFTMAX_K=8 SOFTMAX_SEED=28`: PASS.
  - `make softmax_reduce8_stream SOFTMAX_K=16 SOFTMAX_SEED=29`: PASS.
  - `make softmax_reduce8_stream SOFTMAX_K=33 SOFTMAX_SEED=30`: PASS.
  - `make softmax_reduce8_stream SOFTMAX_K=128 SOFTMAX_SEED=31`: PASS.
  - `make perf_models`: PASS.
  - Active RTL strict elaboration with `iverilog -g2012 -Wall -Itest_vectors -Irtl/top -Irtl/common -tnull ...`: PASS.
  - `python3 synth/run_yosys.py layernorm_stream eltwise_stream`: PASS.
  - `python3 synth/run_yosys.py rope_stream`: PASS.
  - `python3 synth/run_yosys.py softmax_stream`: PASS.
  - `python3 synth/run_yosys.py rmsnorm_reduce8_stream`: PASS.
  - `python3 synth/run_yosys.py layernorm_reduce8_stream`: PASS.
  - `python3 synth/run_yosys.py softmax_reduce8_stream`: PASS.
  - `make random_golden RANDOM_TRIALS=1 RANDOM_SEED=20260618 RANDOM_ARGS=--skip-top`: PASS.
  - `make random_golden RANDOM_TRIALS=1 RANDOM_SEED=20260619 RANDOM_ARGS=--skip-top`: PASS.
  - `make random_golden RANDOM_TRIALS=1 RANDOM_SEED=20260620 RANDOM_ARGS=--skip-top`: PASS.
  - `make random_golden RANDOM_TRIALS=1 RANDOM_SEED=20260621 RANDOM_ARGS=--skip-top`: PASS.
  - `make random_golden RANDOM_TRIALS=1 RANDOM_SEED=20260622 RANDOM_ARGS=--skip-top`: PASS.
- Measured cycle improvement:
  - Conservative LayerNorm: `27K + 114`, output II=13.
  - Streaming LayerNorm output: `15K + 125`, output II=1.
  - Conservative eltwise add/mul: `7K + 1` / `5K + 1`.
  - Streaming eltwise add/mul: `K + 7` / `K + 5`, both II=1.
  - Conservative RoPE: `12HD + 1`.
  - Streaming RoPE: `HD + 11`, II=1.
  - Conservative Softmax: `28K + 88`.
  - Streaming Softmax output: `16K + 100`, output II=1.
  - RMSNorm with 8-way streamed reduction: `2K + 162`, reduction/output II=1.
  - LayerNorm with 8-way streamed reductions: `2K + 187`, reduction/output II=1.
  - Softmax with 8-way denominator reduction: `3K + 169`, denominator/output II=1.
- Generic synthesis snapshot:
  - `layernorm_stream`: 24,686 cells, 35,877 wire bits.
  - `eltwise_stream`: 5,697 cells, 7,631 wire bits.
  - `rope_stream`: 7,304 cells, 9,939 wire bits.
  - `softmax_stream`: 20,711 cells, 29,857 wire bits.
  - `rmsnorm_reduce8_stream`: 24,624 cells, 35,418 wire bits.
  - `layernorm_reduce8_stream`: 33,615 cells, 45,436 wire bits.
  - `softmax_reduce8_stream`: 27,077 cells, 36,846 wire bits.

### Phase 30: Direct Reciprocal for Softmax Pooling
- **Status:** complete
- Actions taken:
  - Added `rtl/common/fp32_recip_pipe.v`, a Newton-Raphson FP32 reciprocal for positive denominators using the common `x0 = 48/17 - (32/17)D`, `x_{n+1}=x_n(2-Dx_n)` form.
  - Fixed reciprocal pipe result alignment by adding explicit capture states after pipelined FP add/mul `out_valid`.
  - Added `tb/fp32_recip_pipe_tb.v` and `fp32_recip` vectors in `sw/gen_vectors.py`.
  - Updated `sim/Makefile` and `synth/run_yosys.py` so reciprocal is part of pipe primitive tests, perf builds, and synthesis targets.
  - Replaced softmax-pool reciprocal computation from `rsqrt(denom)^2` to direct `fp32_recip_pipe`.
  - Updated `sw/gen_softmax.py` so fused pool golden vectors use the same reciprocal NR model.
- Validation:
  - `make fp32_recip_pipe`: PASS, 20011 vectors, 0 errors.
  - `make softmax_pool_reduce8_stream SOFTMAX_K=33 SOFTMAX_SEED=7`: PASS.
  - `make softmax_pool4_reduce32_stream SOFTMAX_K=33 SOFTMAX_SEED=7`: PASS.
  - `iverilog -g2005 -Wall -tnull ... fp32_recip_pipe.v softmax_pool*_stream.v`: PASS.
  - `python3 synth/run_yosys.py fp32_recip_pipe softmax_pool_reduce8_stream softmax_pool4_reduce32_stream`: PASS.
  - `make random_golden RANDOM_TRIALS=2 RANDOM_SEED=20260618`: PASS.
- Measured cycle impact:
  - `softmax_pool_reduce8_stream`: normal-data model is `2K + 185`.
  - `softmax_pool4_reduce32_stream`: normal-data model is `0.5K + 353`.
  - Earlier `2K + 86` / `0.5K + 254` numbers came from the perf harness initializing the exp LUT as `lut[i]=i`, which could drive the reciprocal input onto a special fast path. `tb/perf/perf_sfu_tb.v` now initializes the exp LUT to normal `1.0`.
  - K=128 measured done cycles after the perf fix: pool8 = 441, pool4 = 417.
- Generic synthesis snapshot:
  - `fp32_recip_pipe`: 9,879 cells, 14,102 wire bits.
  - `softmax_pool_reduce8_stream`: 33,343 cells, 43,864 wire bits.
  - `softmax_pool4_reduce32_stream`: 132,278 cells, 165,800 wire bits.
- Design note:
  - The 32 partial accumulators are not mathematically required. They avoid read-after-write hazards when issuing four elements per cycle into multi-cycle FP adders. A single accumulator would need to wait for each add result before issuing the next dependent add, dropping throughput toward one element per FP-adder latency. The remaining large fixed term is mostly from serially folding those 32 partials; the next optimization should use a tree or staged fold.

### Phase 31: Cycle-List Golden Recheck
- **Status:** complete
- Actions taken:
  - Added standalone `tb/embed_tb.v` for embedding row gather.
  - Added `make embed` and included it in `sw/run_random_golden.py` preflight.
  - Updated `docs/current_cycle_list.md` with current golden coverage.
- Validation:
  - `make random_golden RANDOM_TRIALS=2 RANDOM_SEED=20260619`: PASS.
  - `make embed`: PASS, 0 errors.
  - `make rmsnorm_stream RMS_K=64 RMS_SEED=401`: PASS.
  - `make layernorm_stream LN_K=96 LN_SEED=402`: PASS.
  - `make eltwise_stream ELT_K=65 ELT_MODE=0/1`: PASS.
  - `make pwl_activation_stream PWL_ACT=silu/gelu PWL_K=257`: PASS.
  - `make pwl_int PWL_INT_ACT=hswish PWL_INT_K=257`: PASS.
  - `make primitives && make fp16_add && make fp16_mul_f16`: PASS.
  - `make pwl_activation PWL_ACT=silu/hswish/gelu PWL_K=257`: PASS.
  - `make random_golden RANDOM_TRIALS=1 RANDOM_SEED=20260620 RANDOM_ARGS=--skip-top`: PASS, including new `embed` preflight.

### Phase 32: 3D Point-Cloud Hilbert Encoder
- **Status:** complete
- Actions taken:
  - Added `rtl/compute/hilbert3d_pipe.v` from the user-provided Hilbert encoder structure.
  - Added input and output staging so `valid_o/h_o/meta_o` are stable and aligned from the first accepted point after reset.
  - Added `sw/gen_hilbert3d.py`, an independent Python golden model for 3D Axes-to-Transpose Hilbert coding.
  - Added `tb/hilbert3d_pipe_tb.v` with boundary/random point checks and periodic `ce=0` stall coverage.
  - Added `make hilbert3d_pipe`, a Yosys target, current cycle-list documentation, and random-regression preflight coverage.
- Validation:
  - `make hilbert3d_pipe HILBERT_BITS=4 HILBERT_N=512 HILBERT_SEED=11`: PASS, 520 vectors, 0 errors.
  - `make hilbert3d_pipe HILBERT_BITS=10 HILBERT_N=4096 HILBERT_SEED=20260619`: PASS, 4104 vectors, 0 errors.
  - `make hilbert3d_pipe HILBERT_BITS=12 HILBERT_N=2048 HILBERT_SEED=12345`: PASS, 2056 vectors, 0 errors.
  - `iverilog -g2005 -Wall -Itest_vectors -tnull rtl/compute/hilbert3d_pipe.v tb/hilbert3d_pipe_tb.v`: PASS.
  - `python3 synth/run_yosys.py hilbert3d_pipe`: PASS, 1,867 generic cells, 3,647 wire bits.
  - `python3 synth/run_yosys.py --sky130 --abc hilbert3d_pipe`: PASS, 1,472 cells, area 22,131.225600.
  - `make random_golden RANDOM_TRIALS=1 RANDOM_SEED=20260621 RANDOM_ARGS=--skip-top`: PASS, including Hilbert preflight.
- Cycle/throughput:
  - Latency: `BITS + 2` cycles when `ce=1`.
  - Throughput: one point per cycle when `ce=1`.
  - The TB treats `ce=0` as backpressure/hold and only consumes output when `ce && valid_o`.
