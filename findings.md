# Findings & Decisions

## Phase 23 Perf Harness Findings
- Added `tb/perf/perf_sfu_tb.v`, a simulation-only SFU performance harness.
- Added `sim/Makefile` targets:
  - `perf_sfu`
  - `perf_sfu_sweep`
- Measurement definition:
  - cycle deltas are from the accepted `start` clock edge to post-NBA sampled
    `first_y_we`, `last_y_we`, and `done`.
  - the monitor samples at `posedge clk; #1`, so 1-cycle registered `done`
    pulses are observed correctly.
- Current harness memory model is explicitly `async_comb_lut`, matching existing
  golden testbenches that use continuous assignments such as
  `assign lut_data = lut[lut_addr]`.
- SiLU cycle result is now measured, not guessed:
  - `K=16`: first output at cycle 1, last output at cycle 16, done at cycle 17.
  - `K=128`: first output at cycle 1, last output at cycle 128, done at cycle 129.
- This SiLU result is precise for the current RTL/testbench combination only.
  It is not a zero-latency SRAM/ROM claim. An ASIC synchronous ROM/SRAM version
  should add address/data latency to `silu.v` or to a wrapper and re-run the same
  harness.
- Current sweep results:

| Module | Args | start->first_y | start->last_y | start->done | y_count |
| --- | --- | ---: | ---: | ---: | ---: |
| `silu` | `K=16` | 1 | 16 | 17 | 16 |
| `silu` | `K=128` | 1 | 128 | 129 | 128 |
| `eltwise` add | `K=16` | 7 | 112 | 113 | 16 |
| `eltwise` mul | `K=16` | 5 | 80 | 81 | 16 |
| `rope` | `HD=64` | 12 | 768 | 769 | 64 |
| `rmsnorm` | `K=16` | 212 | 302 | 303 | 16 |
| `layernorm` | `K=16` | 350 | 545 | 546 | 16 |
| `softmax` | `K=16` | 340 | 535 | 536 | 16 |
- One attempted parallel run of two `make perf_sfu` commands collided because
  both wrote `sim/build/perf_sfu.vvp`; use `perf_sfu_sweep` or run one target at
  a time unless unique output names are added.

## Phase 24 PWL Activation Findings
- `/home/GQA-LUT` provides Python/PyTorch PWL tooling and pretrained JSON for
  GELU, HardSwish, and exp. The checked-out pretrained directory does not include
  a SiLU JSON file.
- Added `sw/gen_pwl.py`:
  - imports GQA-LUT pretrained coefficients for GELU/HardSwish when available;
  - locally fits SiLU PWL coefficients when no pretrained SiLU JSON is present;
  - emits `test_vectors/pwl_coeffs.vh`, `pwl_params.vh`, `pwl_x.hex`,
    `pwl_y.hex`, and `pwl_meta.json`;
  - generates golden data using the same RTL operation order:
    `fp16_to_fp32 -> fp32_mul -> fp32_add -> fp32_to_fp16`.
- Added `rtl/sfu/pwl_activation.v`, a reusable PWL nonlinear SFU for:
  - `PWL_ACT_SILU = 0`
  - `PWL_ACT_GELU = 1`
  - `PWL_ACT_HSWISH = 2`
- Current PWL RTL is latency-safe and ASIC-oriented:
  - segment select with FP16 breakpoints;
  - one `fp32_mul_pipe3`;
  - one `fp32_add_pipe4`;
  - final `fp32_to_fp16`.
- It intentionally does not replace `rtl/sfu/silu.v`; the exact 64K-LUT SiLU
  path is still present and still passes golden.
- Verification:
  - `make pwl_sweep`: PASS for SiLU, HardSwish, GELU, each `K=1024`,
    `segments=16`, 0 errors.
  - `make silu`: PASS, `K=4864`, 0 errors.
  - Clean stack strict compile including `rtl/sfu/pwl_activation.v`: PASS.
  - Yosys generic hierarchy synthesis for `pwl_activation`: PASS, 738 cells
    including child FP units.
- Current caveat:
  - `pwl_activation` uses explicit issue/wait FSMs around pipelined FP units, so
    it is not yet II=1. This was chosen to avoid the valid/data alignment hazards
    seen in the first fully streaming attempt.
  - Generated `test_vectors/pwl_*` files are shared; do not run multiple PWL
    generator targets in parallel without unique output paths.

## Requirements
- Integrate more than RMSNorm/RoPE/SiLU: include memory, compute, common, SFU, and top modules from the `atom-npu` style stack.
- Provide golden/self-checking tests, not just syntax or smoke tests.
- Keep RTL strictly Verilog-compliant and suitable for efficient synthesis where practical.
- Avoid unnecessary `qfp*` names; common operators should use generic LLM names such as `fp16_mul`, `fp32_add`, `rsqrt_fp32`.

## Research Findings
- Previous local work created `rtl/llm/llm_ops.v` and smoke test, but did not run atom-npu golden vector tests.
- `AlwaysAtNeu/atom-npu` clone is available at `/tmp/atom-npu`, commit `8d5ce70ed7ae0c22e3495670cc4c187e433ed62a`.
- Atom-NPU structure:
  - `rtl/common`: FP16/FP32 arithmetic, converters, `rsqrt_fp32`, `int8_to_fp16`.
  - `rtl/sfu`: `rmsnorm`, `layernorm`, `rope`, `silu`, `embed`, `attention`, `eltwise`, `argmax`.
  - `rtl/compute`: PE, systolic array, matmul engines.
  - `rtl/mem`: AXI reader/writer, DRAM model, weight streamer.
  - `rtl/top`: `npu_top`.
  - `tb`, `sw`, `sim/Makefile`, `test_vectors`: golden vector generation and self-checking tests.
- Atom-NPU golden flow uses Python/Numpy generators under `sw/` and Icarus Verilog tests under `tb/`.
- Full imported stack now exists in `LUT-LLM`: `rtl/common`, `rtl/sfu`, `rtl/compute`, `rtl/mem`, `rtl/top`, `tb`, `sw`, `sim`, `test_vectors`, `model`, `golden`, `docs`.
- Strict RTL-only compile with `iverilog -g2005 -Wall -tnull` passed for imported common/SFU/compute/mem/top RTL. The earlier `systolic_matmul` large array combinational read warnings were removed by registering FEED inputs.
- Golden tests passed for primitives, SFU, compute, memory, synthetic MLP, and tiny `npu_top`.
- ASIC-oriented pipelined common primitives were added:
  - `rtl/common/fp32_mul_pipe3.v`: registered FP32 multiplier with valid propagation and stable registered output.
  - `rtl/common/fp32_add_pipe4.v`: registered FP32 adder with staged classify/align, add/sub, normalize, and round/pack work.
  - `rtl/common/rsqrt_fp32_pipe.v`: sequential/pipelined rsqrt using one pipelined FP32 multiplier and one pipelined FP32 adder for the same three Newton iterations as `rsqrt_fp32`.
- The new pipelined primitives pass the same golden vector files as the original combinational primitives:
  - `fp32_mul_pipe3`: 20011 vectors, 0 errors.
  - `fp32_add_pipe4`: 25010 vectors, 0 errors.
  - `rsqrt_fp32_pipe`: 20008 vectors, 0 errors.
- Full strict compile including the new pipelined modules passed with `iverilog -g2005 -Wall -Itest_vectors -Irtl/common -tnull rtl/common/*.v rtl/sfu/*.v rtl/compute/*.v rtl/mem/*.v rtl/top/*.v`.
- `SumitSengar47/Softmax-Hardware-Accelerator` was cloned to `/tmp/Softmax-Hardware-Accelerator`. Its useful transferable architecture is max-subtract, exp LUT, pipelined adder tree, reciprocal, multiplier, argmax, and explicit valid handoff. Its Q16.16 fixed-point datapath was not copied because the LLM stack uses FP16 inputs with FP32 reductions.
- Added a reusable standalone LLM softmax:
  - `rtl/sfu/softmax.v`: stable FP16/FP32 softmax, three passes over input, exp via shared FP16 bit-pattern LUT, reciprocal as `rsqrt(denom)^2`.
  - `sw/gen_softmax.py`, `tb/softmax_tb.v`, and `sim/Makefile` target `softmax`.
  - Golden result: `softmax K=128`, 0 errors.
- Root-level legacy/OASIS RTL strict compile now passes with no warnings using `iverilog -g2005 -Wall -tnull` over `cartesian_product_lut`, `clustering_unit`, `concat_unit`, `dequant_unit`, `error_calc_unit`, root FP16 nonlinear units, `gemm_ctrl`, `histogram_accumulator`, `index_counter_16`, `mac_tree32`, `orizuru16`, `orizuru_forest`, `pe_line`, and `oasis_top`.
- Legacy fixes:
  - Removed illegal dummy label and unused placeholder regs from `rtl/gemm_ctrl.v`.
  - Rewrote `rtl/index_counter_16.v` and `rtl/histogram_accumulator.v` to avoid large combinational array sensitivity warnings.
  - Replaced array-done combinational loops in `rtl/orizuru_forest.v` with vector reductions.
  - Rewired stale comparator ports in `rtl/fp16_softmax.v`.
  - Made root `rtl/int_to_fp16.v` parameter-safe for `INT_W=8`.
  - Removed duplicate local `int_to_fp16` from `rtl/mac_tree32.v`.
  - Moved `rtl/fp16_rmsnorm.v` lane-sum array reduction into registered local accumulation.
- Focused legacy tests passed:
  - `tb/sv/tb_index_counter_16.v`: all tests passed.
  - `tb/sv/tb_orizuru16.v`: smoke test completed with expected max/min pop sequence.

## Technical Decisions
| Decision | Rationale |
|----------|-----------|
| Import into subdirectories mirroring atom-npu (`rtl/common`, `rtl/sfu`, etc.) | Avoid module-name collisions with legacy root-level RTL while providing a clean LLM stack. |
| Preserve smoke test under `tb/llm` for quick integration checks | Useful fast check, but not a replacement for golden tests. |
| Run golden tests via imported `sim/Makefile` | Matches upstream test methodology and gives numerical verification. |

## Issues Encountered
| Issue | Resolution |
|-------|------------|
| Legacy root-level RTL has incompatible `fp16_mul`/`fp16_adder` interfaces | New LLM stack must be compiled from `rtl/common` and `rtl/sfu`, not mixed with legacy root files. |
| No LICENSE file found in shallow clone scan | Treat as reference/import requested by user; do not overstate licensing. |
| `gen_mlp.py` default real Qwen path expects `model/qwen2_int8.npz`, not present in the reference clone | Use supported `--synthetic` mode unless the real Qwen2 weight archive is provided. |
| `systolic_matmul` used large local register arrays with combinational indexed reads | Refactored FEED into `FPREP` + registered `a_left/w_top`; warning removed and golden tests still pass. Larger designs should still map buffers to explicit scratchpad RAMs. |
| ASIC target cannot rely on FPGA DSP/IP | Added standard-cell-friendly pipelined FP32 add/mul/rsqrt modules instead of hard-IP wrappers. Existing combinational modules remain for compatibility while higher-level SFUs migrate incrementally. |
| Root `mac_tree32` and `fp16_ws_pe` used long combinational FP16 multiply/add paths | Reworked both to use existing multi-stage FP16 mul/add pipelines with ready/valid. `mac_tree32` accepts one batch at a time due to accumulator feedback. |
| Root `gemm_ctrl` is still MVP/TB-oriented | It compiles cleanly, but A/B read addresses are placeholders. It is not yet a production GEMM controller. |
| Root `fp16_softmax` now compiles but is not the recommended LLM softmax | Prefer `rtl/sfu/softmax.v`, which has golden vectors and matches the clean LLM stack's FP16/FP32/LUT semantics. |
| Clean `rmsnorm/layernorm/attention/softmax` used combinational FP32/rsqrt internally | Migrated these SFUs to explicit `out_valid` waits around `fp32_add_pipe4`, `fp32_mul_pipe3`, and `rsqrt_fp32_pipe`. |

## Phase 9 MAC Pipeline Findings
- `rtl/mac_tree32.v` now uses:
  - 32 parallel `fp16_mul_pipe3_ftz` lanes.
  - Five levels of `fp16_adder_pipe4_ftz` reduction.
  - A final pipelined accumulator add.
  - `in_ready` to prevent accepting another batch while the accumulator feedback update is outstanding.
- `rtl/fp16_ws_pe.v` now uses:
  - `fp16_mul_pipe3_ftz` followed by `fp16_adder_pipe4_ftz`.
  - `in_ready` and `result_valid` around the accumulator feedback.
- `rtl/fp16_systolic_array.v` now propagates aggregate `in_ready` and `result_valid`.
- `rtl/pe_line.v` now gates main-branch histogram/LUT batch reads on MAC readiness and aligns LUT data with delayed histogram data before asserting `mac_tree32.in_valid`.
- `rtl/oasis_top.v` now advances `S_REDUCTION` only on `reduction_fire`, which requires all PE lines to be ready.

## Phase 10 Pipelined SFU Findings
- `rtl/sfu/rmsnorm.v` now sequences sum-of-squares, mean, eps add, rsqrt, and normalization through pipelined FP32/rsqrt units.
- `rtl/sfu/layernorm.v` now sequences sum, sumsq, mean, variance, eps add, rsqrt, `x-mean`, and normalization through pipelined FP32/rsqrt units.
- `rtl/sfu/attention.v` now sequences score accumulation, scale, softmax denom/numerator accumulation, reciprocal, and output scaling through pipelined FP32/rsqrt units.
- `rtl/sfu/softmax.v` now sequences `x-max`, denom accumulation, reciprocal, and output scaling through pipelined FP32/rsqrt units.
- Golden regressions passed bit-exact:
  - `rmsnorm`: K=896, 0 errors.
  - `layernorm`: K=768, 0 errors.
  - `attention`: HD=64, L=8, 0 errors.
  - `softmax`: K=128, 0 errors.
  - `mlp --synthetic`: 0 errors.
  - `npu_top tiny full`: 0 bit-mismatches, token got=8 exp=8.

## Phase 11/12 Management and VPU Pipeline Findings
- `MarkZwolinski/tensor_accelerator` core reference at `/tmp/tensor_accelerator` commit `cd4f710` contains four relevant core files: `dma_engine.v`, `mac_pe.v`, `systolic_array.v`, and `vector_unit.v`.
- Useful transferable ideas from that core:
  - Command-level ready/done interfaces per execution domain.
  - Separating DMA, systolic-array, and VPU/vector execution instead of embedding all scheduling in one datapath FSM.
  - Explicit start/compute/drain/done style control around systolic arrays.
  - Registering command fields before execution to shorten decode-to-datapath timing.
- Added `rtl/top/llm_core_manager.v` as a strict-Verilog control-plane dispatcher for the existing LLM ISA. It does not replace `npu_top`; it creates a cleaner integration point for future instruction fetch/queue logic and external DMA/systolic/VPU engines.
- Extended `rtl/common/npu_isa.vh` with `OP_SOFTMAX` and `OP_DMA` encodings for the new management layer.
- Added `tb/llm_core_manager_tb.v` and `sim/Makefile` target `manager`.
- Added `rtl/common/fp16_mul_pipe3.v`, a clean-stack FP16-to-FP32 3-stage multiplier matching `rtl/common/fp16_mul.v` semantics.
- `rtl/sfu/eltwise.v` now waits on `fp32_add_pipe4` for residual add and `fp16_mul_pipe3` for SwiGLU multiply.
- `rtl/sfu/rope.v` now waits on two parallel `fp16_mul_pipe3` instances and one `fp32_add_pipe4`, removing the prior long combinational multiply-add-convert chain.
- Test results:
  - `make manager`: PASS.
  - `make rope`: PASS, HD=64, 0 errors.
  - `make eltwise ELT_MODE=0`: PASS, K=896, 0 errors.
  - `make eltwise ELT_MODE=1`: PASS, K=896, 0 errors.
  - `make softmax`: PASS, K=128, 0 errors.
  - `make mlp MLP_ARGS=--synthetic`: PASS, 0 errors.
  - `make npu_top NPU_MODEL=tiny NPU_LAYERS=999 NPU_FULL=1`: PASS, 0 bit-mismatches.
  - Clean LLM stack strict `iverilog -g2005 -Wall`: PASS.
  - Root legacy/OASIS strict `iverilog -g2005 -Wall`: PASS.
- Remaining performance caveat: the SFU/VPU blocks are now latency-safe, but most reductions still issue dependent scalar FP operations one at a time. High-throughput ASIC versions should add banked SRAM scheduling plus lane-parallel/tree reductions.

## Phase 13 Random Golden Findings
- Added `sw/run_random_golden.py`, a sequential random regression driver. It intentionally avoids parallel Makefile invocations because existing generators share `test_vectors/*.hex`.
- Added `tb/fp16_mul_pipe3_tb.v` and Makefile target `fp16_mul_pipe3` to directly verify the clean-stack FP16-to-FP32 multiplier pipeline against `fp16_mul.hex`.
- `random_golden` now runs:
  - clean-stack strict compile with `iverilog -g2005 -Wall`;
  - `fp16_mul_pipe3`;
  - `pipe_primitives` (`fp32_mul_pipe3`, `fp32_add_pipe4`, `rsqrt_fp32_pipe`);
  - `manager`;
  - randomized `rmsnorm`, `layernorm`, `rope`, `attention`, `softmax`, `silu/gelu`, `eltwise` add/mul, `matmul`, `systolic_array`, and `systolic_matmul`;
  - synthetic `mlp`;
  - optional tiny `npu_top`.
- Fixed Makefile seed plumbing for `silu`, `eltwise`, and `systolic_array`, so random regression actually varies those vectors.
- Random regression results:
  - `make random_golden RANDOM_TRIALS=2 RANDOM_SEED=20260616`: PASS, including tiny `npu_top`.
  - After adding direct `fp16_mul_pipe3` and pipe primitive coverage: `make random_golden RANDOM_TRIALS=1 RANDOM_SEED=20260617`: PASS, including tiny `npu_top`.
- Current random coverage includes K/HD/L boundary-like values such as `K=1`, small odd lengths, and regular LLM-ish sizes. Remaining gap: it is still simulation/golden coverage, not synthesis timing closure or formal proof.

## Phase 14 Root RTL Archive Findings
- Root-level `rtl/*.v` is the OASIS/legacy compatibility path; clean LLM modules remain in categorized subdirectories.
- All active root `.v` files compile cleanly with strict Verilog after archival:
  - `iverilog -g2005 -Wall -tnull rtl/cartesian_product_lut.v ... rtl/oasis_top.v`: PASS.
- Clean LLM strict compile still passes after archival:
  - `iverilog -g2005 -Wall -Itest_vectors -Irtl/common -tnull rtl/common/*.v rtl/sfu/*.v rtl/compute/*.v rtl/mem/*.v rtl/top/*.v`: PASS.
- Archived stale duplicate:
  - moved `rtl/fp16_rmsnorm_pipelined_v2.sv` to `rtl/archive/legacy_snapshots/fp16_rmsnorm_pipelined_v2.sv`.
  - Reason: it redefines `fp16_rmsnorm`, `fp16_mul_pipe3_ftz`, and `fp16_adder_pipe4_ftz`, colliding with active root modules.
- Added archive documentation:
  - `rtl/archive/README.md`.
  - `rtl/ROOT_RTL_ARCHIVE.md`.
- Updated stale root e2e TB:
  - `tb/sv/tb_e2e_main_branch.v` no longer references internal `mac_tree32` implementation signals and now drives the public `in_ready/out_valid` handshake.
- Root focused tests after audit:
  - `tb_pipe_golden`: PASS, 61 pass / 0 fail.
  - `tb_nonlinear`: PASS, 48 pass / 0 fail.
  - `tb_mac_tree32_pipe`: PASS, `sum_o=4200`.
  - `tb_fp16_ws_pe_pipe`: PASS, `result=3a00`.
  - `tb_index_counter_16`: PASS.
  - `tb_orizuru16`: smoke PASS.
  - `tb_concat_unit`: PASS, 256 cases.
  - `tb_fp16_arith`: PASS.
  - `tb_fp16_minmax_cmp`: PASS.
  - `tb_e2e_main_branch`: PASS, final `Y*=0x4b40`.
- Post-archive random clean-stack smoke:
  - `make random_golden RANDOM_TRIALS=1 RANDOM_SEED=314159 RANDOM_ARGS=--skip-top`: PASS.
- Remaining root caveats:
  - `gemm_ctrl.v` is strict-syntax clean but still not a production memory scheduler.
  - root `fp16_softmax.v` compiles and is kept for compatibility, but `rtl/sfu/softmax.v` is the recommended LLM path.
  - root modules have focused smoke/golden tests, but not the same breadth as the clean LLM random golden suite.

## Phase 15 Root Duplicate Cleanup Findings
- Named modules are optimized active OASIS/root modules, not stale duplicates:
  - `rtl/mac_tree32.v`: uses `int_to_fp16`, 32 parallel `fp16_mul_pipe3_ftz`, a multi-level `fp16_adder_pipe4_ftz` tree, accumulator feedback, `in_ready`, and `out_valid`.
  - `rtl/int_to_fp16.v`: active shared helper used by `mac_tree32`; not replaced by clean `int8_to_fp16.v` because it is parameterized for wider unsigned counts.
  - `rtl/index_counter_16.v`: registered count generation; focused TB passed.
  - `rtl/histogram_accumulator.v`: registered histogram update/read path; active inside `pe_line`.
  - `rtl/pe_line.v`: active OASIS line controller; gates MAC reads on readiness and aligns LUT/histogram data.
  - `rtl/orizuru16.v` and `rtl/orizuru_forest.v`: active OASIS min/max structures; no clean LLM equivalent exists.
- Root files with better clean LLM replacements were archived:
  - `rtl/archive/legacy_nonlinear/fp16_rmsnorm.v` -> use `rtl/sfu/rmsnorm.v`.
  - `rtl/archive/legacy_nonlinear/fp16_rope.v` -> use `rtl/sfu/rope.v`.
  - `rtl/archive/legacy_nonlinear/fp16_silu.v` -> use `rtl/sfu/silu.v`.
  - `rtl/archive/legacy_nonlinear/fp16_softmax.v` -> use `rtl/sfu/softmax.v`.
  - `rtl/archive/legacy_nonlinear/fp16_exp.v` and `fp16_reciprocal.v` were archived as helpers for the legacy nonlinear modules.
- Active root directory now contains only OASIS/root infrastructure and primitives needed by that path.
- Verification after cleanup:
  - active root/OASIS strict compile: PASS.
  - clean LLM strict compile: PASS.
  - `make random_golden RANDOM_TRIALS=1 RANDOM_SEED=271828 RANDOM_ARGS=--skip-top`: PASS.
  - `tb_pipe_golden`: PASS.
  - `tb_mac_tree32_pipe`: PASS.
  - `tb_index_counter_16`: PASS.
  - `tb_e2e_main_branch`: PASS, final `0x4b40`.
  - `tb_orizuru16`: smoke PASS.
- Files intentionally not removed:
  - `mac_tree32.v`, `int_to_fp16.v`, `orizuru16.v`, `orizuru_forest.v`, `pe_line.v`, `index_counter_16.v`, and `histogram_accumulator.v` are required by active root/OASIS modules and do not have equivalent clean LLM replacements.

## Phase 16 OASIS Categorization Findings
- Active OASIS compatibility RTL is no longer left loose under `rtl/`; it is categorized under:
  - `rtl/common/oasis`: OASIS FP16 arithmetic/comparator/count conversion helpers.
  - `rtl/compute/oasis`: OASIS clustering, histogram, Orizuru, PE-line, MAC-tree, systolic, and related compute units.
  - `rtl/top/oasis`: `oasis_top.v`.
- Same-name audit after categorization found only one intentional active basename collision:
  - `rtl/common/fp16_mul.v`: clean LLM FP16-to-FP32 multiplier used by SFU/compute golden stack.
  - `rtl/common/oasis/fp16_mul.v`: OASIS FP16-to-FP16 arithmetic package with `fp16_mul_pipe3_ftz`.
  - These are not interchangeable and are kept in separate compile paths.
- `rtl/archive` is reference-only. Files there are not required by current optimized clean LLM or OASIS compatibility builds and should not be included in default compile lists.
- Added `sim/Makefile` targets:
  - `oasis_strict`: strict `-g2005 -Wall -tnull` compile over categorized OASIS files.
  - `oasis_smoke`: focused OASIS pipeline, MAC, counter, Orizuru, and e2e main-branch simulations.
- Updated `tb/sv/tb_e2e_main_branch.v` so it works from `sim/` by default, supports `+CP_LUT=...`, and calls `$fatal` on mismatch.
- Verification after categorization:
  - `make oasis_smoke`: PASS.
  - clean LLM strict compile: PASS.
  - `make random_golden RANDOM_TRIALS=1 RANDOM_SEED=161803 RANDOM_ARGS=--skip-top`: PASS.

## Phase 17 OASIS Top Main-Branch Findings
- `rtl/top/oasis/oasis_top.v` is now stronger than a compile-only shell for the main branch:
  - Added a top-level weight-index buffer configuration port and wired it into each `pe_line`.
  - Stored activation centroids, activation boundaries, and weight codebook data from `lut_cfg_*` writes instead of feeding clustering/dequant with zero constants.
  - Rejects nonzero `cmd_outlier_k` with status `32'h8000_0002` rather than silently ignoring the outlier branch.
  - Waits for all PE main results and emits a 256-bit writeback word on `mem_wr_*`.
- Fixed main-branch timing bugs:
  - `pe_line` now stages synchronous weight-buffer read, concat, and index-count valid alignment explicitly.
  - `oasis_top` now drains the `pe_line` frontend pipeline in `S_INDEX_COUNT` before starting reduction.
  - `oasis_top` registers the reduction base so the one-cycle-delayed LUT batch and histogram batch use the same CP-entry range.
  - `oasis_top` delays all-PE result-valid before sampling `mac_tree32.sum_o`, because `sum_o` is registered in the same cycle as `out_valid`.
- Added `tb/sv/tb_oasis_top_main_smoke.v` and included it in `make oasis_smoke`.
  - The test configures `CP_LUT[0]=1.0`, weight indices all zero, sends one activation that quantizes to index 0, and checks writeback result `{16{16'h4c00}}`.
- Verification:
  - `make oasis_smoke`: PASS, including `tb_oasis_top_main_smoke`.
  - `make random_golden RANDOM_TRIALS=1 RANDOM_SEED=424242 RANDOM_ARGS=--skip-top`: PASS.
- Remaining OASIS top gaps:
  - External read-side memory scheduling is still not implemented; `mem_rd_*` remains a placeholder.
  - Outlier detection/compensation is not wired into the top-level command flow yet.
  - The new top-level smoke is deterministic/minimal; a randomized `oasis_top` golden test against `tb/python/oasis_golden.py` is still needed before calling this a full OASIS accelerator.

## Phase 18 Argmax Findings
- `rtl/sfu/argmax.v` implements greedy next-token selection after LM head logits:
  - It scans `N` FP16 logits through `in_addr/in_data`.
  - It keeps the current maximum value and index.
  - It outputs the first index that reaches the maximum value.
- Robustness fixes:
  - `N=0` now completes immediately with `out_idx=0`.
  - `+0` and `-0` compare equal, preserving first-tie behavior.
  - NaNs are ignored; if all inputs are NaN, `out_idx` remains zero.
  - A `max_valid` bit distinguishes the initial state from a real `-Inf` maximum, so a valid `-Inf` after leading NaNs can still be selected.
- Added direct verification:
  - `tb/argmax_tb.v`: covers zero length, signed zero, first ties, infinities, NaNs, and 100 randomized vectors.
  - `sim/Makefile` target `argmax`.
  - `sw/run_random_golden.py` now runs `make argmax` in preflight.
- Verification:
  - `make argmax`: PASS.
  - clean LLM strict compile: PASS.
  - `make random_golden RANDOM_TRIALS=1 RANDOM_SEED=515151 RANDOM_ARGS=--skip-top`: PASS.
- Remaining caveat:
  - The `argmax` interface assumes combinational/read-through memory data for the current `in_addr`, matching the current `npu_top` activation array. A true synchronous SRAM wrapper would need a one-cycle address/data pipeline or a valid-return interface.

## Phase 19 OASIS Top Boundary and Handshake Findings
- `rtl/top/oasis/oasis_top.v` main-branch principle:
  - `lut_cfg_*` loads the CP LUT plus activation/weight codebook metadata.
  - Activations stream through several `clustering_unit` instances and become 4-bit activation indices.
  - The activation indices are stored in the AIB and replayed across 16 PE lines.
  - Each `pe_line` reads 16 packed weight indices, concatenates `{a_idx,w_idx}` into a CP-LUT bin index, accumulates a 256-bin histogram, then reduces `sum(hist[bin] * cp_lut[bin])` through `mac_tree32`.
  - `oasis_top` waits for all PE lines and writes the 16 FP16 main-branch results as one 256-bit word.
- Current supported boundary:
  - `cmd_outlier_k == 0`.
  - `1 <= cmd_K <= K_MAX`.
  - `1 <= cmd_N <= PE_LINES`.
  - Larger `N` requires an output-channel tile loop plus weight-buffer reload scheduling; it is not implemented yet.
- New cleanup:
  - `cu_sel` now advances only on `act_valid & act_ready`, so input backpressure cannot corrupt the round-robin CU assignment.
  - Unsupported command status is explicit:
    - `32'h8000_0002`: outlier path not wired.
    - `32'h8000_0003`: invalid K.
    - `32'h8000_0004`: unsupported N tiling.
  - `tb/sv/tb_oasis_top_main_smoke.v` now checks unsupported outlier and unsupported N status paths before the valid main-branch run.
- Verification:
  - `make oasis_strict`: PASS.
  - `make oasis_smoke`: PASS.
  - `make random_golden RANDOM_TRIALS=1 RANDOM_SEED=616161 RANDOM_ARGS=--skip-top`: PASS.
- Remaining top-level work:
  - Add an N-tile FSM for `cmd_N > PE_LINES`.
  - Wire external memory read scheduling instead of relying on host-side config ports.
  - Wire Orizuru/outlier detection and compensation into the top-level command flow.
  - Add randomized `oasis_top` golden tests against `tb/python/oasis_golden.py`.

## Phase 20 Yosys Synthesis and OASIS Area Findings
- Installed Yosys 0.9 and Berkeley ABC from Ubuntu packages.
- Added `synth/run_yosys.py` and `synth/README.md`.
- Environment limitation:
  - `/usr/share/yosys/cells.lib` has no real cell `area` or timing arcs.
  - ABC mapping failed to produce usable timing/area output with the generic library.
  - Current numbers are generic mapped cell-count proxies, not PDK area/Fmax.
- Yosys snapshot results:
  - `argmax`: PASS, 1,213 generic cells, 1,342 wire bits.
  - `oasis_index_counter16`: PASS, 29,987 generic cells, 93,104 wire bits after sequentialization.
  - `oasis_mac_tree32`: PASS, 94,598 generic cells, 137,486 wire bits.
  - `oasis_index_counter16_small`: PASS, 988 generic cells, 2,945 wire bits.
  - `oasis_histogram_small`: PASS, 1,348 generic cells, 1,474 wire bits.
- Optimization performed from synthesis feedback:
  - `rtl/compute/oasis/index_counter_16.v` was rebuilt from a single-cycle 256-bin x 16-input compare/popcount mesh into a ready/valid sequential counter.
  - `rtl/compute/oasis/pe_line.v` now propagates the index-counter and histogram backpressure through `aidx_ready`.
  - `rtl/top/oasis/oasis_top.v` now broadcasts activation indices only on `concat_fire`, waiting for all PE lines.
  - `rtl/compute/oasis/histogram_accumulator.v` now uses sequential clear/accumulate and a 32-bank read layout.
- Verification after synthesis-driven changes:
  - `make oasis_strict`: PASS.
  - `make oasis_smoke`: PASS.
  - `make random_golden RANDOM_TRIALS=1 RANDOM_SEED=717171 RANDOM_ARGS=--skip-top`: PASS.
- Remaining synthesis issue:
  - The packed 256-bin local-count interface still causes large mux structures in Yosys. The next area optimization should replace `index_counter_16 -> histogram_accumulator` with a sparse `(bin_idx, count)` event stream or a true banked SRAM/register-file protocol.

## Phase 21 Sparse Histogram Event Stream and Sky130 Findings
- Replaced the old OASIS packed local-count connection:
  - `rtl/compute/oasis/index_counter_16.v` now accepts one packed 16-lane index vector and emits sparse ready/valid events.
  - Event payload is `(event_bin_o, event_count_o)`, with `event_count_o=1` for each accepted lane.
  - `out_valid` pulses after the final lane event for the current vector has been accepted.
- Rebuilt `rtl/compute/oasis/histogram_accumulator.v` around sparse event updates:
  - `event_valid/event_ready` updates one bin per event.
  - `hist_clear` still clears the 256 counters sequentially.
  - 32-lane readout remains for the existing `mac_tree32` reduction path.
  - Bank/row decode now uses static bit slicing instead of `%` and `/`, matching the 256-bin/32-lane organization.
- Updated `rtl/compute/oasis/pe_line.v`:
  - Removed the packed 256-bin local-count bus.
  - Propagates histogram/event backpressure through `aidx_ready` and `main_in_ready`.
  - Fixed the histogram instance to use `MAC_TREE_INPUTS` read banks instead of the old single-bank MVP setting, so all 32 reduction lanes are populated.
- Verification:
  - Direct sparse `tb_index_counter_16`: PASS.
  - Direct `tb_oasis_top_main_smoke`: PASS.
  - Full OASIS RTL `iverilog -g2012 -Wall -tnull` elaboration: PASS.
  - Generic small synthesis sanity:
    - `oasis_index_counter16_small`: PASS, 140 generic cells.
    - `oasis_histogram_small`: PASS, 1,839 generic cells.
- Sky130 setup:
  - Added `synth/lib/sky130_fd_sc_hd__tt_025C_1v80.lib`.
  - Extended `synth/run_yosys.py` with `--sky130` and `--liberty`.
  - Fixed area extraction to capture the full top hierarchy area.
- Sky130 mapped baseline:
  - `oasis_index_counter16`: PASS, 368 mapped cells, area 6042.044800.
  - `oasis_histogram`: PASS, 24,681 mapped cells, area 212935.472000.
  - `oasis_mac_tree32`: PASS, 61,484 mapped cells, area 503510.406400.
- Interpretation:
  - The sparse event conversion removes the large index-counter compare/popcount mesh from the area-critical path.
  - The current histogram hotspot is now honest storage/readout cost: 256 counters plus 32-lane read muxing/registering.
  - For a tighter ASIC implementation, the next step should be replacing the flop-based histogram with a banked SRAM/register-file macro protocol, or serializing reduction reads when throughput permits.
  - Generic `oasis_pe_line/oasis_top_small` synthesis was interrupted after several minutes; use block-level Sky130 numbers as the current baseline until the top flow is split or constrained.

## Phase 22 Full Active RTL Synthesis Audit Findings
- Active RTL scope:
  - Included `rtl/common`, `rtl/sfu`, `rtl/compute`, `rtl/mem`, `rtl/top/llm_core_manager.v`, and active OASIS directories.
  - Excluded `rtl/archive`, because it is explicitly reference-only and contains superseded nonlinear modules.
- Strict elaboration:
  - Clean stack including `npu_top`: `iverilog -g2012 -Wall -Irtl/common -tnull rtl/common/*.v rtl/sfu/*.v rtl/compute/*.v rtl/mem/*.v rtl/top/*.v`: PASS.
  - OASIS stack including `oasis_top`: `iverilog -g2012 -Wall -tnull rtl/common/oasis/*.v rtl/compute/oasis/*.v rtl/top/oasis/oasis_top.v`: PASS.
- Generic Yosys synthesis status:
  - All active child/block targets added to `synth/run_yosys.py` pass generic Yosys synthesis.
  - Representative large generic cell counts:
    - `attention`: 167,066 cells.
    - `rsqrt_fp32`: 48,120 cells; `rsqrt_fp32_pipe`: 9,449 cells.
    - `systolic_array`: 37,040 cells.
    - `systolic_matmul`: 34,918 cells.
    - `oasis_cartesian_product_lut`: 311,242 cells.
    - `oasis_histogram`: 52,038 cells.
    - `oasis_mac_tree32`: 94,598 cells.
    - `oasis_orizuru_forest`: 1,781,327 cells.
    - `oasis_pe_line`: 356,323 cells.
- Sky130 mapped area snapshots:
  - Common/control/memory:
    - `fp16_add`: 557 cells, area 3341.955200.
    - `fp16_mul`: 647 cells, area 4609.420800.
    - `fp32_add_pipe4`: 2,255 cells, area 22547.875200.
    - `fp32_mul_pipe3`: 3,474 cells, area 27161.049600.
    - `rsqrt_fp32_pipe`: 6,715 cells, area 61431.417600.
    - `axi_dram`: 18,609 cells, area 166896.316800.
    - `llm_core_manager`: 2,013 cells, area 19996.678400.
  - Clean LLM/SFU:
    - `attention`: 82,481 cells, area 864211.347199.
    - `softmax`: 14,045 cells, area 128540.780800.
    - `rmsnorm`: 15,375 cells, area 138659.235200.
    - `layernorm`: 16,101 cells, area 148921.577600.
    - `matmul_engine`: 10,385 cells, area 76484.604800.
    - `systolic_matmul`: 20,727 cells, area 167529.424000.
  - OASIS:
    - `oasis_index_counter16`: 368 cells, area 6042.044800.
    - `oasis_histogram`: 24,681 cells, area 212935.472000.
    - `oasis_mac_tree32`: 61,484 cells, area 503510.406400.
    - `oasis_orizuru16`: 3,592 cells, area 39364.003200.
    - `oasis_fp16_systolic_array`: 7,371 cells, area 61297.539200.
    - `oasis_fp16_error_mac`: 11,585 cells, area 86127.603200.
- Top-level synthesis boundary:
  - `npu_top_tiny` and `oasis_top_small` both pass Icarus elaboration.
  - Monolithic Yosys synthesis with tiny parameters timed out at 240 seconds. Logs show hierarchy/proc/optimization progress rather than syntax failure.
  - Current top-level area should therefore be estimated hierarchically from block snapshots until memories/LUTs/submodules are black-boxed or a hierarchical ASIC synthesis script is added.
- Histogram bank/row decode principle:
  - Logical bin id is 8 bits for 256 bins.
  - With 32 read lanes, the storage is organized as `hist[bank][row]`, where `bank = bin[4:0]` and `row = bin[7:5]`.
  - This is static bit slicing, not dynamic division/modulo.
  - The old style `bank = bin % 32` and `row = bin / 32` can synthesize into divider/modulo hardware unless the tool proves the divisor is a power of two.
  - The current code explicitly slices low/high address bits, so synthesis sees wires/mux selects instead of arithmetic div/mod operators.
  - Runtime behavior is still dynamic in the sense that `event_bin_i` selects a bank and row each event, but the decode logic is static and power-of-two aligned.

## Resources
- Local reference clone: `/tmp/atom-npu`
- User-provided URL: `https://github.com/AlwaysAtNeu/atom-npu/tree/main/rtl`
- Current project root: `/home/PointAcc/LUT-LLM`
- Imported sim entry: `/home/PointAcc/LUT-LLM/sim/Makefile`

## Visual/Browser Findings
- No browser screenshots used; reference inspected through local clone.

## Phase 25 GQA-LUT Integer PWL Findings
- GQA-LUT PWL can be implemented as an integer datapath. Its Python operator takes int8 input and a scale, clips `power_bit=-log2(scale)` into `[0, decimal_bit]`, bucketizes in the scaled integer domain, and computes `slope * input + intercept / scale`.
- The previous `rtl/sfu/pwl_activation.v` is intentionally FP-oriented: FP16 input, FP32 multiply/add pipeline, FP16 output. It is useful for the existing FP16 SFU stack but is not the closest hardware form of GQA-LUT.
- New `rtl/sfu/pwl_activation_int.v` implements the closer GQA form:
  - input: signed int8 `x_data`;
  - segment boundary: `round(breakpoint * 2^power_bit)`;
  - coefficient format: `slope_q=round(slope*2^frac)`, `intercept_q=round(intercept*2^power_bit*2^frac)`;
  - output: signed int32 `y_q = slope_q*x_int + intercept_q`.
- The INT path avoids FP32 units entirely and reaches II=1 after fill. It should map much more cleanly in ASIC than a 64K activation ROM or FP32 PWL datapath.
- Current golden tests are bit-exact against the generated fixed-point PWL model, not against the true transcendental function. Approximation quality versus exact SiLU/GELU/HardSwish should be evaluated separately per model/quantization scale.

## Phase 26 Perf Cycle Model Findings
- The measured cycle formulas are exact linear fits over the swept sizes in `docs/perf_cycle_models.md`.
- Current one-result-per-cycle modules under async testbench memory are `silu`, `embed`, and `pwl_activation_int`.
- `argmax` consumes one element per cycle but has only one visible result event at `done`, so it models as `K+1` with no streaming II.
- FP issue/wait modules remain conservative:
  - `eltwise_add`: `7K+1`.
  - `eltwise_mul`: `5K+1`.
  - `pwl_activation`: `13K+1`.
  - `rope`: `12HD+1`.
  - `rmsnorm`: `13K+95`.
  - `layernorm`: `27K+114`.
  - `softmax`: `28K+88`.
- These are actual RTL simulation results, not analytic guesses. They still assume combinational local memories/LUTs in the TB; ASIC SRAM/ROM wrappers will add or hide latency depending on banking/pipelining.
- Added `pwl_activation_stream` as the first FP high-throughput refactor proof point. It reduces FP PWL from `13K+1` to `K+12` while passing the same golden vectors for SiLU/GELU/HardSwish.
- Added `rmsnorm_stream` as the second proof point. It reduces RMSNorm from
  `13K+95` to `8K+100` by changing only the output pass to II=1; the reduction
  pass is still the next bottleneck.
- Added `layernorm_stream` using separate add-stage and mul-stage sideband
  tag pipelines for gamma/beta. It reduces LayerNorm from `27K+114` to
  `15K+125`, with output II=1. The remaining bottleneck is the serialized
  `sum(x)` and `sum(x^2)` reduction pair.
- Added `eltwise_stream` with registered operands before the FP pipes. It
  reduces add from `7K+1` to `K+7` and mul from `5K+1` to `K+5`, both II=1.
- Added `rope_stream` with registered q/cos/sin operands, parallel FP16
  multiply pipes, and streamed FP32 add. It reduces RoPE from `12HD+1` to
  `HD+11`, II=1.
- Added `softmax_stream`, preserving the max/denominator/reciprocal sequence
  while streaming the final output pass. It reduces softmax from `28K+88` to
  `16K+100`, output II=1.
- Added `rmsnorm_reduce8_stream`, which changes the RMSNorm FP32 accumulation
  order to 8 interleaved partial sums and uses matching `--lanes 8` golden
  vectors. It reduces RMSNorm from `8K+100` (`rmsnorm_stream`) to `2K+162`.
- Added `layernorm_reduce8_stream`, which applies the same 8-lane reduction
  order to both `sum(x)` and `sum(x^2)` using two FP32 add pipes. It reduces
  LayerNorm from `15K+125` (`layernorm_stream`) to `2K+187`.
- Added `softmax_reduce8_stream`, which changes denominator accumulation to
  eight FP32 partial sums and matching `--lanes 8` golden vectors. It reduces
  Softmax from `16K+100` (`softmax_stream`) to `3K+169`.
- The main remaining SFU throughput limit is now algorithmic/pass structure:
  softmax still scans max, denominator, and output in three vector passes.
  Reducing below `3K` likely needs exp scratch storage, online softmax, or
  deeper integration with attention. A true ASIC datapath also still needs
  SRAM/LUT-latency-aware prefetch.
