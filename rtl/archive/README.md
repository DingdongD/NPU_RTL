# RTL Archive

This directory stores historical RTL snapshots that should not be part of the
active compile list.

The current active OASIS compatibility RTL has been categorized under
`rtl/common/oasis`, `rtl/compute/oasis`, and `rtl/top/oasis`. The active clean
LLM stack remains under `rtl/common`, `rtl/sfu`, `rtl/compute`, `rtl/mem`, and
`rtl/top`. Nothing in this archive is required by those active builds.

## legacy_snapshots

- `fp16_rmsnorm_pipelined_v2.sv`: older monolithic RMSNorm experiment. It
  redefines `fp16_rmsnorm`, `fp16_mul_pipe3_ftz`, and
  `fp16_adder_pipe4_ftz`, which collide with the active root-level `.v`
  modules. Kept for reference only.

## legacy_nonlinear

Root-level nonlinear modules that have better maintained clean-stack LLM
replacements under `rtl/sfu`.

- `fp16_rmsnorm.v` -> use `rtl/sfu/rmsnorm.v`.
- `fp16_rope.v` -> use `rtl/sfu/rope.v`.
- `fp16_silu.v` -> use `rtl/sfu/silu.v`.
- `fp16_softmax.v` -> use `rtl/sfu/softmax.v`.
- `fp16_exp.v` and `fp16_reciprocal.v` are helpers for the archived nonlinear
  modules and are not needed by active OASIS root RTL.
