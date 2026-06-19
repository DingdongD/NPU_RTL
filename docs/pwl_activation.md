# Unified PWL Activation SFU

`rtl/sfu/pwl_activation.v` is a shared piecewise-linear nonlinear unit for:

- SiLU
- GELU
- HardSwish

It does not replace the existing 64K-entry exact SiLU LUT. The LUT path remains
available for bit-exact SiLU. The PWL path is an ASIC-oriented alternative when
area or memory macro usage is more important than exact transcendental behavior.

## Parameter Source

`sw/gen_pwl.py` generates:

- `test_vectors/pwl_coeffs.vh`
- `test_vectors/pwl_params.vh`
- `test_vectors/pwl_x.hex`
- `test_vectors/pwl_y.hex`
- `test_vectors/pwl_meta.json`

For GELU and HardSwish, it imports pretrained GQA-LUT JSON files from
`/home/GQA-LUT/pretrained` when the requested segment count is available. For
SiLU, the checked-out GQA-LUT pretrained directory does not include `silu`, so
the script currently builds local least-squares PWL coefficients over `[-4, 4]`
with saturation-style outer segments.

## Datapath

Per element:

```text
fp16 x
  -> segment compare against FP16 breakpoints
  -> fp16_to_fp32(x)
  -> fp32_mul_pipe3(x, slope)
  -> fp32_add_pipe4(product, intercept)
  -> fp32_to_fp16(y)
```

The current implementation is an explicit issue/wait FSM around the pipelined
FP32 units, so it is latency-safe but not yet II=1. This matches the conservative
style used by `rmsnorm`, `layernorm`, `rope`, and `softmax`.

## Verification

Run:

```sh
cd sim
make pwl_sweep
```

Current result:

```text
pwl_activation: act=0 K=1024 segments=16, 0 errors  # SiLU
pwl_activation: act=2 K=1024 segments=16, 0 errors  # HardSwish
pwl_activation: act=1 K=1024 segments=16, 0 errors  # GELU
```

The golden generator mirrors RTL ordering: FP16-to-FP32, FP32 multiply, FP32 add,
then FP32-to-FP16.

## Streaming FP Variant

`rtl/sfu/pwl_activation_stream.v` is a high-throughput FP PWL variant with the
same external interface. It keeps `fp32_mul_pipe3` and `fp32_add_pipe4`
continuously fed and carries the intercept sideband through an explicit tag
pipeline.

Verification:

```sh
cd sim
make pwl_activation_stream PWL_ACT=silu   PWL_K=1024 PWL_SEGMENTS=16 PWL_SEED=0
make pwl_activation_stream PWL_ACT=hswish PWL_K=1024 PWL_SEGMENTS=16 PWL_SEED=1
make pwl_activation_stream PWL_ACT=gelu   PWL_K=1024 PWL_SEGMENTS=16 PWL_SEED=2
```

Current result: all three pass with 0 errors.

Perf model:

```text
pwl_activation        : 13K + 1, II=13
pwl_activation_stream :  K + 12, II=1
```

The original `pwl_activation.v` is still kept as the conservative reference
implementation while downstream modules migrate to the streaming version.

## Notes

- Existing `silu.v` still uses the exact 64K FP16 LUT and passes its golden test.
- PWL generated files under `test_vectors/` are shared, so do not run multiple
  `make pwl_activation` jobs in parallel unless unique output filenames are
  added.
- The next throughput optimization is to centralize FP pipeline valid/data
  alignment and convert PWL to one accepted element per cycle after fill.

## Integer GQA-LUT Path

`rtl/sfu/pwl_activation_int.v` implements the GQA-LUT integer-domain form. It is
separate from the FP16/FP32 PWL module above:

- `pwl_activation.v`: FP16 input, FP32 multiply/add pipeline, FP16 output.
- `pwl_activation_int.v`: signed int8 input, fixed-point coefficients, signed
  int32 output `y_q`.

For an external activation scale `scale = 2^-power_bit`, the integer datapath is:

```text
seg = bucketize(x_int, round(breakpoint * 2^power_bit))
y_q = slope_q * x_int + intercept_q
real_y ~= y_q * 2^-PWL_INT_SLOPE_FRAC * 2^-power_bit
```

The generated coefficients use `PWL_INT_SLOPE_FRAC=6` by default, matching the
GQA-LUT pretrained JSON convention where slopes/intercepts are stored in a small
fixed-point grid. GELU and HardSwish coefficients are imported from
`/home/GQA-LUT/pretrained`; SiLU is locally fitted because the current GQA-LUT
checkout does not provide pretrained SiLU JSON.

Run:

```sh
cd sim
make pwl_int_sweep
```

Current result:

```text
pwl_activation_int: act=0 K=1024 segments=16 power_bit=5 slope_frac=6, 0 errors
pwl_activation_int: act=2 K=1024 segments=16 power_bit=5 slope_frac=6, 0 errors
pwl_activation_int: act=1 K=1024 segments=16 power_bit=5 slope_frac=6, 0 errors
pwl_activation_int: act=2 K=1024 segments=8 power_bit=6 slope_frac=6, 0 errors
```

The integer RTL accepts one element per cycle after fill. For `K=1024`, the TB
finishes after roughly `K + 9` cycles including reset/start/drain bookkeeping.
Generic Yosys synthesis reports 160 cells before technology mapping, including
one signed multiplier. A Sky130 ABC snapshot maps to 1709 cells with reported
combinational area `9983.324800`; this number excludes the internally generated
`$_DFF_*` area in this quick Yosys flow, so use it as a relative proxy rather
than final PPA.

Approximation error can be reproduced with:

```sh
cd sim
make pwl_error
```

For 16 segments, the current sampled INT-PWL best MSE values are:

```text
SiLU      power_bit=5  MSE=5.80466540e-05
GELU      power_bit=4  MSE=9.05540900e-06
HardSwish power_bit=4  MSE=9.12240810e-06
```
