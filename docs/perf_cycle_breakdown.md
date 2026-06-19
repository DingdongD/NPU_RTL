# Perf Cycle Breakdown

This note explains where the current measured cycle models come from. The
numbers are RTL simulation results under the combinational-memory perf harness,
not post-layout timing estimates.

## Pipeline Costs

The SFU FSMs issue one operation, wait for `out_valid`, then issue the next
dependent operation. Under this handshake style:

- `fp32_mul_pipe3` appears as about 5 cycles per standalone element.
- `fp32_add_pipe4` appears as about 7 cycles per standalone element.
- A dependent `mul -> add` or `add -> mul` chain costs 13 cycles per element in
  the current FSMs, because the next op is issued only after the prior wait
  state observes `out_valid`.
- `rsqrt_fp32_pipe` is a long scalar operation reused once per normalization or
  softmax vector. It is not in the per-output loop.

## `pwl_activation`: `13K + 1`

Per element:

```text
S_MUL_I/S_MUL_W : x * slope
S_ADD_I/S_ADD_W : product + intercept
```

The FSM does not overlap element `i+1` with element `i`; it waits for the mul,
then issues the add, then waits for the add before moving to the next index.
Measured result:

```text
first = 13
last  = 13K
done  = 13K + 1
```

## `pwl_activation_stream`: `K + 12`

The streaming variant uses the same math as `pwl_activation`, but it does not
wait for each element to finish before issuing the next one.

```text
issue one x/slope/intercept per cycle
mul pipe carries product
intercept tag pipe aligns with product
add pipe produces one result per cycle after fill
```

Measured result:

```text
first = 12
last  = K + 11
done  = K + 12
```

This is the target scheduling style for other FP SFU output passes.

## `rmsnorm`: `13K + 95`

Phases:

```text
1. Sum of squares: K fp32 adds
2. Scalar setup: mean multiply, eps add, rsqrt
3. Output pass: K fp32 multiplies plus fp16 gamma scale
```

The measured model decomposes as:

```text
first output = 7K + 100
output II    = 6
last output  = first + 6(K-1) = 13K + 94
done         = last + 1       = 13K + 95
```

Interpretation:

- The reduction pass costs `7K` because each accumulation waits for one
  `fp32_add_pipe4`.
- The scalar setup plus first normalization output costs 100 cycles.
- Once output starts, each additional element costs 6 cycles in the current
  `S_NORM_ISSUE/S_NORM_WAIT` loop.

## `rmsnorm_stream`: `8K + 100`

`rmsnorm_stream` keeps the reduction/scalar setup unchanged but streams the
second pass through `fp32_mul_pipe3` with a gamma tag pipeline.

Measured result:

```text
first output = 7K + 100
output II    = 1
last output  = first + (K-1) = 8K + 99
done         = 8K + 100
```

The remaining `7K` term is the serial sum-of-squares pass. Removing it requires
a streaming accumulator with multiple lanes or a tree reduction, not only an
output-pass scheduler change.

## `rmsnorm_reduce8_stream`: `2K + 162`

This variant changes the FP32 reduction order, so it is not bit-identical to
`rmsnorm.v`. The matching golden model uses the same order:

```text
partial[k % 8] += x[k]^2
acc = partial[0] + partial[1] + ... + partial[7]
```

The reduction add pipe receives one element per cycle. Eight partial
accumulators avoid reusing a lane before its previous `fp32_add_pipe4` result
returns. After the streamed reduction drains, the eight partial sums are folded
serially, then the same scalar rsqrt and II=1 output pass are used.

Measured result:

```text
first output = K + 162
output II    = 1
last output  = first + (K-1) = 2K + 161
done         = 2K + 162
```

This is the first normalization datapath where both reduction issue and output
issue are one element per cycle under the current combinational memory model.

## `layernorm`: `27K + 114`

Phases:

```text
1. Reduction pass: sum(x) and sum(x^2)
2. Scalar setup: mean, mean-square, mean^2, variance, eps, rsqrt
3. Output pass: x-mean, multiply by r, gamma/beta
```

The measured model decomposes as:

```text
first output = 14K + 126
output II    = 13
last output  = first + 13(K-1) = 27K + 113
done         = last + 1        = 27K + 114
```

Interpretation:

- The reduction pass performs two serialized fp32 additions per element:
  `sumx += x` and `sumsq += x^2`, so it costs `14K`.
- The scalar setup plus first output costs 126 cycles.
- The output loop is a dependent `fp32_add_pipe4` for `x-mean` followed by
  `fp32_mul_pipe3` for normalization, costing 13 cycles per element.

## `layernorm_stream`: `15K + 125`

`layernorm_stream` leaves the reduction and scalar setup unchanged, but streams
the output pass:

```text
issue one x/gamma/beta per cycle
subtract pipeline computes x-mean
gamma/beta tags transfer at add_out_valid
normalize multiply pipeline produces one result per cycle after fill
```

Measured result:

```text
first output = 14K + 125
output II    = 1
last output  = first + (K-1) = 15K + 124
done         = 15K + 125
```

The remaining `14K` term is still the serialized pair of reductions:
`sum(x)` and `sum(x^2)`.

## `layernorm_reduce8_stream`: `2K + 187`

This variant changes the FP32 reduction order, so its golden vectors are
generated with `--lanes 8`. The matching arithmetic order is:

```text
sumx_part[k % 8]  += x[k]
sumsq_part[k % 8] += x[k]^2
sumx  = sumx_part[0] + ... + sumx_part[7]
sumsq = sumsq_part[0] + ... + sumsq_part[7]
```

Two `fp32_add_pipe4` instances run in parallel during reduction, one for
`sum(x)` and one for `sum(x^2)`. After reduction drains, both partial-sum sets
are folded together, then the scalar mean/variance/rsqrt path and II=1 output
pass run as in `layernorm_stream`.

Measured result:

```text
first output = K + 187
output II    = 1
last output  = first + (K-1) = 2K + 186
done         = 2K + 187
```

## `eltwise_stream`: `K + 7` add, `K + 5` mul

The conservative `eltwise` FSM holds the address stable while waiting for each
FP result, so add costs `7K+1` and mul costs `5K+1`. The streaming variant
registers `a_data/b_data` before the FP pipes and keeps the selected pipe full.

Measured result:

```text
add first = 7, last = K + 6, done = K + 7
mul first = 5, last = K + 4, done = K + 5
```

This is an output-only vector op, so after the pipeline fill it reaches one
write per cycle.

## `rope_stream`: `HD + 11`

The conservative `rope` FSM issues both FP16 multiplies for one element, waits
for them, then issues the FP32 add and waits again. That costs `12HD+1`.

The streaming variant:

```text
register q[idx], q[partner], cos, sin operands
issue both FP16 multiplies every cycle
carry the lower-half sign tag with the multiply result
issue the FP32 add every cycle once multiply outputs start
```

Measured result:

```text
first output = 11
last output  = HD + 10
done         = HD + 11
```

The implementation still assumes the same combinational local q/cos/sin tables
as the existing testbench. A synchronous SRAM/table wrapper should add read
latency in front of the operand register and hide it with prefetch or banking.

## `softmax`: `28K + 88`

Phases:

```text
1. Max pass: K direct compare cycles
2. Denominator pass: K * (x-max add + denom add)
3. Scalar reciprocal: rsqrt(denom), then square it to get 1/denom
4. Output pass: K * (x-max add + exp*recip multiply)
```

The measured model decomposes as:

```text
prefix before first output = K + 14K = 15K
first output               = 15K + 100
output II                  = 13
last output                = first + 13(K-1) = 28K + 87
done                       = last + 1        = 28K + 88
```

Interpretation:

- The max pass is one element per cycle: `K`.
- The denominator pass does two serialized fp32 adds per element: `14K`.
- The scalar reciprocal setup plus first output costs 100 cycles.
- The output loop is again a dependent `add -> mul` chain at 13 cycles per
  element.

## `softmax_stream`: `16K + 100`

`softmax_stream` keeps the max pass, denominator pass, rsqrt, and reciprocal
calculation in the same order as `softmax`. Only the final output pass changes:

```text
issue one x-max add per cycle
convert add result to FP16 exp-LUT index
read exp LUT one cycle later
issue exp*recip multiply every cycle
```

Measured result:

```text
first output = 15K + 100
output II    = 1
last output  = first + (K-1) = 16K + 99
done         = 16K + 100
```

The remaining `15K` term is mostly the conservative denominator path:
`K` max scan plus `14K` for serialized `x-max` and denominator accumulation.

## `softmax_reduce8_stream`: `3K + 169`

This variant changes the denominator FP32 reduction order, so its golden
vectors are generated with `--lanes 8`. The matching arithmetic order is:

```text
denom_part[k % 8] += exp_lut(fp16(x[k] - max))
denom = denom_part[0] + ... + denom_part[7]
```

The denominator pass streams one `x-max` add per cycle, then one denominator
add per cycle after the exp-LUT lookup. Eight partial sums avoid reusing a lane
before the previous add result returns. The final output pass remains II=1.

Measured result:

```text
first output = 2K + 169
output II    = 1
last output  = first + (K-1) = 3K + 168
done         = 3K + 169
```

The slope is still 3 because the implementation keeps three vector passes:
max scan, denominator accumulation, and output. Reducing below `3K` would require
algorithmic fusion, scratch storage for exp values, or a different online
softmax formulation.

## `softmax_pool_reduce8_stream`: `2K + 169`

This module is the stable version of the old `s-pool` idea:

```text
y = sum(exp(x[k] - max(x)) * v[k]) / sum(exp(x[k] - max(x)))
```

It is not a replacement for a standalone softmax that must write all `K`
probabilities. It is a fused attention/value-pooling primitive for one value
lane. Because the numerator and denominator are accumulated in the same streamed
pass, the third vector pass in `softmax_reduce8_stream` disappears.

Measured result:

```text
single output = 2K + 168
done          = 2K + 169
```

The two vector passes are:

```text
1. max scan
2. streamed exp(x-max), denominator partial add, numerator partial add
```

The fixed `+169` term is the same class of overhead as
`softmax_reduce8_stream`: pipeline drain, eight-lane fold, reciprocal via
`rsqrt(denom)^2`, final multiply, and FSM handoff. For full multi-dimensional
attention output this primitive can be replicated across value lanes or wrapped
with a value-dimension scheduler.

## `softmax_pool4_reduce32_stream`: `0.5K + 337`

This is the first multi-lane fused pooling experiment based on the older
S-pool/center-lane scheduling idea. It exposes four score ports, four value
ports, and four exp-LUT ports, so both the max scan and the accumulation pass
issue four elements per cycle.

Measured result:

```text
single output = 0.5K + 336
done          = 0.5K + 337
```

The reduction order is different from `softmax_pool_reduce8_stream`; golden
vectors are generated with `--lanes 32`. The 32 partial accumulators are
intentional. With four elements issued per cycle and a multi-cycle FP32 add
pipe, 16 partials would reuse a partial sum too soon and read a stale value.

This version is useful for long sequence lengths, but it has a larger fixed
cost because the 32 partial sums are currently folded serially:

```text
softmax_pool_reduce8_stream      = 2K + 169
softmax_pool4_reduce32_stream    = 0.5K + 337
crossover                        ~= K > 112
```

For short vectors the single-lane fused path remains better. The next step is
to replace the serial 32-way fold with a small pipelined fold tree or a 4-lane
fold phase, which should keep the `0.5K` slope while lowering the `+337`
constant.

## Optimization Direction

The coefficients are large because these modules are latency-safe but not
throughput-optimized. To reduce them:

- Convert per-element FP loops from issue/wait to streaming valid pipelines.
- Keep independent FP ops in flight with address/data FIFOs.
- Use tree reductions for `sum`, `sumsq`, denominator, and max.
- Fuse softmax with the consuming value/matmul stage when probabilities are not
  externally needed; this changes standalone `3K + fixed` softmax work into
  pooled `2K + fixed` work per value lane.
- For long attention windows, use multi-lane fused pooling. The current
  4-lane prototype proves the slope reduction but still needs a parallel fold
  to reduce fixed latency and area-per-cycle cost.
- Add explicit SRAM/ROM latency and then hide it with banking/prefetch rather
  than relying on combinational testbench arrays.
