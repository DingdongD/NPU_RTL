# Provided RTL Cycle Analysis

This note analyzes the two provided older modules:

- `op_spool #(K=24, P=4)`
- `op_layer_norm #(MAX_DIM=512)`

The goal is to compare their scheduling assumptions with the current
LUT-LLM SFU implementations and identify useful optimization directions.

## Latency Symbols

The old modules instantiate FP units with this style:

```verilog
valid_in -> valid_out
```

Their cycle cost depends entirely on the actual FP unit latency. This note uses:

```text
A = fp32_add latency, valid_in to valid_out
M = fp32_mul latency, valid_in to valid_out
D = fp32_div latency, valid_in to valid_out
R = K / P
N = layernorm dimension
```

For comparison, the current LUT-LLM ASIC-safe FP pipes use:

```text
fp32_add_pipe4: A = 4
fp32_mul_pipe3: M = 3
```

Some older experimental FP blocks appear to assert `valid_out <= valid_in`,
which makes `A = 1`, `M = 1`. That is a very different timing model.

## `op_spool`

### Semantics

The provided module computes a softmax-weighted average of its own input:

```text
y = sum(exp(x[k] - max(x)) * x[k]) / sum(exp(x[k] - max(x)))
```

This differs from the current fused attention primitive:

```text
y = sum(exp(score[k] - max(score)) * value[k]) / sum(exp(score[k] - max(score)))
```

### Structure

For default `K=24`, `P=4`, the module:

1. Captures all 24 FP32 inputs into `xr0..xr23`.
2. Computes max through a fully combinational compare tree.
3. Processes 4 elements per round.
4. For each element group, approximates exp using:

```text
p = (x - max) * log2(e)
n = floor(p)
f = p - n
poly = ((C2 * f) + C1) * f + C0
exp = exponent_adjust(poly, n)
```

5. Accumulates numerator and denominator.
6. Performs one FP32 division.

### Cycle Formula

Per 4-element round, the FSM performs:

```text
sub add
mul by LOG2E
split add
mul C2*f
add C1
mul *f
add C0
mul exp*x
red4 add
red2 add
acc add
```

The effective round cost is approximately:

```text
round_cycles = 1 + 7A + 4M
```

Total latency from accepted `valid_in` to `valid_out` is approximately:

```text
op_spool_cycles = 3 + R * (1 + 7A + 4M) + D
```

For the default `K=24`, `P=4`, `R=6`:

```text
op_spool_cycles = 3 + 6 * (1 + 7A + 4M) + D
```

Example estimates:

| FP assumption | Formula result for K=24, P=4 |
|---|---:|
| `A=1, M=1, D=14` | `89` cycles |
| `A=4, M=3, D=14` | `263` cycles |
| `A=4, M=3, D=32` | `281` cycles |

### Why It Can Look Faster

It can look much faster than the current generic softmax path when:

- K is fixed at 24.
- Four elements are processed in parallel.
- FP add/mul are modeled as one-cycle valid blocks.
- Output is a single pooled scalar, not K softmax probabilities.

### Main Limitations

- `K` is not really generic: the datapath explicitly names `xr0..xr23`.
- `P` is not really generic beyond the hardwired 4-lane datapath.
- Input is a huge packed bus, not SRAM/stream-friendly for LLM sequence lengths.
- It computes `softmax(x)*x`, not `softmax(score)*value`.
- Exp is a quadratic approximation, not the current bit-exact FP16 exp-LUT path.
- The FSM only checks `ad0/md0`; it assumes all four lanes complete together.

## Current `softmax_pool_reduce8_stream`

The current LUT-LLM fused primitive uses:

```text
max scan
streamed exp(score-max), denominator accumulation, numerator accumulation
8-lane partial fold
reciprocal via rsqrt(denom)^2
final numerator * reciprocal
```

Measured by the perf harness:

```text
softmax_pool_reduce8_stream = 2K + 169
```

For `K=24`:

```text
2*24 + 169 = 217 cycles
```

That is slower than the optimistic one-cycle-FP estimate of `op_spool`, but
faster than the same `op_spool` schedule using the current 3/4-stage FP pipes
and a nontrivial divider. It also supports runtime K, SRAM-style addressing,
separate score/value inputs, and golden-tested FP16/FP32 LLM semantics.

## `op_layer_norm`

### Semantics

The provided module computes FP32 LayerNorm:

```text
mean = sum(x) / N
var  = sum(x^2) / N - mean^2
inv  = rsqrt(var + eps)
y    = ((x - mean) * inv) * weight + bias
```

It buffers input in ping-pong SRAM-like arrays and later replays the buffer for
normalization.

### Cycle Formula

The collect phase accepts one input per cycle:

```text
collect = N
```

The variance pass rereads the buffer. For each element it issues sum and square
work, then waits for `sum_sq += x*x`:

```text
variance_pass = N * (1 + max(A, M) + A)
```

The scalar mean/variance setup costs approximately:

```text
scalar_setup = 2M + M + A + A
             = 3M + 2A
```

The provided rsqrt block uses a LUT seed plus two Newton-style refinement
chains. Approximate cost:

```text
rsqrt_setup = 1 + 6M + 2A
```

The output pass performs, per element:

```text
x - mean
* inv_std
* weight
+ bias
one bubble state
```

Approximate output cost:

```text
output_pass = N * (2 + 2A + 2M)
```

Total:

```text
op_layer_norm_cycles =
    N
  + N * (1 + max(A, M) + A)
  + (3M + 2A)
  + (1 + 6M + 2A)
  + N * (2 + 2A + 2M)
```

Simplified:

```text
op_layer_norm_cycles =
    N * (4 + max(A, M) + 3A + 2M)
  + 9M + 4A + 1
```

Example estimates:

| FP assumption | Formula |
|---|---:|
| `A=1, M=1` | `11N + 14` |
| `A=4, M=3` | `26N + 44` |

For `N=512`:

| FP assumption | Estimated cycles |
|---|---:|
| `A=1, M=1` | `5,646` |
| `A=4, M=3` | `13,356` |

### Current LUT-LLM LayerNorm

The optimized current path is:

```text
layernorm_reduce8_stream = 2K + 187
```

For `K=512`:

```text
2*512 + 187 = 1,211 cycles
```

This is much lower because it:

- Uses 8 interleaved partial sums.
- Runs `sum(x)` and `sum(x^2)` in parallel.
- Streams the output pass with II=1.
- Avoids the old per-element issue/wait/bubble normalization loop.

## Optimization Takeaways

The provided modules contain two useful ideas:

1. `op_spool` shows that fused softmax pooling should be treated separately
   from standalone softmax. If probabilities do not need to be materialized,
   fusing the value multiply saves a full vector pass.
2. `op_layer_norm` uses double buffering, which is useful at the system level
   to overlap input collection of the next vector with output of the current
   vector.

The next high-value RTL optimizations are:

1. Add a multi-lane fused softmax pool variant, for example P=4 or P=8, so the
   vector portion approaches `ceil(K/P)` rather than `2K`.
2. Replace the `rsqrt(denom)^2` reciprocal in softmax pooling with a dedicated
   reciprocal approximation/refinement pipeline if bit-exact compatibility can
   be relaxed or separately modeled.
3. Add ping-pong buffering around LayerNorm/RMSNorm at the top-level scheduler
   so consecutive vectors overlap, while keeping the internal reduce8 datapath.

## Implemented Follow-Up: 4-Lane Stable Fused Pool

`rtl/sfu/softmax_pool4_reduce32_stream.v` implements the first version of item
1 above. It keeps the stable two-pass formulation but exposes four score,
value, and exp-LUT ports.

Measured model:

```text
softmax_pool4_reduce32_stream = 0.5K + 337
```

The module uses 32 partial accumulators, not 16. A 16-way partial layout was
tested first and failed bit-exact golden tests for K=24 because the same partial
sum was reused before the FP32 add pipe had written back the previous result.
With four inputs per cycle, 32 partials give an 8-cycle reuse distance.

Tradeoff:

```text
single-lane fused pool : 2K + 169
4-lane fused pool      : 0.5K + 337
```

The crossover is roughly K>112. This is a long-context attention optimization,
not a short-vector optimization yet. The fixed term is dominated by the current
serial 32-way fold, so the next scheduler improvement should be a pipelined
fold tree or a 4-lane fold phase.
