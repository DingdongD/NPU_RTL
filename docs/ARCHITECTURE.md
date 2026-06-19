# NPU for Qwen2-0.5B — Architecture Specification

Status: living document. This is the contract that the RTL and software toolchain
implement. Numbers come from the real `Qwen/Qwen2-0.5B` `config.json`.

---

## 1. Goal & scope

Build a **synthesis-style Verilog NPU** that performs **correct autoregressive
inference** of the real **Qwen2-0.5B** model, verified in simulation against a
PyTorch/HuggingFace golden reference.

- **Precision:** W8A16 — weights stored INT8 (per-output-channel symmetric
  quant), activations FP16, accumulation FP32. This is the realistic sweet spot
  for a 0.5B model: ~4× weight-memory reduction (the dominant cost for
  streaming) while keeping near-FP16 accuracy.
- **Memory:** all weights live in external DRAM (DDR on FPGA) and are
  **streamed** tile-by-tile; only activations, KV cache, norm/scale params, and
  the current weight tile sit in on-chip SRAM.
- **Verification:** every compute block has a self-checking testbench comparing
  against numpy/torch within tolerance. Integration test runs a full decoder
  layer, then all 24 layers + LM head, matching HF next-token logits/argmax.
- **Target:** portable, synthesizable RTL (verified with iverilog; intended for
  FPGA via Vivado/Quartus/yosys). No vendor primitives in the core; memory and
  DSP mapping documented in §10.

Non-goals (for now): training, batching >1 beyond prefill, tensor/pipeline
parallelism, on-chip tokenizer (host tokenizes), production-grade timing closure.

---

## 2. Target model: Qwen2-0.5B

| Param | Value | Notes |
|---|---|---|
| `hidden_size` (d) | 896 | residual stream width |
| `intermediate_size` (d_ff) | 4864 | SwiGLU MLP inner |
| `num_hidden_layers` (L) | 24 | decoder blocks |
| `num_attention_heads` (Hq) | 14 | query heads |
| `num_key_value_heads` (Hkv) | 2 | **GQA**: 7 Q heads share 1 KV head |
| `head_dim` (hd) | 64 | = 896/14 |
| `vocab_size` (V) | 151936 | |
| `rms_norm_eps` | 1e-6 | |
| `rope_theta` | 1,000,000.0 | RoPE base |
| `hidden_act` | silu | SwiGLU gate |
| `tie_word_embeddings` | true | lm_head shares `embed_tokens` |
| `torch_dtype` | bfloat16 | reference weights |
| `max_position_embeddings` | 131072 | we cap KV at a runtime SEQ_MAX |

Derived projection shapes (`out × in`), Qwen2 puts **bias on Q/K/V only**:

| Tensor | Shape | Bias | Notes |
|---|---|---|---|
| `q_proj` | 896 × 896 | yes (896) | out = Hq·hd = 14·64 |
| `k_proj` | 128 × 896 | yes (128) | out = Hkv·hd = 2·64 |
| `v_proj` | 128 × 896 | yes (128) | |
| `o_proj` | 896 × 896 | no | |
| `gate_proj` | 4864 × 896 | no | |
| `up_proj` | 4864 × 896 | no | |
| `down_proj` | 896 × 4864 | no | |
| `input_layernorm` | 896 | — | RMSNorm γ |
| `post_attention_layernorm` | 896 | — | RMSNorm γ |
| `model.norm` (final) | 896 | — | RMSNorm γ |
| `embed_tokens` = `lm_head` | 151936 × 896 | no | tied |

**Weight inventory:** ~14.67M params/layer × 24 ≈ 352M + embedding 136.1M ≈
**488M params** → ~488 MB INT8 + ~1 MB FP16 per-channel scales.

### 2.1 Decoder block (per layer, residual stream `x` ∈ FP16^d)
```
h   = x + Attn( RMSNorm(x, γ_in) )
out = h + MLP ( RMSNorm(h, γ_post) )
```
Attention (per position t, causal):
```
xn      = RMSNorm(x, γ_in)
q       = xn·Wq^T + bq      # [Hq, hd]
k       = xn·Wk^T + bk      # [Hkv, hd]
v       = xn·Wv^T + bv      # [Hkv, hd]
q, k    = RoPE(q, k, pos=t)                 # rotate even/odd pairs
append k,v -> KV cache[layer]
for each q head i (kv head = i // (Hq/Hkv)):
    s   = (q_i · K_kv^T) / sqrt(hd)         # [t+1]  causal
    a   = softmax(s)                        # [t+1]
    o_i = a · V_kv                          # [hd]
attn    = concat(o_i)·Wo^T                  # [d]
```
MLP (SwiGLU):
```
hn   = RMSNorm(h, γ_post)
g    = SiLU(hn·Wgate^T)                      # [d_ff]
u    =      hn·Wup^T                          # [d_ff]
mlp  = (g ⊙ u)·Wdown^T                        # [d]
```
Final: `logits = RMSNorm(out_L, γ_final) · embed_tokens^T`  → [V].

---

## 3. Precision scheme (W8A16)

**Weights** quantized per **output channel** (row i of an `out×in` matrix),
symmetric INT8:
```
scale_i = max_j |W[i,j]| / 127            (FP32, stored as FP16 in image is lossy;
q[i,j]  = clamp(round(W[i,j]/scale_i), -127, 127)   we store scales as FP32)
```
**Matmul** factors the scale out of the inner product:
```
y[i] = scale_i * ( Σ_j  q[i,j] * x[j] ) + bias[i]
```
- `q[i,j] ∈ [-127,127]` is **exactly representable in FP16**, so the streamer
  widens INT8 → FP16 losslessly. The MAC is a pure **FP16-multiply /
  FP32-accumulate** engine; per-channel `scale_i` and `bias` are applied once in
  the epilogue. This means INT8 is purely a storage/bandwidth format — the
  arithmetic core never sees integers.
- **Accumulate in FP32** for dynamic range; convert epilogue result back to FP16
  for the activation stream.

**Activations / norms / softmax / silu:** FP16 storage, FP32 internal math.

**FP16 datapath conventions (RTL):** IEEE-754 binary16, round-to-nearest-even,
**denormals flushed to zero (FTZ)**, inf/nan propagated minimally. These small
deviations from torch are within the verification tolerance (rel/abs ~2^-8 per
op, checked cumulatively). Documented per-module.

---

## 4. System architecture

```
                       External DRAM (DDR)
        ┌───────────────────────────────────────────────┐
        │  weight image: INT8 q  ||  FP32 per-ch scales  │
        │  instruction stream  ||  embedding table        │
        └───────────────▲───────────────────┬────────────┘
                        │ AXI-like burst     │ stream
        ┌───────────────┴───────────────────▼────────────────────────┐
        │                         NPU TOP                              │
        │  ┌────────────┐   ┌──────────────────────────────────────┐  │
        │  │  Control   │   │            Compute core               │  │
        │  │ sequencer  │──▶│  Weight Streamer (INT8→FP16 dequant)  │  │
        │  │ ISA decode │   │  Matmul engine: MAC lanes,  FP32 acc  │  │
        │  │  (FSM)     │   │  Epilogue: ×scale +bias →FP16          │  │
        │  └─────┬──────┘   └───────────────┬──────────────────────┘  │
        │        │                          │                          │
        │        ▼                          ▼                          │
        │  ┌───────────────────────────────────────────────────────┐  │
        │  │  Special Function Units (SFU)                          │  │
        │  │   RMSNorm | RoPE | Softmax/Attn | SiLU | EltwiseMul/Add │  │
        │  └───────────────────────────────────────────────────────┘  │
        │        │                                                      │
        │        ▼                                                      │
        │  ┌──────────────┐  ┌───────────────┐  ┌──────────────────┐  │
        │  │ Activation   │  │  KV cache SRAM │  │ scale/γ/sincos   │  │
        │  │  SRAM (FP16) │  │  (FP16)        │  │ param SRAM       │  │
        │  └──────────────┘  └───────────────┘  └──────────────────┘  │
        └──────────────────────────────────────────────────────────────┘
```

The **matmul engine** is the workhorse (>95% of FLOPs). SFUs handle the
element-wise / reduction ops between matmuls. Everything is driven by an
**instruction stream** the software toolchain emits per model+prompt.

**Architecture coverage.** Two compiler frontends target the same RTL: **Llama/Qwen**
(RMSNorm, RoPE, GQA, SwiGLU) and **GPT-2** (LayerNorm with beta, learned absolute
position embeddings folded into the embed table, MHA, non-gated GELU MLP). The only
GPT-2-specific RTL is `layernorm.v` (op `LAYERNORM`) and a GELU table loaded into the
SiLU LUT block; the systolic array, attention, KV-in-DRAM and AXI subsystem are shared.
Both run whole-network bit-exact (Qwen2-0.5B and GPT-2-124M).

---

## 5. Memory map

### 5.1 DRAM (behavioral model in sim; DDR on FPGA)
Byte-addressed regions, base offsets in a manifest emitted by `extract_qwen.py`:
```
[ INSTR ]   instruction stream (see §6)
[ WEIGHTS]  per tensor: INT8 q block (row-major out×in), then FP32 scale[out]
            order: embed, then per layer {q,k,v,o,gate,up,down + 2 norms}, final norm
[ EMBED  ]  embedding table reused as lm_head (tied)
[ KVCACHE]  per-layer K then V (FP16), head-major (kvh·seq·hd + pos·hd)
```
A `manifest.json` maps every tensor name → {dram_offset, shape, qscale_offset, has_bias, bias_offset}.

**AXI4 access.** Everything off-chip is reached over AXI4 (on FPGA: the DDR/HBM
controller / MIG). The RTL implements behavioral AXI4 slaves — `axi_wmem`
(read-only weight DRAM, DPI-backed for the 488 MB image) and `axi_dram` (the
ucode store and a *writable* KV DRAM) — plus burst masters `axi_reader`
(prefetch, ≤256-beat bursts) and `axi_writer` (KV eviction, AW/W/B). On-chip:
the matmul prefetches each weight tile (C·K contiguous INT8) into a buffer before
it feeds the array; the sequencer fetches each 256-bit instruction as 4× 64-bit
beats; the KV cache is evicted to DRAM as RoPE emits K/V and prefetched per
attention head (latency hidden by the buffers, so the compute FSMs see local reads).

### 5.2 On-chip SRAM (sized for SEQ_MAX, e.g. 512)
| Buffer | Size (SEQ=512) | Purpose |
|---|---|---|
| Activation A/B (ping-pong) | 2 × d × 2B ≈ 3.6 KB (decode) / ×SEQ for prefill | residual & temporaries |
| MLP temp | d_ff × 2B ≈ 9.7 KB | gate/up/SwiGLU |
| KV cache | Hkv·hd·2·L·SEQ·2B ≈ **6.3 MB** | per-layer K,V (FP16) |
| Param SRAM | γ (3×896) + sincos(SEQ×hd) | norms + RoPE tables |
| Weight tile | TILE_OUT × TILE_K × (1B q + scale) | current matmul tile |

KV cache dominates on-chip storage; in the RTL it now **lives in DRAM** (a
writable AXI slave): RoPE evicts K/V over an AXI write burst and attention
prefetches the head's slice over an AXI read burst into a small on-chip buffer.
This keeps on-chip KV O(one head) instead of O(Hkv·hd·SEQ), the win that matters
for long sequences (the weight-tile buffer is sized the same way).

**Incremental decode** (`compile.py --gen N`) uses this directly: each layer's KV
gets its own persistent DRAM region (`KC + (l·Hkv+h)·MAXT·hd + pos·hd`), so after
the prompt is prefilled, generation runs **single-token steps** — embed the new
token, recompute one position through all layers (M=1 matmuls), append its K/V to
the cache, attend over positions 0..t — instead of re-prefilling the whole
sequence. Verified bit-exact end-to-end: "The capital of France is" → "Paris. It".

---

## 6. NPU ISA

Flat **256-bit instruction** (`rtl/common/npu_isa.vh`). The compiler unrolls all
layers/heads/positions, so the hardware sequencer is a simple fetch/decode/dispatch
loop — no loops or macro expansion in HW. Each instruction is fetched from the ucode
DRAM as **4× 64-bit AXI beats** and reassembled. Address fields index the activation
SRAM (relative; the active op's addresses are offset by the instruction's bases) or
the param/embed memories; weights live in DRAM and stream over AXI.

```
 [255:248] opcode      [247:240] flags (bit0 = has_bias)
 [239:224] M  (16b)    [223:192] N (32b, up to vocab)
 [191:160] src0        [159:128] src1     [127:96] dst
 [ 95: 64] aux0        [ 63: 32] aux1      [ 31: 0] K (32b)
```

| Op | Mnemonic | Semantics |
|---|---|---|
| 1  | `EMBED`     | dst = embed[src0]  (Qwen: token row; GPT-2: precomputed wte+wpe per position) |
| 2  | `MATMUL`    | dst[M×N] = Xact[M×K]·Wdram[N×K]^T·scale(+bias); src1=weight DRAM base, aux0=scale, aux1=bias |
| 3  | `RMSNORM`   | dst = rmsnorm(src0, γ=aux0)  (Llama/Qwen) |
| 4  | `ROPE`      | dst = rope(src0, cos/sin=aux0/aux1); identity (pos 0) doubles as a K/V copy-to-cache |
| 5  | `ATTN`      | dst = attn(q=src0, K=src1, V=aux0) over L=N keys (causal), 1/√hd scale, exp LUT |
| 6  | `SILU`      | dst = LUT(src0)  (SiLU for Qwen, GELU for GPT-2 — same op, different LUT) |
| 7  | `EMUL`      | dst = src0 ⊙ src1   (SwiGLU gate·up) |
| 8  | `EADD`      | dst = src0 + src1   (residual) |
| 9  | `ARGMAX`    | out_token = argmax(src0[0..N)) |
| 10 | `LAYERNORM` | dst = layernorm(src0, γ=aux0, β=aux1)  (GPT-2) |
| 15 | `DONE`      | end of program |

`MATMUL` is parameterized so prefill (M=seqlen) and single-token decode (M=1) use the
same op. The compiler lowers every transformer op to these primitives directly.

---

## 7. Dataflow / lowering (op → instructions)

Llama/Qwen decoder layer (per position; prefill batches M=seq):
```
norm(x)        : RMSNORM
q,k,v          : MATMUL(Wq,+b) ; MATMUL(Wk,+b) ; MATMUL(Wv,+b)
RoPE + cache   : ROPE q ; ROPE k -> KVcache ; ROPE(identity) v -> KVcache
attention      : per q-head ATTN(q, K[kvh], V[kvh])  (causal, L=pos+1)
o + residual   : MATMUL(Wo) ; EADD
norm(h)        : RMSNORM
SwiGLU + resid : MATMUL(Wgate) ; SILU ; MATMUL(Wup) ; EMUL ; MATMUL(Wdown) ; EADD
... ×L layers ; final : RMSNORM ; MATMUL(embed^T) ; ARGMAX
```
GPT-2 decoder layer — same skeleton, GPT-2-specific ops in **bold**:
```
embed          : EMBED (wte+wpe folded per position)
norm(x)        : **LAYERNORM** (γ,β)
q,k,v          : MATMUL(Wq,+b) ; MATMUL(Wk,+b) ; MATMUL(Wv,+b)   (fused c_attn, split at extract)
cache          : ROPE(identity) k,v -> KVcache   (no RoPE; q used directly)
attention      : per q-head ATTN (MHA = GQA grp 1)
o + residual   : MATMUL(Wo,+b) ; EADD
norm(h)        : **LAYERNORM** (γ,β)
GELU MLP+resid : MATMUL(Wfc,+b) ; **SILU=GELU LUT** ; MATMUL(Wproj,+b) ; EADD
... ×L layers ; final : **LAYERNORM** ; MATMUL(embed^T) ; ARGMAX
```
**Incremental decode** (`--gen N`): after prefill, each new token runs the layer
skeleton with M=1 at one growing position; K/V append to the persistent per-layer
KV-DRAM region and attention reads positions 0..t — no re-prefill.

---

## 8. Module hierarchy (files)

```
rtl/common/
  npu_isa.vh            256-bit instruction encoding + opcodes
  int8_to_fp16.v        INT8 → FP16 exact widen (dequant)
  fp16_mul.v            FP16 × FP16 → FP32 product (RNE, FTZ)
  fp16_mul_f16.v        FP16 × FP16 → FP16 (systolic PE multiply)
  fp16_add.v            FP16 + FP16 → FP16 (systolic PE accumulate)
  fp32_add.v  fp32_mul.v  fp16_to_fp32.v  fp32_to_fp16.v
  rsqrt_fp32.v          1/sqrt via Newton (RMSNorm/LayerNorm)
rtl/compute/
  pe.v                  one FP16 MAC processing element
  systolic_array.v      R×C output-stationary FP16 array
  systolic_matmul.v     W8A16 tiling engine; prefetches each weight tile over AXI
  matmul_engine.v       FP32-accumulate alternative (kept)
rtl/sfu/
  rmsnorm.v  layernorm.v  rope.v  attention.v  silu.v  eltwise.v  embed.v  argmax.v
rtl/mem/
  axi_dram.v            behavioral AXI4 DRAM slave (ucode + writable KV)
  axi_wmem.v            AXI4 weight-DRAM slave (DPI-backed 488MB / array for tiny)
  axi_reader.v          AXI4 read-burst master (weight/ucode/KV prefetch)
  axi_writer.v          AXI4 write-burst master (KV eviction)
  dram_model.v  weight_streamer.v   (legacy req/ack, superseded by AXI)
rtl/top/
  npu_top.v             memories + integrated fetch/decode/dispatch sequencer + all blocks
sw/
  npu_fp.py             bit-accurate FP16/FP32 model (single source of truth)
  extract_qwen.py / extract_gpt2.py   HF → INT8 npz + config
  tiny_model.py / tiny_gpt2.py        small random models for fast bring-up
  compile.py            Llama/Qwen + GPT-2 frontends → instruction stream + memory images
  qwen_npu.py           full-model ISS vs HF ; golden.py ; gen_*.py (per-op goldens)
sim/  Makefile (iverilog + Verilator targets) ; dpi_wmem.cpp (DPI weight/ucode DRAM)
tb/   one *_tb.v per block + npu_top_tb.v (whole-model) ; test_vectors/  (compiled images)
```

---

## 9. Verification strategy

1. **Unit:** each `rtl/` block has `tb/<name>_tb.v` that reads numpy-generated
   stimulus + expected `.hex`, asserts max rel/abs error < tol. `make <name>`.
2. **Op-level:** RMSNorm/RoPE/attn/MLP checked against `golden.py` dumps from the
   real model's first layer on a real prompt.
3. **Layer-level:** one decoder layer end-to-end vs HF hidden_states[1].
4. **Model-level:** whole network (all layers + lm_head) in `npu_top` via Verilator;
   every logit + the argmax token checked **bit-exact** vs the compiled golden.

The verification is **bit-exact, not tolerance-based**: every RTL block matches
`sw/npu_fp.py` (the hardware's exact FP16/FP32 rounding + FTZ), and `npu_fp` drives a
full-model ISS that matches HuggingFace. So RTL == npu_fp and npu_fp == HF ⇒ the
hardware computes correct inference. Realized for **Qwen2-0.5B** and **GPT-2-124M**
(151,936 / 50,257 logits + token, 0 mismatches), including incremental decode.

---

## 10. FPGA mapping notes (for synthesis later)

- **MAC array:** the FP16 systolic array (`pe`/`systolic_array`, FP16 multiply +
  FP16 accumulate) maps to a DSP per PE; the generic `*`/`+` over explicit fields let
  vendor tools infer DSPs. The array is `R×C` (4×4 here) — scale it for throughput.
  A FP32-accumulate `matmul_engine` is kept as an alternative.
- **SRAM:** the activation/param/embed/LUT memories → BRAM/URAM. They are modeled
  as **asynchronous-read** arrays; real BRAM is synchronous-read (1-cycle), so the
  compute FSMs need a pipeline stage inserted at each memory read (see SYNTHESIS §3) —
  this is the main remaining synthesizability gap.
- **DRAM/DDR over AXI4:** weights, instructions, and the KV cache all sit behind
  AXI4 slaves (`axi_wmem`, `axi_dram`) driven by burst masters (`axi_reader`,
  `axi_writer`); on FPGA these connect straight to the DDR/HBM controller (MIG) — the
  behavioral slaves are the only sim-only piece. **Bandwidth:** decode of 1 token
  reads all 488 MB INT8 weights once → at e.g. 12.8 GB/s DDR ≈ 38 ms/token
  (memory-bound, as expected for GEMV LLM decode) — the realistic perf ceiling.
- **Clocking:** single clock domain; the DDR/AXI clock-domain crossing is handled by
  the MIG IP (not modeled here).

---

## 11. Build & run

```
# 0) software env (venv has torch/transformers/numpy)
.venv/bin/python sw/extract_qwen.py            # download + INT8-quantize Qwen2-0.5B
.venv/bin/python sw/extract_gpt2.py            # ... or GPT-2
.venv/bin/python sw/golden.py --prompt "The capital of France is"   # HF golden input_ids

# 1) RTL unit tests (iverilog), self-checking & bit-exact
make -C sim primitives                         # 6 FP primitives
make -C sim rmsnorm layernorm rope attention silu eltwise systolic_matmul
make -C sim axi_reader axi_writer              # AXI4 masters

# 2) whole network via Verilator (DPI weight DRAM) — bit-exact vs golden
make -C sim vnpu NPU_MODEL=real  NPU_PROMPT=1 NPU_GEN=2     # Qwen2-0.5B, +2 decode tokens
make -C sim vnpu NPU_MODEL=gpt2tiny NPU_TID=1              # tiny GPT-2 smoke test
# real GPT-2 (manual prompt tokens):
.venv/bin/python sw/compile.py --model gpt2 --tokens "464,3139,286,4881,318" --full --gen 2
make -C sim vnpu_build && (cd sim && ./obj_dir/vnpu_sim)
```

---

## 12. Status

Built bottom-up, **verified bit-exact at every step**: FP primitives → FP16 systolic
array → W8A16 matmul → SFUs (RMSNorm/LayerNorm/RoPE/attention/SiLU·GELU/eltwise) →
`npu_top` integration → whole **Qwen2-0.5B** and **GPT-2-124M** (prefill + incremental
decode) → AXI4 memory subsystem (weights/ucode/KV all in DRAM). **Remaining toward
silicon:** async→sync BRAM conversion + pipelining (SYNTHESIS §3–4), real MIG/DDR
hookup, larger array / throughput, then synthesis + board bring-up.
