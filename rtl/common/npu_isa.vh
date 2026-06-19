// NPU instruction encoding (256-bit, flat stream emitted by sw/compile.py).
// The compiler unrolls all layers/heads -> the hardware sequencer is a simple
// fetch/decode/dispatch loop. Field accessors take the 256-bit instr word `I`.
`ifndef NPU_ISA_VH
`define NPU_ISA_VH

`define OP_NOP      8'd0
`define OP_EMBED    8'd1     // dst[0..H) = embed[tid]       ; M=H, src0=tid
`define OP_MATMUL   8'd2     // dst = x.W^T*scale(+bias)     ; M,N,K, src0=x, src1=Wdram, dst, aux0=scale, aux1=bias, flags[0]=has_bias
`define OP_RMSNORM  8'd3     // dst = rmsnorm(x, gamma)      ; K, src0=x, dst, aux0=gamma
`define OP_ROPE     8'd4     // dst = rope(q)                ; M=HD, src0=q, dst, aux0=cossin
`define OP_ATTN     8'd5     // dst = attn(q, K, V)          ; M=HD, N=L, src0=q, src1=Kbase, dst, aux0=Vbase
`define OP_SILU     8'd6     // dst = silu(x)                ; K, src0=x, dst
`define OP_EMUL     8'd7     // dst = a*b                    ; K, src0=a, src1=b, dst
`define OP_EADD     8'd8     // dst = a+b                    ; K, src0=a, src1=b, dst
`define OP_ARGMAX   8'd9     // out_idx = argmax(x[0..N))    ; N, src0=x
`define OP_LAYERNORM 8'd10   // dst = layernorm(x,gamma,beta); K, src0=x, dst, aux0=gamma, aux1=beta (GPT-2)
`define OP_SOFTMAX  8'd11    // dst = softmax(x[0..K))       ; K, src0=x, dst, aux0=exp_lut
`define OP_DMA      8'd12    // DMA command                  ; flags=subop, src0/ext, dst/int, K/length
`define OP_DONE     8'd15

`define I_OP(I)    (I[255:248])
`define I_FLAGS(I) (I[247:240])
`define I_M(I)     (I[239:224])      // 16-bit (seqlen/head_dim, <=512)
`define I_N(I)     (I[223:192])      // 32-bit (output channels; vocab=151936 > 16b)
`define I_SRC0(I)  (I[191:160])
`define I_SRC1(I)  (I[159:128])
`define I_DST(I)   (I[127:96])
`define I_AUX0(I)  (I[95:64])
`define I_AUX1(I)  (I[63:32])
`define I_K(I)     (I[31:0])         // 32-bit (contraction dim, <=4864)

`endif
