// llm_core_manager : strict-Verilog command dispatcher for the LLM RTL stack.
//
// The manager is intentionally a control-plane module. It decodes one flat
// 256-bit NPU instruction, launches exactly one execution domain, and waits for
// that domain's done pulse before accepting the next command. This keeps the
// existing golden datapaths intact while giving a cleaner integration point for
// a tensor-core style system with DMA, systolic matmul, and VPU/SFU engines.
`timescale 1ns/1ps
`include "npu_isa.vh"

module llm_core_manager #(
    parameter AW = 32
) (
    input  wire         clk,
    input  wire         rst_n,

    input  wire [255:0] cmd,
    input  wire         cmd_valid,
    output wire         cmd_ready,

    output reg          busy,
    output reg          done,
    output reg          error,
    output reg  [7:0]   active_op,
    output reg  [1:0]   active_engine,

    output reg          mat_start,
    input  wire         mat_busy,
    input  wire         mat_done,
    output reg  [15:0]  mat_m,
    output reg  [31:0]  mat_n,
    output reg  [15:0]  mat_k,
    output reg          mat_has_bias,
    output reg  [AW-1:0] mat_src0,
    output reg  [AW-1:0] mat_src1,
    output reg  [AW-1:0] mat_dst,
    output reg  [AW-1:0] mat_aux0,
    output reg  [AW-1:0] mat_aux1,

    output reg          vpu_start,
    input  wire         vpu_busy,
    input  wire         vpu_done,
    output reg  [7:0]   vpu_op,
    output reg  [15:0]  vpu_m,
    output reg  [31:0]  vpu_n,
    output reg  [15:0]  vpu_k,
    output reg  [AW-1:0] vpu_src0,
    output reg  [AW-1:0] vpu_src1,
    output reg  [AW-1:0] vpu_dst,
    output reg  [AW-1:0] vpu_aux0,
    output reg  [AW-1:0] vpu_aux1,

    output reg          dma_start,
    input  wire         dma_busy,
    input  wire         dma_done,
    output reg  [7:0]   dma_subop,
    output reg  [AW-1:0] dma_src,
    output reg  [AW-1:0] dma_dst,
    output reg  [31:0]  dma_len
);
    localparam ENG_NONE   = 2'd0;
    localparam ENG_MATMUL = 2'd1;
    localparam ENG_VPU    = 2'd2;
    localparam ENG_DMA    = 2'd3;

    localparam S_IDLE  = 2'd0;
    localparam S_ISSUE = 2'd1;
    localparam S_WAIT  = 2'd2;
    localparam S_DONE  = 2'd3;

    reg [1:0] state;

    wire [7:0]  cmd_op    = `I_OP(cmd);
    wire [7:0]  cmd_flags = `I_FLAGS(cmd);
    wire [15:0] cmd_m     = `I_M(cmd);
    wire [31:0] cmd_n     = `I_N(cmd);
    wire [31:0] cmd_k     = `I_K(cmd);
    wire [31:0] cmd_src0_full = `I_SRC0(cmd);
    wire [31:0] cmd_src1_full = `I_SRC1(cmd);
    wire [31:0] cmd_dst_full  = `I_DST(cmd);
    wire [31:0] cmd_aux0_full = `I_AUX0(cmd);
    wire [31:0] cmd_aux1_full = `I_AUX1(cmd);
    wire [AW-1:0] cmd_src0 = cmd_src0_full[AW-1:0];
    wire [AW-1:0] cmd_src1 = cmd_src1_full[AW-1:0];
    wire [AW-1:0] cmd_dst  = cmd_dst_full[AW-1:0];
    wire [AW-1:0] cmd_aux0 = cmd_aux0_full[AW-1:0];
    wire [AW-1:0] cmd_aux1 = cmd_aux1_full[AW-1:0];

    function [1:0] route_engine;
        input [7:0] op;
        begin
            case (op)
                `OP_MATMUL: route_engine = ENG_MATMUL;
                `OP_EMBED,
                `OP_RMSNORM,
                `OP_ROPE,
                `OP_ATTN,
                `OP_SILU,
                `OP_EMUL,
                `OP_EADD,
                `OP_ARGMAX,
                `OP_LAYERNORM,
                `OP_SOFTMAX: route_engine = ENG_VPU;
                `OP_DMA: route_engine = ENG_DMA;
                default: route_engine = ENG_NONE;
            endcase
        end
    endfunction

    function op_is_legal;
        input [7:0] op;
        begin
            case (op)
                `OP_NOP,
                `OP_EMBED,
                `OP_MATMUL,
                `OP_RMSNORM,
                `OP_ROPE,
                `OP_ATTN,
                `OP_SILU,
                `OP_EMUL,
                `OP_EADD,
                `OP_ARGMAX,
                `OP_LAYERNORM,
                `OP_SOFTMAX,
                `OP_DMA,
                `OP_DONE: op_is_legal = 1'b1;
                default:  op_is_legal = 1'b0;
            endcase
        end
    endfunction

    wire [1:0] cmd_engine = route_engine(cmd_op);
    wire engine_available =
        (cmd_engine == ENG_NONE) ||
        (cmd_engine == ENG_MATMUL && !mat_busy) ||
        (cmd_engine == ENG_VPU    && !vpu_busy) ||
        (cmd_engine == ENG_DMA    && !dma_busy);

    assign cmd_ready = (state == S_IDLE) && engine_available;

    wire selected_done =
        (active_engine == ENG_MATMUL) ? mat_done :
        (active_engine == ENG_VPU)    ? vpu_done :
        (active_engine == ENG_DMA)    ? dma_done : 1'b1;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE;
            busy <= 1'b0;
            done <= 1'b0;
            error <= 1'b0;
            active_op <= `OP_NOP;
            active_engine <= ENG_NONE;
            mat_start <= 1'b0;
            vpu_start <= 1'b0;
            dma_start <= 1'b0;
            mat_m <= 16'd0;
            mat_n <= 32'd0;
            mat_k <= 16'd0;
            mat_has_bias <= 1'b0;
            mat_src0 <= {AW{1'b0}};
            mat_src1 <= {AW{1'b0}};
            mat_dst <= {AW{1'b0}};
            mat_aux0 <= {AW{1'b0}};
            mat_aux1 <= {AW{1'b0}};
            vpu_op <= `OP_NOP;
            vpu_m <= 16'd0;
            vpu_n <= 32'd0;
            vpu_k <= 16'd0;
            vpu_src0 <= {AW{1'b0}};
            vpu_src1 <= {AW{1'b0}};
            vpu_dst <= {AW{1'b0}};
            vpu_aux0 <= {AW{1'b0}};
            vpu_aux1 <= {AW{1'b0}};
            dma_subop <= 8'd0;
            dma_src <= {AW{1'b0}};
            dma_dst <= {AW{1'b0}};
            dma_len <= 32'd0;
        end else begin
            done <= 1'b0;
            mat_start <= 1'b0;
            vpu_start <= 1'b0;
            dma_start <= 1'b0;

            case (state)
                S_IDLE: begin
                    busy <= 1'b0;
                    if (cmd_valid && cmd_ready) begin
                        active_op <= cmd_op;
                        active_engine <= cmd_engine;
                        error <= !op_is_legal(cmd_op);
                        mat_m <= cmd_m;
                        mat_n <= cmd_n;
                        mat_k <= cmd_k[15:0];
                        mat_has_bias <= cmd_flags[0];
                        mat_src0 <= cmd_src0;
                        mat_src1 <= cmd_src1;
                        mat_dst <= cmd_dst;
                        mat_aux0 <= cmd_aux0;
                        mat_aux1 <= cmd_aux1;
                        vpu_op <= cmd_op;
                        vpu_m <= cmd_m;
                        vpu_n <= cmd_n;
                        vpu_k <= cmd_k[15:0];
                        vpu_src0 <= cmd_src0;
                        vpu_src1 <= cmd_src1;
                        vpu_dst <= cmd_dst;
                        vpu_aux0 <= cmd_aux0;
                        vpu_aux1 <= cmd_aux1;
                        dma_subop <= cmd_flags;
                        dma_src <= cmd_src0;
                        dma_dst <= cmd_dst;
                        dma_len <= cmd_k;

                        if (!op_is_legal(cmd_op) || cmd_engine == ENG_NONE) begin
                            state <= S_DONE;
                        end else begin
                            busy <= 1'b1;
                            state <= S_ISSUE;
                        end
                    end
                end

                S_ISSUE: begin
                    busy <= 1'b1;
                    case (active_engine)
                        ENG_MATMUL: mat_start <= 1'b1;
                        ENG_VPU:    vpu_start <= 1'b1;
                        ENG_DMA:    dma_start <= 1'b1;
                        default: ;
                    endcase
                    state <= S_WAIT;
                end

                S_WAIT: begin
                    busy <= 1'b1;
                    if (selected_done) begin
                        state <= S_DONE;
                    end
                end

                S_DONE: begin
                    busy <= 1'b0;
                    done <= 1'b1;
                    state <= S_IDLE;
                end

                default: begin
                    busy <= 1'b0;
                    state <= S_IDLE;
                end
            endcase
        end
    end
endmodule
