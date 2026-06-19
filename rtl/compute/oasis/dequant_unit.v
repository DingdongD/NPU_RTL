`timescale 1ns/1ps

// Weight dequantization: maps weight index to FP16 weight value
// W_fp16 = C_W[w_idx] * scale[n]  (optional per-output-channel scale)
module dequant_unit #(
    parameter FP16_W       = 16,
    parameter W_IDX_W      = 4,
    parameter WT_CENTS     = (1 << W_IDX_W),
    parameter CHANNEL_IDX_W = 16,
    parameter LANES        = 8  // parallel dequant lanes
)(
    input  wire                              clk,
    input  wire                              rst_n,

    input  wire                              in_valid,
    output wire                              in_ready,

    // Weight indices for one outlier channel across LANES output channels
    input  wire [LANES*W_IDX_W-1:0]          w_idx_packed_i,
    // Per-output-channel scales (optional, set to FP16 1.0 = 0x3C00 if unused)
    input  wire [LANES*FP16_W-1:0]           scale_packed_i,

    // Weight codebook (shared)
    input  wire [WT_CENTS*FP16_W-1:0]        wt_codebook_packed_i,

    output reg                               out_valid,
    input  wire                              out_ready,
    output reg  [LANES*FP16_W-1:0]           w_fp16_packed_o
);

    assign in_ready = !out_valid | out_ready;

    // Unpack codebook
    wire [FP16_W-1:0] codebook [0:WT_CENTS-1];
    genvar ci;
    generate
        for (ci = 0; ci < WT_CENTS; ci = ci + 1) begin : cb_unpack
            assign codebook[ci] = wt_codebook_packed_i[ci*FP16_W +: FP16_W];
        end
    endgenerate

    // Per-lane: look up codebook[w_idx], multiply by scale
    wire [FP16_W-1:0] dequant_out [0:LANES-1];
    genvar li;
    generate
        for (li = 0; li < LANES; li = li + 1) begin : dq_lane
            wire [W_IDX_W-1:0] w_idx = w_idx_packed_i[li*W_IDX_W +: W_IDX_W];
            wire [FP16_W-1:0]  scale = scale_packed_i[li*FP16_W +: FP16_W];
            wire [FP16_W-1:0]  centroid_val = codebook[w_idx];

            fp16_mul u_mul (
                .clk(clk), .rst_n(rst_n), .en(1'b0),
                .a(centroid_val), .b(scale),
                .p_comb(dequant_out[li]), .p(), .valid()
            );
        end
    endgenerate

    // Register output
    integer i;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_valid        <= 1'b0;
            w_fp16_packed_o  <= {(LANES*FP16_W){1'b0}};
        end else if (in_ready) begin
            out_valid <= in_valid;
            if (in_valid) begin
                for (i = 0; i < LANES; i = i + 1)
                    w_fp16_packed_o[i*FP16_W +: FP16_W] <= dequant_out[i];
            end
        end
    end

endmodule

// ============================================================
// Pipelined dequantization unit with optional FP16 scale multiply
// L0: codebook lookup (registered)
// L1+: fp16_mul_pipe3_ftz per lane (when USE_SCALE=1)
// ============================================================
module dequant_unit_pipe #(
    parameter FP16_W    = 16,
    parameter W_IDX_W   = 4,
    parameter WT_CENTS  = (1 << W_IDX_W),
    parameter LANES     = 8,
    parameter USE_SCALE = 1   // 0 = bypass multiply, output after L0
)(
    input  wire                              clk,
    input  wire                              rst_n,

    input  wire                              in_valid,
    output wire                              in_ready,

    input  wire [LANES*W_IDX_W-1:0]          w_idx_packed_i,
    input  wire [LANES*FP16_W-1:0]           scale_packed_i,
    input  wire [WT_CENTS*FP16_W-1:0]        wt_codebook_packed_i,

    output wire                              out_valid,
    input  wire                              out_ready,
    output wire [LANES*FP16_W-1:0]           w_fp16_packed_o
);

    // Unpack codebook
    wire [FP16_W-1:0] codebook [0:WT_CENTS-1];
    genvar ci;
    generate
        for (ci = 0; ci < WT_CENTS; ci = ci + 1) begin : cb_unpack
            assign codebook[ci] = wt_codebook_packed_i[ci*FP16_W +: FP16_W];
        end
    endgenerate

    // L0: codebook lookup register stage
    generate
        if (USE_SCALE) begin : gen_scaled
            // L0 registers
            wire l0_ready;
            reg  l0_valid;
            reg  [LANES*FP16_W-1:0] l0_centroid;
            reg  [LANES*FP16_W-1:0] l0_scale;

            assign in_ready = !l0_valid || l0_ready;

            integer li;
            always @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    l0_valid    <= 1'b0;
                    l0_centroid <= {(LANES*FP16_W){1'b0}};
                    l0_scale    <= {(LANES*FP16_W){1'b0}};
                end else if (!l0_valid || l0_ready) begin
                    l0_valid <= in_valid;
                    if (in_valid) begin
                        for (li = 0; li < LANES; li = li + 1) begin
                            l0_centroid[li*FP16_W +: FP16_W] <=
                                codebook[w_idx_packed_i[li*W_IDX_W +: W_IDX_W]];
                            l0_scale[li*FP16_W +: FP16_W] <=
                                scale_packed_i[li*FP16_W +: FP16_W];
                        end
                    end
                end
            end

            // Per-lane fp16_mul_pipe3_ftz
            // All lanes share the same valid/ready (lock-step)
            wire [LANES-1:0] mul_in_ready_w;
            wire [LANES-1:0] mul_out_valid_w;

            assign l0_ready  = mul_in_ready_w[0]; // all lanes identical
            assign out_valid = mul_out_valid_w[0];

            genvar gi;
            for (gi = 0; gi < LANES; gi = gi + 1) begin : mul_lane
                fp16_mul_pipe3_ftz u_mul (
                    .clk(clk), .rst_n(rst_n),
                    .in_valid(l0_valid),
                    .in_ready(mul_in_ready_w[gi]),
                    .a(l0_centroid[gi*FP16_W +: FP16_W]),
                    .b(l0_scale[gi*FP16_W +: FP16_W]),
                    .out_valid(mul_out_valid_w[gi]),
                    .out_ready(out_ready),
                    .p(w_fp16_packed_o[gi*FP16_W +: FP16_W])
                );
            end

        end else begin : gen_unscaled
            // No scale multiply: just codebook lookup with 1-cycle latency
            reg  l0_valid_r;
            reg  [LANES*FP16_W-1:0] l0_centroid_r;

            assign in_ready  = !l0_valid_r || out_ready;
            assign out_valid = l0_valid_r;
            assign w_fp16_packed_o = l0_centroid_r;

            integer li;
            always @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    l0_valid_r    <= 1'b0;
                    l0_centroid_r <= {(LANES*FP16_W){1'b0}};
                end else if (!l0_valid_r || out_ready) begin
                    l0_valid_r <= in_valid;
                    if (in_valid) begin
                        for (li = 0; li < LANES; li = li + 1)
                            l0_centroid_r[li*FP16_W +: FP16_W] <=
                                codebook[w_idx_packed_i[li*W_IDX_W +: W_IDX_W]];
                    end
                end
            end
        end
    endgenerate

endmodule
