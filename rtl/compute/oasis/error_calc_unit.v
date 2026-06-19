`timescale 1ns/1ps

// Computes residual = A_outlier - Q(A_outlier) = A_outlier - centroid[a_idx]
module error_calc_unit #(
    parameter FP16_W       = 16,
    parameter A_IDX_W      = 4,
    parameter CHANNEL_IDX_W = 16
)(
    input  wire                      clk,
    input  wire                      rst_n,

    input  wire                      in_valid,
    output wire                      in_ready,
    input  wire [FP16_W-1:0]         outlier_value_i,
    input  wire [CHANNEL_IDX_W-1:0]  outlier_ch_i,
    input  wire [FP16_W-1:0]         activation_centroid_i, // C_A[a_idx[ch]]

    output reg                       out_valid,
    input  wire                      out_ready,
    output reg  [FP16_W-1:0]         residual_o,
    output reg  [CHANNEL_IDX_W-1:0]  outlier_ch_o
);

    assign in_ready = !out_valid | out_ready;

    // FP16 subtraction: outlier_value - centroid
    wire [FP16_W-1:0] residual_comb;
    fp16_adder u_sub (
        .clk(clk), .rst_n(rst_n), .en(1'b0),
        .a(outlier_value_i), .b(activation_centroid_i), .sub(1'b1),
        .s_comb(residual_comb), .s(), .valid()
    );

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_valid    <= 1'b0;
            residual_o   <= 16'h0;
            outlier_ch_o <= {CHANNEL_IDX_W{1'b0}};
        end else if (in_ready) begin
            out_valid    <= in_valid;
            residual_o   <= residual_comb;
            outlier_ch_o <= outlier_ch_i;
        end
    end

endmodule
