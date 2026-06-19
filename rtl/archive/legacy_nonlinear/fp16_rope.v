`timescale 1ns/1ps

// FP16 Rotary Position Embedding (RoPE)
// For each pair (x[2i], x[2i+1]):
//   y[2i]   = x[2i]   * cos(theta) - x[2i+1] * sin(theta)
//   y[2i+1] = x[2i]   * sin(theta) + x[2i+1] * cos(theta)
// where theta[i] = position * base^(-2i/d)
//
// cos/sin values are precomputed and loaded via config port
// This module applies rotation to PAIRS pairs per cycle
module fp16_rope #(
    parameter FP16_W = 16,
    parameter PAIRS  = 4,     // process 4 pairs = 8 elements per cycle
    parameter MAX_D  = 128    // max head dimension / 2
)(
    input  wire                         clk,
    input  wire                         rst_n,

    // cos/sin table write port (precomputed for each position)
    input  wire                         tbl_wr_en,
    input  wire [$clog2(MAX_D)-1:0]     tbl_wr_addr,
    input  wire [FP16_W-1:0]            tbl_wr_cos,
    input  wire [FP16_W-1:0]            tbl_wr_sin,

    // Input stream (2*PAIRS elements per cycle)
    input  wire                         in_valid,
    input  wire [2*PAIRS*FP16_W-1:0]   x_data,
    input  wire [$clog2(MAX_D)-1:0]     pair_base, // starting pair index

    // Output
    output reg                          out_valid,
    output reg  [2*PAIRS*FP16_W-1:0]   y_data
);

    // cos/sin tables
    reg [FP16_W-1:0] cos_tbl [0:MAX_D-1];
    reg [FP16_W-1:0] sin_tbl [0:MAX_D-1];

    always @(posedge clk) begin
        if (tbl_wr_en) begin
            cos_tbl[tbl_wr_addr] <= tbl_wr_cos;
            sin_tbl[tbl_wr_addr] <= tbl_wr_sin;
        end
    end

    // Per-pair rotation
    wire [FP16_W-1:0] y_even [0:PAIRS-1]; // y[2i]
    wire [FP16_W-1:0] y_odd  [0:PAIRS-1]; // y[2i+1]

    genvar g;
    generate
        for (g = 0; g < PAIRS; g = g + 1) begin : rot
            wire [FP16_W-1:0] x_e = x_data[(2*g)*FP16_W +: FP16_W];
            wire [FP16_W-1:0] x_o = x_data[(2*g+1)*FP16_W +: FP16_W];
            wire [FP16_W-1:0] c   = cos_tbl[pair_base + g];
            wire [FP16_W-1:0] s   = sin_tbl[pair_base + g];

            // x_e * cos
            wire [FP16_W-1:0] ec;
            fp16_mul u_ec (.clk(clk), .rst_n(rst_n), .en(1'b0),
                .a(x_e), .b(c), .p_comb(ec), .p(), .valid());

            // x_o * sin
            wire [FP16_W-1:0] os;
            fp16_mul u_os (.clk(clk), .rst_n(rst_n), .en(1'b0),
                .a(x_o), .b(s), .p_comb(os), .p(), .valid());

            // x_e * sin
            wire [FP16_W-1:0] es;
            fp16_mul u_es (.clk(clk), .rst_n(rst_n), .en(1'b0),
                .a(x_e), .b(s), .p_comb(es), .p(), .valid());

            // x_o * cos
            wire [FP16_W-1:0] oc;
            fp16_mul u_oc (.clk(clk), .rst_n(rst_n), .en(1'b0),
                .a(x_o), .b(c), .p_comb(oc), .p(), .valid());

            // y[2i]   = x_e*cos - x_o*sin
            fp16_adder u_ye (.clk(clk), .rst_n(rst_n), .en(1'b0),
                .a(ec), .b(os), .sub(1'b1),
                .s_comb(y_even[g]), .s(), .valid());

            // y[2i+1] = x_e*sin + x_o*cos
            fp16_adder u_yo (.clk(clk), .rst_n(rst_n), .en(1'b0),
                .a(es), .b(oc), .sub(1'b0),
                .s_comb(y_odd[g]), .s(), .valid());
        end
    endgenerate

    integer ii;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_valid <= 0;
            y_data <= 0;
        end else begin
            out_valid <= in_valid;
            if (in_valid) begin
                for (ii = 0; ii < PAIRS; ii = ii + 1) begin
                    y_data[(2*ii)*FP16_W +: FP16_W]     <= y_even[ii];
                    y_data[(2*ii+1)*FP16_W +: FP16_W]   <= y_odd[ii];
                end
            end
        end
    end

endmodule
