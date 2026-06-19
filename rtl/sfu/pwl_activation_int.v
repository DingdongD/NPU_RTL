// pwl_activation_int : GQA-LUT-style integer-domain PWL nonlinear SFU.
//
// Input is signed int8 activation x_int with an external power-of-two scale.
// Generated constants implement:
//   y_q = slope_q * x_int + intercept_q
// where slope_q/intercept_q use PWL_INT_SLOPE_FRAC fractional bits and
// intercept_q already includes the 2^power_bit scale compensation.
//
// This module is intentionally separate from pwl_activation.v, which is the
// FP16/FP32 compatibility path. This one is the ASIC-friendly quantized path:
// segment compare, one signed multiply, one signed add, II=1 after fill.
`timescale 1ns/1ps

module pwl_activation_int #(
    parameter AW = 32
) (
    input  wire              clk,
    input  wire              rst_n,
    input  wire              start,
    input  wire [15:0]       K,
    input  wire [1:0]        act,
    output wire [AW-1:0]     x_addr,
    input  wire signed [7:0] x_data,
    output reg               y_we,
    output reg  [AW-1:0]     y_addr,
    output reg  signed [31:0] y_data,
    output reg               busy,
    output reg               done
);
    `include "pwl_int_coeffs.vh"

    localparam S_IDLE  = 2'd0;
    localparam S_RUN   = 2'd1;
    localparam S_DRAIN = 2'd2;
    localparam S_DONE  = 2'd3;

    reg [1:0]  state;
    reg [15:0] Kr;
    reg [15:0] issue_idx;
    reg [15:0] out_count;
    reg [1:0]  act_r;
    reg [4:0]  segs_r;

    reg                s0_valid;
    reg signed [7:0]   s0_x;
    reg signed [15:0]  s0_slope;
    reg signed [31:0]  s0_intercept;
    reg [15:0]         s0_addr;

    reg                s1_valid;
    reg signed [31:0]  s1_product;
    reg signed [31:0]  s1_intercept;
    reg [15:0]         s1_addr;

    reg                s2_valid;
    reg signed [31:0]  s2_sum;
    reg [15:0]         s2_addr;

    assign x_addr = {{(AW-16){1'b0}}, issue_idx};

    function [4:0] select_segment;
        input [1:0] act_i;
        input signed [7:0] x_i;
        input [4:0] segs_i;
        integer si;
        reg found;
        begin
            select_segment = segs_i - 5'd1;
            found = 1'b0;
            for (si = 0; si < PWL_INT_MAX_SEG-1; si = si + 1) begin
                if (!found && (si < (segs_i - 1)) &&
                    ($signed({{8{x_i[7]}}, x_i}) <= pwl_int_break_const(act_i, si[4:0]))) begin
                    select_segment = si[4:0];
                    found = 1'b1;
                end
            end
        end
    endfunction

    wire [4:0] seg_sel = select_segment(act_r, x_data, segs_r);
    wire accept_input = (state == S_RUN) && (issue_idx < Kr);
    wire last_output  = s2_valid && (out_count == (Kr - 16'd1));

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state<=S_IDLE; Kr<=0; issue_idx<=0; out_count<=0; act_r<=0; segs_r<=0;
            s0_valid<=0; s0_x<=0; s0_slope<=0; s0_intercept<=0; s0_addr<=0;
            s1_valid<=0; s1_product<=0; s1_intercept<=0; s1_addr<=0;
            s2_valid<=0; s2_sum<=0; s2_addr<=0;
            y_we<=0; y_addr<={AW{1'b0}}; y_data<=0; busy<=0; done<=0;
        end else begin
            done<=1'b0;
            y_we<=s2_valid;
            y_addr<={{(AW-16){1'b0}}, s2_addr};
            y_data<=s2_sum;

            s2_valid<=s1_valid;
            s2_sum<=s1_product + s1_intercept;
            s2_addr<=s1_addr;

            s1_valid<=s0_valid;
            s1_product<=$signed(s0_slope) * $signed(s0_x);
            s1_intercept<=s0_intercept;
            s1_addr<=s0_addr;

            s0_valid<=accept_input;
            s0_x<=x_data;
            s0_slope<=pwl_int_slope_const(act_r, seg_sel);
            s0_intercept<=pwl_int_intercept_const(act_r, seg_sel);
            s0_addr<=issue_idx;

            if (s2_valid)
                out_count<=out_count + 16'd1;

            case (state)
                S_IDLE: begin
                    s0_valid<=1'b0;
                    s1_valid<=1'b0;
                    s2_valid<=1'b0;
                    y_we<=1'b0;
                    busy<=1'b0;
                    if (start) begin
                        Kr<=K;
                        issue_idx<=0;
                        out_count<=0;
                        act_r<=act;
                        segs_r<=pwl_int_segments_const(act);
                        busy<=1'b1;
                        if (K == 16'd0)
                            state<=S_DONE;
                        else
                            state<=S_RUN;
                    end
                end

                S_RUN: begin
                    if (accept_input) begin
                        if (issue_idx == Kr - 16'd1)
                            state<=S_DRAIN;
                        issue_idx<=issue_idx + 16'd1;
                    end
                end

                S_DRAIN: begin
                    if (last_output)
                        state<=S_DONE;
                end

                S_DONE: begin
                    busy<=1'b0;
                    done<=1'b1;
                    y_we<=1'b0;
                    state<=S_IDLE;
                end

                default: state<=S_IDLE;
            endcase
        end
    end
endmodule
