// pwl_activation : unified piecewise-linear nonlinear SFU.
//
// Supports SiLU/GELU/HardSwish through generated constants in
// test_vectors/pwl_coeffs.vh. This is an ASIC-oriented alternative to large
// function LUTs: segment select + pipelined FP32 multiply/add.
//
// Current version uses an explicit issue/wait FSM around the pipelined FP units,
// matching the rest of the latency-safe SFU stack. A throughput pass should use
// explicit queues to align sideband metadata with continuous pipe outputs.
`timescale 1ns/1ps

module pwl_activation #(
    parameter AW = 32
) (
    input  wire          clk,
    input  wire          rst_n,
    input  wire          start,
    input  wire [15:0]   K,
    input  wire [1:0]    act,
    output wire [AW-1:0] x_addr,
    input  wire [15:0]   x_data,
    output reg           y_we,
    output reg  [AW-1:0] y_addr,
    output reg  [15:0]   y_data,
    output reg           busy,
    output reg           done
);
    `include "pwl_coeffs.vh"

    localparam S_IDLE  = 3'd0;
    localparam S_MUL_I = 3'd1;
    localparam S_MUL_W = 3'd2;
    localparam S_ADD_I = 3'd3;
    localparam S_ADD_W = 3'd4;
    localparam S_DONE  = 3'd5;

    reg [2:0]  state;
    reg [15:0] Kr, ki;
    reg [1:0]  act_r;
    reg [4:0]  segs_r;
    reg [31:0] intercept_r;

    assign x_addr = {{(AW-16){1'b0}}, ki};

    function fp16_lt;
        input [15:0] a;
        input [15:0] b;
        reg a_nan, b_nan;
        begin
            a_nan = (a[14:10] == 5'h1f) && (a[9:0] != 10'd0);
            b_nan = (b[14:10] == 5'h1f) && (b[9:0] != 10'd0);
            if (a_nan || b_nan)
                fp16_lt = 1'b0;
            else if ((a[14:0] == 15'd0) && (b[14:0] == 15'd0))
                fp16_lt = 1'b0;
            else if (a[15] != b[15])
                fp16_lt = a[15];
            else if (a[15])
                fp16_lt = (a[14:0] > b[14:0]);
            else
                fp16_lt = (a[14:0] < b[14:0]);
        end
    endfunction

    function [4:0] select_segment;
        input [1:0] act_i;
        input [15:0] x_i;
        input [4:0] segs_i;
        integer si;
        reg found;
        begin
            select_segment = segs_i - 5'd1;
            found = 1'b0;
            for (si = 0; si < PWL_MAX_SEG-1; si = si + 1) begin
                if (!found && (si < (segs_i - 1)) && fp16_lt(x_i, pwl_break_const(act_i, si[4:0]))) begin
                    select_segment = si[4:0];
                    found = 1'b1;
                end
            end
        end
    endfunction

    wire [4:0]  seg_sel = select_segment(act_r, x_data, segs_r);
    wire [31:0] x_f32;
    fp16_to_fp32 u_xf (.a(x_data), .y(x_f32));

    reg        mul_valid;
    reg [31:0] mul_a, mul_b;
    wire       mul_out_valid;
    wire [31:0] mul_y;
    fp32_mul_pipe3 u_mul (
        .clk(clk), .rst_n(rst_n), .in_valid(mul_valid),
        .a(mul_a), .b(mul_b), .out_valid(mul_out_valid), .y(mul_y)
    );

    reg        add_valid;
    reg [31:0] add_a, add_b;
    wire       add_out_valid;
    wire [31:0] add_y;
    fp32_add_pipe4 u_add (
        .clk(clk), .rst_n(rst_n), .in_valid(add_valid),
        .a(add_a), .b(add_b), .out_valid(add_out_valid), .y(add_y)
    );

    wire [15:0] y16;
    fp32_to_fp16 u_y (.a(add_y), .y(y16));

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state<=S_IDLE; Kr<=0; ki<=0; act_r<=0; segs_r<=0; intercept_r<=0;
            busy<=0; done<=0; y_we<=0; y_addr<={AW{1'b0}}; y_data<=0;
            mul_valid<=0; mul_a<=0; mul_b<=0; add_valid<=0; add_a<=0; add_b<=0;
        end else begin
            done<=0; y_we<=0; mul_valid<=0; add_valid<=0;
            case (state)
                S_IDLE: if (start) begin
                    Kr<=K;
                    ki<=0;
                    act_r<=act;
                    segs_r<=pwl_segments_const(act);
                    busy<=1'b1;
                    state<=S_MUL_I;
                end

                S_MUL_I: begin
                    mul_a<=x_f32;
                    mul_b<=pwl_slope_const(act_r, seg_sel);
                    intercept_r<=pwl_intercept_const(act_r, seg_sel);
                    mul_valid<=1'b1;
                    state<=S_MUL_W;
                end

                S_MUL_W: if (mul_out_valid) begin
                    add_a<=mul_y;
                    add_b<=intercept_r;
                    state<=S_ADD_I;
                end

                S_ADD_I: begin
                    add_valid<=1'b1;
                    state<=S_ADD_W;
                end

                S_ADD_W: if (add_out_valid) begin
                    y_we<=1'b1;
                    y_addr<={{(AW-16){1'b0}}, ki};
                    y_data<=y16;
                    if (ki == Kr - 16'd1) state<=S_DONE;
                    else begin
                        ki<=ki+16'd1;
                        state<=S_MUL_I;
                    end
                end

                S_DONE: begin
                    busy<=1'b0;
                    done<=1'b1;
                    state<=S_IDLE;
                end

                default: state<=S_IDLE;
            endcase
        end
    end
endmodule
