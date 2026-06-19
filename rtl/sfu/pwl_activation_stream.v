// pwl_activation_stream : high-throughput PWL nonlinear SFU.
//
// Same external contract as pwl_activation.v, but it keeps the FP32 mul/add
// pipelines full and carries sideband metadata through explicit valid/tag
// pipelines. This is the preferred ASIC scheduling style for long vectors.
`timescale 1ns/1ps

module pwl_activation_stream #(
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
    `ifdef PWL_COEFFS_VH
    `undef PWL_COEFFS_VH
    `endif
    `include "pwl_coeffs.vh"

    localparam S_IDLE  = 2'd0;
    localparam S_RUN   = 2'd1;
    localparam S_DRAIN = 2'd2;
    localparam S_DONE  = 2'd3;

    reg [1:0]  state;
    reg [15:0] Kr, issue_idx, out_count;
    reg [1:0]  act_r;
    reg [4:0]  segs_r;

    assign x_addr = {{(AW-16){1'b0}}, issue_idx};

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

    wire [4:0] seg_sel = select_segment(act_r, x_data, segs_r);
    wire [31:0] x_f32;
    fp16_to_fp32 u_xf (.a(x_data), .y(x_f32));

    wire accept_input = (state == S_RUN) && (issue_idx < Kr);

    reg        mul_valid;
    reg [31:0] mul_a, mul_b;
    wire       mul_out_valid;
    wire [31:0] mul_y;
    fp32_mul_pipe3 u_mul (
        .clk(clk), .rst_n(rst_n), .in_valid(mul_valid),
        .a(mul_a), .b(mul_b), .out_valid(mul_out_valid), .y(mul_y)
    );

    // Tag latency is matched to what the parent module observes from
    // fp32_mul_pipe3: issue at T, usable out_valid/y at T+4.
    reg        mt_v0, mt_v1, mt_v2, mt_v3, mt_v4, mt_v5;
    reg [15:0] mt_addr0, mt_addr1, mt_addr2, mt_addr3, mt_addr4, mt_addr5;
    reg [31:0] mt_int0, mt_int1, mt_int2, mt_int3, mt_int4, mt_int5;

    reg        add_valid;
    reg [31:0] add_a, add_b;
    wire       add_out_valid;
    wire [31:0] add_y;
    fp32_add_pipe4 u_add (
        .clk(clk), .rst_n(rst_n), .in_valid(add_valid),
        .a(add_a), .b(add_b), .out_valid(add_out_valid), .y(add_y)
    );

    // Parent-visible add latency is T+5 from add issue.
    reg        at_v0, at_v1, at_v2, at_v3, at_v4;
    reg [15:0] at_addr0, at_addr1, at_addr2, at_addr3, at_addr4;

    wire [15:0] y16;
    fp32_to_fp16 u_y (.a(add_y), .y(y16));

    wire output_fire = add_out_valid && (out_count < Kr);
    wire last_output = output_fire && (out_count == Kr - 16'd1);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state<=S_IDLE; Kr<=0; issue_idx<=0; out_count<=0; act_r<=0; segs_r<=0;
            busy<=0; done<=0; y_we<=0; y_addr<={AW{1'b0}}; y_data<=0;
            mul_valid<=0; mul_a<=0; mul_b<=0; add_valid<=0; add_a<=0; add_b<=0;
            mt_v0<=0; mt_v1<=0; mt_v2<=0; mt_v3<=0; mt_v4<=0; mt_v5<=0;
            mt_addr0<=0; mt_addr1<=0; mt_addr2<=0; mt_addr3<=0; mt_addr4<=0; mt_addr5<=0;
            mt_int0<=0; mt_int1<=0; mt_int2<=0; mt_int3<=0; mt_int4<=0; mt_int5<=0;
            at_v0<=0; at_v1<=0; at_v2<=0; at_v3<=0; at_v4<=0;
            at_addr0<=0; at_addr1<=0; at_addr2<=0; at_addr3<=0; at_addr4<=0;
        end else begin
            done<=1'b0;
            y_we<=1'b0;

            mul_valid<=accept_input;
            mul_a<=x_f32;
            mul_b<=pwl_slope_const(act_r, seg_sel);

            mt_v0<=accept_input;
            mt_v1<=mt_v0;
            mt_v2<=mt_v1;
            mt_v3<=mt_v2;
            mt_v4<=mt_v3;
            mt_v5<=mt_v4;
            mt_addr0<=issue_idx;
            mt_addr1<=mt_addr0;
            mt_addr2<=mt_addr1;
            mt_addr3<=mt_addr2;
            mt_addr4<=mt_addr3;
            mt_addr5<=mt_addr4;
            mt_int0<=pwl_intercept_const(act_r, seg_sel);
            mt_int1<=mt_int0;
            mt_int2<=mt_int1;
            mt_int3<=mt_int2;
            mt_int4<=mt_int3;
            mt_int5<=mt_int4;

            add_valid<=mul_out_valid;
            add_a<=mul_y;
            add_b<=mt_int4;

            at_v0<=mul_out_valid && mt_v2;
            at_v1<=at_v0;
            at_v2<=at_v1;
            at_v3<=at_v2;
            at_v4<=at_v3;
            at_addr0<=mt_addr2;
            at_addr1<=at_addr0;
            at_addr2<=at_addr1;
            at_addr3<=at_addr2;
            at_addr4<=at_addr3;

            if (output_fire) begin
                y_we<=1'b1;
                y_addr<={{(AW-16){1'b0}}, out_count};
                y_data<=y16;
                out_count<=out_count + 16'd1;
            end

            case (state)
                S_IDLE: if (start) begin
                    Kr<=K;
                    issue_idx<=0;
                    out_count<=0;
                    act_r<=act;
                    segs_r<=pwl_segments_const(act);
                    busy<=1'b1;
                    if (K == 16'd0) state<=S_DONE;
                    else state<=S_RUN;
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
                    state<=S_IDLE;
                end

                default: state<=S_IDLE;
            endcase
        end
    end
endmodule
