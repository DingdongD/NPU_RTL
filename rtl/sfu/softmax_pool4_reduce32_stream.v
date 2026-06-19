// softmax_pool4_reduce32_stream : 4-lane stable softmax pooling.
//
// Computes one scalar:
//   y = sum_k(exp(x[k] - max(x)) * v[k]) / sum_k(exp(x[k] - max(x)))
//
// Compared with softmax_pool_reduce8_stream, this version exposes four score,
// value, and exp-LUT ports. The vector work is issued four elements per cycle.
`timescale 1ns/1ps
module softmax_pool4_reduce32_stream #(
    parameter AW = 32
) (
    input  wire          clk,
    input  wire          rst_n,
    input  wire          start,
    input  wire [15:0]   K,
    output wire [AW-1:0] x0_addr,
    output wire [AW-1:0] x1_addr,
    output wire [AW-1:0] x2_addr,
    output wire [AW-1:0] x3_addr,
    input  wire [15:0]   x0_data,
    input  wire [15:0]   x1_data,
    input  wire [15:0]   x2_data,
    input  wire [15:0]   x3_data,
    output wire [AW-1:0] v0_addr,
    output wire [AW-1:0] v1_addr,
    output wire [AW-1:0] v2_addr,
    output wire [AW-1:0] v3_addr,
    input  wire [15:0]   v0_data,
    input  wire [15:0]   v1_data,
    input  wire [15:0]   v2_data,
    input  wire [15:0]   v3_data,
    output wire [AW-1:0] elut0_addr,
    output wire [AW-1:0] elut1_addr,
    output wire [AW-1:0] elut2_addr,
    output wire [AW-1:0] elut3_addr,
    input  wire [15:0]   elut0_data,
    input  wire [15:0]   elut1_data,
    input  wire [15:0]   elut2_data,
    input  wire [15:0]   elut3_data,
    output reg           y_we,
    output reg  [AW-1:0] y_addr,
    output reg  [15:0]   y_data,
    output reg           busy,
    output reg           done
);
    localparam S_IDLE       = 4'd0;
    localparam S_MAX        = 4'd1;
    localparam S_ACC_RUN    = 4'd2;
    localparam S_ACC_DRAIN  = 4'd3;
    localparam S_FOLD_ISSUE = 4'd4;
    localparam S_FOLD_WAIT  = 4'd5;
    localparam S_RECIP_I    = 4'd6;
    localparam S_RECIP_W    = 4'd7;
    localparam S_OUT_I      = 4'd8;
    localparam S_OUT_W      = 4'd9;
    localparam S_DONE       = 4'd10;

    localparam DSUB_TAG_TAP = 5;
    localparam MUL_TAG_TAP  = 4;
    localparam ADD_TAG_TAP  = 5;

    reg [3:0]  state;
    reg [15:0] Kr, base, den_count, num_count;
    reg [4:0]  fold_idx;
    reg [31:0] maxv, denom, numer, recip;
    reg [31:0] den_part [0:31];
    reg [31:0] num_part [0:31];
    reg [15:0] elut_idx_r [0:3];
    reg [4:0]  dsub_part_t [0:3][0:6];
    reg [4:0]  den_part_r [0:3];
    reg [4:0]  den_part_t [0:3][0:6];
    reg [4:0]  mul_part_t [0:3][0:4];
    reg [4:0]  num_part_t [0:3][0:6];
    reg [15:0] v_t [0:3][0:6];
    reg [15:0] v_exp_r [0:3];
    reg        act_t [0:3][0:6];
    reg        exp_valid_d [0:3];
    integer ti, li;

    wire [15:0] idx0 = base;
    wire [15:0] idx1 = base + 16'd1;
    wire [15:0] idx2 = base + 16'd2;
    wire [15:0] idx3 = base + 16'd3;
    wire        a0 = idx0 < Kr;
    wire        a1 = idx1 < Kr;
    wire        a2 = idx2 < Kr;
    wire        a3 = idx3 < Kr;
    wire [15:0] safe0 = a0 ? idx0 : (Kr - 16'd1);
    wire [15:0] safe1 = a1 ? idx1 : (Kr - 16'd1);
    wire [15:0] safe2 = a2 ? idx2 : (Kr - 16'd1);
    wire [15:0] safe3 = a3 ? idx3 : (Kr - 16'd1);

    assign x0_addr = {{(AW-16){1'b0}}, safe0};
    assign x1_addr = {{(AW-16){1'b0}}, safe1};
    assign x2_addr = {{(AW-16){1'b0}}, safe2};
    assign x3_addr = {{(AW-16){1'b0}}, safe3};
    assign v0_addr = x0_addr;
    assign v1_addr = x1_addr;
    assign v2_addr = x2_addr;
    assign v3_addr = x3_addr;
    assign elut0_addr = {{(AW-16){1'b0}}, elut_idx_r[0]};
    assign elut1_addr = {{(AW-16){1'b0}}, elut_idx_r[1]};
    assign elut2_addr = {{(AW-16){1'b0}}, elut_idx_r[2]};
    assign elut3_addr = {{(AW-16){1'b0}}, elut_idx_r[3]};

    wire [31:0] xf0, xf1, xf2, xf3;
    wire [31:0] ew0, ew1, ew2, ew3;
    wire [31:0] vf0, vf1, vf2, vf3;
    fp16_to_fp32 u_xf0 (.a(x0_data), .y(xf0));
    fp16_to_fp32 u_xf1 (.a(x1_data), .y(xf1));
    fp16_to_fp32 u_xf2 (.a(x2_data), .y(xf2));
    fp16_to_fp32 u_xf3 (.a(x3_data), .y(xf3));
    fp16_to_fp32 u_ew0 (.a(elut0_data), .y(ew0));
    fp16_to_fp32 u_ew1 (.a(elut1_data), .y(ew1));
    fp16_to_fp32 u_ew2 (.a(elut2_data), .y(ew2));
    fp16_to_fp32 u_ew3 (.a(elut3_data), .y(ew3));
    fp16_to_fp32 u_vf0 (.a(v_exp_r[0]), .y(vf0));
    fp16_to_fp32 u_vf1 (.a(v_exp_r[1]), .y(vf1));
    fp16_to_fp32 u_vf2 (.a(v_exp_r[2]), .y(vf2));
    fp16_to_fp32 u_vf3 (.a(v_exp_r[3]), .y(vf3));

    function fgt;
        input [31:0] a;
        input [31:0] b;
        begin
            fgt = (a != b) && ((a[31] != b[31]) ? b[31]
                  : (a[31] ? (a[30:0] < b[30:0]) : (a[30:0] > b[30:0])));
        end
    endfunction

    function [31:0] fmax2;
        input [31:0] a;
        input [31:0] b;
        begin
            fmax2 = fgt(a, b) ? a : b;
        end
    endfunction

    wire [31:0] max01 = fmax2(a0 ? xf0 : 32'hFF800000, a1 ? xf1 : 32'hFF800000);
    wire [31:0] max23 = fmax2(a2 ? xf2 : 32'hFF800000, a3 ? xf3 : 32'hFF800000);
    wire [31:0] max4  = fmax2(max01, max23);

    reg [3:0] active_pop;
    always @(*) begin
        active_pop = {3'd0, a0} + {3'd0, a1} + {3'd0, a2} + {3'd0, a3};
    end

    reg        dsub_valid [0:3];
    reg [31:0] dsub_a [0:3];
    reg [31:0] dsub_b [0:3];
    wire       dsub_out_valid [0:3];
    wire [31:0] dsub_y [0:3];
    fp32_add_pipe4 u_dsub0 (.clk(clk), .rst_n(rst_n), .in_valid(dsub_valid[0]), .a(dsub_a[0]), .b(dsub_b[0]), .out_valid(dsub_out_valid[0]), .y(dsub_y[0]));
    fp32_add_pipe4 u_dsub1 (.clk(clk), .rst_n(rst_n), .in_valid(dsub_valid[1]), .a(dsub_a[1]), .b(dsub_b[1]), .out_valid(dsub_out_valid[1]), .y(dsub_y[1]));
    fp32_add_pipe4 u_dsub2 (.clk(clk), .rst_n(rst_n), .in_valid(dsub_valid[2]), .a(dsub_a[2]), .b(dsub_b[2]), .out_valid(dsub_out_valid[2]), .y(dsub_y[2]));
    fp32_add_pipe4 u_dsub3 (.clk(clk), .rst_n(rst_n), .in_valid(dsub_valid[3]), .a(dsub_a[3]), .b(dsub_b[3]), .out_valid(dsub_out_valid[3]), .y(dsub_y[3]));

    reg        den_valid [0:3];
    reg [31:0] den_a [0:3];
    reg [31:0] den_b [0:3];
    wire       den_out_valid [0:3];
    wire [31:0] den_y [0:3];
    fp32_add_pipe4 u_den0 (.clk(clk), .rst_n(rst_n), .in_valid(den_valid[0]), .a(den_a[0]), .b(den_b[0]), .out_valid(den_out_valid[0]), .y(den_y[0]));
    fp32_add_pipe4 u_den1 (.clk(clk), .rst_n(rst_n), .in_valid(den_valid[1]), .a(den_a[1]), .b(den_b[1]), .out_valid(den_out_valid[1]), .y(den_y[1]));
    fp32_add_pipe4 u_den2 (.clk(clk), .rst_n(rst_n), .in_valid(den_valid[2]), .a(den_a[2]), .b(den_b[2]), .out_valid(den_out_valid[2]), .y(den_y[2]));
    fp32_add_pipe4 u_den3 (.clk(clk), .rst_n(rst_n), .in_valid(den_valid[3]), .a(den_a[3]), .b(den_b[3]), .out_valid(den_out_valid[3]), .y(den_y[3]));

    reg        num_valid [0:3];
    reg [31:0] num_a [0:3];
    reg [31:0] num_b [0:3];
    wire       num_out_valid [0:3];
    wire [31:0] num_y [0:3];
    fp32_add_pipe4 u_num0 (.clk(clk), .rst_n(rst_n), .in_valid(num_valid[0]), .a(num_a[0]), .b(num_b[0]), .out_valid(num_out_valid[0]), .y(num_y[0]));
    fp32_add_pipe4 u_num1 (.clk(clk), .rst_n(rst_n), .in_valid(num_valid[1]), .a(num_a[1]), .b(num_b[1]), .out_valid(num_out_valid[1]), .y(num_y[1]));
    fp32_add_pipe4 u_num2 (.clk(clk), .rst_n(rst_n), .in_valid(num_valid[2]), .a(num_a[2]), .b(num_b[2]), .out_valid(num_out_valid[2]), .y(num_y[2]));
    fp32_add_pipe4 u_num3 (.clk(clk), .rst_n(rst_n), .in_valid(num_valid[3]), .a(num_a[3]), .b(num_b[3]), .out_valid(num_out_valid[3]), .y(num_y[3]));

    reg        mul_valid [0:3];
    reg [31:0] mul_a [0:3];
    reg [31:0] mul_b [0:3];
    wire       mul_out_valid [0:3];
    wire [31:0] mul_y [0:3];
    fp32_mul_pipe3 u_mul0 (.clk(clk), .rst_n(rst_n), .in_valid(mul_valid[0]), .a(mul_a[0]), .b(mul_b[0]), .out_valid(mul_out_valid[0]), .y(mul_y[0]));
    fp32_mul_pipe3 u_mul1 (.clk(clk), .rst_n(rst_n), .in_valid(mul_valid[1]), .a(mul_a[1]), .b(mul_b[1]), .out_valid(mul_out_valid[1]), .y(mul_y[1]));
    fp32_mul_pipe3 u_mul2 (.clk(clk), .rst_n(rst_n), .in_valid(mul_valid[2]), .a(mul_a[2]), .b(mul_b[2]), .out_valid(mul_out_valid[2]), .y(mul_y[2]));
    fp32_mul_pipe3 u_mul3 (.clk(clk), .rst_n(rst_n), .in_valid(mul_valid[3]), .a(mul_a[3]), .b(mul_b[3]), .out_valid(mul_out_valid[3]), .y(mul_y[3]));

    reg        fold_den_valid, fold_num_valid, out_mul_valid, rcp_valid;
    reg [31:0] fold_den_a, fold_den_b, fold_num_a, fold_num_b, out_mul_a, out_mul_b, rcp_x;
    wire       fold_den_out_valid, fold_num_out_valid, out_mul_out_valid, rcp_out_valid;
    wire [31:0] fold_den_y, fold_num_y, out_mul_y, rcp_y;
    fp32_add_pipe4 u_fold_den (.clk(clk), .rst_n(rst_n), .in_valid(fold_den_valid), .a(fold_den_a), .b(fold_den_b), .out_valid(fold_den_out_valid), .y(fold_den_y));
    fp32_add_pipe4 u_fold_num (.clk(clk), .rst_n(rst_n), .in_valid(fold_num_valid), .a(fold_num_a), .b(fold_num_b), .out_valid(fold_num_out_valid), .y(fold_num_y));
    fp32_mul_pipe3 u_out_mul (.clk(clk), .rst_n(rst_n), .in_valid(out_mul_valid), .a(out_mul_a), .b(out_mul_b), .out_valid(out_mul_out_valid), .y(out_mul_y));
    fp32_recip_pipe u_rcp (.clk(clk), .rst_n(rst_n), .in_valid(rcp_valid), .x(rcp_x), .out_valid(rcp_out_valid), .y(rcp_y));

    wire [15:0] d16_0, d16_1, d16_2, d16_3, y16;
    fp32_to_fp16 u_d16_0 (.a(dsub_y[0]), .y(d16_0));
    fp32_to_fp16 u_d16_1 (.a(dsub_y[1]), .y(d16_1));
    fp32_to_fp16 u_d16_2 (.a(dsub_y[2]), .y(d16_2));
    fp32_to_fp16 u_d16_3 (.a(dsub_y[3]), .y(d16_3));
    fp32_to_fp16 u_y16   (.a(out_mul_y),  .y(y16));

    wire [31:0] fold_den_val = den_part[fold_idx];
    wire [31:0] fold_num_val = num_part[fold_idx];
    wire acc_done = (den_count == Kr) && (num_count == Kr);
    wire den_fire0 = den_out_valid[0] && ((state == S_ACC_RUN) || (state == S_ACC_DRAIN)) && (den_count < Kr);
    wire den_fire1 = den_out_valid[1] && ((state == S_ACC_RUN) || (state == S_ACC_DRAIN)) && (den_count < Kr);
    wire den_fire2 = den_out_valid[2] && ((state == S_ACC_RUN) || (state == S_ACC_DRAIN)) && (den_count < Kr);
    wire den_fire3 = den_out_valid[3] && ((state == S_ACC_RUN) || (state == S_ACC_DRAIN)) && (den_count < Kr);
    wire num_fire0 = num_out_valid[0] && ((state == S_ACC_RUN) || (state == S_ACC_DRAIN)) && (num_count < Kr);
    wire num_fire1 = num_out_valid[1] && ((state == S_ACC_RUN) || (state == S_ACC_DRAIN)) && (num_count < Kr);
    wire num_fire2 = num_out_valid[2] && ((state == S_ACC_RUN) || (state == S_ACC_DRAIN)) && (num_count < Kr);
    wire num_fire3 = num_out_valid[3] && ((state == S_ACC_RUN) || (state == S_ACC_DRAIN)) && (num_count < Kr);
    wire [2:0] den_fire_count = {2'd0, den_fire0} + {2'd0, den_fire1} + {2'd0, den_fire2} + {2'd0, den_fire3};
    wire [2:0] num_fire_count = {2'd0, num_fire0} + {2'd0, num_fire1} + {2'd0, num_fire2} + {2'd0, num_fire3};

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state<=S_IDLE; busy<=0; done<=0; y_we<=0; Kr<=0; base<=0; den_count<=0; num_count<=0;
            fold_idx<=0; maxv<=32'hFF800000; denom<=0; numer<=0; recip<=0;
            fold_den_valid<=0; fold_num_valid<=0; out_mul_valid<=0; rcp_valid<=0;
            fold_den_a<=0; fold_den_b<=0; fold_num_a<=0; fold_num_b<=0; out_mul_a<=0; out_mul_b<=0; rcp_x<=0;
            y_addr<={AW{1'b0}}; y_data<=0;
            for (ti = 0; ti < 32; ti = ti + 1) begin
                den_part[ti]<=0;
                num_part[ti]<=0;
            end
            for (li = 0; li < 4; li = li + 1) begin
                elut_idx_r[li]<=0; den_part_r[li]<=0; v_exp_r[li]<=0; exp_valid_d[li]<=0;
                dsub_valid[li]<=0; dsub_a[li]<=0; dsub_b[li]<=0;
                den_valid[li]<=0; den_a[li]<=0; den_b[li]<=0;
                num_valid[li]<=0; num_a[li]<=0; num_b[li]<=0;
                mul_valid[li]<=0; mul_a[li]<=0; mul_b[li]<=0;
                for (ti = 0; ti < 7; ti = ti + 1) begin
                    dsub_part_t[li][ti]<=0;
                    den_part_t[li][ti]<=0;
                    num_part_t[li][ti]<=0;
                    v_t[li][ti]<=0;
                    act_t[li][ti]<=0;
                end
                for (ti = 0; ti < 5; ti = ti + 1)
                    mul_part_t[li][ti]<=0;
            end
        end else begin
            done<=0; y_we<=0; fold_den_valid<=0; fold_num_valid<=0; out_mul_valid<=0; rcp_valid<=0;
            for (li = 0; li < 4; li = li + 1) begin
                dsub_valid[li]<=0; den_valid[li]<=0; num_valid[li]<=0; mul_valid[li]<=0;
                exp_valid_d[li]<=dsub_out_valid[li] && act_t[li][DSUB_TAG_TAP] &&
                                  ((state == S_ACC_RUN) || (state == S_ACC_DRAIN));
                for (ti = 6; ti > 0; ti = ti - 1) begin
                    dsub_part_t[li][ti]<=dsub_part_t[li][ti-1];
                    den_part_t[li][ti]<=den_part_t[li][ti-1];
                    num_part_t[li][ti]<=num_part_t[li][ti-1];
                    v_t[li][ti]<=v_t[li][ti-1];
                    act_t[li][ti]<=act_t[li][ti-1];
                end
                for (ti = 4; ti > 0; ti = ti - 1)
                    mul_part_t[li][ti]<=mul_part_t[li][ti-1];
            end

            dsub_part_t[0][0]<=idx0[4:0]; dsub_part_t[1][0]<=idx1[4:0];
            dsub_part_t[2][0]<=idx2[4:0]; dsub_part_t[3][0]<=idx3[4:0];
            v_t[0][0]<=v0_data; v_t[1][0]<=v1_data; v_t[2][0]<=v2_data; v_t[3][0]<=v3_data;
            act_t[0][0]<= (state == S_ACC_RUN) && a0;
            act_t[1][0]<= (state == S_ACC_RUN) && a1;
            act_t[2][0]<= (state == S_ACC_RUN) && a2;
            act_t[3][0]<= (state == S_ACC_RUN) && a3;

            for (li = 0; li < 4; li = li + 1) begin
                den_part_t[li][0]<=exp_valid_d[li] ? den_part_r[li] : 5'd0;
                mul_part_t[li][0]<=exp_valid_d[li] ? den_part_r[li] : 5'd0;
                num_part_t[li][0]<=mul_out_valid[li] ? mul_part_t[li][MUL_TAG_TAP] : 5'd0;
            end

            if (dsub_out_valid[0]) begin elut_idx_r[0]<=d16_0; den_part_r[0]<=dsub_part_t[0][DSUB_TAG_TAP]; v_exp_r[0]<=v_t[0][DSUB_TAG_TAP]; end
            if (dsub_out_valid[1]) begin elut_idx_r[1]<=d16_1; den_part_r[1]<=dsub_part_t[1][DSUB_TAG_TAP]; v_exp_r[1]<=v_t[1][DSUB_TAG_TAP]; end
            if (dsub_out_valid[2]) begin elut_idx_r[2]<=d16_2; den_part_r[2]<=dsub_part_t[2][DSUB_TAG_TAP]; v_exp_r[2]<=v_t[2][DSUB_TAG_TAP]; end
            if (dsub_out_valid[3]) begin elut_idx_r[3]<=d16_3; den_part_r[3]<=dsub_part_t[3][DSUB_TAG_TAP]; v_exp_r[3]<=v_t[3][DSUB_TAG_TAP]; end

            if (exp_valid_d[0]) begin den_a[0]<=den_part[den_part_r[0]]; den_b[0]<=ew0; den_valid[0]<=1'b1; mul_a[0]<=ew0; mul_b[0]<=vf0; mul_valid[0]<=1'b1; end
            if (exp_valid_d[1]) begin den_a[1]<=den_part[den_part_r[1]]; den_b[1]<=ew1; den_valid[1]<=1'b1; mul_a[1]<=ew1; mul_b[1]<=vf1; mul_valid[1]<=1'b1; end
            if (exp_valid_d[2]) begin den_a[2]<=den_part[den_part_r[2]]; den_b[2]<=ew2; den_valid[2]<=1'b1; mul_a[2]<=ew2; mul_b[2]<=vf2; mul_valid[2]<=1'b1; end
            if (exp_valid_d[3]) begin den_a[3]<=den_part[den_part_r[3]]; den_b[3]<=ew3; den_valid[3]<=1'b1; mul_a[3]<=ew3; mul_b[3]<=vf3; mul_valid[3]<=1'b1; end

            for (li = 0; li < 4; li = li + 1) begin
                if (mul_out_valid[li] && ((state == S_ACC_RUN) || (state == S_ACC_DRAIN))) begin
                    num_a[li]<=num_part[mul_part_t[li][MUL_TAG_TAP]];
                    num_b[li]<=mul_y[li];
                    num_valid[li]<=1'b1;
                end
                if ((li == 0 && den_fire0) || (li == 1 && den_fire1) ||
                    (li == 2 && den_fire2) || (li == 3 && den_fire3)) begin
                    den_part[den_part_t[li][ADD_TAG_TAP]]<=den_y[li];
                end
                if ((li == 0 && num_fire0) || (li == 1 && num_fire1) ||
                    (li == 2 && num_fire2) || (li == 3 && num_fire3)) begin
                    num_part[num_part_t[li][ADD_TAG_TAP]]<=num_y[li];
                end
            end
            if (den_fire_count != 3'd0)
                den_count<=den_count + {13'd0, den_fire_count};
            if (num_fire_count != 3'd0)
                num_count<=num_count + {13'd0, num_fire_count};

            case (state)
                S_IDLE: if (start) begin
                    Kr<=K; base<=0; den_count<=0; num_count<=0; fold_idx<=0;
                    maxv<=32'hFF800000; denom<=0; numer<=0; recip<=0;
                    for (ti = 0; ti < 32; ti = ti + 1) begin
                        den_part[ti]<=0;
                        num_part[ti]<=0;
                    end
                    busy<=1; state<=S_MAX;
                end

                S_MAX: begin
                    if (fgt(max4, maxv)) maxv<=max4;
                    if (base + 16'd4 >= Kr) begin base<=0; den_count<=0; num_count<=0; state<=S_ACC_RUN; end
                    else base<=base + 16'd4;
                end

                S_ACC_RUN: begin
                    if (a0) begin dsub_a[0]<=xf0; dsub_b[0]<={~maxv[31], maxv[30:0]}; dsub_valid[0]<=1'b1; end
                    if (a1) begin dsub_a[1]<=xf1; dsub_b[1]<={~maxv[31], maxv[30:0]}; dsub_valid[1]<=1'b1; end
                    if (a2) begin dsub_a[2]<=xf2; dsub_b[2]<={~maxv[31], maxv[30:0]}; dsub_valid[2]<=1'b1; end
                    if (a3) begin dsub_a[3]<=xf3; dsub_b[3]<={~maxv[31], maxv[30:0]}; dsub_valid[3]<=1'b1; end
                    if (base + 16'd4 >= Kr)
                        state<=S_ACC_DRAIN;
                    base<=base + 16'd4;
                end

                S_ACC_DRAIN: begin
                    if (acc_done) begin denom<=0; numer<=0; fold_idx<=0; state<=S_FOLD_ISSUE; end
                end

                S_FOLD_ISSUE: begin
                    fold_den_a<=denom; fold_den_b<=fold_den_val; fold_den_valid<=1'b1;
                    fold_num_a<=numer; fold_num_b<=fold_num_val; fold_num_valid<=1'b1;
                    state<=S_FOLD_WAIT;
                end
                S_FOLD_WAIT: if (fold_den_out_valid && fold_num_out_valid) begin
                    denom<=fold_den_y; numer<=fold_num_y;
                    if (fold_idx == 5'd31) state<=S_RECIP_I;
                    else begin fold_idx<=fold_idx + 5'd1; state<=S_FOLD_ISSUE; end
                end

                S_RECIP_I: begin rcp_x<=denom; rcp_valid<=1'b1; state<=S_RECIP_W; end
                S_RECIP_W: if (rcp_out_valid) begin recip<=rcp_y; state<=S_OUT_I; end

                S_OUT_I: begin out_mul_a<=numer; out_mul_b<=recip; out_mul_valid<=1'b1; state<=S_OUT_W; end
                S_OUT_W: if (out_mul_out_valid) begin
                    y_we<=1'b1; y_addr<={AW{1'b0}}; y_data<=y16; state<=S_DONE;
                end

                S_DONE: begin busy<=0; done<=1; state<=S_IDLE; end
                default: state<=S_IDLE;
            endcase
        end
    end
endmodule
