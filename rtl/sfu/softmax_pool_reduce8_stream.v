// softmax_pool_reduce8_stream : stable softmax pooling.
//
// Computes one scalar:
//   y = sum_k(exp(x[k] - max(x)) * v[k]) / sum_k(exp(x[k] - max(x)))
//
// This is the useful fused form for one attention value lane. It avoids writing
// K softmax probabilities and accumulates numerator/denominator in the same
// streamed pass after the max scan.
`timescale 1ns/1ps
module softmax_pool_reduce8_stream #(
    parameter AW = 32
) (
    input  wire          clk,
    input  wire          rst_n,
    input  wire          start,
    input  wire [15:0]   K,
    output wire [AW-1:0] x_addr,
    input  wire [15:0]   x_data,
    output wire [AW-1:0] v_addr,
    input  wire [15:0]   v_data,
    output wire [AW-1:0] elut_addr,
    input  wire [15:0]   elut_data,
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
    reg [15:0] Kr, ki, den_count, num_count, elut_idx_r;
    reg [3:0]  fold_idx;
    reg [31:0] maxv, denom, numer, recip;
    reg [31:0] den_part [0:7];
    reg [31:0] num_part [0:7];
    reg [2:0]  dsub_lane_t [0:6];
    reg [2:0]  den_lane_r;
    reg [2:0]  den_lane_t [0:6];
    reg [2:0]  mul_lane_t [0:4];
    reg [2:0]  num_lane_t [0:6];
    reg [15:0] v_t [0:6];
    reg [15:0] v_exp_r;
    reg        exp_valid_d;
    integer ti;

    wire [15:0] mem_idx = (ki < Kr) ? ki : (Kr - 16'd1);
    assign x_addr    = {{(AW-16){1'b0}}, mem_idx};
    assign v_addr    = {{(AW-16){1'b0}}, mem_idx};
    assign elut_addr = {{(AW-16){1'b0}}, elut_idx_r};

    wire [2:0] lane_now = ki[2:0];
    wire [31:0] den_lane_acc = den_part[den_lane_r];
    wire [31:0] num_lane_acc = num_part[mul_lane_t[MUL_TAG_TAP]];
    wire [31:0] den_fold_val = (fold_idx < 4'd8) ? den_part[fold_idx[2:0]] : 32'd0;
    wire [31:0] num_fold_val = (fold_idx < 4'd8) ? num_part[fold_idx[2:0]] : 32'd0;

    wire [31:0] xf, ew, vf;
    fp16_to_fp32 u_xf (.a(x_data),    .y(xf));
    fp16_to_fp32 u_ew (.a(elut_data), .y(ew));
    fp16_to_fp32 u_vf (.a(v_exp_r),   .y(vf));

    reg        dsub_valid;
    reg [31:0] dsub_a, dsub_b;
    wire       dsub_out_valid;
    wire [31:0] dsub_y;
    fp32_add_pipe4 u_dsub (
        .clk(clk), .rst_n(rst_n), .in_valid(dsub_valid),
        .a(dsub_a), .b(dsub_b), .out_valid(dsub_out_valid), .y(dsub_y)
    );

    reg        den_valid;
    reg [31:0] den_a, den_b;
    wire       den_out_valid;
    wire [31:0] den_y;
    fp32_add_pipe4 u_den (
        .clk(clk), .rst_n(rst_n), .in_valid(den_valid),
        .a(den_a), .b(den_b), .out_valid(den_out_valid), .y(den_y)
    );

    reg        num_add_valid;
    reg [31:0] num_add_a, num_add_b;
    wire       num_add_out_valid;
    wire [31:0] num_add_y;
    fp32_add_pipe4 u_num_add (
        .clk(clk), .rst_n(rst_n), .in_valid(num_add_valid),
        .a(num_add_a), .b(num_add_b), .out_valid(num_add_out_valid), .y(num_add_y)
    );

    reg        mul_valid;
    reg [31:0] mul_a, mul_b;
    wire       mul_out_valid;
    wire [31:0] mul_y;
    fp32_mul_pipe3 u_mul (
        .clk(clk), .rst_n(rst_n), .in_valid(mul_valid),
        .a(mul_a), .b(mul_b), .out_valid(mul_out_valid), .y(mul_y)
    );

    reg        rcp_valid;
    reg [31:0] rcp_x;
    wire       rcp_out_valid;
    wire [31:0] rcp_y;
    fp32_recip_pipe u_rcp (
        .clk(clk), .rst_n(rst_n), .in_valid(rcp_valid),
        .x(rcp_x), .out_valid(rcp_out_valid), .y(rcp_y)
    );

    wire [15:0] d16, y16;
    fp32_to_fp16 u_d16 (.a(dsub_y), .y(d16));
    fp32_to_fp16 u_y   (.a(mul_y),  .y(y16));

    wire x_gt_max = (xf != maxv) &&
        ((xf[31] != maxv[31]) ? maxv[31]
         : (xf[31] ? (xf[30:0] < maxv[30:0])
                   : (xf[30:0] > maxv[30:0])));

    wire accept_acc = (state == S_ACC_RUN) && (ki < Kr);
    wire in_acc_phase = (state == S_ACC_RUN) || (state == S_ACC_DRAIN);
    wire dsub_fire = in_acc_phase && dsub_out_valid;
    wire den_fire = in_acc_phase && den_out_valid && (den_count < Kr);
    wire num_fire = in_acc_phase && num_add_out_valid && (num_count < Kr);
    wire acc_done = (den_count == Kr) && (num_count == Kr);
    wire fold_fire = (state == S_FOLD_WAIT) && den_out_valid && num_add_out_valid;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state<=S_IDLE; busy<=0; done<=0; y_we<=0;
            Kr<=0; ki<=0; den_count<=0; num_count<=0; elut_idx_r<=0; fold_idx<=0;
            maxv<=32'hFF800000; denom<=0; numer<=0; recip<=0;
            den_lane_r<=0; v_exp_r<=0; exp_valid_d<=0;
            dsub_valid<=0; dsub_a<=0; dsub_b<=0; den_valid<=0; den_a<=0; den_b<=0;
            num_add_valid<=0; num_add_a<=0; num_add_b<=0; mul_valid<=0; mul_a<=0; mul_b<=0;
            rcp_valid<=0; rcp_x<=0; y_addr<={AW{1'b0}}; y_data<=0;
            for (ti = 0; ti < 8; ti = ti + 1) begin
                den_part[ti]<=0;
                num_part[ti]<=0;
            end
            for (ti = 0; ti < 7; ti = ti + 1) begin
                dsub_lane_t[ti]<=0;
                den_lane_t[ti]<=0;
                num_lane_t[ti]<=0;
                v_t[ti]<=0;
            end
            for (ti = 0; ti < 5; ti = ti + 1)
                mul_lane_t[ti]<=0;
        end else begin
            done<=0; y_we<=0; dsub_valid<=0; den_valid<=0; num_add_valid<=0; mul_valid<=0; rcp_valid<=0;
            exp_valid_d<=dsub_fire;

            for (ti = 6; ti > 0; ti = ti - 1) begin
                dsub_lane_t[ti]<=dsub_lane_t[ti-1];
                den_lane_t[ti]<=den_lane_t[ti-1];
                num_lane_t[ti]<=num_lane_t[ti-1];
                v_t[ti]<=v_t[ti-1];
            end
            dsub_lane_t[0]<=accept_acc ? lane_now : 3'd0;
            den_lane_t[0]<=exp_valid_d ? den_lane_r : 3'd0;
            num_lane_t[0]<=mul_out_valid ? mul_lane_t[MUL_TAG_TAP] : 3'd0;
            v_t[0]<=accept_acc ? v_data : 16'd0;

            for (ti = 4; ti > 0; ti = ti - 1)
                mul_lane_t[ti]<=mul_lane_t[ti-1];
            mul_lane_t[0]<=exp_valid_d ? den_lane_r : 3'd0;

            if (dsub_fire) begin
                elut_idx_r<=d16;
                den_lane_r<=dsub_lane_t[DSUB_TAG_TAP];
                v_exp_r<=v_t[DSUB_TAG_TAP];
            end

            if (exp_valid_d) begin
                den_a<=den_lane_acc;
                den_b<=ew;
                den_valid<=1'b1;
                mul_a<=ew;
                mul_b<=vf;
                mul_valid<=1'b1;
            end

            if (mul_out_valid && in_acc_phase) begin
                num_add_a<=num_lane_acc;
                num_add_b<=mul_y;
                num_add_valid<=1'b1;
            end

            if (den_fire) begin
                den_part[den_lane_t[ADD_TAG_TAP]]<=den_y;
                den_count<=den_count + 16'd1;
            end

            if (num_fire) begin
                num_part[num_lane_t[ADD_TAG_TAP]]<=num_add_y;
                num_count<=num_count + 16'd1;
            end

            case (state)
                S_IDLE: if (start) begin
                    Kr<=K; ki<=0; den_count<=0; num_count<=0; maxv<=32'hFF800000;
                    denom<=0; numer<=0; recip<=0; fold_idx<=0; exp_valid_d<=0;
                    for (ti = 0; ti < 8; ti = ti + 1) begin
                        den_part[ti]<=0;
                        num_part[ti]<=0;
                    end
                    busy<=1; state<=S_MAX;
                end

                S_MAX: begin
                    if (x_gt_max) maxv<=xf;
                    if (ki==Kr-16'd1) begin ki<=0; den_count<=0; num_count<=0; state<=S_ACC_RUN; end
                    else ki<=ki+16'd1;
                end

                S_ACC_RUN: begin
                    if (accept_acc) begin
                        dsub_a<=xf;
                        dsub_b<={~maxv[31], maxv[30:0]};
                        dsub_valid<=1'b1;
                        if (ki == Kr - 16'd1)
                            state<=S_ACC_DRAIN;
                        ki<=ki+16'd1;
                    end
                end

                S_ACC_DRAIN: begin
                    if (acc_done) begin
                        denom<=0; numer<=0; fold_idx<=0; exp_valid_d<=0; state<=S_FOLD_ISSUE;
                    end
                end

                S_FOLD_ISSUE: begin
                    den_a<=denom; den_b<=den_fold_val; den_valid<=1'b1;
                    num_add_a<=numer; num_add_b<=num_fold_val; num_add_valid<=1'b1;
                    state<=S_FOLD_WAIT;
                end
                S_FOLD_WAIT: if (fold_fire) begin
                    denom<=den_y;
                    numer<=num_add_y;
                    if (fold_idx == 4'd7)
                        state<=S_RECIP_I;
                    else begin
                        fold_idx<=fold_idx + 4'd1;
                        state<=S_FOLD_ISSUE;
                    end
                end

                S_RECIP_I: begin rcp_x<=denom; rcp_valid<=1'b1; state<=S_RECIP_W; end
                S_RECIP_W: if (rcp_out_valid) begin recip<=rcp_y; state<=S_OUT_I; end

                S_OUT_I: begin mul_a<=numer; mul_b<=recip; mul_valid<=1'b1; state<=S_OUT_W; end
                S_OUT_W: if (mul_out_valid) begin
                    y_we<=1'b1;
                    y_addr<={AW{1'b0}};
                    y_data<=y16;
                    state<=S_DONE;
                end

                S_DONE: begin busy<=0; done<=1; state<=S_IDLE; end
                default: state<=S_IDLE;
            endcase
        end
    end
endmodule
