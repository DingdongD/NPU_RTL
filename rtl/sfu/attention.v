// attention : scaled dot-product attention for ONE query head over a KV cache.
// Stable softmax with exp LUT. FP32 add/mul/rsqrt operations are sequenced
// through explicit out_valid waits for ASIC-friendly timing.
`timescale 1ns/1ps
module attention #(
    parameter AW = 32,
    parameter SEQ_MAX = 512,
    parameter HD_MAX  = 128
) (
    input  wire          clk,
    input  wire          rst_n,
    input  wire          start,
    input  wire [15:0]   L,
    input  wire [15:0]   HD,
    input  wire [31:0]   inv_sqrt_hd,
    output wire [AW-1:0] q_addr,
    input  wire [15:0]   q_data,
    output wire [AW-1:0] k_addr,
    input  wire [15:0]   k_data,
    output wire [AW-1:0] v_addr,
    input  wire [15:0]   v_data,
    output wire [AW-1:0] elut_addr,
    input  wire [15:0]   elut_data,
    output reg           o_we,
    output reg  [AW-1:0] o_addr,
    output reg  [15:0]   o_data,
    output reg           busy,
    output reg           done
);
    localparam S_IDLE        = 5'd0;
    localparam S_CLEAR       = 5'd1;
    localparam S_SCORE_ISSUE = 5'd2;
    localparam S_SCORE_WAIT  = 5'd3;
    localparam S_SCALE_ISSUE = 5'd4;
    localparam S_SCALE_WAIT  = 5'd5;
    localparam S_DSUB_ISSUE  = 5'd6;
    localparam S_DSUB_WAIT   = 5'd7;
    localparam S_DEN_ISSUE   = 5'd8;
    localparam S_DEN_WAIT    = 5'd9;
    localparam S_NUM_ISSUE   = 5'd10;
    localparam S_NUM_WAIT    = 5'd11;
    localparam S_RSQ_ISSUE   = 5'd12;
    localparam S_RSQ_WAIT    = 5'd13;
    localparam S_RECIP_ISSUE = 5'd14;
    localparam S_RECIP_WAIT  = 5'd15;
    localparam S_OUT_ISSUE   = 5'd16;
    localparam S_OUT_WAIT    = 5'd17;
    localparam S_DONE        = 5'd18;

    reg [4:0]  state;
    reg [15:0] Lr, HDr, j, d;
    reg [31:0] invsqrt_r, acc, maxv, denom, recip, rs_r;
    reg [15:0] ej_reg, elut_idx_r;
    reg [31:0] scores [0:SEQ_MAX-1];
    reg [31:0] numer  [0:HD_MAX-1];

    assign q_addr    = {{(AW-16){1'b0}}, d};
    assign k_addr    = j*HDr + d;
    assign v_addr    = j*HDr + d;
    assign elut_addr = {{(AW-16){1'b0}}, elut_idx_r};

    wire [31:0] qk, ev, ew;
    fp16_mul     u_qk (.a(q_data),  .b(k_data), .y(qk));
    fp16_mul     u_ev (.a(ej_reg),  .b(v_data), .y(ev));
    fp16_to_fp32 u_ew (.a(elut_data), .y(ew));

    reg        add_valid;
    reg [31:0] add_a, add_b;
    wire       add_out_valid;
    wire [31:0] add_y;
    fp32_add_pipe4 u_add (
        .clk(clk), .rst_n(rst_n), .in_valid(add_valid),
        .a(add_a), .b(add_b), .out_valid(add_out_valid), .y(add_y)
    );

    reg        mul_valid;
    reg [31:0] mul_a, mul_b;
    wire       mul_out_valid;
    wire [31:0] mul_y;
    fp32_mul_pipe3 u_mul (
        .clk(clk), .rst_n(rst_n), .in_valid(mul_valid),
        .a(mul_a), .b(mul_b), .out_valid(mul_out_valid), .y(mul_y)
    );

    reg        rs_valid;
    reg [31:0] rs_x;
    wire       rs_out_valid;
    wire [31:0] rs_y;
    rsqrt_fp32_pipe u_rs (
        .clk(clk), .rst_n(rst_n), .in_valid(rs_valid),
        .x(rs_x), .out_valid(rs_out_valid), .y(rs_y)
    );

    wire [15:0] dsub16, o16;
    fp32_to_fp16 u_d16 (.a(add_y), .y(dsub16));
    fp32_to_fp16 u_o16 (.a(mul_y), .y(o16));

    wire [31:0] score_j = scores[j];
    wire [31:0] numer_d = numer[d];
    wire scaled_gt_max = (mul_y != maxv) &&
        ((mul_y[31] != maxv[31]) ? maxv[31]
         : (mul_y[31] ? (mul_y[30:0] < maxv[30:0])
                      : (mul_y[30:0] > maxv[30:0])));

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state<=S_IDLE; busy<=0; done<=0; o_we<=0;
            Lr<=0; HDr<=0; j<=0; d<=0; invsqrt_r<=0; acc<=0;
            maxv<=32'hFF800000; denom<=0; recip<=0; rs_r<=0; ej_reg<=0; elut_idx_r<=0;
            add_valid<=0; add_a<=0; add_b<=0; mul_valid<=0; mul_a<=0; mul_b<=0;
            rs_valid<=0; rs_x<=0; o_addr<={AW{1'b0}}; o_data<=0;
        end else begin
            done<=0; o_we<=0; add_valid<=0; mul_valid<=0; rs_valid<=0;
            case (state)
                S_IDLE: if (start) begin
                    Lr<=L; HDr<=HD; invsqrt_r<=inv_sqrt_hd;
                    denom<=0; maxv<=32'hFF800000; d<=0; j<=0; acc<=0; busy<=1;
                    state<=S_CLEAR;
                end

                S_CLEAR: begin
                    numer[d]<=32'd0;
                    if (d==HD-16'd1) begin d<=0; j<=0; acc<=0; state<=S_SCORE_ISSUE; end
                    else d<=d+16'd1;
                end

                S_SCORE_ISSUE: begin
                    add_a<=acc; add_b<=qk; add_valid<=1'b1; state<=S_SCORE_WAIT;
                end
                S_SCORE_WAIT: if (add_out_valid) begin
                    acc<=add_y;
                    if (d==HDr-16'd1) begin d<=0; state<=S_SCALE_ISSUE; end
                    else begin d<=d+16'd1; state<=S_SCORE_ISSUE; end
                end

                S_SCALE_ISSUE: begin
                    mul_a<=acc; mul_b<=invsqrt_r; mul_valid<=1'b1; state<=S_SCALE_WAIT;
                end
                S_SCALE_WAIT: if (mul_out_valid) begin
                    scores[j]<=mul_y;
                    if (scaled_gt_max) maxv<=mul_y;
                    acc<=0;
                    if (j==Lr-16'd1) begin j<=0; denom<=0; state<=S_DSUB_ISSUE; end
                    else begin j<=j+16'd1; d<=0; state<=S_SCORE_ISSUE; end
                end

                S_DSUB_ISSUE: begin
                    add_a<=score_j; add_b<={~maxv[31], maxv[30:0]}; add_valid<=1'b1;
                    state<=S_DSUB_WAIT;
                end
                S_DSUB_WAIT: if (add_out_valid) begin
                    elut_idx_r<=dsub16; state<=S_DEN_ISSUE;
                end

                S_DEN_ISSUE: begin
                    ej_reg<=elut_data;
                    add_a<=denom; add_b<=ew; add_valid<=1'b1;
                    state<=S_DEN_WAIT;
                end
                S_DEN_WAIT: if (add_out_valid) begin
                    denom<=add_y; d<=0; state<=S_NUM_ISSUE;
                end

                S_NUM_ISSUE: begin
                    add_a<=numer_d; add_b<=ev; add_valid<=1'b1; state<=S_NUM_WAIT;
                end
                S_NUM_WAIT: if (add_out_valid) begin
                    numer[d]<=add_y;
                    if (d==HDr-16'd1) begin
                        d<=0;
                        if (j==Lr-16'd1) state<=S_RSQ_ISSUE;
                        else begin j<=j+16'd1; state<=S_DSUB_ISSUE; end
                    end else begin
                        d<=d+16'd1; state<=S_NUM_ISSUE;
                    end
                end

                S_RSQ_ISSUE: begin
                    rs_x<=denom; rs_valid<=1'b1; state<=S_RSQ_WAIT;
                end
                S_RSQ_WAIT: if (rs_out_valid) begin
                    rs_r<=rs_y; state<=S_RECIP_ISSUE;
                end

                S_RECIP_ISSUE: begin
                    mul_a<=rs_r; mul_b<=rs_r; mul_valid<=1'b1; state<=S_RECIP_WAIT;
                end
                S_RECIP_WAIT: if (mul_out_valid) begin
                    recip<=mul_y; d<=0; state<=S_OUT_ISSUE;
                end

                S_OUT_ISSUE: begin
                    mul_a<=numer_d; mul_b<=recip; mul_valid<=1'b1; state<=S_OUT_WAIT;
                end
                S_OUT_WAIT: if (mul_out_valid) begin
                    o_we<=1'b1; o_addr<={{(AW-16){1'b0}}, d}; o_data<=o16;
                    if (d==HDr-16'd1) state<=S_DONE;
                    else begin d<=d+16'd1; state<=S_OUT_ISSUE; end
                end

                S_DONE: begin busy<=0; done<=1; state<=S_IDLE; end
                default: state<=S_IDLE;
            endcase
        end
    end
endmodule
