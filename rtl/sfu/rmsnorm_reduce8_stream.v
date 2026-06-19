// rmsnorm_reduce8_stream : RMSNorm with 8-way interleaved reduction.
//
// This variant changes the FP32 reduction order versus rmsnorm.v:
//   partial[lane] += x[k]^2, lane = k % 8
//   acc = sum(partial[0..7])
// The output pass is the same II=1 streaming schedule as rmsnorm_stream.v.
`timescale 1ns/1ps
module rmsnorm_reduce8_stream #(
    parameter AW = 32
) (
    input  wire          clk,
    input  wire          rst_n,
    input  wire          start,
    input  wire [15:0]   K,
    input  wire [31:0]   inv_k,
    input  wire [31:0]   eps,
    output wire [AW-1:0] x_addr,
    input  wire [15:0]   x_data,
    output wire [AW-1:0] g_addr,
    input  wire [15:0]   g_data,
    output reg           y_we,
    output reg  [AW-1:0] y_addr,
    output reg  [15:0]   y_data,
    output reg           busy,
    output reg           done
);
    localparam S_IDLE       = 5'd0;
    localparam S_RED_RUN    = 5'd1;
    localparam S_RED_DRAIN  = 5'd2;
    localparam S_FOLD_ISSUE = 5'd3;
    localparam S_FOLD_WAIT  = 5'd4;
    localparam S_MEAN_ISSUE = 5'd5;
    localparam S_MEAN_WAIT  = 5'd6;
    localparam S_EPS_ISSUE  = 5'd7;
    localparam S_EPS_WAIT   = 5'd8;
    localparam S_RSQ_ISSUE  = 5'd9;
    localparam S_RSQ_WAIT   = 5'd10;
    localparam S_NORM_RUN   = 5'd11;
    localparam S_NORM_DRAIN = 5'd12;
    localparam S_DONE       = 5'd13;

    localparam ADD_LANE_TAP = 5;

    reg [4:0]  state;
    reg [15:0] Kr, ki, red_out_count, out_count;
    reg [3:0]  fold_idx;
    reg [31:0] invk_r, eps_r, acc, mean_r, ve_r, r;
    reg [31:0] part0, part1, part2, part3, part4, part5, part6, part7;
    reg [2:0]  lane_t0, lane_t1, lane_t2, lane_t3, lane_t4, lane_t5;

    wire [15:0] mem_idx = (ki < Kr) ? ki : (Kr - 16'd1);
    assign x_addr = {{(AW-16){1'b0}}, mem_idx};
    assign g_addr = {{(AW-16){1'b0}}, mem_idx};

    wire [2:0] lane_now = ki[2:0];
    wire [31:0] lane_acc =
        (lane_now == 3'd0) ? part0 :
        (lane_now == 3'd1) ? part1 :
        (lane_now == 3'd2) ? part2 :
        (lane_now == 3'd3) ? part3 :
        (lane_now == 3'd4) ? part4 :
        (lane_now == 3'd5) ? part5 :
        (lane_now == 3'd6) ? part6 : part7;

    wire [31:0] fold_val =
        (fold_idx == 4'd0) ? part0 :
        (fold_idx == 4'd1) ? part1 :
        (fold_idx == 4'd2) ? part2 :
        (fold_idx == 4'd3) ? part3 :
        (fold_idx == 4'd4) ? part4 :
        (fold_idx == 4'd5) ? part5 :
        (fold_idx == 4'd6) ? part6 :
        (fold_idx == 4'd7) ? part7 : 32'd0;

    wire [31:0] sq;
    fp16_mul u_sq (.a(x_data), .b(x_data), .y(sq));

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

    wire [31:0] xf;
    fp16_to_fp32 u_xf (.a(x_data), .y(xf));

    wire [15:0] xn16;
    fp32_to_fp16 u_xn16 (.a(mul_y), .y(xn16));

    reg [15:0] g_t0, g_t1, g_t2, g_t3, g_t4;
    wire [31:0] gprod;
    wire [15:0] y16;
    fp16_mul     u_g (.a(g_t4), .b(xn16), .y(gprod));
    fp32_to_fp16 u_y (.a(gprod), .y(y16));

    wire accept_red = (state == S_RED_RUN) && (ki < Kr);
    wire in_red_phase = (state == S_RED_RUN) || (state == S_RED_DRAIN);
    wire red_fire = in_red_phase && add_out_valid && (red_out_count < Kr);
    wire last_red = red_fire && (red_out_count == Kr - 16'd1);

    wire accept_norm = (state == S_NORM_RUN) && (ki < Kr);
    wire in_output_phase = (state == S_NORM_RUN) || (state == S_NORM_DRAIN);
    wire output_fire = in_output_phase && mul_out_valid && (out_count < Kr);
    wire last_output = output_fire && (out_count == Kr - 16'd1);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state<=S_IDLE; busy<=0; done<=0; y_we<=0;
            Kr<=0; ki<=0; red_out_count<=0; out_count<=0; fold_idx<=0;
            invk_r<=0; eps_r<=0; acc<=0; mean_r<=0; ve_r<=0; r<=0;
            part0<=0; part1<=0; part2<=0; part3<=0; part4<=0; part5<=0; part6<=0; part7<=0;
            lane_t0<=0; lane_t1<=0; lane_t2<=0; lane_t3<=0; lane_t4<=0; lane_t5<=0;
            add_valid<=0; add_a<=0; add_b<=0; mul_valid<=0; mul_a<=0; mul_b<=0;
            rs_valid<=0; rs_x<=0; y_addr<={AW{1'b0}}; y_data<=0;
            g_t0<=0; g_t1<=0; g_t2<=0; g_t3<=0; g_t4<=0;
        end else begin
            done<=0; y_we<=0; add_valid<=0; mul_valid<=0; rs_valid<=0;

            lane_t0<=accept_red ? lane_now : 3'd0;
            lane_t1<=lane_t0; lane_t2<=lane_t1; lane_t3<=lane_t2; lane_t4<=lane_t3; lane_t5<=lane_t4;

            g_t0<=g_data;
            g_t1<=g_t0;
            g_t2<=g_t1;
            g_t3<=g_t2;
            g_t4<=g_t3;

            if (red_fire) begin
                case (lane_t5)
                    3'd0: part0<=add_y;
                    3'd1: part1<=add_y;
                    3'd2: part2<=add_y;
                    3'd3: part3<=add_y;
                    3'd4: part4<=add_y;
                    3'd5: part5<=add_y;
                    3'd6: part6<=add_y;
                    default: part7<=add_y;
                endcase
                red_out_count<=red_out_count + 16'd1;
            end

            if (output_fire) begin
                y_we<=1'b1;
                y_addr<={{(AW-16){1'b0}}, out_count};
                y_data<=y16;
                out_count<=out_count + 16'd1;
            end

            case (state)
                S_IDLE: if (start) begin
                    Kr<=K; invk_r<=inv_k; eps_r<=eps; ki<=0; red_out_count<=0; out_count<=0;
                    acc<=0; part0<=0; part1<=0; part2<=0; part3<=0; part4<=0; part5<=0; part6<=0; part7<=0;
                    busy<=1; state<=S_RED_RUN;
                end

                S_RED_RUN: begin
                    if (accept_red) begin
                        add_a<=lane_acc;
                        add_b<=sq;
                        add_valid<=1'b1;
                        if (ki == Kr - 16'd1)
                            state<=S_RED_DRAIN;
                        ki<=ki+16'd1;
                    end
                end

                S_RED_DRAIN: begin
                    if (last_red) begin
                        acc<=0; fold_idx<=0; state<=S_FOLD_ISSUE;
                    end
                end

                S_FOLD_ISSUE: begin
                    add_a<=acc; add_b<=fold_val; add_valid<=1'b1; state<=S_FOLD_WAIT;
                end
                S_FOLD_WAIT: if (add_out_valid) begin
                    acc<=add_y;
                    if (fold_idx == 4'd7)
                        state<=S_MEAN_ISSUE;
                    else begin
                        fold_idx<=fold_idx + 4'd1;
                        state<=S_FOLD_ISSUE;
                    end
                end

                S_MEAN_ISSUE: begin
                    mul_a<=acc; mul_b<=invk_r; mul_valid<=1'b1;
                    state<=S_MEAN_WAIT;
                end
                S_MEAN_WAIT: if (mul_out_valid) begin
                    mean_r<=mul_y; state<=S_EPS_ISSUE;
                end

                S_EPS_ISSUE: begin
                    add_a<=mean_r; add_b<=eps_r; add_valid<=1'b1;
                    state<=S_EPS_WAIT;
                end
                S_EPS_WAIT: if (add_out_valid) begin
                    ve_r<=add_y; state<=S_RSQ_ISSUE;
                end

                S_RSQ_ISSUE: begin
                    rs_x<=ve_r; rs_valid<=1'b1;
                    state<=S_RSQ_WAIT;
                end
                S_RSQ_WAIT: if (rs_out_valid) begin
                    r<=rs_y; ki<=0; out_count<=0; state<=S_NORM_RUN;
                end

                S_NORM_RUN: begin
                    if (accept_norm) begin
                        mul_a<=xf; mul_b<=r; mul_valid<=1'b1;
                        if (ki == Kr - 16'd1)
                            state<=S_NORM_DRAIN;
                        ki<=ki+16'd1;
                    end
                end

                S_NORM_DRAIN: begin
                    if (last_output)
                        state<=S_DONE;
                end

                S_DONE: begin busy<=0; done<=1; state<=S_IDLE; end
                default: state<=S_IDLE;
            endcase
        end
    end
endmodule
