`timescale 1ns/1ps

// FP16 Softmax: y[i] = exp(x[i] - max(x)) / sum(exp(x[j] - max(x)))
// Safe softmax with max subtraction for numerical stability
// Processes LANES elements per cycle, two passes:
//   Pass 1: find max and compute exp(x[i] - max) + accumulate sum
//   Pass 2: divide each exp by sum
module fp16_softmax #(
    parameter FP16_W  = 16,
    parameter LANES   = 8,
    parameter MAX_LEN = 512,
    parameter LEN_W   = 10
)(
    input  wire                       clk,
    input  wire                       rst_n,

    input  wire                       start,
    input  wire [LEN_W-1:0]           length,

    // Input (LANES per cycle)
    input  wire                       x_valid,
    input  wire [LANES*FP16_W-1:0]   x_data,

    // Output
    output reg                        y_valid,
    output reg  [LANES*FP16_W-1:0]   y_data
);

    localparam S_IDLE    = 3'd0;
    localparam S_FINDMAX = 3'd1;
    localparam S_EXP_SUM = 3'd2;  // compute exp(x-max) and accumulate sum
    localparam S_DIVIDE  = 3'd3;  // divide by sum

    reg [2:0] state;
    reg [LEN_W-1:0] cnt, len_reg;

    // Buffers
    reg [FP16_W-1:0] x_buf [0:MAX_LEN-1];
    reg [FP16_W-1:0] exp_buf [0:MAX_LEN-1]; // exp(x-max) storage

    // Max finding
    reg [FP16_W-1:0] cur_max;

    // Per-lane max finding
    wire [FP16_W-1:0] lane_max;
    wire [FP16_W-1:0] m0 [0:3];
    wire [FP16_W-1:0] m1 [0:1];
    genvar g;
    generate
        for (g = 0; g < 4; g = g + 1) begin : max_l0
            wire sel_right;
            fp16_minmax_cmp u_cmp (
                .a_i(x_data[(2*g)*FP16_W +: FP16_W]),
                .b_i(x_data[(2*g+1)*FP16_W +: FP16_W]),
                .a_valid_i(1'b1), .b_valid_i(1'b1),
                .select_right_for_max_o(sel_right),
                .select_right_for_min_o(), .equal_o()
            );
            assign m0[g] = sel_right ? x_data[(2*g+1)*FP16_W +: FP16_W]
                                     : x_data[(2*g)*FP16_W +: FP16_W];
        end
        for (g = 0; g < 2; g = g + 1) begin : max_l1
            wire sel_right;
            fp16_minmax_cmp u_cmp (
                .a_i(m0[2*g]), .b_i(m0[2*g+1]),
                .a_valid_i(1'b1), .b_valid_i(1'b1),
                .select_right_for_max_o(sel_right),
                .select_right_for_min_o(), .equal_o()
            );
            assign m1[g] = sel_right ? m0[2*g+1] : m0[2*g];
        end
    endgenerate
    wire top_sel_right;
    fp16_minmax_cmp u_cmp_top (
        .a_i(m1[0]), .b_i(m1[1]),
        .a_valid_i(1'b1), .b_valid_i(1'b1),
        .select_right_for_max_o(top_sel_right),
        .select_right_for_min_o(), .equal_o()
    );
    assign lane_max = top_sel_right ? m1[1] : m1[0];

    // Compare lane_max with cur_max
    wire cur_sel_right, lane_eq_cur;
    fp16_minmax_cmp u_cmp_global (
        .a_i(lane_max), .b_i(cur_max),
        .a_valid_i(1'b1), .b_valid_i(1'b1),
        .select_right_for_max_o(cur_sel_right),
        .select_right_for_min_o(), .equal_o(lane_eq_cur)
    );
    wire lane_gt_cur = !cur_sel_right && !lane_eq_cur;

    // exp(x - max) computation for each lane
    wire [FP16_W-1:0] x_sub_max [0:LANES-1];
    wire [FP16_W-1:0] exp_val [0:LANES-1];
    wire exp_lane_valid [0:LANES-1];
    generate
        for (g = 0; g < LANES; g = g + 1) begin : exp_gen
            fp16_adder u_sub (
                .clk(clk), .rst_n(rst_n), .en(1'b0),
                .a(x_buf[cnt * LANES + g]), .b(cur_max), .sub(1'b1),
                .s_comb(x_sub_max[g]), .s(), .valid()
            );
            fp16_exp u_exp (
                .clk(clk), .rst_n(rst_n),
                .in_valid(state == S_EXP_SUM && cnt < (len_reg + LANES - 1) / LANES),
                .x_i(x_sub_max[g]),
                .out_valid(exp_lane_valid[g]), .y_o(exp_val[g])
            );
        end
    endgenerate

    // Sum exp values across lanes (adder tree)
    wire [FP16_W-1:0] es0 [0:3];
    wire [FP16_W-1:0] es1 [0:1];
    wire [FP16_W-1:0] exp_lane_sum;
    generate
        for (g = 0; g < 4; g = g + 1) begin : esum_l0
            fp16_adder u_a (.clk(clk), .rst_n(rst_n), .en(1'b0),
                .a(exp_val[2*g]), .b(exp_val[2*g+1]), .sub(1'b0),
                .s_comb(es0[g]), .s(), .valid());
        end
        for (g = 0; g < 2; g = g + 1) begin : esum_l1
            fp16_adder u_a (.clk(clk), .rst_n(rst_n), .en(1'b0),
                .a(es0[2*g]), .b(es0[2*g+1]), .sub(1'b0),
                .s_comb(es1[g]), .s(), .valid());
        end
    endgenerate
    fp16_adder u_esum_top (
        .clk(clk), .rst_n(rst_n), .en(1'b0),
        .a(es1[0]), .b(es1[1]), .sub(1'b0),
        .s_comb(exp_lane_sum), .s(), .valid()
    );

    // Sum accumulator
    reg [FP16_W-1:0] sum_exp;
    wire [FP16_W-1:0] sum_exp_next;
    fp16_adder u_sum_acc (
        .clk(clk), .rst_n(rst_n), .en(1'b0),
        .a(sum_exp), .b(exp_lane_sum), .sub(1'b0),
        .s_comb(sum_exp_next), .s(), .valid()
    );

    // Reciprocal of sum for division
    reg [FP16_W-1:0] recip_sum;
    wire recip_valid;
    wire [FP16_W-1:0] recip_sum_w;
    fp16_reciprocal u_recip_sum (
        .clk(clk), .rst_n(rst_n),
        .in_valid(state == S_DIVIDE && cnt == 0),
        .x_i(sum_exp),
        .out_valid(recip_valid), .y_o(recip_sum_w)
    );

    // Output: exp_buf[i] * recip_sum
    wire [FP16_W-1:0] y_lane [0:LANES-1];
    generate
        for (g = 0; g < LANES; g = g + 1) begin : div_gen
            fp16_mul u_div (
                .clk(clk), .rst_n(rst_n), .en(1'b0),
                .a(exp_buf[cnt * LANES + g]), .b(recip_sum),
                .p_comb(y_lane[g]), .p(), .valid()
            );
        end
    endgenerate

    integer ii;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE;
            cnt <= 0; len_reg <= 0;
            cur_max <= 16'hFC00; // -inf
            sum_exp <= 16'h0;
            y_valid <= 0; y_data <= 0;
            recip_sum <= 16'h3C00;
        end else begin
            y_valid <= 0;

            case (state)
            S_IDLE: begin
                if (start) begin
                    state   <= S_FINDMAX;
                    cnt     <= 0;
                    len_reg <= length;
                    cur_max <= 16'hFC00; // -inf
                end
            end

            S_FINDMAX: begin
                if (x_valid) begin
                    // Store and find max
                    for (ii = 0; ii < LANES; ii = ii + 1)
                        x_buf[cnt * LANES + ii] <= x_data[ii*FP16_W +: FP16_W];
                    if (lane_gt_cur)
                        cur_max <= lane_max;
                    cnt <= cnt + 1;
                    if (cnt + 1 >= (len_reg + LANES - 1) / LANES) begin
                        cnt <= 0;
                        sum_exp <= 16'h0;
                        state <= S_EXP_SUM;
                    end
                end
            end

            S_EXP_SUM: begin
                // exp(x - max) computed combinationally, store and accumulate
                for (ii = 0; ii < LANES; ii = ii + 1)
                    exp_buf[cnt * LANES + ii] <= exp_val[ii];
                sum_exp <= sum_exp_next;
                cnt <= cnt + 1;
                if (cnt + 1 >= (len_reg + LANES - 1) / LANES) begin
                    cnt <= 0;
                    state <= S_DIVIDE;
                end
            end

            S_DIVIDE: begin
                if (cnt == 0) begin
                    // Wait for reciprocal
                    if (recip_valid) begin
                        recip_sum <= recip_sum_w;
                        cnt <= 0; // start output next cycle
                    end
                end else begin
                    y_valid <= 1;
                    for (ii = 0; ii < LANES; ii = ii + 1)
                        y_data[ii*FP16_W +: FP16_W] <= y_lane[ii];
                    cnt <= cnt + 1;
                    if (cnt >= (len_reg + LANES - 1) / LANES)
                        state <= S_IDLE;
                end
            end

            default: state <= S_IDLE;
            endcase
        end
    end

endmodule
