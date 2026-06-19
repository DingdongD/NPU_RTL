// layernorm_reduce8_stream : LayerNorm with 8-way interleaved reductions.
//
// This variant changes the FP32 reduction order versus layernorm.v:
//   sumx_part[lane]  += x[k]
//   sumsq_part[lane] += x[k]^2, lane = k % 8
//   sumx/sumsq are folded from lane 0 to lane 7.
// The output pass is the same II=1 streaming schedule as layernorm_stream.v.
`timescale 1ns/1ps
module layernorm_reduce8_stream #(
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
    output wire [AW-1:0] b_addr,
    input  wire [15:0]   b_data,
    output reg           y_we,
    output reg  [AW-1:0] y_addr,
    output reg  [15:0]   y_data,
    output reg           busy,
    output reg           done
);
    localparam S_IDLE         = 5'd0;
    localparam S_RED_RUN      = 5'd1;
    localparam S_RED_DRAIN    = 5'd2;
    localparam S_FOLD_ISSUE   = 5'd3;
    localparam S_FOLD_WAIT    = 5'd4;
    localparam S_MEAN_ISSUE   = 5'd5;
    localparam S_MEAN_WAIT    = 5'd6;
    localparam S_MEANSQ_ISSUE = 5'd7;
    localparam S_MEANSQ_WAIT  = 5'd8;
    localparam S_MEAN2_ISSUE  = 5'd9;
    localparam S_MEAN2_WAIT   = 5'd10;
    localparam S_VAR_ISSUE    = 5'd11;
    localparam S_VAR_WAIT     = 5'd12;
    localparam S_EPS_ISSUE    = 5'd13;
    localparam S_EPS_WAIT     = 5'd14;
    localparam S_RSQ_ISSUE    = 5'd15;
    localparam S_RSQ_WAIT     = 5'd16;
    localparam S_NORM_RUN     = 5'd17;
    localparam S_NORM_DRAIN   = 5'd18;
    localparam S_DONE         = 5'd19;

    localparam ADD_TAG_TAP = 5;
    localparam MUL_TAG_TAP = 4;
    localparam RED_TAG_TAP = 5;

    reg [4:0]  state;
    reg [15:0] Kr, ki, red_out_count, out_count;
    reg [3:0]  fold_idx;
    reg [31:0] invk_r, eps_r;
    reg [31:0] sumx, sumsq, meanx_r, meansq_r, mean2_r, var_r, ve_r, r;
    reg [31:0] sumx_part [0:7];
    reg [31:0] sumsq_part [0:7];
    reg [2:0]  lane_t [0:6];
    integer ti;

    wire [15:0] mem_idx = (ki < Kr) ? ki : (Kr - 16'd1);
    assign x_addr = {{(AW-16){1'b0}}, mem_idx};
    assign g_addr = {{(AW-16){1'b0}}, mem_idx};
    assign b_addr = {{(AW-16){1'b0}}, mem_idx};

    wire [2:0] lane_now = ki[2:0];
    wire [31:0] sumx_lane = sumx_part[lane_now];
    wire [31:0] sumsq_lane = sumsq_part[lane_now];
    wire [31:0] fold_x_val = (fold_idx < 4'd8) ? sumx_part[fold_idx[2:0]] : 32'd0;
    wire [31:0] fold_sq_val = (fold_idx < 4'd8) ? sumsq_part[fold_idx[2:0]] : 32'd0;

    wire [31:0] xf, sq;
    fp16_to_fp32 u_xf (.a(x_data), .y(xf));
    fp16_mul     u_sq (.a(x_data), .b(x_data), .y(sq));

    reg        addx_valid;
    reg [31:0] addx_a, addx_b;
    wire       addx_out_valid;
    wire [31:0] addx_y;
    fp32_add_pipe4 u_addx (
        .clk(clk), .rst_n(rst_n), .in_valid(addx_valid),
        .a(addx_a), .b(addx_b), .out_valid(addx_out_valid), .y(addx_y)
    );

    reg        addsq_valid;
    reg [31:0] addsq_a, addsq_b;
    wire       addsq_out_valid;
    wire [31:0] addsq_y;
    fp32_add_pipe4 u_addsq (
        .clk(clk), .rst_n(rst_n), .in_valid(addsq_valid),
        .a(addsq_a), .b(addsq_b), .out_valid(addsq_out_valid), .y(addsq_y)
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

    reg [15:0] g_add_tag [0:6];
    reg [15:0] b_add_tag [0:6];
    reg [15:0] g_mul_tag [0:5];
    reg [15:0] b_mul_tag [0:5];

    wire [15:0] xn16, gx16, y16;
    wire [31:0] gprod;
    fp32_to_fp16 u_xn16 (.a(mul_y), .y(xn16));
    fp16_mul     u_g    (.a(g_mul_tag[MUL_TAG_TAP]), .b(xn16), .y(gprod));
    fp32_to_fp16 u_gx16 (.a(gprod), .y(gx16));
    fp16_add     u_y    (.a(gx16), .b(b_mul_tag[MUL_TAG_TAP]), .y(y16));

    wire accept_red = (state == S_RED_RUN) && (ki < Kr);
    wire in_red_phase = (state == S_RED_RUN) || (state == S_RED_DRAIN);
    wire red_fire = in_red_phase && addx_out_valid && addsq_out_valid && (red_out_count < Kr);
    wire last_red = red_fire && (red_out_count == Kr - 16'd1);

    wire accept_norm = (state == S_NORM_RUN) && (ki < Kr);
    wire in_output_phase = (state == S_NORM_RUN) || (state == S_NORM_DRAIN);
    wire accept_xc = in_output_phase && addx_out_valid;
    wire output_fire = in_output_phase && mul_out_valid && (out_count < Kr);
    wire last_output = output_fire && (out_count == Kr - 16'd1);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state<=S_IDLE; busy<=0; done<=0; y_we<=0; ki<=0; Kr<=0; red_out_count<=0; out_count<=0; fold_idx<=0;
            invk_r<=0; eps_r<=0; sumx<=0; sumsq<=0; meanx_r<=0; meansq_r<=0;
            mean2_r<=0; var_r<=0; ve_r<=0; r<=0;
            addx_valid<=0; addx_a<=0; addx_b<=0; addsq_valid<=0; addsq_a<=0; addsq_b<=0;
            mul_valid<=0; mul_a<=0; mul_b<=0; rs_valid<=0; rs_x<=0;
            y_addr<={AW{1'b0}}; y_data<=0;
            for (ti = 0; ti < 8; ti = ti + 1) begin
                sumx_part[ti]<=0;
                sumsq_part[ti]<=0;
            end
            for (ti = 0; ti < 7; ti = ti + 1) begin
                lane_t[ti]<=0;
                g_add_tag[ti]<=0;
                b_add_tag[ti]<=0;
            end
            for (ti = 0; ti < 6; ti = ti + 1) begin
                g_mul_tag[ti]<=0;
                b_mul_tag[ti]<=0;
            end
        end else begin
            done<=0; y_we<=0; addx_valid<=0; addsq_valid<=0; mul_valid<=0; rs_valid<=0;

            for (ti = 6; ti > 0; ti = ti - 1)
                lane_t[ti]<=lane_t[ti-1];
            lane_t[0]<=accept_red ? lane_now : 3'd0;

            for (ti = 6; ti > 0; ti = ti - 1) begin
                g_add_tag[ti]<=g_add_tag[ti-1];
                b_add_tag[ti]<=b_add_tag[ti-1];
            end
            g_add_tag[0]<=accept_norm ? g_data : 16'd0;
            b_add_tag[0]<=accept_norm ? b_data : 16'd0;

            for (ti = 5; ti > 0; ti = ti - 1) begin
                g_mul_tag[ti]<=g_mul_tag[ti-1];
                b_mul_tag[ti]<=b_mul_tag[ti-1];
            end
            g_mul_tag[0]<=accept_xc ? g_add_tag[ADD_TAG_TAP] : 16'd0;
            b_mul_tag[0]<=accept_xc ? b_add_tag[ADD_TAG_TAP] : 16'd0;

            if (red_fire) begin
                sumx_part[lane_t[RED_TAG_TAP]]<=addx_y;
                sumsq_part[lane_t[RED_TAG_TAP]]<=addsq_y;
                red_out_count<=red_out_count + 16'd1;
            end

            if (accept_xc) begin
                mul_a<=addx_y;
                mul_b<=r;
                mul_valid<=1'b1;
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
                    sumx<=0; sumsq<=0; fold_idx<=0;
                    for (ti = 0; ti < 8; ti = ti + 1) begin
                        sumx_part[ti]<=0;
                        sumsq_part[ti]<=0;
                    end
                    busy<=1; state<=S_RED_RUN;
                end

                S_RED_RUN: begin
                    if (accept_red) begin
                        addx_a<=sumx_lane; addx_b<=xf; addx_valid<=1'b1;
                        addsq_a<=sumsq_lane; addsq_b<=sq; addsq_valid<=1'b1;
                        if (ki == Kr - 16'd1)
                            state<=S_RED_DRAIN;
                        ki<=ki+16'd1;
                    end
                end

                S_RED_DRAIN: begin
                    if (last_red) begin
                        sumx<=0; sumsq<=0; fold_idx<=0; state<=S_FOLD_ISSUE;
                    end
                end

                S_FOLD_ISSUE: begin
                    addx_a<=sumx; addx_b<=fold_x_val; addx_valid<=1'b1;
                    addsq_a<=sumsq; addsq_b<=fold_sq_val; addsq_valid<=1'b1;
                    state<=S_FOLD_WAIT;
                end
                S_FOLD_WAIT: if (addx_out_valid && addsq_out_valid) begin
                    sumx<=addx_y; sumsq<=addsq_y;
                    if (fold_idx == 4'd7)
                        state<=S_MEAN_ISSUE;
                    else begin
                        fold_idx<=fold_idx + 4'd1;
                        state<=S_FOLD_ISSUE;
                    end
                end

                S_MEAN_ISSUE: begin mul_a<=sumx; mul_b<=invk_r; mul_valid<=1'b1; state<=S_MEAN_WAIT; end
                S_MEAN_WAIT: if (mul_out_valid) begin meanx_r<=mul_y; state<=S_MEANSQ_ISSUE; end

                S_MEANSQ_ISSUE: begin mul_a<=sumsq; mul_b<=invk_r; mul_valid<=1'b1; state<=S_MEANSQ_WAIT; end
                S_MEANSQ_WAIT: if (mul_out_valid) begin meansq_r<=mul_y; state<=S_MEAN2_ISSUE; end

                S_MEAN2_ISSUE: begin mul_a<=meanx_r; mul_b<=meanx_r; mul_valid<=1'b1; state<=S_MEAN2_WAIT; end
                S_MEAN2_WAIT: if (mul_out_valid) begin mean2_r<=mul_y; state<=S_VAR_ISSUE; end

                S_VAR_ISSUE: begin addx_a<=meansq_r; addx_b<={~mean2_r[31], mean2_r[30:0]}; addx_valid<=1'b1; state<=S_VAR_WAIT; end
                S_VAR_WAIT: if (addx_out_valid) begin var_r<=addx_y; state<=S_EPS_ISSUE; end

                S_EPS_ISSUE: begin addx_a<=var_r; addx_b<=eps_r; addx_valid<=1'b1; state<=S_EPS_WAIT; end
                S_EPS_WAIT: if (addx_out_valid) begin ve_r<=addx_y; state<=S_RSQ_ISSUE; end

                S_RSQ_ISSUE: begin rs_x<=ve_r; rs_valid<=1'b1; state<=S_RSQ_WAIT; end
                S_RSQ_WAIT: if (rs_out_valid) begin
                    r<=rs_y; ki<=0; out_count<=0; state<=S_NORM_RUN;
                end

                S_NORM_RUN: begin
                    if (accept_norm) begin
                        addx_a<=xf;
                        addx_b<={~meanx_r[31], meanx_r[30:0]};
                        addx_valid<=1'b1;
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
