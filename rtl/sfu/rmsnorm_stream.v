// rmsnorm_stream : RMSNorm with streaming output pass.
//
// Reduction/scalar setup matches rmsnorm.v. The second pass keeps the FP32
// normalize multiplier full and carries gamma through a tag pipeline, reducing
// output II from 6 to 1 while preserving bit-exact results.
`timescale 1ns/1ps
module rmsnorm_stream #(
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
    localparam S_IDLE       = 4'd0;
    localparam S_SUM_ISSUE  = 4'd1;
    localparam S_SUM_WAIT   = 4'd2;
    localparam S_MEAN_ISSUE = 4'd3;
    localparam S_MEAN_WAIT  = 4'd4;
    localparam S_EPS_ISSUE  = 4'd5;
    localparam S_EPS_WAIT   = 4'd6;
    localparam S_RSQ_ISSUE  = 4'd7;
    localparam S_RSQ_WAIT   = 4'd8;
    localparam S_NORM_RUN   = 4'd9;
    localparam S_NORM_DRAIN = 4'd10;
    localparam S_DONE       = 4'd11;

    reg [3:0]  state;
    reg [15:0] Kr, ki, out_count;
    reg [31:0] invk_r, eps_r, acc, mean_r, ve_r, r;

    assign x_addr = {{(AW-16){1'b0}}, ki};
    assign g_addr = {{(AW-16){1'b0}}, ki};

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

    wire accept_norm = (state == S_NORM_RUN) && (ki < Kr);
    wire in_output_phase = (state == S_NORM_RUN) || (state == S_NORM_DRAIN);
    wire output_fire = in_output_phase && mul_out_valid && (out_count < Kr);
    wire last_output = output_fire && (out_count == Kr - 16'd1);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state<=S_IDLE; busy<=0; done<=0; y_we<=0;
            ki<=0; Kr<=0; out_count<=0; invk_r<=0; eps_r<=0; acc<=0; mean_r<=0; ve_r<=0; r<=0;
            add_valid<=0; add_a<=0; add_b<=0; mul_valid<=0; mul_a<=0; mul_b<=0;
            rs_valid<=0; rs_x<=0; y_addr<={AW{1'b0}}; y_data<=0;
            g_t0<=0; g_t1<=0; g_t2<=0; g_t3<=0; g_t4<=0;
        end else begin
            done<=0; y_we<=0; add_valid<=0; mul_valid<=0; rs_valid<=0;

            g_t0<=g_data;
            g_t1<=g_t0;
            g_t2<=g_t1;
            g_t3<=g_t2;
            g_t4<=g_t3;

            if (output_fire) begin
                y_we<=1'b1;
                y_addr<={{(AW-16){1'b0}}, out_count};
                y_data<=y16;
                out_count<=out_count + 16'd1;
            end

            case (state)
                S_IDLE: if (start) begin
                    Kr<=K; invk_r<=inv_k; eps_r<=eps; ki<=0; acc<=0; out_count<=0;
                    busy<=1; state<=S_SUM_ISSUE;
                end

                S_SUM_ISSUE: begin
                    add_a<=acc; add_b<=sq; add_valid<=1'b1;
                    state<=S_SUM_WAIT;
                end
                S_SUM_WAIT: if (add_out_valid) begin
                    acc<=add_y;
                    if (ki==Kr-16'd1) begin ki<=0; state<=S_MEAN_ISSUE; end
                    else begin ki<=ki+16'd1; state<=S_SUM_ISSUE; end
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
