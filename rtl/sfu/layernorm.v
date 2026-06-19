// layernorm : GPT-2 LayerNorm over a length-K vector (mean-centered, with beta).
//   mean = mean_k(x)                         (fp32)
//   var  = mean_k(x^2) - mean^2              (fp32)
//   r    = 1/sqrt(var + eps)                 (pipelined rsqrt_fp32_pipe)
//   y[k] = fp16( gamma[k] * fp16((x[k]-mean)*r) ) + beta[k]
// The external interface is unchanged. FP32 add/mul/rsqrt operations are
// sequenced through explicit out_valid waits for ASIC-friendly timing.
`timescale 1ns/1ps
module layernorm #(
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
    localparam S_SUMX_ISSUE   = 5'd1;
    localparam S_SUMX_WAIT    = 5'd2;
    localparam S_SUMSQ_ISSUE  = 5'd3;
    localparam S_SUMSQ_WAIT   = 5'd4;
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
    localparam S_XC_ISSUE     = 5'd17;
    localparam S_XC_WAIT      = 5'd18;
    localparam S_XN_ISSUE     = 5'd19;
    localparam S_XN_WAIT      = 5'd20;
    localparam S_DONE         = 5'd21;

    reg [4:0]  state;
    reg [15:0] Kr, ki;
    reg [31:0] invk_r, eps_r;
    reg [31:0] sumx, sumsq, meanx_r, meansq_r, mean2_r, var_r, ve_r, r, xc_r;

    assign x_addr = {{(AW-16){1'b0}}, ki};
    assign g_addr = {{(AW-16){1'b0}}, ki};
    assign b_addr = {{(AW-16){1'b0}}, ki};

    wire [31:0] xf, sq;
    fp16_to_fp32 u_xf (.a(x_data), .y(xf));
    fp16_mul     u_sq (.a(x_data), .b(x_data), .y(sq));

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

    wire [15:0] xn16, gx16, y16;
    wire [31:0] gprod;
    fp32_to_fp16 u_xn16 (.a(mul_y), .y(xn16));
    fp16_mul     u_g    (.a(g_data), .b(xn16), .y(gprod));
    fp32_to_fp16 u_gx16 (.a(gprod), .y(gx16));
    fp16_add     u_y    (.a(gx16), .b(b_data), .y(y16));

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state<=S_IDLE; busy<=0; done<=0; y_we<=0; ki<=0; Kr<=0;
            invk_r<=0; eps_r<=0; sumx<=0; sumsq<=0; meanx_r<=0; meansq_r<=0;
            mean2_r<=0; var_r<=0; ve_r<=0; r<=0; xc_r<=0;
            add_valid<=0; add_a<=0; add_b<=0; mul_valid<=0; mul_a<=0; mul_b<=0;
            rs_valid<=0; rs_x<=0; y_addr<={AW{1'b0}}; y_data<=0;
        end else begin
            done<=0; y_we<=0; add_valid<=0; mul_valid<=0; rs_valid<=0;
            case (state)
                S_IDLE: if (start) begin
                    Kr<=K; invk_r<=inv_k; eps_r<=eps; ki<=0; sumx<=0; sumsq<=0;
                    busy<=1; state<=S_SUMX_ISSUE;
                end

                S_SUMX_ISSUE: begin add_a<=sumx; add_b<=xf; add_valid<=1'b1; state<=S_SUMX_WAIT; end
                S_SUMX_WAIT: if (add_out_valid) begin sumx<=add_y; state<=S_SUMSQ_ISSUE; end

                S_SUMSQ_ISSUE: begin add_a<=sumsq; add_b<=sq; add_valid<=1'b1; state<=S_SUMSQ_WAIT; end
                S_SUMSQ_WAIT: if (add_out_valid) begin
                    sumsq<=add_y;
                    if (ki==Kr-16'd1) begin ki<=0; state<=S_MEAN_ISSUE; end
                    else begin ki<=ki+16'd1; state<=S_SUMX_ISSUE; end
                end

                S_MEAN_ISSUE: begin mul_a<=sumx; mul_b<=invk_r; mul_valid<=1'b1; state<=S_MEAN_WAIT; end
                S_MEAN_WAIT: if (mul_out_valid) begin meanx_r<=mul_y; state<=S_MEANSQ_ISSUE; end

                S_MEANSQ_ISSUE: begin mul_a<=sumsq; mul_b<=invk_r; mul_valid<=1'b1; state<=S_MEANSQ_WAIT; end
                S_MEANSQ_WAIT: if (mul_out_valid) begin meansq_r<=mul_y; state<=S_MEAN2_ISSUE; end

                S_MEAN2_ISSUE: begin mul_a<=meanx_r; mul_b<=meanx_r; mul_valid<=1'b1; state<=S_MEAN2_WAIT; end
                S_MEAN2_WAIT: if (mul_out_valid) begin mean2_r<=mul_y; state<=S_VAR_ISSUE; end

                S_VAR_ISSUE: begin add_a<=meansq_r; add_b<={~mean2_r[31], mean2_r[30:0]}; add_valid<=1'b1; state<=S_VAR_WAIT; end
                S_VAR_WAIT: if (add_out_valid) begin var_r<=add_y; state<=S_EPS_ISSUE; end

                S_EPS_ISSUE: begin add_a<=var_r; add_b<=eps_r; add_valid<=1'b1; state<=S_EPS_WAIT; end
                S_EPS_WAIT: if (add_out_valid) begin ve_r<=add_y; state<=S_RSQ_ISSUE; end

                S_RSQ_ISSUE: begin rs_x<=ve_r; rs_valid<=1'b1; state<=S_RSQ_WAIT; end
                S_RSQ_WAIT: if (rs_out_valid) begin r<=rs_y; ki<=0; state<=S_XC_ISSUE; end

                S_XC_ISSUE: begin add_a<=xf; add_b<={~meanx_r[31], meanx_r[30:0]}; add_valid<=1'b1; state<=S_XC_WAIT; end
                S_XC_WAIT: if (add_out_valid) begin xc_r<=add_y; state<=S_XN_ISSUE; end

                S_XN_ISSUE: begin mul_a<=xc_r; mul_b<=r; mul_valid<=1'b1; state<=S_XN_WAIT; end
                S_XN_WAIT: if (mul_out_valid) begin
                    y_we<=1'b1; y_addr<={{(AW-16){1'b0}}, ki}; y_data<=y16;
                    if (ki==Kr-16'd1) state<=S_DONE;
                    else begin ki<=ki+16'd1; state<=S_XC_ISSUE; end
                end

                S_DONE: begin busy<=0; done<=1; state<=S_IDLE; end
                default: state<=S_IDLE;
            endcase
        end
    end
endmodule
