`timescale 1ns/1ps

// FP16 SiLU (Swish): y = x * sigmoid(x) = x / (1 + exp(-x))
// Used in LLaMA/Mistral FFN (gate projection)
// Implementation: compute exp(-x), then 1+exp(-x), then x/(1+exp(-x))
module fp16_silu (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        in_valid,
    input  wire [15:0] x_i,
    output reg         out_valid,
    output reg  [15:0] y_o
);

    // Negate x: flip sign bit
    wire [15:0] neg_x = {~x_i[15], x_i[14:0]};

    // exp(-x)
    wire        exp_valid;
    wire [15:0] exp_neg_x;
    fp16_exp u_exp (
        .clk(clk), .rst_n(rst_n),
        .in_valid(in_valid), .x_i(neg_x),
        .out_valid(exp_valid), .y_o(exp_neg_x)
    );

    // 1 + exp(-x)
    wire [15:0] one_plus_exp;
    localparam [15:0] FP16_ONE = 16'h3C00;
    fp16_adder u_add (
        .clk(clk), .rst_n(rst_n), .en(1'b0),
        .a(FP16_ONE), .b(exp_neg_x), .sub(1'b0),
        .s_comb(one_plus_exp), .s(), .valid()
    );

    // 1 / (1 + exp(-x)) = sigmoid(x)
    wire        recip_valid;
    wire [15:0] sigmoid_x;
    fp16_reciprocal u_recip (
        .clk(clk), .rst_n(rst_n),
        .in_valid(exp_valid), .x_i(one_plus_exp),
        .out_valid(recip_valid), .y_o(sigmoid_x)
    );

    // x * sigmoid(x)
    wire [15:0] silu_result;
    fp16_mul u_mul (
        .clk(clk), .rst_n(rst_n), .en(1'b0),
        .a(x_i), .b(sigmoid_x),
        .p_comb(silu_result), .p(), .valid()
    );

    // Register output (2-cycle latency: exp + reciprocal)
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_valid <= 0;
            y_o <= 16'h0;
        end else begin
            out_valid <= recip_valid;
            if (recip_valid)
                y_o <= silu_result;
        end
    end

endmodule
