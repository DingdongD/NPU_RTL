`timescale 1ns/1ps

// FP16 Reciprocal: y = 1/x
// Uses Newton-Raphson iteration: x_{n+1} = x_n * (2 - x_n * b)
// 2 iterations starting from LUT initial estimate gives ~10-bit accuracy
// (sufficient for FP16's 10-bit mantissa)
module fp16_reciprocal (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        in_valid,
    input  wire [15:0] x_i,       // input (must be > 0 for normal use)
    output reg         out_valid,
    output reg  [15:0] y_o        // 1/x
);

    localparam [15:0] FP16_TWO  = 16'h4000; // 2.0
    localparam [15:0] FP16_INF  = 16'h7C00;
    localparam [15:0] FP16_ZERO = 16'h0000;
    localparam [15:0] FP16_NAN  = 16'h7E00;

    wire x_sign = x_i[15];
    wire [4:0] x_exp  = x_i[14:10];
    wire [9:0] x_frac = x_i[9:0];
    wire x_is_zero = (~|x_exp) & (~|x_frac);
    wire x_is_inf  = (&x_exp) & (~|x_frac);
    wire x_is_nan  = (&x_exp) & (|x_frac);

    // Normalize input to [1, 2): extract mantissa and exponent
    // For FP16 normal: value = 1.frac * 2^(exp-15)
    // reciprocal = (1/1.frac) * 2^(15-exp)
    // We compute 1/1.frac using Newton iteration on the mantissa

    // Initial estimate via LUT (4-bit index -> 10-bit estimate)
    // Index = top 4 bits of fraction (frac[9:6])
    // 1/1.xxxx ≈ LUT[xxxx_top4]
    reg [15:0] x0;
    always @(*) begin
        case (x_frac[9:6])
            4'h0: x0 = 16'h3C00; // 1/1.0    = 1.0
            4'h1: x0 = 16'h3B80; // 1/1.0625 ≈ 0.941
            4'h2: x0 = 16'h3B00; // 1/1.125  ≈ 0.889
            4'h3: x0 = 16'h3A80; // 1/1.1875 ≈ 0.842
            4'h4: x0 = 16'h3A00; // 1/1.25   = 0.8
            4'h5: x0 = 16'h3980; // 1/1.3125 ≈ 0.762
            4'h6: x0 = 16'h3900; // 1/1.375  ≈ 0.727
            4'h7: x0 = 16'h38C0; // 1/1.4375 ≈ 0.696
            4'h8: x0 = 16'h3800; // 1/1.5    ≈ 0.667
            4'h9: x0 = 16'h3780; // 1/1.5625 ≈ 0.64
            4'hA: x0 = 16'h3700; // 1/1.625  ≈ 0.615
            4'hB: x0 = 16'h36C0; // 1/1.6875 ≈ 0.593
            4'hC: x0 = 16'h3680; // 1/1.75   ≈ 0.571
            4'hD: x0 = 16'h3600; // 1/1.8125 ≈ 0.552
            4'hE: x0 = 16'h3580; // 1/1.875  ≈ 0.533
            4'hF: x0 = 16'h3500; // 1/1.9375 ≈ 0.516
        endcase
    end

    // Normalize x to [1,2) range for iteration: x_norm = 1.frac (exponent = 15)
    wire [15:0] x_norm = {1'b0, 5'd15, x_frac};

    // Newton iteration 1: x1 = x0 * (2 - x0 * x_norm)
    wire [15:0] x0_times_xn;
    fp16_mul u_mul_iter1a (
        .clk(clk), .rst_n(rst_n), .en(1'b0),
        .a(x0), .b(x_norm),
        .p_comb(x0_times_xn), .p(), .valid()
    );

    wire [15:0] two_minus_x0xn;
    fp16_adder u_sub_iter1 (
        .clk(clk), .rst_n(rst_n), .en(1'b0),
        .a(FP16_TWO), .b(x0_times_xn), .sub(1'b1),
        .s_comb(two_minus_x0xn), .s(), .valid()
    );

    wire [15:0] x1;
    fp16_mul u_mul_iter1b (
        .clk(clk), .rst_n(rst_n), .en(1'b0),
        .a(x0), .b(two_minus_x0xn),
        .p_comb(x1), .p(), .valid()
    );

    // Newton iteration 2: x2 = x1 * (2 - x1 * x_norm)
    wire [15:0] x1_times_xn;
    fp16_mul u_mul_iter2a (
        .clk(clk), .rst_n(rst_n), .en(1'b0),
        .a(x1), .b(x_norm),
        .p_comb(x1_times_xn), .p(), .valid()
    );

    wire [15:0] two_minus_x1xn;
    fp16_adder u_sub_iter2 (
        .clk(clk), .rst_n(rst_n), .en(1'b0),
        .a(FP16_TWO), .b(x1_times_xn), .sub(1'b1),
        .s_comb(two_minus_x1xn), .s(), .valid()
    );

    wire [15:0] x2; // 1/1.frac with ~10-bit accuracy
    fp16_mul u_mul_iter2b (
        .clk(clk), .rst_n(rst_n), .en(1'b0),
        .a(x1), .b(two_minus_x1xn),
        .p_comb(x2), .p(), .valid()
    );

    // Reconstruct result: adjust exponent
    // 1/x = (1/1.frac) * 2^(15-exp)
    // x2 has exponent ~15 (result in [0.5, 1.0]), new exp = 15 + (15 - x_exp)
    wire [5:0] new_exp = 6'd15 + (6'd15 - {1'b0, x_exp});
    wire [4:0] x2_exp  = x2[14:10];
    wire [9:0] x2_frac = x2[9:0];

    // Adjust: x2 already has its own exponent (should be near 15 for result near 1)
    // True output exponent = x2_exp + (15 - x_exp) - 15 = x2_exp - x_exp + 15
    wire signed [6:0] out_exp_s = $signed({2'b0, x2_exp}) - $signed({2'b0, x_exp}) + 7'sd15;

    reg [15:0] result;
    always @(*) begin
        if (x_is_nan)
            result = FP16_NAN;
        else if (x_is_inf)
            result = {x_sign, 15'h0000}; // 1/inf = ±0
        else if (x_is_zero)
            result = {x_sign, FP16_INF[14:0]}; // 1/0 = ±inf
        else if (out_exp_s <= 0)
            result = {x_sign, 15'h0000}; // underflow
        else if (out_exp_s >= 7'sd31)
            result = {x_sign, FP16_INF[14:0]}; // overflow
        else
            result = {x_sign, out_exp_s[4:0], x2_frac};
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_valid <= 0;
            y_o <= 16'h0;
        end else begin
            out_valid <= in_valid;
            if (in_valid)
                y_o <= result;
        end
    end

endmodule
