`timescale 1ns/1ps

// FP16 Exponential: y = exp(x)
// Uses range reduction + LUT + linear interpolation
// exp(x) = 2^n * exp(f), where x = n*ln2 + f, |f| < ln2/2
// exp(f) approximated by 1 + f + f^2/2 (Taylor 2nd order)
// For LLM softmax, input range is typically [-16, 0]
module fp16_exp (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        in_valid,
    input  wire [15:0] x_i,
    output reg         out_valid,
    output reg  [15:0] y_o
);

    // Constants in FP16
    localparam [15:0] FP16_ONE     = 16'h3C00; // 1.0
    localparam [15:0] FP16_ZERO    = 16'h0000; // 0.0
    localparam [15:0] FP16_INF     = 16'h7C00; // +inf
    localparam [15:0] FP16_LN2     = 16'h398C; // ln(2) = 0.6931
    localparam [15:0] FP16_INV_LN2 = 16'h3DC5; // 1/ln(2) = 1.4427
    localparam [15:0] FP16_HALF    = 16'h3800; // 0.5

    // Pipeline stage 1: range reduction
    // n = round(x / ln2), f = x - n * ln2
    wire [15:0] x_div_ln2; // x * (1/ln2)
    fp16_mul u_mul_inv_ln2 (
        .clk(clk), .rst_n(rst_n), .en(1'b0),
        .a(x_i), .b(FP16_INV_LN2),
        .p_comb(x_div_ln2), .p(), .valid()
    );

    // Round to nearest integer: extract integer part from FP16
    // x_div_ln2 is a FP16 number, we need floor/round
    wire        x_sign = x_i[15];
    wire [4:0]  x_exp  = x_i[14:10];
    wire        is_zero = (~|x_exp) & (~|x_i[9:0]);
    wire        is_inf  = (&x_exp) & (~|x_i[9:0]);
    wire        is_nan  = (&x_exp) & (|x_i[9:0]);

    // For n extraction from x_div_ln2
    wire        n_sign = x_div_ln2[15];
    wire [4:0]  n_exp  = x_div_ln2[14:10];
    wire [9:0]  n_frac = x_div_ln2[9:0];

    // Extract floor(x_div_ln2) as signed integer
    // FP16: value = (-1)^sign * 2^(exp-15) * (1.frac[9:0])
    // Mantissa with implicit 1 = {1'b1, frac} (11 bits)
    // Integer part = mantissa >> (10 - (exp - 15)) when exp >= 15
    reg signed [7:0] n_int;
    reg [7:0] n_mag;       // magnitude of integer part (truncated)
    reg       has_frac;    // whether fractional bits exist
    always @(*) begin
        n_mag = 0;
        has_frac = 0;
        if (n_exp < 5'd15) begin
            // |value| < 1
            n_mag = 0;
            has_frac = (n_exp != 0 || n_frac != 0); // nonzero
        end else if (n_exp >= 5'd25) begin
            // shift <= 0, all bits are integer (overflow for our range)
            n_mag = 8'd30;
            has_frac = 0;
        end else begin
            // General: shift = 25 - n_exp (range 1..10)
            case (n_exp)
                5'd15: begin n_mag = 8'd1;                                      has_frac = |n_frac[9:0]; end
                5'd16: begin n_mag = {6'd0, 1'b1, n_frac[9]};                   has_frac = |n_frac[8:0]; end
                5'd17: begin n_mag = {5'd0, 1'b1, n_frac[9:8]};                 has_frac = |n_frac[7:0]; end
                5'd18: begin n_mag = {4'd0, 1'b1, n_frac[9:7]};                 has_frac = |n_frac[6:0]; end
                5'd19: begin n_mag = {3'd0, 1'b1, n_frac[9:6]};                 has_frac = |n_frac[5:0]; end
                5'd20: begin n_mag = {2'd0, 1'b1, n_frac[9:5]};                 has_frac = |n_frac[4:0]; end
                5'd21: begin n_mag = {1'd0, 1'b1, n_frac[9:4]};                 has_frac = |n_frac[3:0]; end
                5'd22: begin n_mag = {1'b1, n_frac[9:3]};                       has_frac = |n_frac[2:0]; end
                5'd23: begin n_mag = {1'b1, n_frac[9:3]};                       has_frac = |n_frac[1:0]; end // capped
                5'd24: begin n_mag = {1'b1, n_frac[9:3]};                       has_frac = |n_frac[0];   end // capped
                default: begin n_mag = 8'd30; has_frac = 0; end
            endcase
        end

        // floor: for positive, truncate; for negative, truncate then subtract 1 if fractional
        if (n_sign) begin
            if (has_frac)
                n_int = -$signed({1'b0, n_mag}) - 8'sd1;
            else
                n_int = -$signed({1'b0, n_mag});
        end else begin
            n_int = $signed({1'b0, n_mag});
        end
    end

    // Compute f = x - n * ln2 using FP16 arithmetic
    // First convert n to FP16
    wire [15:0] n_fp16;
    wire [7:0] n_abs = (n_int[7]) ? (~n_int + 8'd1) : n_int[7:0];

    // Simple int-to-fp16 for small integers (|n| < 30)
    int_to_fp16 #(.INT_W(8)) u_n2fp (
        .int_val(n_abs),
        .fp16_val(n_fp16)
    );
    wire [15:0] n_fp16_signed = n_int[7] ? {1'b1, n_fp16[14:0]} : n_fp16;

    // n * ln2
    wire [15:0] n_times_ln2;
    fp16_mul u_mul_nln2 (
        .clk(clk), .rst_n(rst_n), .en(1'b0),
        .a(n_fp16_signed), .b(FP16_LN2),
        .p_comb(n_times_ln2), .p(), .valid()
    );

    // f = x - n*ln2
    wire [15:0] f;
    fp16_adder u_sub_f (
        .clk(clk), .rst_n(rst_n), .en(1'b0),
        .a(x_i), .b(n_times_ln2), .sub(1'b1),
        .s_comb(f), .s(), .valid()
    );

    // Compute exp(f) = 1 + f + f^2/2 + f^3/6 (Taylor 3rd order, |f| < ln2/2)
    localparam [15:0] FP16_ONE_SIXTH = 16'h3155; // 1/6 = 0.1667

    wire [15:0] f_sq;
    fp16_mul u_mul_fsq (
        .clk(clk), .rst_n(rst_n), .en(1'b0),
        .a(f), .b(f),
        .p_comb(f_sq), .p(), .valid()
    );

    wire [15:0] f_sq_half;
    fp16_mul u_mul_half (
        .clk(clk), .rst_n(rst_n), .en(1'b0),
        .a(f_sq), .b(FP16_HALF),
        .p_comb(f_sq_half), .p(), .valid()
    );

    // f^3 = f^2 * f
    wire [15:0] f_cu;
    fp16_mul u_mul_fcu (
        .clk(clk), .rst_n(rst_n), .en(1'b0),
        .a(f_sq), .b(f),
        .p_comb(f_cu), .p(), .valid()
    );

    // f^3 / 6
    wire [15:0] f_cu_sixth;
    fp16_mul u_mul_sixth (
        .clk(clk), .rst_n(rst_n), .en(1'b0),
        .a(f_cu), .b(FP16_ONE_SIXTH),
        .p_comb(f_cu_sixth), .p(), .valid()
    );

    // 1 + f
    wire [15:0] one_plus_f;
    fp16_adder u_add_1f (
        .clk(clk), .rst_n(rst_n), .en(1'b0),
        .a(FP16_ONE), .b(f), .sub(1'b0),
        .s_comb(one_plus_f), .s(), .valid()
    );

    // (1 + f) + f^2/2
    wire [15:0] t2;
    fp16_adder u_add_t2 (
        .clk(clk), .rst_n(rst_n), .en(1'b0),
        .a(one_plus_f), .b(f_sq_half), .sub(1'b0),
        .s_comb(t2), .s(), .valid()
    );

    // exp(f) = (1 + f + f^2/2) + f^3/6
    wire [15:0] exp_f;
    fp16_adder u_add_expf (
        .clk(clk), .rst_n(rst_n), .en(1'b0),
        .a(t2), .b(f_cu_sixth), .sub(1'b0),
        .s_comb(exp_f), .s(), .valid()
    );

    // Scale by 2^n: multiply exp(f) exponent by adding n
    // exp(x) = 2^n * exp(f): simply add n to the exponent field
    wire [4:0] expf_exp = exp_f[14:10];
    wire [9:0] expf_frac = exp_f[9:0];
    wire        expf_zero = (~|expf_exp) & (~|expf_frac);

    reg [15:0] result;
    always @(*) begin
        if (is_nan)
            result = 16'h7E00; // NaN
        else if (x_sign & is_inf)
            result = FP16_ZERO; // exp(-inf) = 0
        else if (~x_sign & is_inf)
            result = FP16_INF;  // exp(+inf) = inf
        else if (is_zero)
            result = FP16_ONE;  // exp(0) = 1
        else if (n_int > 8'sd15)
            result = FP16_INF;  // overflow
        else if (n_int < -8'sd24)
            result = FP16_ZERO; // underflow
        else if (expf_zero)
            result = FP16_ZERO;
        else begin
            // Add n to exponent
            if (n_int >= 0) begin
                if (expf_exp + n_int[4:0] >= 5'd31)
                    result = FP16_INF;
                else
                    result = {1'b0, expf_exp + n_int[4:0], expf_frac};
            end else begin
                // n_int is negative; compute magnitude
                // Use n_abs which is already |n_int|
                if ({3'd0, expf_exp} <= {3'd0, n_abs[4:0]})
                    result = FP16_ZERO; // underflow
                else
                    result = {1'b0, expf_exp - n_abs[4:0], expf_frac};
            end
        end
    end

    // Register output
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
