`timescale 1ns/1ps

// ============================================================
// FP16 Pipelined Multiplier (3-stage, FTZ, valid/ready)
// ============================================================
module fp16_mul_pipe3_ftz (
    input  wire        clk,
    input  wire        rst_n,

    input  wire        in_valid,
    output wire        in_ready,
    input  wire [15:0] a,
    input  wire [15:0] b,

    output wire        out_valid,
    input  wire        out_ready,
    output wire [15:0] p
);

    // Stallable 3-register pipeline:
    // S0: classify/extract
    // S1: 11x11 mantissa multiply
    // S2: normalize/round/pack
    // FTZ mode: subnormal inputs/results are treated as zero.

    reg s0_valid, s1_valid, s2_valid;

    wire s2_ready = !s2_valid || out_ready;
    wire s1_ready = !s1_valid || s2_ready;
    wire s0_ready = !s0_valid || s1_ready;

    assign in_ready  = s0_ready;
    assign out_valid = s2_valid;

    // ---------- Stage 0 decode ----------
    wire        a_sign_w = a[15];
    wire [4:0]  a_exp_w  = a[14:10];
    wire [9:0]  a_frac_w = a[9:0];
    wire        b_sign_w = b[15];
    wire [4:0]  b_exp_w  = b[14:10];
    wire [9:0]  b_frac_w = b[9:0];

    wire a_exp_ff_w = &a_exp_w;
    wire b_exp_ff_w = &b_exp_w;
    wire a_frac_z_w = ~|a_frac_w;
    wire b_frac_z_w = ~|b_frac_w;

    wire a_is_nan_w  = a_exp_ff_w & ~a_frac_z_w;
    wire b_is_nan_w  = b_exp_ff_w & ~b_frac_z_w;
    wire a_is_inf_w  = a_exp_ff_w &  a_frac_z_w;
    wire b_is_inf_w  = b_exp_ff_w &  b_frac_z_w;
    wire a_is_zero_w = (a_exp_w == 5'd0); // includes subnormal: FTZ
    wire b_is_zero_w = (b_exp_w == 5'd0); // includes subnormal: FTZ

    wire [10:0] a_mant_w = a_is_zero_w ? 11'd0 : {1'b1, a_frac_w};
    wire [10:0] b_mant_w = b_is_zero_w ? 11'd0 : {1'b1, b_frac_w};
    wire signed [8:0] exp_sum_w = $signed({4'b0, a_exp_w}) +
                                   $signed({4'b0, b_exp_w}) - 9'sd15;

    reg        s0_sign;
    reg        s0_a_zero, s0_b_zero;
    reg        s0_a_inf,  s0_b_inf;
    reg        s0_a_nan,  s0_b_nan;
    reg [10:0] s0_a_mant, s0_b_mant;
    reg signed [8:0] s0_exp_sum;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s0_valid <= 1'b0;
        end else if (s0_ready) begin
            s0_valid <= in_valid;
            if (in_valid) begin
                s0_sign    <= a_sign_w ^ b_sign_w;
                s0_a_zero  <= a_is_zero_w;
                s0_b_zero  <= b_is_zero_w;
                s0_a_inf   <= a_is_inf_w;
                s0_b_inf   <= b_is_inf_w;
                s0_a_nan   <= a_is_nan_w;
                s0_b_nan   <= b_is_nan_w;
                s0_a_mant  <= a_mant_w;
                s0_b_mant  <= b_mant_w;
                s0_exp_sum <= exp_sum_w;
            end
        end
    end

    // ---------- Stage 1 multiply ----------
    wire [21:0] prod_w = s0_a_mant * s0_b_mant;

    reg        s1_sign;
    reg        s1_a_zero, s1_b_zero;
    reg        s1_a_inf,  s1_b_inf;
    reg        s1_a_nan,  s1_b_nan;
    reg [21:0] s1_prod;
    reg signed [8:0] s1_exp_sum;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1_valid <= 1'b0;
        end else if (s1_ready) begin
            s1_valid <= s0_valid;
            if (s0_valid) begin
                s1_sign    <= s0_sign;
                s1_a_zero  <= s0_a_zero;
                s1_b_zero  <= s0_b_zero;
                s1_a_inf   <= s0_a_inf;
                s1_b_inf   <= s0_b_inf;
                s1_a_nan   <= s0_a_nan;
                s1_b_nan   <= s0_b_nan;
                s1_prod    <= prod_w;
                s1_exp_sum <= s0_exp_sum;
            end
        end
    end

    // ---------- Stage 2 normalize / round / pack ----------
    reg [15:0] result_w;
    reg        prod_msb;
    reg [9:0]  norm_frac;
    reg        guard_bit;
    reg        sticky_bit;
    reg        round_inc;
    reg [10:0] frac_rounded;
    reg        frac_carry;
    reg signed [8:0] norm_exp;
    reg signed [8:0] final_exp;
    reg [9:0]  final_frac;

    always @(*) begin
        result_w     = 16'h0000;
        prod_msb     = s1_prod[21];
        norm_frac    = prod_msb ? s1_prod[20:11] : s1_prod[19:10];
        guard_bit    = prod_msb ? s1_prod[10]    : s1_prod[9];
        sticky_bit   = prod_msb ? (|s1_prod[9:0]) : (|s1_prod[8:0]);
        round_inc    = guard_bit & (sticky_bit | norm_frac[0]); // RNE
        frac_rounded = {1'b0, norm_frac} + {10'b0, round_inc};
        frac_carry   = frac_rounded[10];
        norm_exp     = s1_exp_sum + (prod_msb ? 9'sd1 : 9'sd0);
        final_exp    = norm_exp + (frac_carry ? 9'sd1 : 9'sd0);
        final_frac   = frac_carry ? 10'd0 : frac_rounded[9:0];

        if (s1_a_nan | s1_b_nan | (s1_a_inf & s1_b_zero) | (s1_b_inf & s1_a_zero)) begin
            result_w = {1'b0, 5'h1f, 10'h200}; // qNaN
        end else if (s1_a_inf | s1_b_inf) begin
            result_w = {s1_sign, 5'h1f, 10'h000};
        end else if (s1_a_zero | s1_b_zero) begin
            result_w = {s1_sign, 15'h0000};
        end else if (final_exp >= 9'sd31) begin
            result_w = {s1_sign, 5'h1f, 10'h000}; // overflow -> inf
        end else if (final_exp <= 9'sd0) begin
            result_w = {s1_sign, 15'h0000};       // FTZ underflow
        end else begin
            result_w = {s1_sign, final_exp[4:0], final_frac};
        end
    end

    reg [15:0] s2_p;
    assign p = s2_p;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s2_valid <= 1'b0;
            s2_p     <= 16'h0000;
        end else if (s2_ready) begin
            s2_valid <= s1_valid;
            if (s1_valid)
                s2_p <= result_w;
        end
    end

endmodule

// ============================================================
// Backward-compatible combinational fp16_mul wrapper
// Used by: fp16_exp, fp16_reciprocal, fp16_rope, fp16_ws_pe,
//          mac_tree32, fp16_silu, fp16_rmsnorm, fp16_softmax, etc.
// ============================================================
module fp16_mul (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        en,
    input  wire [15:0] a,
    input  wire [15:0] b,
    output wire [15:0] p_comb,
    output reg  [15:0] p,
    output reg         valid
);

    wire        a_sign = a[15];
    wire [4:0]  a_exp  = a[14:10];
    wire [9:0]  a_frac = a[9:0];
    wire        b_sign = b[15];
    wire [4:0]  b_exp  = b[14:10];
    wire [9:0]  b_frac = b[9:0];

    wire a_exp_ff = &a_exp;  wire b_exp_ff = &b_exp;
    wire a_frac_z = ~|a_frac; wire b_frac_z = ~|b_frac;

    wire a_is_nan  = a_exp_ff & ~a_frac_z;
    wire b_is_nan  = b_exp_ff & ~b_frac_z;
    wire a_is_inf  = a_exp_ff &  a_frac_z;
    wire b_is_inf  = b_exp_ff &  b_frac_z;
    wire a_is_zero = (a_exp == 5'd0);
    wire b_is_zero = (b_exp == 5'd0);

    wire [10:0] a_mant = a_is_zero ? 11'd0 : {1'b1, a_frac};
    wire [10:0] b_mant = b_is_zero ? 11'd0 : {1'b1, b_frac};
    wire        res_sign = a_sign ^ b_sign;

    wire [21:0] prod_raw = a_mant * b_mant;
    wire signed [8:0] exp_sum = $signed({4'b0, a_exp})
                              + $signed({4'b0, b_exp}) - 9'sd15;

    wire        prod_msb   = prod_raw[21];
    wire [9:0]  norm_frac  = prod_msb ? prod_raw[20:11] : prod_raw[19:10];
    wire        guard_bit  = prod_msb ? prod_raw[10]     : prod_raw[9];
    wire        sticky_bit = prod_msb ? (|prod_raw[9:0]) : (|prod_raw[8:0]);
    wire        round_inc  = guard_bit & (sticky_bit | norm_frac[0]);
    wire [10:0] frac_rounded = {1'b0, norm_frac} + {10'b0, round_inc};
    wire        frac_carry   = frac_rounded[10];
    wire signed [8:0] norm_exp  = exp_sum + (prod_msb ? 9'sd1 : 9'sd0);
    wire signed [8:0] final_exp = norm_exp + (frac_carry ? 9'sd1 : 9'sd0);
    wire [9:0]  final_frac = frac_carry ? 10'd0 : frac_rounded[9:0];

    reg [15:0] result;
    always @(*) begin
        if (a_is_nan | b_is_nan | (a_is_inf & b_is_zero) | (b_is_inf & a_is_zero))
            result = {1'b0, 5'h1f, 10'h200};
        else if (a_is_inf | b_is_inf)
            result = {res_sign, 5'h1f, 10'h000};
        else if (a_is_zero | b_is_zero)
            result = {res_sign, 15'h0000};
        else if (final_exp >= 9'sd31)
            result = {res_sign, 5'h1f, 10'h000};
        else if (final_exp <= 9'sd0)
            result = {res_sign, 15'h0000};
        else
            result = {res_sign, final_exp[4:0], final_frac};
    end

    assign p_comb = result;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            p     <= 16'h0;
            valid <= 1'b0;
        end else begin
            valid <= en;
            if (en) p <= result;
        end
    end

endmodule
