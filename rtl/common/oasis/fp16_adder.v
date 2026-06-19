`timescale 1ns/1ps

// IEEE 754 half-precision (FP16) adder/subtractor
module fp16_adder (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        en,
    input  wire [15:0] a,
    input  wire [15:0] b,
    input  wire        sub,   // 1 = a - b, 0 = a + b
    output wire [15:0] s_comb,
    output reg  [15:0] s,
    output reg         valid
);

    // Flip b sign if subtracting
    wire [15:0] b_eff = {b[15] ^ sub, b[14:0]};

    // Extract fields
    wire        a_sign = a[15];
    wire [4:0]  a_exp  = a[14:10];
    wire [9:0]  a_frac = a[9:0];
    wire        b_sign = b_eff[15];
    wire [4:0]  b_exp  = b_eff[14:10];
    wire [9:0]  b_frac = b_eff[9:0];

    // Special values
    wire a_is_zero = (~|a_exp) & (~|a_frac);
    wire b_is_zero = (~|b_exp) & (~|b_frac);
    wire a_is_inf  = (&a_exp) & (~|a_frac);
    wire b_is_inf  = (&b_exp) & (~|b_frac);
    wire a_is_nan  = (&a_exp) & (|a_frac);
    wire b_is_nan  = (&b_exp) & (|b_frac);

    // Mantissa with hidden bit (1.frac for normal, 0.frac for denormal)
    wire [10:0] a_mant = {|a_exp, a_frac};
    wire [10:0] b_mant = {|b_exp, b_frac};

    // Determine larger magnitude
    wire a_mag_gt = ({a_exp, a_frac} > {b_exp, b_frac});
    wire a_mag_eq = ({a_exp, a_frac} == {b_exp, b_frac});

    wire swap = !a_mag_gt & !a_mag_eq; // b is strictly larger
    wire [4:0]  lg_exp  = swap ? b_exp  : a_exp;
    wire [4:0]  sm_exp  = swap ? a_exp  : b_exp;
    wire [10:0] lg_mant = swap ? b_mant : a_mant;
    wire [10:0] sm_mant = swap ? a_mant : b_mant;
    wire        lg_sign = swap ? b_sign : a_sign;
    wire        sm_sign = swap ? a_sign : b_sign;

    // Effective operation
    wire eff_sub = lg_sign ^ sm_sign;

    // Exponent difference and alignment
    wire [4:0] exp_diff = lg_exp - sm_exp;

    // Shift small mantissa right, keep guard/round/sticky
    // Use 25-bit: {mantissa[10:0], 14 guard bits}
    wire [24:0] sm_shifted_full = {sm_mant, 14'b0} >> exp_diff;
    wire [12:0] sm_aligned = sm_shifted_full[24:12]; // 13 bits: 11 mant + 2 guard
    wire        sticky = |sm_shifted_full[11:0];

    // Add or subtract mantissas (13-bit + carry)
    wire [12:0] lg_aligned = {lg_mant, 2'b00};
    wire [13:0] sum_raw = eff_sub ? ({1'b0, lg_aligned} - {1'b0, sm_aligned} - {13'b0, sticky & eff_sub})
                                  : ({1'b0, lg_aligned} + {1'b0, sm_aligned});

    // Result sign
    wire res_sign = lg_sign;

    // Normalize: find leading one position in sum_raw[13:0]
    // Overflow (sum_raw[13]=1): shift right 1
    // No leading one shift needed if sum_raw[12]=1
    // Otherwise count leading zeros
    reg [4:0]  norm_exp;
    reg [9:0]  norm_frac;

    // Leading zero count on sum_raw[12:0]
    reg [3:0] lzc;
    reg [12:0] lz_in;
    always @(*) begin
        lz_in = sum_raw[12:0];
        if      (lz_in[12]) lzc = 0;
        else if (lz_in[11]) lzc = 1;
        else if (lz_in[10]) lzc = 2;
        else if (lz_in[9])  lzc = 3;
        else if (lz_in[8])  lzc = 4;
        else if (lz_in[7])  lzc = 5;
        else if (lz_in[6])  lzc = 6;
        else if (lz_in[5])  lzc = 7;
        else if (lz_in[4])  lzc = 8;
        else if (lz_in[3])  lzc = 9;
        else if (lz_in[2])  lzc = 10;
        else if (lz_in[1])  lzc = 11;
        else if (lz_in[0])  lzc = 12;
        else                lzc = 13;
    end

    always @(*) begin
        if (sum_raw == 14'd0) begin
            // Zero result
            norm_exp  = 5'd0;
            norm_frac = 10'd0;
        end else if (sum_raw[13]) begin
            // Overflow: shift right, increment exponent
            norm_exp  = lg_exp + 5'd1;
            norm_frac = sum_raw[12:3]; // drop 2 guard + 1 overflow, take top 10 of mantissa
        end else if (lzc == 0) begin
            // Already normalized (bit 12 is set)
            norm_exp  = lg_exp;
            norm_frac = sum_raw[11:2];
        end else if (lg_exp > {1'b0, lzc}) begin
            // Can normalize by left-shifting
            norm_exp  = lg_exp - {1'b0, lzc};
            norm_frac = (sum_raw[12:0] << lzc) >> 2; // shift left, then extract [11:2]
        end else begin
            // Denormalized result
            norm_exp  = 5'd0;
            if (lg_exp > 0)
                norm_frac = (sum_raw[12:0] << (lg_exp - 5'd1)) >> 2;
            else
                norm_frac = sum_raw[11:2];
        end
    end

    // Assemble
    reg [15:0] result;
    always @(*) begin
        if (a_is_nan | b_is_nan) begin
            result = {1'b0, 5'h1f, 10'h200}; // qNaN
        end else if (a_is_inf & b_is_inf) begin
            if (a_sign == b_sign)
                result = {a_sign, 5'h1f, 10'h0}; // same sign inf
            else
                result = {1'b0, 5'h1f, 10'h200}; // inf - inf = NaN
        end else if (a_is_inf) begin
            result = a;
        end else if (b_is_inf) begin
            result = b_eff;
        end else if (norm_exp >= 5'd31) begin
            result = {res_sign, 5'h1f, 10'h0}; // overflow to inf
        end else begin
            result = {res_sign, norm_exp, norm_frac};
        end
    end

    assign s_comb = result;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s     <= 16'h0;
            valid <= 1'b0;
        end else begin
            valid <= en;
            if (en)
                s <= result;
        end
    end

endmodule

// ============================================================
// FP16 Pipelined Adder/Subtractor (4-stage, FTZ, valid/ready)
// ============================================================
module fp16_adder_pipe4_ftz (
    input  wire        clk,
    input  wire        rst_n,

    input  wire        in_valid,
    output wire        in_ready,
    input  wire [15:0] a,
    input  wire [15:0] b,
    input  wire        sub,

    output wire        out_valid,
    input  wire        out_ready,
    output wire [15:0] s
);

    // Stallable 4-register pipeline:
    // S0: decode / sign-flip / swap by magnitude
    // S1: align (shift smaller mantissa)
    // S2: add/subtract mantissas
    // S3: normalize / round / pack
    // FTZ mode: subnormal inputs/results treated as zero.

    reg s0_valid, s1_valid, s2_valid, s3_valid;

    wire s3_ready = !s3_valid || out_ready;
    wire s2_ready = !s2_valid || s3_ready;
    wire s1_ready = !s1_valid || s2_ready;
    wire s0_ready = !s0_valid || s1_ready;

    assign in_ready  = s0_ready;
    assign out_valid = s3_valid;

    // ---------- Stage 0: decode / swap ----------
    wire [15:0] b_eff_w = {b[15] ^ sub, b[14:0]};

    wire        a_sign_w = a[15];
    wire [4:0]  a_exp_w  = a[14:10];
    wire [9:0]  a_frac_w = a[9:0];
    wire        b_sign_w = b_eff_w[15];
    wire [4:0]  b_exp_w  = b_eff_w[14:10];
    wire [9:0]  b_frac_w = b_eff_w[9:0];

    wire a_exp_ff_w = &a_exp_w;  wire b_exp_ff_w = &b_exp_w;
    wire a_frac_z_w = ~|a_frac_w; wire b_frac_z_w = ~|b_frac_w;

    wire a_is_nan_w  = a_exp_ff_w & ~a_frac_z_w;
    wire b_is_nan_w  = b_exp_ff_w & ~b_frac_z_w;
    wire a_is_inf_w  = a_exp_ff_w &  a_frac_z_w;
    wire b_is_inf_w  = b_exp_ff_w &  b_frac_z_w;
    wire a_is_zero_w = (a_exp_w == 5'd0); // FTZ
    wire b_is_zero_w = (b_exp_w == 5'd0); // FTZ

    wire [10:0] a_mant_w = a_is_zero_w ? 11'd0 : {1'b1, a_frac_w};
    wire [10:0] b_mant_w = b_is_zero_w ? 11'd0 : {1'b1, b_frac_w};

    // Magnitude compare for swap
    wire a_mag_gt_w = ({a_exp_w, a_frac_w} > {b_exp_w, b_frac_w});
    wire swap_w     = !a_mag_gt_w & ({a_exp_w, a_frac_w} != {b_exp_w, b_frac_w});

    reg        s0_sign_lg, s0_sign_sm;
    reg [4:0]  s0_exp_lg, s0_exp_sm;
    reg [10:0] s0_mant_lg, s0_mant_sm;
    reg        s0_eff_sub;
    reg        s0_a_nan, s0_b_nan;
    reg        s0_a_inf, s0_b_inf;
    reg        s0_a_zero, s0_b_zero;
    reg        s0_a_sign, s0_b_sign;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s0_valid <= 1'b0;
        end else if (s0_ready) begin
            s0_valid <= in_valid;
            if (in_valid) begin
                s0_sign_lg <= swap_w ? b_sign_w : a_sign_w;
                s0_sign_sm <= swap_w ? a_sign_w : b_sign_w;
                s0_exp_lg  <= swap_w ? b_exp_w  : a_exp_w;
                s0_exp_sm  <= swap_w ? a_exp_w  : b_exp_w;
                s0_mant_lg <= swap_w ? b_mant_w : a_mant_w;
                s0_mant_sm <= swap_w ? a_mant_w : b_mant_w;
                s0_eff_sub <= (swap_w ? b_sign_w : a_sign_w) ^ (swap_w ? a_sign_w : b_sign_w);
                s0_a_nan   <= a_is_nan_w;
                s0_b_nan   <= b_is_nan_w;
                s0_a_inf   <= a_is_inf_w;
                s0_b_inf   <= b_is_inf_w;
                s0_a_zero  <= a_is_zero_w;
                s0_b_zero  <= b_is_zero_w;
                s0_a_sign  <= a_sign_w;
                s0_b_sign  <= b_sign_w;
            end
        end
    end

    // ---------- Stage 1: align ----------
    wire [4:0] exp_diff_w = s0_exp_lg - s0_exp_sm;
    wire [24:0] sm_shifted_full_w = {s0_mant_sm, 14'b0} >> exp_diff_w;
    wire [12:0] sm_aligned_w = sm_shifted_full_w[24:12];
    wire        sticky_w     = |sm_shifted_full_w[11:0];

    reg        s1_sign_lg, s1_eff_sub;
    reg [4:0]  s1_exp_lg;
    reg [12:0] s1_lg_aligned, s1_sm_aligned;
    reg        s1_sticky;
    reg        s1_a_nan, s1_b_nan;
    reg        s1_a_inf, s1_b_inf;
    reg        s1_a_zero, s1_b_zero;
    reg        s1_a_sign, s1_b_sign;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1_valid <= 1'b0;
        end else if (s1_ready) begin
            s1_valid <= s0_valid;
            if (s0_valid) begin
                s1_sign_lg   <= s0_sign_lg;
                s1_eff_sub   <= s0_eff_sub;
                s1_exp_lg    <= s0_exp_lg;
                s1_lg_aligned<= {s0_mant_lg, 2'b00};
                s1_sm_aligned<= sm_aligned_w;
                s1_sticky    <= sticky_w;
                s1_a_nan     <= s0_a_nan;
                s1_b_nan     <= s0_b_nan;
                s1_a_inf     <= s0_a_inf;
                s1_b_inf     <= s0_b_inf;
                s1_a_zero    <= s0_a_zero;
                s1_b_zero    <= s0_b_zero;
                s1_a_sign    <= s0_a_sign;
                s1_b_sign    <= s0_b_sign;
            end
        end
    end

    // ---------- Stage 2: add/sub ----------
    wire [13:0] sum_raw_w = s1_eff_sub
        ? ({1'b0, s1_lg_aligned} - {1'b0, s1_sm_aligned} - {13'b0, s1_sticky & s1_eff_sub})
        : ({1'b0, s1_lg_aligned} + {1'b0, s1_sm_aligned});

    reg        s2_sign;
    reg [4:0]  s2_exp_lg;
    reg [13:0] s2_sum_raw;
    reg        s2_a_nan, s2_b_nan;
    reg        s2_a_inf, s2_b_inf;
    reg        s2_a_zero, s2_b_zero;
    reg        s2_a_sign, s2_b_sign;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s2_valid <= 1'b0;
        end else if (s2_ready) begin
            s2_valid <= s1_valid;
            if (s1_valid) begin
                s2_sign    <= s1_sign_lg;
                s2_exp_lg  <= s1_exp_lg;
                s2_sum_raw <= sum_raw_w;
                s2_a_nan   <= s1_a_nan;
                s2_b_nan   <= s1_b_nan;
                s2_a_inf   <= s1_a_inf;
                s2_b_inf   <= s1_b_inf;
                s2_a_zero  <= s1_a_zero;
                s2_b_zero  <= s1_b_zero;
                s2_a_sign  <= s1_a_sign;
                s2_b_sign  <= s1_b_sign;
            end
        end
    end

    // ---------- Stage 3: normalize / round / pack ----------
    reg [15:0] result_w;

    // Leading zero count
    reg [3:0] lzc;
    reg [4:0] norm_exp;
    reg [9:0] norm_frac;

    always @(*) begin
        if      (s2_sum_raw[12]) lzc = 0;
        else if (s2_sum_raw[11]) lzc = 1;
        else if (s2_sum_raw[10]) lzc = 2;
        else if (s2_sum_raw[9])  lzc = 3;
        else if (s2_sum_raw[8])  lzc = 4;
        else if (s2_sum_raw[7])  lzc = 5;
        else if (s2_sum_raw[6])  lzc = 6;
        else if (s2_sum_raw[5])  lzc = 7;
        else if (s2_sum_raw[4])  lzc = 8;
        else if (s2_sum_raw[3])  lzc = 9;
        else if (s2_sum_raw[2])  lzc = 10;
        else if (s2_sum_raw[1])  lzc = 11;
        else if (s2_sum_raw[0])  lzc = 12;
        else                     lzc = 13;
    end

    always @(*) begin
        result_w = 16'h0000;
        norm_exp  = 5'd0;
        norm_frac = 10'd0;

        if (s2_a_nan | s2_b_nan) begin
            result_w = {1'b0, 5'h1f, 10'h200}; // qNaN
        end else if (s2_a_inf & s2_b_inf) begin
            if (s2_a_sign == s2_b_sign)
                result_w = {s2_a_sign, 5'h1f, 10'h0};
            else
                result_w = {1'b0, 5'h1f, 10'h200}; // inf - inf = NaN
        end else if (s2_a_inf) begin
            result_w = {s2_a_sign, 5'h1f, 10'h0};
        end else if (s2_b_inf) begin
            result_w = {s2_b_sign, 5'h1f, 10'h0};
        end else if (s2_sum_raw == 14'd0) begin
            result_w = {s2_sign, 15'h0000};
        end else if (s2_sum_raw[13]) begin
            // Overflow: shift right
            norm_exp  = s2_exp_lg + 5'd1;
            norm_frac = s2_sum_raw[12:3];
            if (norm_exp >= 5'd31)
                result_w = {s2_sign, 5'h1f, 10'h0}; // overflow to inf
            else
                result_w = {s2_sign, norm_exp, norm_frac};
        end else if (lzc == 0) begin
            norm_exp  = s2_exp_lg;
            norm_frac = s2_sum_raw[11:2];
            if (norm_exp >= 5'd31)
                result_w = {s2_sign, 5'h1f, 10'h0};
            else
                result_w = {s2_sign, norm_exp, norm_frac};
        end else if (s2_exp_lg > {1'b0, lzc}) begin
            norm_exp  = s2_exp_lg - {1'b0, lzc};
            norm_frac = (s2_sum_raw[12:0] << lzc) >> 2;
            result_w  = {s2_sign, norm_exp, norm_frac};
        end else begin
            // Underflow -> FTZ
            result_w = {s2_sign, 15'h0000};
        end
    end

    reg [15:0] s3_s;
    assign s = s3_s;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s3_valid <= 1'b0;
            s3_s     <= 16'h0000;
        end else if (s3_ready) begin
            s3_valid <= s2_valid;
            if (s2_valid)
                s3_s <= result_w;
        end
    end

endmodule
