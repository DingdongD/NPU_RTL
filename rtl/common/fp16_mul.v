// fp16_mul : IEEE-754 binary16 multiply -> binary32 product.
//
// Key property: the exact product of two NORMAL fp16 values is always exactly
// representable in fp32 (11x11=22-bit significand <= 24; exponent range fits),
// so this unit is EXACT for normal operands -- no rounding needed.
//
// Conventions (see docs/ARCHITECTURE.md sec.3):
//   - FTZ: denormal/zero inputs (exp field == 0) are flushed to signed zero.
//   - inf/nan handled minimally: inf*0 -> nan; nan propagates.
// Fully combinational.
`timescale 1ns/1ps
module fp16_mul (
    input  wire [15:0] a,
    input  wire [15:0] b,
    output reg  [31:0] y      // fp32 exact product
);
    wire        sa = a[15],  sb = b[15];
    wire [4:0]  ea = a[14:10], eb = b[14:10];
    wire [9:0]  fa = a[9:0],   fb = b[9:0];
    wire        sy = sa ^ sb;

    // classify (FTZ: exp==0 treated as zero, denormals flushed)
    wire a_zero = (ea == 5'd0);
    wire b_zero = (eb == 5'd0);
    wire a_inf  = (ea == 5'h1F) && (fa == 10'd0);
    wire b_inf  = (eb == 5'h1F) && (fb == 10'd0);
    wire a_nan  = (ea == 5'h1F) && (fa != 10'd0);
    wire b_nan  = (eb == 5'h1F) && (fb != 10'd0);

    // significands with implicit leading 1 (11 bits each), product 22 bits
    wire [10:0] siga = {1'b1, fa};
    wire [10:0] sigb = {1'b1, fb};
    wire [21:0] prod = siga * sigb;               // in [2^20, 2^22)

    // normalize: leading 1 is at bit 21 or bit 20
    wire        lead21 = prod[21];
    // unbiased exp_unb = lead + ea + eb - 50 ; biased E = exp_unb + 127
    //   => E = lead + ea + eb + 77   (always in [99,158] for normal*normal)
    wire [9:0]  E = (lead21 ? 10'd21 : 10'd20) + {5'd0, ea} + {5'd0, eb} + 10'd77;
    // left-align significand so leading 1 sits at bit 23; drop it -> 23-bit frac
    wire [24:0] prod_sh = lead21 ? ({3'd0, prod} << 2) : ({3'd0, prod} << 3);
    wire [22:0] frac32  = prod_sh[22:0];

    always @(*) begin
        if (a_nan || b_nan || (a_inf && b_zero) || (b_inf && a_zero))
            y = {sy, 8'hFF, 23'h400000};          // quiet NaN
        else if (a_inf || b_inf)
            y = {sy, 8'hFF, 23'h0};               // inf
        else if (a_zero || b_zero)
            y = {sy, 8'h00, 23'h0};               // (signed) zero
        else
            y = {sy, E[7:0], frac32};             // exact normal product
    end
endmodule
