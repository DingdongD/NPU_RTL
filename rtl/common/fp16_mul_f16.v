// fp16_mul_f16 : IEEE-754 binary16 multiply, fp16 result, round-to-nearest-even.
// Native (no fp32): rounds the 22-bit significand product to 10-bit mantissa.
// FTZ on denormal inputs/underflow, overflow -> inf. Used in the systolic PE.
// Verified bit-exact vs numpy float16 multiply (normal range).
`timescale 1ns/1ps
module fp16_mul_f16 (
    input  wire [15:0] a,
    input  wire [15:0] b,
    output reg  [15:0] y
);
    wire        sa = a[15], sb = b[15];
    wire [4:0]  ea = a[14:10], eb = b[14:10];
    wire [9:0]  fa = a[9:0],   fb = b[9:0];
    wire        sy = sa ^ sb;

    wire a_nan  = (ea==5'h1F) && (fa!=0);
    wire b_nan  = (eb==5'h1F) && (fb!=0);
    wire a_inf  = (ea==5'h1F) && (fa==0);
    wire b_inf  = (eb==5'h1F) && (fb==0);
    wire a_zero = (ea==5'd0);          // FTZ
    wire b_zero = (eb==5'd0);

    wire [10:0] siga = {1'b1, fa};
    wire [10:0] sigb = {1'b1, fb};
    wire [21:0] P = siga * sigb;       // [2^20, 2^22)

    wire        lead21 = P[21];
    wire [10:0] sigr_pre = lead21 ? P[21:11] : P[20:10];
    wire        guard    = lead21 ? P[10]    : P[9];
    wire        rbit     = lead21 ? P[9]     : P[8];
    wire        sticky   = lead21 ? (|P[8:0]) : (|P[7:0]);
    wire        round_up = guard & (rbit | sticky | sigr_pre[0]);
    wire [11:0] sigr = {1'b0, sigr_pre} + round_up;
    // biased exp: lead21 -> ea+eb-14 ; lead20 -> ea+eb-15
    wire signed [7:0] E0 = $signed({3'b0,ea}) + $signed({3'b0,eb})
                         + (lead21 ? -8'sd14 : -8'sd15);

    reg signed [7:0] E;
    reg [9:0] frac;
    always @(*) begin
        if (sigr[11]) begin E = E0 + 8'sd1; frac = sigr[10:1]; end
        else          begin E = E0;          frac = sigr[9:0];  end

        if (a_nan || b_nan || (a_inf && b_zero) || (b_inf && a_zero))
            y = {sy, 5'h1F, 10'h200};
        else if (a_inf || b_inf)    y = {sy, 5'h1F, 10'd0};
        else if (a_zero || b_zero)  y = {sy, 5'd0,  10'd0};
        else if (E >= 8'sd31)       y = {sy, 5'h1F, 10'd0};   // overflow -> inf
        else if (E <= 8'sd0)        y = {sy, 5'd0,  10'd0};   // underflow -> FTZ 0
        else                        y = {sy, E[4:0], frac};
    end
endmodule
