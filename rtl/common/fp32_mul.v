// fp32_mul : IEEE-754 binary32 multiply, round-to-nearest-even.
// Used only in the matmul epilogue (scale * accumulator) and other per-output
// scalar scaling -- never in the K inner loop -- so cost is amortized.
// FTZ on denormal inputs / underflow; overflow -> inf; inf/nan minimal.
// Combinational. Verified bit-exact vs numpy float32 multiply (normal range).
`timescale 1ns/1ps
module fp32_mul (
    input  wire [31:0] a,
    input  wire [31:0] b,
    output reg  [31:0] y
);
    wire        sa = a[31], sb = b[31];
    wire [7:0]  ea = a[30:23], eb = b[30:23];
    wire [22:0] fa = a[22:0],  fb = b[22:0];
    wire        sy = sa ^ sb;

    wire a_nan  = (ea==8'hFF) && (fa!=0);
    wire b_nan  = (eb==8'hFF) && (fb!=0);
    wire a_inf  = (ea==8'hFF) && (fa==0);
    wire b_inf  = (eb==8'hFF) && (fb==0);
    wire a_zero = (ea==8'd0);          // FTZ
    wire b_zero = (eb==8'd0);

    wire [23:0] siga = {1'b1, fa};
    wire [23:0] sigb = {1'b1, fb};
    wire [47:0] P = siga * sigb;       // in [2^46, 2^48)

    wire        lead47 = P[47];
    wire [23:0] sig24  = lead47 ? P[47:24] : P[46:23];
    wire        guard  = lead47 ? P[23]     : P[22];
    wire        rbit   = lead47 ? P[22]     : P[21];
    wire        sticky = lead47 ? (|P[21:0]) : (|P[20:0]);
    wire        round_up = guard & (rbit | sticky | sig24[0]);
    wire [24:0] sig25  = {1'b0, sig24} + round_up;
    // biased exp: lead47 -> ea+eb-126 ; lead46 -> ea+eb-127
    wire signed [11:0] E0 = $signed({4'b0, ea}) + $signed({4'b0, eb})
                          + (lead47 ? -12'sd126 : -12'sd127);

    reg signed [11:0] E;
    reg [22:0] frac;
    always @(*) begin
        if (sig25[24]) begin E = E0 + 12'sd1; frac = 23'd0;        end
        else           begin E = E0;          frac = sig25[22:0];  end

        if (a_nan || b_nan || (a_inf && b_zero) || (b_inf && a_zero))
            y = {sy, 8'hFF, 23'h400000};
        else if (a_inf || b_inf)     y = {sy, 8'hFF, 23'd0};
        else if (a_zero || b_zero)   y = {sy, 8'h00, 23'd0};
        else if (E >= 12'sd255)      y = {sy, 8'hFF, 23'd0};   // overflow -> inf
        else if (E <= 12'sd0)        y = {sy, 8'h00, 23'd0};   // underflow -> FTZ 0
        else                         y = {sy, E[7:0], frac};
    end
endmodule
