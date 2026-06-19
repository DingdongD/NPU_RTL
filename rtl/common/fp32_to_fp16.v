// fp32_to_fp16 : binary32 -> binary16 narrow, round-to-nearest-even.
// FTZ on underflow, overflow -> inf, inf/nan propagate. Used for the FP16
// activation output of every op. Combinational.
`timescale 1ns/1ps
module fp32_to_fp16 (
    input  wire [31:0] a,
    output reg  [15:0] y
);
    wire        s = a[31];
    wire [7:0]  e = a[30:23];
    wire [22:0] f = a[22:0];

    wire is_nan  = (e == 8'hFF) && (f != 0);
    wire is_inf  = (e == 8'hFF) && (f == 0);
    wire is_zero = (e == 8'd0);

    wire signed [9:0] e16 = $signed({2'b0, e}) - 10'sd112;   // fp16 biased exp

    wire [9:0] frac_pre = f[22:13];
    wire       guard    = f[12];
    wire       round    = f[11];
    wire       sticky   = |f[10:0];
    wire       round_up = guard & (round | sticky | frac_pre[0]);
    wire [10:0] frac_rnd = {1'b0, frac_pre} + round_up;      // bit10 = overflow

    reg  signed [9:0] e16f;
    reg  [9:0]  frac16;
    always @(*) begin
        if (frac_rnd[10]) begin e16f = e16 + 10'sd1; frac16 = 10'd0;        end
        else              begin e16f = e16;          frac16 = frac_rnd[9:0]; end

        if (is_nan)               y = {s, 5'h1F, 10'h200};   // nan
        else if (is_inf)          y = {s, 5'h1F, 10'd0};     // inf
        else if (is_zero)         y = {s, 5'd0,  10'd0};     // zero
        else if (e16f >= 10'sd31) y = {s, 5'h1F, 10'd0};     // overflow -> inf
        else if (e16f <= 10'sd0)  y = {s, 5'd0,  10'd0};     // underflow -> FTZ 0
        else                      y = {s, e16f[4:0], frac16};
    end
endmodule
