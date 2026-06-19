// fp32_add : IEEE-754 binary32 addition, round-to-nearest-even.
// Used as the MAC accumulator. Handles alignment, cancellation (full
// left-normalize), and RNE rounding with guard/round/sticky.
//
// Conventions (docs/ARCHITECTURE.md sec.3): FTZ on denormal inputs and on
// underflowing results; inf/nan handled minimally. Verified bit-exact vs numpy
// float32 for normal-range operands. Fully combinational.
`timescale 1ns/1ps
module fp32_add (
    input  wire [31:0] a,
    input  wire [31:0] b,
    output reg  [31:0] y
);
    wire        sa = a[31];
    wire [7:0]  ea = a[30:23];
    wire [22:0] fa = a[22:0];
    wire        sb = b[31];
    wire [7:0]  eb = b[30:23];
    wire [22:0] fb = b[22:0];

    wire a_nan = (ea==8'hFF) && (fa!=0);
    wire b_nan = (eb==8'hFF) && (fb!=0);
    wire a_inf = (ea==8'hFF) && (fa==0);
    wire b_inf = (eb==8'hFF) && (fb==0);
    wire a_zero = (ea==8'h00);          // FTZ: denormals treated as zero
    wire b_zero = (eb==8'h00);

    wire [23:0] ma = a_zero ? 24'd0 : {1'b1, fa};
    wire [23:0] mb = b_zero ? 24'd0 : {1'b1, fb};

    // pick larger-magnitude operand as "big"
    wire a_ge_b = (ea > eb) || ((ea==eb) && (fa >= fb));
    wire        big_s   = a_ge_b ? sa : sb;
    wire [7:0]  big_e   = a_ge_b ? ea : eb;
    wire [23:0] big_m   = a_ge_b ? ma : mb;
    wire [7:0]  small_e = a_ge_b ? eb : ea;
    wire [23:0] small_m = a_ge_b ? mb : ma;
    wire same_sign = (a_ge_b ? sa : sb) == (a_ge_b ? sb : sa);
    wire [7:0]  exp_diff = big_e - small_e;

    // 27-bit working layout: [26:3]=24-bit significand, [2]=G,[1]=R,[0]=S
    reg  [26:0] big_ext, small_aligned, norm;
    reg         sticky_lost;
    reg  [27:0] raw;
    reg  signed [10:0] exp_n;
    integer     i;
    reg  [4:0]  msb, shift;
    reg  [23:0] sig24;
    reg  [24:0] sig25;
    reg         round_up, res_zero;
    reg  [7:0]  exp_f;
    reg  [22:0] frac_f;

    always @(*) begin
        big_ext = {big_m, 3'b000};
        // align smaller operand, capturing sticky of dropped bits
        if (exp_diff >= 8'd27) begin
            small_aligned = 27'd0;
            sticky_lost   = (small_m != 24'd0);
        end else begin
            small_aligned = ({small_m, 3'b000}) >> exp_diff;
            sticky_lost   = | (({small_m, 3'b000}) & ((27'd1 << exp_diff) - 27'd1));
        end
        small_aligned[0] = small_aligned[0] | sticky_lost;

        raw = same_sign ? ({1'b0, big_ext} + {1'b0, small_aligned})
                        : ({1'b0, big_ext} - {1'b0, small_aligned});

        // normalize so leading 1 sits at bit 26
        res_zero = 1'b0;
        if (raw[27]) begin                          // carry out (same-sign add)
            norm    = raw[27:1];
            norm[0] = norm[0] | raw[0];
            exp_n   = $signed({3'b000, big_e}) + 11'sd1;
        end else begin
            msb = 5'd0;
            for (i=0; i<27; i=i+1) if (raw[i]) msb = i[4:0];
            if (raw[26:0] == 27'd0) begin
                res_zero = 1'b1; norm = 27'd0; exp_n = 11'sd0;
            end else begin
                shift = 5'd26 - msb;
                norm  = raw[26:0] << shift;
                exp_n = $signed({3'b000, big_e}) - $signed({6'b0, shift});
            end
        end

        // round to nearest even
        sig24    = norm[26:3];
        round_up = norm[2] & (norm[1] | norm[0] | sig24[0]);
        sig25    = {1'b0, sig24} + round_up;
        if (sig25[24]) begin                        // rounding overflowed significand
            exp_n  = exp_n + 11'sd1;
            frac_f = sig25[23:1];
        end else begin
            frac_f = sig25[22:0];
        end
        exp_f = exp_n[7:0];

        // assemble + specials
        if (a_nan || b_nan || (a_inf && b_inf && (sa != sb)))
            y = {1'b0, 8'hFF, 23'h400000};
        else if (a_inf) y = {sa, 8'hFF, 23'd0};
        else if (b_inf) y = {sb, 8'hFF, 23'd0};
        else if (a_zero && b_zero) y = {sa & sb, 8'h00, 23'd0};
        else if (a_zero) y = b;
        else if (b_zero) y = a;
        else if (res_zero) y = {1'b0, 8'h00, 23'd0};
        else if (exp_n >= 11'sd255) y = {big_s, 8'hFF, 23'd0};   // overflow -> inf
        else if (exp_n <= 11'sd0)   y = {big_s, 8'h00, 23'd0};   // underflow -> FTZ 0
        else y = {big_s, exp_f, frac_f};
    end
endmodule
