// fp16_add : IEEE-754 binary16 addition, round-to-nearest-even, FTZ.
// Native fp16 datapath (no fp32 intermediate) -- used as the systolic PE's
// FP16 accumulator. Verified bit-exact vs numpy float16 add (normal range).
`timescale 1ns/1ps
module fp16_add (
    input  wire [15:0] a,
    input  wire [15:0] b,
    output reg  [15:0] y
);
    wire        sa = a[15];  wire [4:0] ea = a[14:10];  wire [9:0] fa = a[9:0];
    wire        sb = b[15];  wire [4:0] eb = b[14:10];  wire [9:0] fb = b[9:0];

    wire a_nan = (ea==5'h1F) && (fa!=0);
    wire b_nan = (eb==5'h1F) && (fb!=0);
    wire a_inf = (ea==5'h1F) && (fa==0);
    wire b_inf = (eb==5'h1F) && (fb==0);
    wire a_zero = (ea==5'd0);          // FTZ
    wire b_zero = (eb==5'd0);

    wire [10:0] ma = a_zero ? 11'd0 : {1'b1, fa};
    wire [10:0] mb = b_zero ? 11'd0 : {1'b1, fb};

    wire a_ge_b = (ea > eb) || ((ea==eb) && (fa >= fb));
    wire        big_s   = a_ge_b ? sa : sb;
    wire [4:0]  big_e   = a_ge_b ? ea : eb;
    wire [10:0] big_m   = a_ge_b ? ma : mb;
    wire [4:0]  small_e = a_ge_b ? eb : ea;
    wire [10:0] small_m = a_ge_b ? mb : ma;
    wire same_sign = (a_ge_b ? sa : sb) == (a_ge_b ? sb : sa);
    wire [4:0]  ediff = big_e - small_e;

    // 14-bit working layout: [13:3]=11-bit significand, [2:0]=G,R,S
    reg [13:0] big_ext, small_al, norm;
    reg        sticky_lost;
    reg [14:0] raw;
    reg signed [7:0] exp_n;
    integer    i;
    reg [3:0]  msb, shift;
    reg [10:0] sig11;
    reg [11:0] sig12;
    reg        round_up, res_zero;
    reg [4:0]  exp_f;
    reg [9:0]  frac_f;

    always @(*) begin
        big_ext = {big_m, 3'b000};
        if (ediff >= 5'd14) begin
            small_al = 14'd0; sticky_lost = (small_m != 11'd0);
        end else begin
            small_al = ({small_m, 3'b000}) >> ediff;
            sticky_lost = | (({small_m, 3'b000}) & ((14'd1 << ediff) - 14'd1));
        end
        small_al[0] = small_al[0] | sticky_lost;

        raw = same_sign ? ({1'b0, big_ext} + {1'b0, small_al})
                        : ({1'b0, big_ext} - {1'b0, small_al});

        res_zero = 1'b0;
        if (raw[14]) begin
            norm = raw[14:1]; norm[0] = norm[0] | raw[0];
            exp_n = $signed({3'b000, big_e}) + 8'sd1;
        end else begin
            msb = 4'd0;
            for (i=0; i<14; i=i+1) if (raw[i]) msb = i[3:0];
            if (raw[13:0] == 14'd0) begin res_zero=1'b1; norm=14'd0; exp_n=8'sd0; end
            else begin
                shift = 4'd13 - msb;
                norm  = raw[13:0] << shift;
                exp_n = $signed({3'b000, big_e}) - $signed({4'b0, shift});
            end
        end

        sig11    = norm[13:3];
        round_up = norm[2] & (norm[1] | norm[0] | sig11[0]);
        sig12    = {1'b0, sig11} + round_up;
        if (sig12[11]) begin exp_n = exp_n + 8'sd1; frac_f = sig12[10:1]; end
        else           frac_f = sig12[9:0];
        exp_f = exp_n[4:0];

        if (a_nan || b_nan || (a_inf && b_inf && (sa != sb)))
            y = {1'b0, 5'h1F, 10'h200};
        else if (a_inf) y = {sa, 5'h1F, 10'd0};
        else if (b_inf) y = {sb, 5'h1F, 10'd0};
        else if (a_zero && b_zero) y = {sa & sb, 5'd0, 10'd0};
        else if (a_zero) y = b;
        else if (b_zero) y = a;
        else if (res_zero) y = {1'b0, 5'd0, 10'd0};
        else if (exp_n >= 8'sd31) y = {big_s, 5'h1F, 10'd0};   // overflow -> inf
        else if (exp_n <= 8'sd0)  y = {big_s, 5'd0, 10'd0};    // underflow -> FTZ 0
        else y = {big_s, exp_f, frac_f};
    end
endmodule
