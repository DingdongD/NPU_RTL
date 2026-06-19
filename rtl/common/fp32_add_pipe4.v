// fp32_add_pipe4 : 4-stage ASIC-oriented FP32 adder.
// Same FTZ/special-case behavior as fp32_add, with in_valid/out_valid timing.
`timescale 1ns/1ps
module fp32_add_pipe4 (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        in_valid,
    input  wire [31:0] a,
    input  wire [31:0] b,
    output reg         out_valid,
    output reg  [31:0] y
);
    reg v1, v2, v3, v4;

    reg [31:0] s1_a, s1_b;
    reg        s1_sa, s1_sb, s1_big_s, s1_same_sign;
    reg [7:0]  s1_big_e, s1_exp_diff;
    reg [23:0] s1_big_m, s1_small_m;
    reg        s1_a_nan, s1_b_nan, s1_a_inf, s1_b_inf, s1_a_zero, s1_b_zero;

    reg [31:0] s2_a, s2_b;
    reg        s2_sa, s2_sb, s2_big_s;
    reg        s2_a_nan, s2_b_nan, s2_a_inf, s2_b_inf, s2_a_zero, s2_b_zero;
    reg [7:0]  s2_big_e;
    reg [27:0] s2_raw;

    reg [31:0] s3_a, s3_b;
    reg        s3_sa, s3_sb, s3_big_s;
    reg        s3_a_nan, s3_b_nan, s3_a_inf, s3_b_inf, s3_a_zero, s3_b_zero;
    reg        s3_res_zero;
    reg [26:0] s3_norm;
    reg signed [10:0] s3_exp_n;
    reg [31:0] y_core;

    wire        sa = a[31];
    wire [7:0]  ea = a[30:23];
    wire [22:0] fa = a[22:0];
    wire        sb = b[31];
    wire [7:0]  eb = b[30:23];
    wire [22:0] fb = b[22:0];
    wire        a_zero = (ea == 8'h00);
    wire        b_zero = (eb == 8'h00);
    wire [23:0] ma = a_zero ? 24'd0 : {1'b1, fa};
    wire [23:0] mb = b_zero ? 24'd0 : {1'b1, fb};
    wire        a_ge_b = (ea > eb) || ((ea == eb) && (fa >= fb));

    reg [26:0] big_ext, small_aligned;
    reg        sticky_lost;
    reg [26:0] shifted_mask;
    reg [4:0]  msb, shift;
    reg [23:0] sig24;
    reg [24:0] sig25;
    reg        round_up;
    reg signed [10:0] exp_tmp;
    reg [22:0] frac_f;
    integer i;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v1 <= 1'b0;
            v2 <= 1'b0;
            v3 <= 1'b0;
            v4 <= 1'b0;
            out_valid <= 1'b0;
            y <= 32'd0;
            s1_a <= 32'd0; s1_b <= 32'd0; s1_sa <= 1'b0; s1_sb <= 1'b0; s1_big_s <= 1'b0; s1_same_sign <= 1'b0;
            s1_big_e <= 8'd0; s1_exp_diff <= 8'd0; s1_big_m <= 24'd0; s1_small_m <= 24'd0;
            s1_a_nan <= 1'b0; s1_b_nan <= 1'b0; s1_a_inf <= 1'b0; s1_b_inf <= 1'b0; s1_a_zero <= 1'b0; s1_b_zero <= 1'b0;
            s2_a <= 32'd0; s2_b <= 32'd0; s2_sa <= 1'b0; s2_sb <= 1'b0; s2_big_s <= 1'b0;
            s2_a_nan <= 1'b0; s2_b_nan <= 1'b0; s2_a_inf <= 1'b0; s2_b_inf <= 1'b0; s2_a_zero <= 1'b0; s2_b_zero <= 1'b0;
            s2_big_e <= 8'd0; s2_raw <= 28'd0;
            s3_a <= 32'd0; s3_b <= 32'd0; s3_sa <= 1'b0; s3_sb <= 1'b0; s3_big_s <= 1'b0;
            s3_a_nan <= 1'b0; s3_b_nan <= 1'b0; s3_a_inf <= 1'b0; s3_b_inf <= 1'b0; s3_a_zero <= 1'b0; s3_b_zero <= 1'b0;
            s3_res_zero <= 1'b0; s3_norm <= 27'd0; s3_exp_n <= 11'sd0;
            y_core <= 32'd0;
        end else begin
            v1 <= in_valid;
            v2 <= v1;
            v3 <= v2;
            v4 <= v3;
            out_valid <= v4;
            if (v4)
                y <= y_core;

            if (in_valid) begin
                s1_a <= a;
                s1_b <= b;
                s1_sa <= sa;
                s1_sb <= sb;
                s1_a_nan <= (ea == 8'hFF) && (fa != 23'd0);
                s1_b_nan <= (eb == 8'hFF) && (fb != 23'd0);
                s1_a_inf <= (ea == 8'hFF) && (fa == 23'd0);
                s1_b_inf <= (eb == 8'hFF) && (fb == 23'd0);
                s1_a_zero <= a_zero;
                s1_b_zero <= b_zero;
                s1_big_s <= a_ge_b ? sa : sb;
                s1_big_e <= a_ge_b ? ea : eb;
                s1_big_m <= a_ge_b ? ma : mb;
                s1_small_m <= a_ge_b ? mb : ma;
                s1_exp_diff <= (a_ge_b ? ea : eb) - (a_ge_b ? eb : ea);
                s1_same_sign <= (a_ge_b ? sa : sb) == (a_ge_b ? sb : sa);
            end

            if (v1) begin
                big_ext = {s1_big_m, 3'b000};
                if (s1_exp_diff >= 8'd27) begin
                    small_aligned = 27'd0;
                    sticky_lost   = (s1_small_m != 24'd0);
                end else begin
                    small_aligned = ({s1_small_m, 3'b000}) >> s1_exp_diff;
                    shifted_mask  = (27'd1 << s1_exp_diff) - 27'd1;
                    sticky_lost   = |(({s1_small_m, 3'b000}) & shifted_mask);
                end
                small_aligned[0] = small_aligned[0] | sticky_lost;

                s2_a <= s1_a;
                s2_b <= s1_b;
                s2_sa <= s1_sa;
                s2_sb <= s1_sb;
                s2_big_s <= s1_big_s;
                s2_a_nan <= s1_a_nan;
                s2_b_nan <= s1_b_nan;
                s2_a_inf <= s1_a_inf;
                s2_b_inf <= s1_b_inf;
                s2_a_zero <= s1_a_zero;
                s2_b_zero <= s1_b_zero;
                s2_big_e <= s1_big_e;
                s2_raw <= s1_same_sign ? ({1'b0, big_ext} + {1'b0, small_aligned})
                                       : ({1'b0, big_ext} - {1'b0, small_aligned});
            end

            if (v2) begin
                s3_a <= s2_a;
                s3_b <= s2_b;
                s3_sa <= s2_sa;
                s3_sb <= s2_sb;
                s3_big_s <= s2_big_s;
                s3_a_nan <= s2_a_nan;
                s3_b_nan <= s2_b_nan;
                s3_a_inf <= s2_a_inf;
                s3_b_inf <= s2_b_inf;
                s3_a_zero <= s2_a_zero;
                s3_b_zero <= s2_b_zero;
                if (s2_raw[27]) begin
                    s3_norm <= s2_raw[27:1];
                    s3_norm[0] <= s2_raw[1] | s2_raw[0];
                    s3_exp_n <= $signed({3'b000, s2_big_e}) + 11'sd1;
                    s3_res_zero <= 1'b0;
                end else if (s2_raw[26:0] == 27'd0) begin
                    s3_norm <= 27'd0;
                    s3_exp_n <= 11'sd0;
                    s3_res_zero <= 1'b1;
                end else begin
                    msb = 5'd0;
                    for (i = 0; i < 27; i = i + 1)
                        if (s2_raw[i]) msb = i[4:0];
                    shift = 5'd26 - msb;
                    s3_norm <= s2_raw[26:0] << shift;
                    s3_exp_n <= $signed({3'b000, s2_big_e}) - $signed({6'b0, shift});
                    s3_res_zero <= 1'b0;
                end
            end

            if (v3) begin
                sig24    = s3_norm[26:3];
                round_up = s3_norm[2] & (s3_norm[1] | s3_norm[0] | sig24[0]);
                sig25    = {1'b0, sig24} + round_up;
                exp_tmp  = s3_exp_n;
                if (sig25[24]) begin
                    exp_tmp = exp_tmp + 11'sd1;
                    frac_f  = sig25[23:1];
                end else begin
                    frac_f  = sig25[22:0];
                end

                if (s3_a_nan || s3_b_nan || (s3_a_inf && s3_b_inf && (s3_sa != s3_sb)))
                    y_core <= {1'b0, 8'hFF, 23'h400000};
                else if (s3_a_inf)
                    y_core <= {s3_sa, 8'hFF, 23'd0};
                else if (s3_b_inf)
                    y_core <= {s3_sb, 8'hFF, 23'd0};
                else if (s3_a_zero && s3_b_zero)
                    y_core <= {s3_sa & s3_sb, 8'h00, 23'd0};
                else if (s3_a_zero)
                    y_core <= s3_b;
                else if (s3_b_zero)
                    y_core <= s3_a;
                else if (s3_res_zero)
                    y_core <= {1'b0, 8'h00, 23'd0};
                else if (exp_tmp >= 11'sd255)
                    y_core <= {s3_big_s, 8'hFF, 23'd0};
                else if (exp_tmp <= 11'sd0)
                    y_core <= {s3_big_s, 8'h00, 23'd0};
                else
                    y_core <= {s3_big_s, exp_tmp[7:0], frac_f};
            end
        end
    end
endmodule
