// fp32_mul_pipe3 : 3-stage ASIC-oriented FP32 multiply.
// Same FTZ/special-case behavior as fp32_mul, with in_valid/out_valid timing.
`timescale 1ns/1ps
module fp32_mul_pipe3 (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        in_valid,
    input  wire [31:0] a,
    input  wire [31:0] b,
    output reg         out_valid,
    output reg  [31:0] y
);
    reg        v1, v2, v3;

    reg        s1_sy, s1_a_nan, s1_b_nan, s1_a_inf, s1_b_inf, s1_a_zero, s1_b_zero;
    reg [47:0] s1_p;
    reg signed [11:0] s1_e46, s1_e47;

    reg        s2_sy, s2_a_nan, s2_b_nan, s2_a_inf, s2_b_inf, s2_a_zero, s2_b_zero;
    reg signed [11:0] s2_e;
    reg [22:0] s2_frac;
    reg [31:0] y_core;

    wire        sa = a[31], sb = b[31];
    wire [7:0]  ea = a[30:23], eb = b[30:23];
    wire [22:0] fa = a[22:0],  fb = b[22:0];
    wire [23:0] siga = {1'b1, fa};
    wire [23:0] sigb = {1'b1, fb};

    reg        lead47;
    reg [23:0] sig24;
    reg        guard, rbit, sticky, round_up;
    reg [24:0] sig25;
    reg signed [11:0] e0;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v1 <= 1'b0;
            v2 <= 1'b0;
            v3 <= 1'b0;
            out_valid <= 1'b0;
            y <= 32'd0;
            s1_sy <= 1'b0; s1_a_nan <= 1'b0; s1_b_nan <= 1'b0; s1_a_inf <= 1'b0; s1_b_inf <= 1'b0;
            s1_a_zero <= 1'b0; s1_b_zero <= 1'b0; s1_p <= 48'd0; s1_e46 <= 12'sd0; s1_e47 <= 12'sd0;
            s2_sy <= 1'b0; s2_a_nan <= 1'b0; s2_b_nan <= 1'b0; s2_a_inf <= 1'b0; s2_b_inf <= 1'b0;
            s2_a_zero <= 1'b0; s2_b_zero <= 1'b0; s2_e <= 12'sd0; s2_frac <= 23'd0; y_core <= 32'd0;
        end else begin
            v1 <= in_valid;
            v2 <= v1;
            v3 <= v2;
            out_valid <= v3;
            if (v3)
                y <= y_core;

            if (in_valid) begin
                s1_sy      <= sa ^ sb;
                s1_a_nan   <= (ea == 8'hFF) && (fa != 23'd0);
                s1_b_nan   <= (eb == 8'hFF) && (fb != 23'd0);
                s1_a_inf   <= (ea == 8'hFF) && (fa == 23'd0);
                s1_b_inf   <= (eb == 8'hFF) && (fb == 23'd0);
                s1_a_zero  <= (ea == 8'd0);
                s1_b_zero  <= (eb == 8'd0);
                s1_p       <= siga * sigb;
                s1_e47     <= $signed({4'b0, ea}) + $signed({4'b0, eb}) - 12'sd126;
                s1_e46     <= $signed({4'b0, ea}) + $signed({4'b0, eb}) - 12'sd127;
            end

            if (v1) begin
                lead47   = s1_p[47];
                sig24    = lead47 ? s1_p[47:24] : s1_p[46:23];
                guard    = lead47 ? s1_p[23]    : s1_p[22];
                rbit     = lead47 ? s1_p[22]    : s1_p[21];
                sticky   = lead47 ? (|s1_p[21:0]) : (|s1_p[20:0]);
                round_up = guard & (rbit | sticky | sig24[0]);
                sig25    = {1'b0, sig24} + round_up;
                e0       = lead47 ? s1_e47 : s1_e46;

                s2_sy      <= s1_sy;
                s2_a_nan   <= s1_a_nan;
                s2_b_nan   <= s1_b_nan;
                s2_a_inf   <= s1_a_inf;
                s2_b_inf   <= s1_b_inf;
                s2_a_zero  <= s1_a_zero;
                s2_b_zero  <= s1_b_zero;
                if (sig25[24]) begin
                    s2_e    <= e0 + 12'sd1;
                    s2_frac <= 23'd0;
                end else begin
                    s2_e    <= e0;
                    s2_frac <= sig25[22:0];
                end
            end

            if (v2) begin
                if (s2_a_nan || s2_b_nan || (s2_a_inf && s2_b_zero) || (s2_b_inf && s2_a_zero))
                    y_core <= {s2_sy, 8'hFF, 23'h400000};
                else if (s2_a_inf || s2_b_inf)
                    y_core <= {s2_sy, 8'hFF, 23'd0};
                else if (s2_a_zero || s2_b_zero)
                    y_core <= {s2_sy, 8'h00, 23'd0};
                else if (s2_e >= 12'sd255)
                    y_core <= {s2_sy, 8'hFF, 23'd0};
                else if (s2_e <= 12'sd0)
                    y_core <= {s2_sy, 8'h00, 23'd0};
                else
                    y_core <= {s2_sy, s2_e[7:0], s2_frac};
            end
        end
    end
endmodule
