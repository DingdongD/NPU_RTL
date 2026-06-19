// fp16_mul_pipe3 : 3-stage FP16 multiply with FP32 exact-product output.
//
// Semantics match fp16_mul.v: fp16 inputs, FTZ for exp==0 inputs, minimal
// inf/nan handling, and a binary32 product.
`timescale 1ns/1ps
module fp16_mul_pipe3 (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        in_valid,
    input  wire [15:0] a,
    input  wire [15:0] b,
    output reg         out_valid,
    output reg  [31:0] y
);
    reg        v0, v1;
    reg        s0_sy;
    reg [4:0]  s0_ea, s0_eb;
    reg        s0_a_zero, s0_b_zero;
    reg        s0_a_inf, s0_b_inf;
    reg        s0_a_nan, s0_b_nan;
    reg [10:0] s0_siga, s0_sigb;

    reg        s1_sy;
    reg [4:0]  s1_ea, s1_eb;
    reg        s1_a_zero, s1_b_zero;
    reg        s1_a_inf, s1_b_inf;
    reg        s1_a_nan, s1_b_nan;
    reg [21:0] s1_prod;

    wire a_zero_w = (a[14:10] == 5'd0);
    wire b_zero_w = (b[14:10] == 5'd0);
    wire a_inf_w  = (a[14:10] == 5'h1F) && (a[9:0] == 10'd0);
    wire b_inf_w  = (b[14:10] == 5'h1F) && (b[9:0] == 10'd0);
    wire a_nan_w  = (a[14:10] == 5'h1F) && (a[9:0] != 10'd0);
    wire b_nan_w  = (b[14:10] == 5'h1F) && (b[9:0] != 10'd0);

    wire        lead21 = s1_prod[21];
    wire [9:0] E = (lead21 ? 10'd21 : 10'd20) +
                   {5'd0, s1_ea} + {5'd0, s1_eb} + 10'd77;
    wire [24:0] prod_sh = lead21 ? ({3'd0, s1_prod} << 2) :
                                    ({3'd0, s1_prod} << 3);
    wire [22:0] frac32 = prod_sh[22:0];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v0 <= 1'b0;
            v1 <= 1'b0;
            out_valid <= 1'b0;
            y <= 32'd0;
            s0_sy <= 1'b0;
            s0_ea <= 5'd0;
            s0_eb <= 5'd0;
            s0_a_zero <= 1'b0;
            s0_b_zero <= 1'b0;
            s0_a_inf <= 1'b0;
            s0_b_inf <= 1'b0;
            s0_a_nan <= 1'b0;
            s0_b_nan <= 1'b0;
            s0_siga <= 11'd0;
            s0_sigb <= 11'd0;
            s1_sy <= 1'b0;
            s1_ea <= 5'd0;
            s1_eb <= 5'd0;
            s1_a_zero <= 1'b0;
            s1_b_zero <= 1'b0;
            s1_a_inf <= 1'b0;
            s1_b_inf <= 1'b0;
            s1_a_nan <= 1'b0;
            s1_b_nan <= 1'b0;
            s1_prod <= 22'd0;
        end else begin
            v0 <= in_valid;
            v1 <= v0;
            out_valid <= v1;

            if (in_valid) begin
                s0_sy <= a[15] ^ b[15];
                s0_ea <= a[14:10];
                s0_eb <= b[14:10];
                s0_a_zero <= a_zero_w;
                s0_b_zero <= b_zero_w;
                s0_a_inf <= a_inf_w;
                s0_b_inf <= b_inf_w;
                s0_a_nan <= a_nan_w;
                s0_b_nan <= b_nan_w;
                s0_siga <= {1'b1, a[9:0]};
                s0_sigb <= {1'b1, b[9:0]};
            end

            if (v0) begin
                s1_sy <= s0_sy;
                s1_ea <= s0_ea;
                s1_eb <= s0_eb;
                s1_a_zero <= s0_a_zero;
                s1_b_zero <= s0_b_zero;
                s1_a_inf <= s0_a_inf;
                s1_b_inf <= s0_b_inf;
                s1_a_nan <= s0_a_nan;
                s1_b_nan <= s0_b_nan;
                s1_prod <= s0_siga * s0_sigb;
            end

            if (v1) begin
                if (s1_a_nan || s1_b_nan ||
                    (s1_a_inf && s1_b_zero) || (s1_b_inf && s1_a_zero))
                    y <= {s1_sy, 8'hFF, 23'h400000};
                else if (s1_a_inf || s1_b_inf)
                    y <= {s1_sy, 8'hFF, 23'h0};
                else if (s1_a_zero || s1_b_zero)
                    y <= {s1_sy, 8'h00, 23'h0};
                else
                    y <= {s1_sy, E[7:0], frac32};
            end
        end
    end
endmodule
