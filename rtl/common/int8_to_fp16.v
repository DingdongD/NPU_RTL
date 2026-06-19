// int8_to_fp16 : signed INT8 (-128..127) -> binary16, EXACT.
// Weights are stored INT8 and widened losslessly here before the FP16 MAC
// (|q| <= 128 < 2^11 so every value is exactly representable in fp16).
// Fully combinational.
`timescale 1ns/1ps
module int8_to_fp16 (
    input  wire signed [7:0] x,
    output reg        [15:0] y
);
    wire       sign = x[7];
    wire [7:0] mag  = sign ? (8'd0 - x) : x;     // |x|, 0..128
    reg  [4:0] p;                                 // index of leading 1
    reg [15:0] tmp;
    reg  [9:0] frac;
    integer i;
    always @(*) begin
        p = 5'd0; tmp = 16'd0; frac = 10'd0;
        if (mag == 8'd0) begin
            y = 16'h0000;                         // +0
        end else begin
            for (i = 0; i < 8; i = i + 1)
                if (mag[i]) p = i[4:0];           // highest set bit
            tmp  = {8'd0, mag} << (5'd10 - p);    // align bits below leading 1
            frac = tmp[9:0];
            y    = {sign, (5'd15 + p), frac};     // exp = p + bias(15)
        end
    end
endmodule
