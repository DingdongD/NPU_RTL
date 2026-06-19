// fp16_to_fp32 : binary16 -> binary32 widen, EXACT for normals.
// FTZ: fp16 denormals flush to signed zero. inf/nan propagate. Combinational.
`timescale 1ns/1ps
module fp16_to_fp32 (
    input  wire [15:0] a,
    output reg  [31:0] y
);
    wire        s = a[15];
    wire [4:0]  e = a[14:10];
    wire [9:0]  f = a[9:0];
    always @(*) begin
        if (e == 5'h1F)                              // inf (f==0) / nan (f!=0)
            y = {s, 8'hFF, f, 13'd0};
        else if (e == 5'd0)                          // zero / FTZ denormal
            y = {s, 8'h00, 23'd0};
        else                                         // normal: exp = e-15+127
            y = {s, (e + 8'd112), f, 13'd0};
    end
endmodule
