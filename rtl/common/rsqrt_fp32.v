// rsqrt_fp32 : y ~= 1/sqrt(x) for x>0 (fp32). Fast-inverse-sqrt integer seed
// + 3 Newton-Raphson iterations  y <- y*(1.5 - 0.5*x*y^2), built from the
// verified fp32_mul / fp32_add so a software model matches bit-exactly.
// Accuracy after 3 iters is ~fp32 (<1e-6 rel). Used by RMSNorm. Combinational.
// (On FPGA this long combinational chain would be pipelined; functionally
// identical.)
`timescale 1ns/1ps
module rsqrt_fp32 (
    input  wire [31:0] x,
    output wire [31:0] y
);
    localparam [31:0] HALF   = 32'h3F000000;   // 0.5
    localparam [31:0] THREEH = 32'h3FC00000;   // 1.5

    wire [31:0] seed = 32'h5f3759df - {1'b0, x[31:1]};   // magic seed
    wire [31:0] half_x;
    fp32_mul m_hx (.a(HALF), .b(x), .y(half_x));

    // one Newton step as a chain of fp32 ops
    // iter 1
    wire [31:0] a2, at, as, y1;
    fp32_mul i1a (.a(seed), .b(seed), .y(a2));
    fp32_mul i1b (.a(half_x), .b(a2), .y(at));
    fp32_add i1c (.a(THREEH), .b({~at[31], at[30:0]}), .y(as));   // 1.5 - at
    fp32_mul i1d (.a(seed), .b(as), .y(y1));
    // iter 2
    wire [31:0] b2, bt, bs, y2;
    fp32_mul i2a (.a(y1), .b(y1), .y(b2));
    fp32_mul i2b (.a(half_x), .b(b2), .y(bt));
    fp32_add i2c (.a(THREEH), .b({~bt[31], bt[30:0]}), .y(bs));
    fp32_mul i2d (.a(y1), .b(bs), .y(y2));
    // iter 3
    wire [31:0] c2, ct, cs, y3;
    fp32_mul i3a (.a(y2), .b(y2), .y(c2));
    fp32_mul i3b (.a(half_x), .b(c2), .y(ct));
    fp32_add i3c (.a(THREEH), .b({~ct[31], ct[30:0]}), .y(cs));
    fp32_mul i3d (.a(y2), .b(cs), .y(y3));

    assign y = y3;
endmodule
