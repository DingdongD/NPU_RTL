// Self-checking TB for systolic_array. Feeds X (left) and W (top) as skewed,
// zero-padded streams; after the wavefront drains, checks acc[i][j] bit-exact
// vs the fp16 sequential-accumulate golden.
`timescale 1ns/1ps
`include "syst_params.vh"
module systolic_array_tb;
    localparam R = `SYST_R, C = `SYST_C, K = `SYST_K;
    localparam NC = K + R + C + 4;          // feed cycles (extra zeros are harmless)

    reg clk = 0, clr = 0, en = 0;
    always #5 clk = ~clk;

    reg [15:0] xmem [0:R*K-1];
    reg [15:0] wmem [0:C*K-1];
    reg [15:0] aref [0:R*C-1];

    reg  [16*R-1:0] a_left;
    reg  [16*C-1:0] w_top;
    wire [16*R*C-1:0] acc_flat;

    systolic_array #(.R(R), .C(C)) dut (
        .clk(clk), .clr(clr), .en(en), .a_left(a_left), .w_top(w_top), .acc_flat(acc_flat));

    integer c, i, j, ki, errors;
    reg [15:0] got, exp;
    initial begin
        $readmemh("../test_vectors/syst_x.hex", xmem);
        $readmemh("../test_vectors/syst_w.hex", wmem);
        $readmemh("../test_vectors/syst_acc.hex", aref);
        a_left = 0; w_top = 0;
        // clear accumulators
        @(negedge clk); clr = 1; en = 0;
        @(negedge clk); clr = 0; en = 1;
        // skewed zero-padded feeding
        for (c = 0; c < NC; c = c + 1) begin
            for (i = 0; i < R; i = i + 1) begin
                ki = c - i;
                a_left[16*i +: 16] = (ki >= 0 && ki < K) ? xmem[i*K + ki] : 16'd0;
            end
            for (j = 0; j < C; j = j + 1) begin
                ki = c - j;
                w_top[16*j +: 16] = (ki >= 0 && ki < K) ? wmem[j*K + ki] : 16'd0;
            end
            @(negedge clk);
        end
        en = 0;
        errors = 0;
        for (i = 0; i < R; i = i + 1)
            for (j = 0; j < C; j = j + 1) begin
                got = acc_flat[16*(i*C + j) +: 16];
                exp = aref[i*C + j];
                if (got !== exp) begin
                    errors = errors + 1;
                    if (errors <= 20) $display("MISMATCH acc[%0d][%0d] got=%h exp=%h", i, j, got, exp);
                end
            end
        $display("systolic_array: R=%0d C=%0d K=%0d, %0d errors", R, C, K, errors);
        if (errors == 0) $display("RESULT: PASS"); else $display("RESULT: FAIL");
        $finish;
    end
    initial begin #2000000 $display("TIMEOUT"); $finish; end
endmodule
