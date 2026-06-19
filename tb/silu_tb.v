// Self-checking TB for silu. Loads the 64K LUT + x/golden and checks bit-exact.
`timescale 1ns/1ps
`include "silu_params.vh"
module silu_tb;
    localparam K = `SILU_K;

    reg clk = 0, rst_n = 0, start = 0;
    always #5 clk = ~clk;

    reg [15:0] xmem [0:K-1];
    reg [15:0] lut  [0:65535];
    reg [15:0] yref [0:K-1];
    reg [15:0] ymem [0:K-1];

    wire [31:0] x_addr, lut_addr, y_addr;
    wire [15:0] x_data, lut_data, y_data;
    wire        y_we, busy, done;

    assign x_data   = xmem[x_addr];
    assign lut_data = lut[lut_addr[15:0]];

    silu #(.AW(32)) dut (
        .clk(clk), .rst_n(rst_n), .start(start), .K(K[15:0]),
        .x_addr(x_addr), .x_data(x_data),
        .lut_addr(lut_addr), .lut_data(lut_data),
        .y_we(y_we), .y_addr(y_addr), .y_data(y_data),
        .busy(busy), .done(done)
    );

    always @(posedge clk) if (y_we) ymem[y_addr] <= y_data;

    integer i, errors;
    initial begin
        $readmemh("../test_vectors/silu_lut.hex", lut);
        $readmemh("../test_vectors/silu_x.hex", xmem);
        $readmemh("../test_vectors/silu_y.hex", yref);
        @(negedge clk); rst_n = 1;
        @(negedge clk); start = 1;
        @(negedge clk); start = 0;
        wait (done);
        @(posedge clk);
        errors = 0;
        for (i = 0; i < K; i = i + 1)
            if (ymem[i] !== yref[i]) begin
                errors = errors + 1;
                if (errors <= 20) $display("MISMATCH y[%0d] got=%h exp=%h", i, ymem[i], yref[i]);
            end
        $display("silu: K=%0d, %0d errors", K, errors);
        if (errors == 0) $display("RESULT: PASS"); else $display("RESULT: FAIL");
        $finish;
    end
    initial begin #20000000 $display("TIMEOUT"); $finish; end
endmodule
