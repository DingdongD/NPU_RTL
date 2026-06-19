`timescale 1ns/1ps
`include "softmax_params.vh"
module softmax_pool4_reduce32_stream_tb;
    localparam K = `SOFTMAX_K;

    reg clk = 0, rst_n = 0, start = 0;
    always #5 clk = ~clk;

    reg [15:0] xmem [0:K-1];
    reg [15:0] vmem [0:K-1];
    reg [15:0] elut [0:65535];
    reg [15:0] yref [0:0];
    reg [15:0] ygot;

    wire [31:0] x0_addr, x1_addr, x2_addr, x3_addr;
    wire [31:0] v0_addr, v1_addr, v2_addr, v3_addr;
    wire [31:0] e0_addr, e1_addr, e2_addr, e3_addr;
    wire [31:0] y_addr;
    wire [15:0] y_data;
    wire        y_we, busy, done;

    softmax_pool4_reduce32_stream #(.AW(32)) dut (
        .clk(clk), .rst_n(rst_n), .start(start), .K(K[15:0]),
        .x0_addr(x0_addr), .x1_addr(x1_addr), .x2_addr(x2_addr), .x3_addr(x3_addr),
        .x0_data(xmem[x0_addr]), .x1_data(xmem[x1_addr]), .x2_data(xmem[x2_addr]), .x3_data(xmem[x3_addr]),
        .v0_addr(v0_addr), .v1_addr(v1_addr), .v2_addr(v2_addr), .v3_addr(v3_addr),
        .v0_data(vmem[v0_addr]), .v1_data(vmem[v1_addr]), .v2_data(vmem[v2_addr]), .v3_data(vmem[v3_addr]),
        .elut0_addr(e0_addr), .elut1_addr(e1_addr), .elut2_addr(e2_addr), .elut3_addr(e3_addr),
        .elut0_data(elut[e0_addr[15:0]]), .elut1_data(elut[e1_addr[15:0]]),
        .elut2_data(elut[e2_addr[15:0]]), .elut3_data(elut[e3_addr[15:0]]),
        .y_we(y_we), .y_addr(y_addr), .y_data(y_data),
        .busy(busy), .done(done)
    );

    integer writes, errors;
    always @(posedge clk) begin
        if (y_we) begin
            ygot <= y_data;
            writes <= writes + 1;
        end
    end

    initial begin
        $readmemh("../test_vectors/softmax_x.hex", xmem);
        $readmemh("../test_vectors/softmax_v.hex", vmem);
        $readmemh("../test_vectors/exp_lut.hex", elut);
        $readmemh("../test_vectors/softmax_pool_y.hex", yref);
        writes = 0;
        ygot = 16'd0;
        @(negedge clk); rst_n = 1;
        @(negedge clk); start = 1;
        @(negedge clk); start = 0;
        wait (done);
        @(posedge clk);
        errors = 0;
        if (writes != 1) begin
            errors = errors + 1;
            $display("WRITE_COUNT_MISMATCH got=%0d exp=1", writes);
        end
        if (ygot !== yref[0]) begin
            errors = errors + 1;
            $display("MISMATCH y got=%h exp=%h", ygot, yref[0]);
        end
        $display("softmax_pool4_reduce32_stream: K=%0d, %0d errors", K, errors);
        if (errors == 0) $display("RESULT: PASS"); else $display("RESULT: FAIL");
        $finish;
    end

    initial begin #50000000 $display("TIMEOUT"); $finish; end
endmodule
