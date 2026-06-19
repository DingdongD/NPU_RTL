// Self-checking TB for eltwise_stream.
`timescale 1ns/1ps
`include "elt_params.vh"
module eltwise_stream_tb;
    localparam K = `ELT_K;

    reg clk = 0, rst_n = 0, start = 0;
    always #5 clk = ~clk;

    reg [15:0] amem [0:K-1];
    reg [15:0] bmem [0:K-1];
    reg [15:0] yref [0:K-1];
    reg [15:0] ymem [0:K-1];

    wire [31:0] a_addr, b_addr, y_addr;
    wire [15:0] a_data, b_data, y_data;
    wire        y_we, busy, done;

    assign a_data = amem[a_addr];
    assign b_data = bmem[b_addr];

    eltwise_stream #(.AW(32)) dut (
        .clk(clk), .rst_n(rst_n), .start(start), .K(K[15:0]), .mode(`ELT_MODE),
        .a_addr(a_addr), .a_data(a_data),
        .b_addr(b_addr), .b_data(b_data),
        .y_we(y_we), .y_addr(y_addr), .y_data(y_data),
        .busy(busy), .done(done)
    );

    always @(posedge clk) if (y_we) ymem[y_addr] <= y_data;

    integer i, errors, writes;
    initial begin
        $readmemh("../test_vectors/elt_a.hex", amem);
        $readmemh("../test_vectors/elt_b.hex", bmem);
        $readmemh("../test_vectors/elt_y.hex", yref);
        writes = 0;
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
        if (writes != K) begin
            errors = errors + 1;
            $display("WRITE_COUNT_MISMATCH got=%0d exp=%0d", writes, K);
        end
        $display("eltwise_stream(%s): K=%0d, %0d errors", `ELT_MODE ? "mul" : "add", K, errors);
        if (errors == 0) $display("RESULT: PASS"); else $display("RESULT: FAIL");
        $finish;
    end

    always @(posedge clk) if (y_we) writes <= writes + 1;
    initial begin #5000000 $display("TIMEOUT"); $finish; end
endmodule
