`timescale 1ns/1ps
`include "softmax_params.vh"
module softmax_pool_reduce8_stream_tb;
    localparam K = `SOFTMAX_K;

    reg clk = 0, rst_n = 0, start = 0;
    always #5 clk = ~clk;

    reg [15:0] xmem [0:K-1];
    reg [15:0] vmem [0:K-1];
    reg [15:0] elut [0:65535];
    reg [15:0] yref [0:0];
    reg [15:0] ygot;

    wire [31:0] x_addr, v_addr, elut_addr, y_addr;
    wire [15:0] x_data, v_data, elut_data, y_data;
    wire        y_we, busy, done;

    assign x_data    = xmem[x_addr];
    assign v_data    = vmem[v_addr];
    assign elut_data = elut[elut_addr[15:0]];

    softmax_pool_reduce8_stream #(.AW(32)) dut (
        .clk(clk), .rst_n(rst_n), .start(start), .K(K[15:0]),
        .x_addr(x_addr), .x_data(x_data),
        .v_addr(v_addr), .v_data(v_data),
        .elut_addr(elut_addr), .elut_data(elut_data),
        .y_we(y_we), .y_addr(y_addr), .y_data(y_data),
        .busy(busy), .done(done)
    );

    integer errors, writes;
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
        $display("softmax_pool_reduce8_stream: K=%0d, %0d errors", K, errors);
        if (errors == 0) $display("RESULT: PASS"); else $display("RESULT: FAIL");
        $finish;
    end

    initial begin #50000000 $display("TIMEOUT"); $finish; end
endmodule
