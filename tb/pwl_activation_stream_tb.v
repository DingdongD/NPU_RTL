// Self-checking TB for streaming PWL activation.
`timescale 1ns/1ps
`include "pwl_params.vh"

module pwl_activation_stream_tb;
    localparam K = `PWL_K;
    wire [1:0] act_sel = `PWL_ACT;

    reg clk = 1'b0;
    reg rst_n = 1'b0;
    reg start = 1'b0;
    always #5 clk = ~clk;

    reg [15:0] xmem [0:K-1];
    reg [15:0] yref [0:K-1];
    reg [15:0] ymem [0:K-1];

    wire [31:0] x_addr, y_addr;
    wire [15:0] y_data;
    wire y_we, busy, done;

    pwl_activation_stream #(.AW(32)) dut (
        .clk(clk), .rst_n(rst_n), .start(start), .K(K[15:0]), .act(act_sel),
        .x_addr(x_addr), .x_data(xmem[x_addr]),
        .y_we(y_we), .y_addr(y_addr), .y_data(y_data),
        .busy(busy), .done(done)
    );

    always @(posedge clk) begin
        #1;
        if (y_we)
            ymem[y_addr] = y_data;
    end

    integer i, errors, writes;
    initial begin
        $readmemh("../test_vectors/pwl_x.hex", xmem);
        $readmemh("../test_vectors/pwl_y.hex", yref);
        errors = 0;
        writes = 0;
        repeat (4) @(posedge clk);
        rst_n = 1'b1;
        @(negedge clk); start = 1'b1;
        @(negedge clk); start = 1'b0;
        wait (done);
        @(posedge clk);
        for (i = 0; i < K; i = i + 1) begin
            if (ymem[i] !== yref[i]) begin
                errors = errors + 1;
                if (errors <= 20)
                    $display("MISMATCH y[%0d] got=%h exp=%h", i, ymem[i], yref[i]);
            end
        end
        if (writes != K) begin
            errors = errors + 1;
            $display("WRITE_COUNT_MISMATCH got=%0d exp=%0d", writes, K);
        end
        $display("pwl_activation_stream: act=%0d K=%0d segments=%0d, %0d errors",
                 `PWL_ACT, K, `PWL_SEGMENTS, errors);
        if (errors == 0) $display("RESULT: PASS"); else $display("RESULT: FAIL");
        $finish;
    end

    always @(posedge clk) begin
        #1;
        if (y_we)
            writes = writes + 1;
    end

    initial begin
        #20000000;
        $display("TIMEOUT");
        $finish;
    end
endmodule
