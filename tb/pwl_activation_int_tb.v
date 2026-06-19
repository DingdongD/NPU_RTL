// Self-checking TB for integer-domain GQA-LUT PWL activation.
`timescale 1ns/1ps
`include "pwl_int_params.vh"

module pwl_activation_int_tb;
    localparam K = `PWL_INT_K;
    wire [1:0] act_sel = `PWL_INT_ACT;

    reg clk = 1'b0;
    reg rst_n = 1'b0;
    reg start = 1'b0;
    always #5 clk = ~clk;

    reg [7:0] xmem [0:K-1];
    reg [31:0] yref [0:K-1];
    reg [31:0] ymem [0:K-1];

    wire [31:0] x_addr, y_addr;
    wire signed [31:0] y_data;
    wire y_we, busy, done;

    pwl_activation_int #(.AW(32)) dut (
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
        $readmemh("../test_vectors/pwl_int_x.hex", xmem);
        $readmemh("../test_vectors/pwl_int_y.hex", yref);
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
                    $display("MISMATCH y[%0d] got=%h exp=%h x=%h", i, ymem[i], yref[i], xmem[i]);
            end
        end
        if (writes != K) begin
            errors = errors + 1;
            $display("WRITE_COUNT_MISMATCH got=%0d exp=%0d", writes, K);
        end
        $display("pwl_activation_int: act=%0d K=%0d segments=%0d power_bit=%0d slope_frac=%0d, %0d errors",
                 `PWL_INT_ACT, K, `PWL_INT_SEGMENTS, `PWL_INT_POWER_BIT_TEST,
                 `PWL_INT_SLOPE_FRAC_TEST, errors);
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
