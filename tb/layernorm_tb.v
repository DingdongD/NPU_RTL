// Self-checking TB for layernorm. Loads x, gamma, beta, golden y and checks
// y bit-exact vs the software model.
`timescale 1ns/1ps
`include "ln_params.vh"
module layernorm_tb;
    localparam K = `LN_K;

    reg clk = 0, rst_n = 0, start = 0;
    always #5 clk = ~clk;

    reg [15:0] xmem [0:K-1];
    reg [15:0] gmem [0:K-1];
    reg [15:0] bmem [0:K-1];
    reg [15:0] yref [0:K-1];
    reg [15:0] ymem [0:K-1];

    wire [31:0] x_addr, g_addr, b_addr, y_addr;
    wire [15:0] x_data, g_data, b_data, y_data;
    wire        y_we, busy, done;

    assign x_data = xmem[x_addr];
    assign g_data = gmem[g_addr];
    assign b_data = bmem[b_addr];

    layernorm #(.AW(32)) dut (
        .clk(clk), .rst_n(rst_n), .start(start),
        .K(K[15:0]), .inv_k(`LN_INVK), .eps(`LN_EPS),
        .x_addr(x_addr), .x_data(x_data),
        .g_addr(g_addr), .g_data(g_data),
        .b_addr(b_addr), .b_data(b_data),
        .y_we(y_we), .y_addr(y_addr), .y_data(y_data),
        .busy(busy), .done(done)
    );

    always @(posedge clk) if (y_we) ymem[y_addr] <= y_data;

    integer i, errors;
    initial begin
        $readmemh("../test_vectors/ln_x.hex", xmem);
        $readmemh("../test_vectors/ln_g.hex", gmem);
        $readmemh("../test_vectors/ln_b.hex", bmem);
        $readmemh("../test_vectors/ln_y.hex", yref);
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
        $display("layernorm: K=%0d, %0d errors", K, errors);
        if (errors == 0) $display("RESULT: PASS"); else $display("RESULT: FAIL");
        $finish;
    end
    initial begin #5000000 $display("TIMEOUT"); $finish; end
endmodule
