`timescale 1ns/1ps

module tb_concat_unit;

    parameter A_IDX_W = 4;
    parameter W_IDX_W = 4;
    parameter CP_IDX_W = A_IDX_W + W_IDX_W;

    reg  clk, rst_n, en;
    reg  [A_IDX_W-1:0] a_idx;
    reg  [W_IDX_W-1:0] w_idx;
    wire [CP_IDX_W-1:0] concat_idx;

    concat_unit #(.A_IDX_W(A_IDX_W), .W_IDX_W(W_IDX_W)) dut (
        .clk(clk), .rst_n(rst_n), .en(en),
        .a_idx_i(a_idx), .w_idx_i(w_idx),
        .concat_idx_o(concat_idx)
    );

    initial clk = 0;
    always #1 clk = ~clk;

    integer errors = 0;
    integer a, w;
    reg [CP_IDX_W-1:0] expected;

    initial begin
        $dumpfile("tb_concat_unit.vcd");
        $dumpvars(0, tb_concat_unit);

        rst_n = 0; en = 0; a_idx = 0; w_idx = 0;
        #4 rst_n = 1;

        // Exhaustive test: all 256 combinations
        for (a = 0; a < (1 << A_IDX_W); a = a + 1) begin
            for (w = 0; w < (1 << W_IDX_W); w = w + 1) begin
                @(posedge clk);
                a_idx = a; w_idx = w; en = 1;
                @(posedge clk);
                en = 0;
                expected = {a[A_IDX_W-1:0], w[W_IDX_W-1:0]};
                if (concat_idx !== expected) begin
                    $display("ERROR: a=%0d w=%0d, got %0h expected %0h", a, w, concat_idx, expected);
                    errors = errors + 1;
                end
            end
        end

        if (errors == 0)
            $display("PASS: All 256 concat_unit tests passed.");
        else
            $display("FAIL: %0d errors.", errors);

        $finish;
    end

endmodule
