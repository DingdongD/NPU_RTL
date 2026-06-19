`timescale 1ns/1ps

module tb_fp16_ws_pe_pipe;
    reg clk = 0, rst_n = 0, en = 0, acc_clear = 0;
    reg [15:0] act_in = 0, b_in = 0;
    wire in_ready, result_valid;
    wire [15:0] result;
    integer errors;

    always #5 clk = ~clk;

    fp16_ws_pe dut (
        .clk(clk), .rst_n(rst_n),
        .act_in(act_in), .b_in(b_in),
        .en(en), .in_ready(in_ready),
        .acc_clear(acc_clear),
        .result(result), .result_valid(result_valid)
    );

    task mac_one;
        input [15:0] a;
        input [15:0] b;
        begin
            wait (in_ready);
            @(negedge clk);
            act_in = a;
            b_in = b;
            en = 1'b1;
            @(negedge clk);
            en = 1'b0;
            wait (result_valid);
            @(posedge clk); #1;
        end
    endtask

    initial begin
        errors = 0;
        repeat (4) @(posedge clk);
        rst_n = 1;
        @(posedge clk); acc_clear = 1;
        @(posedge clk); acc_clear = 0;

        mac_one(16'h3C00, 16'h0000); // 1.0 * 0.0
        mac_one(16'h3800, 16'h3C00); // 0.5 * 1.0
        mac_one(16'hB800, 16'h3800); // -0.5 * 0.5
        mac_one(16'h4000, 16'h3400); // 2.0 * 0.25

        $display("fp16_ws_pe_pipe: result=%h expected=3a00", result);
        if (result == 16'h3a00) $display("RESULT: PASS");
        else                    $display("RESULT: FAIL");
        $finish;
    end

    initial begin #2000000 $display("TIMEOUT"); $finish; end
endmodule
