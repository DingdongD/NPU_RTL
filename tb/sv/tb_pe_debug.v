`timescale 1ns/1ps

// Minimal test: single fp16_ws_pe, 4 MAC steps
// Computes: 1.0*0.0 + 0.5*1.0 + (-0.5)*0.5 + 2.0*0.25
//         = 0 + 0.5 - 0.25 + 0.5 = 0.75 (0x3a00)
module tb_pe_debug;

    reg clk, rst_n;
    initial clk = 0;
    always #5 clk = ~clk;

    reg [15:0] act_in, b_in;
    reg en, acc_clear;
    wire [15:0] result;

    // Internal probes
    wire [15:0] product  = u_pe.product;
    wire [15:0] acc_next = u_pe.acc_next;

    fp16_ws_pe u_pe (
        .clk(clk), .rst_n(rst_n),
        .act_in(act_in), .b_in(b_in),
        .en(en), .acc_clear(acc_clear),
        .result(result)
    );

    initial begin
        rst_n = 0; en = 0; acc_clear = 0;
        act_in = 0; b_in = 0;
        #20; rst_n = 1;

        @(posedge clk);
        acc_clear = 1;
        @(posedge clk);
        acc_clear = 0;
        @(posedge clk);

        // k=0: 1.0 * 0.0
        act_in = 16'h3C00; b_in = 16'h0000;
        en = 1;
        #1; $display("k=0 before posedge: prod=0x%04h acc_next=0x%04h result=0x%04h", product, acc_next, result);
        @(posedge clk); #1;
        $display("k=0 after posedge: prod=0x%04h acc_next=0x%04h result=0x%04h", product, acc_next, result);
        en = 0;

        // k=1: 0.5 * 1.0
        act_in = 16'h3800; b_in = 16'h3C00;
        en = 1;
        #1; $display("k=1 before posedge: prod=0x%04h acc_next=0x%04h result=0x%04h", product, acc_next, result);
        @(posedge clk); #1;
        $display("k=1 after posedge: prod=0x%04h acc_next=0x%04h result=0x%04h", product, acc_next, result);
        en = 0;

        // k=2: -0.5 * 0.5
        act_in = 16'hB800; b_in = 16'h3800;
        en = 1;
        #1; $display("k=2 before posedge: prod=0x%04h acc_next=0x%04h result=0x%04h", product, acc_next, result);
        @(posedge clk); #1;
        $display("k=2 after posedge: prod=0x%04h acc_next=0x%04h result=0x%04h", product, acc_next, result);
        en = 0;

        // k=3: 2.0 * 0.25
        act_in = 16'h4000; b_in = 16'h3400;
        en = 1;
        #1; $display("k=3 before posedge: prod=0x%04h acc_next=0x%04h result=0x%04h", product, acc_next, result);
        @(posedge clk); #1;
        $display("k=3 after posedge: prod=0x%04h acc_next=0x%04h result=0x%04h", product, acc_next, result);
        en = 0;

        // Read final
        @(posedge clk); #1;
        $display("\nFinal result=0x%04h (expect 0x3a00 = 0.75)", result);
        if (result == 16'h3a00)
            $display(">>> PASS <<<");
        else
            $display(">>> FAIL <<<");

        $finish;
    end

endmodule
