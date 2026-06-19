`timescale 1ns/1ps

module tb_fp16_arith;

    reg clk, rst_n, en;
    reg [15:0] a, b;

    // Adder
    wire [15:0] sum_comb;
    reg  sub;
    fp16_adder u_add (.clk(clk), .rst_n(rst_n), .en(en), .a(a), .b(b), .sub(sub),
                       .s_comb(sum_comb), .s(), .valid());

    // Multiplier
    wire [15:0] prod_comb;
    fp16_mul u_mul (.clk(clk), .rst_n(rst_n), .en(en), .a(a), .b(b),
                     .p_comb(prod_comb), .p(), .valid());

    initial clk = 0;
    always #1 clk = ~clk;

    integer errors = 0;

    task check_add(input [15:0] ta, tb, expected, input tsub);
        begin
            a = ta; b = tb; sub = tsub; #1;
            if (sum_comb !== expected) begin
                $display("ADD ERROR: %h %s %h = %h (expected %h)",
                         ta, tsub ? "-" : "+", tb, sum_comb, expected);
                errors = errors + 1;
            end
        end
    endtask

    task check_mul(input [15:0] ta, tb, expected);
        begin
            a = ta; b = tb; #1;
            if (prod_comb !== expected) begin
                $display("MUL ERROR: %h * %h = %h (expected %h)",
                         ta, tb, prod_comb, expected);
                errors = errors + 1;
            end
        end
    endtask

    // FP16: +1.0=3C00, +2.0=4000, +3.0=4200, +0.5=3800, -1.0=BC00
    //        +4.0=4400, +0=0000, +inf=7C00
    initial begin
        rst_n = 0; en = 0; a = 0; b = 0; sub = 0;
        #4 rst_n = 1;

        // Addition tests
        check_add(16'h3C00, 16'h3C00, 16'h4000, 0); // 1+1=2
        check_add(16'h4000, 16'h3C00, 16'h4200, 0); // 2+1=3
        check_add(16'h3C00, 16'h0000, 16'h3C00, 0); // 1+0=1
        check_add(16'h3C00, 16'hBC00, 16'h0000, 0); // 1+(-1)=0
        check_add(16'h4000, 16'h3C00, 16'h3C00, 1); // 2-1=1

        // Multiplication tests
        check_mul(16'h3C00, 16'h3C00, 16'h3C00); // 1*1=1
        check_mul(16'h4000, 16'h4000, 16'h4400); // 2*2=4
        check_mul(16'h4000, 16'h3800, 16'h3C00); // 2*0.5=1
        check_mul(16'h3C00, 16'h0000, 16'h0000); // 1*0=0
        check_mul(16'h3C00, 16'hBC00, 16'hBC00); // 1*(-1)=-1
        check_mul(16'h4000, 16'hBC00, 16'hC000); // 2*(-1)=-2

        if (errors == 0)
            $display("PASS: All FP16 arithmetic tests passed.");
        else
            $display("FAIL: %0d errors.", errors);

        $finish;
    end

endmodule
