`timescale 1ns/1ps

module tb_mac_tree32_pipe;
    reg clk = 0, rst_n = 0, clear = 0, in_valid = 0;
    always #5 clk = ~clk;

    reg [32*16-1:0] counts;
    reg [32*16-1:0] luts;
    wire in_ready, out_valid;
    wire [15:0] sum_o;

    mac_tree32 #(.FP16_W(16), .COUNT_W(16), .LANES(32)) dut (
        .clk(clk), .rst_n(rst_n),
        .clear_i(clear),
        .in_valid(in_valid),
        .in_ready(in_ready),
        .count_packed_i(counts),
        .lut_val_packed_i(luts),
        .out_valid(out_valid),
        .sum_o(sum_o)
    );

    initial begin
        counts = 0; luts = 0;
        repeat (4) @(posedge clk);
        rst_n = 1;
        @(posedge clk); clear = 1;
        @(posedge clk); clear = 0;

        counts[0*16 +: 16] = 16'd1; luts[0*16 +: 16] = 16'h4000; // 2.0
        counts[1*16 +: 16] = 16'd2; luts[1*16 +: 16] = 16'h3C00; // +2.0
        counts[2*16 +: 16] = 16'd1; luts[2*16 +: 16] = 16'hBC00; // -1.0
        // expected batch sum = 3.0 (0x4200)

        wait (in_ready);
        @(negedge clk); in_valid = 1;
        @(negedge clk); in_valid = 0;
        wait (out_valid);
        @(posedge clk); #1;
        $display("mac_tree32_pipe: sum_o=%h expected=4200", sum_o);
        if (sum_o == 16'h4200) $display("RESULT: PASS");
        else                   $display("RESULT: FAIL");
        $finish;
    end

    initial begin #2000000 $display("TIMEOUT"); $finish; end
endmodule
