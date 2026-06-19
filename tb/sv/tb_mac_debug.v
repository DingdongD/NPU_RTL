`timescale 1ns/1ps

module tb_mac_debug;
    reg clk, rst_n;
    initial clk = 0;
    always #5 clk = ~clk;

    reg clear, valid_in;
    reg [32*16-1:0] counts, luts;
    wire [15:0] sum_o;
    wire out_valid;

    mac_tree32 #(.FP16_W(16), .COUNT_W(16), .LANES(32)) dut (
        .clk(clk), .rst_n(rst_n),
        .clear_i(clear), .in_valid(valid_in),
        .count_packed_i(counts), .lut_val_packed_i(luts),
        .out_valid(out_valid), .sum_o(sum_o)
    );

    initial begin
        rst_n = 0; clear = 0; valid_in = 0;
        counts = 0; luts = 0;
        #20 rst_n = 1;

        @(posedge clk); clear = 1;
        @(posedge clk); clear = 0;
        @(posedge clk);

        // Single pass: lane 0 has count=1, lut=2.0 (0x4000)
        counts[15:0] = 16'd1;
        luts[15:0] = 16'h4000;
        valid_in = 1;
        @(posedge clk); #1;
        $display("T+0 (valid edge, +#1): sum_o = 0x%04h", sum_o);
        valid_in = 0;
        @(posedge clk); #1;
        $display("T+1 (after valid, +#1): sum_o = 0x%04h", sum_o);
        @(posedge clk); #1;
        $display("T+2 (+#1): sum_o = 0x%04h", sum_o);

        $finish;
    end
endmodule
