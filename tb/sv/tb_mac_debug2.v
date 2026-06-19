`timescale 1ns/1ps

module tb_mac_debug2;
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

    // Probe internal signals
    wire [15:0] cnt_fp16_0 = dut.lane_mul[0].cnt_fp16;
    wire [15:0] prod_0 = dut.lane_mul[0].prod;
    wire [15:0] l0_0 = dut.l0[0];
    wire [15:0] tree_sum_w = dut.tree_sum;
    wire [15:0] accum_w = dut.accum;
    wire [15:0] accum_next_w = dut.accum_next;

    initial begin
        rst_n = 0; clear = 0; valid_in = 0;
        counts = 0; luts = 0;
        #20 rst_n = 1;

        @(posedge clk); clear = 1;
        @(posedge clk); clear = 0;
        @(posedge clk);

        // Set lane 0: count=1, lut=2.0 (0x4000)
        counts[15:0] = 16'd1;
        luts[15:0] = 16'h4000; // 2.0
        #1; // settle combinational
        $display("Before valid: cnt_fp16[0]=0x%04h prod[0]=0x%04h l0[0]=0x%04h tree_sum=0x%04h accum=0x%04h accum_next=0x%04h",
                 cnt_fp16_0, prod_0, l0_0, tree_sum_w, accum_w, accum_next_w);

        valid_in = 1;
        #1;
        $display("Valid=1 (before clk): tree_sum=0x%04h accum=0x%04h accum_next=0x%04h sum_o=0x%04h",
                 tree_sum_w, accum_w, accum_next_w, sum_o);

        @(posedge clk); #1;
        $display("After posedge (valid=1): tree_sum=0x%04h accum=0x%04h accum_next=0x%04h sum_o=0x%04h",
                 tree_sum_w, accum_w, accum_next_w, sum_o);

        valid_in = 0;
        @(posedge clk); #1;
        $display("After posedge (valid=0): tree_sum=0x%04h accum=0x%04h accum_next=0x%04h sum_o=0x%04h",
                 tree_sum_w, accum_w, accum_next_w, sum_o);

        $finish;
    end
endmodule
