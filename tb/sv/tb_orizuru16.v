`timescale 1ns/1ps

module tb_orizuru16;

    parameter FP16_W = 16;
    parameter N = 16;
    parameter CHANNEL_IDX_W = 16;

    reg  clk, rst_n;
    reg  load_valid;
    reg  [N*FP16_W-1:0] x_packed;
    reg  [CHANNEL_IDX_W-1:0] base_idx;
    reg  start_init;
    wire init_done;
    reg  pop_max_req, pop_min_req;
    wire pop_valid, pop_is_max;
    wire [FP16_W-1:0] pop_value;
    wire [CHANNEL_IDX_W-1:0] pop_channel_idx;
    reg  maintain_req;
    wire maintain_done;
    wire [FP16_W-1:0] cur_max, cur_min;
    wire [CHANNEL_IDX_W-1:0] cur_max_idx, cur_min_idx;

    orizuru16 #(
        .FP16_W(FP16_W), .N(N), .CHANNEL_IDX_W(CHANNEL_IDX_W)
    ) dut (
        .clk(clk), .rst_n(rst_n),
        .load_valid(load_valid),
        .x_packed_i(x_packed),
        .base_idx_i(base_idx),
        .start_init(start_init),
        .init_done(init_done),
        .pop_max_req(pop_max_req),
        .pop_min_req(pop_min_req),
        .pop_valid(pop_valid),
        .pop_is_max(pop_is_max),
        .pop_value_o(pop_value),
        .pop_channel_idx_o(pop_channel_idx),
        .maintain_req(maintain_req),
        .maintain_done(maintain_done),
        .current_max_o(cur_max),
        .current_max_idx_o(cur_max_idx),
        .current_min_o(cur_min),
        .current_min_idx_o(cur_min_idx)
    );

    initial clk = 0;
    always #1 clk = ~clk;

    // FP16 values: use small integers for easy verification
    // 1.0=3C00, 2.0=4000, 3.0=4200, ..., 16.0=4C00
    // Approximate FP16 encodings for 1-16:
    // 1=3C00, 2=4000, 3=4200, 4=4400, 5=4500, 6=4600, 7=4700,
    // 8=4800, 9=4880, 10=4900, 11=4980, 12=4A00, 13=4A80, 14=4B00, 15=4B80, 16=4C00

    initial begin
        $dumpfile("tb_orizuru16.vcd");
        $dumpvars(0, tb_orizuru16);

        rst_n = 0; load_valid = 0; start_init = 0;
        pop_max_req = 0; pop_min_req = 0; maintain_req = 0;
        x_packed = 0; base_idx = 0;

        #4 rst_n = 1;

        // Load monotonically increasing values (1.0 to 16.0)
        @(posedge clk);
        x_packed[0*16 +: 16]  = 16'h3C00; // 1.0
        x_packed[1*16 +: 16]  = 16'h4000; // 2.0
        x_packed[2*16 +: 16]  = 16'h4200; // 3.0
        x_packed[3*16 +: 16]  = 16'h4400; // 4.0
        x_packed[4*16 +: 16]  = 16'h4500; // 5.0
        x_packed[5*16 +: 16]  = 16'h4600; // 6.0
        x_packed[6*16 +: 16]  = 16'h4700; // 7.0
        x_packed[7*16 +: 16]  = 16'h4800; // 8.0
        x_packed[8*16 +: 16]  = 16'h4880; // 9.0
        x_packed[9*16 +: 16]  = 16'h4900; // 10.0
        x_packed[10*16 +: 16] = 16'h4980; // 11.0
        x_packed[11*16 +: 16] = 16'h4A00; // 12.0
        x_packed[12*16 +: 16] = 16'h4A80; // 13.0
        x_packed[13*16 +: 16] = 16'h4B00; // 14.0
        x_packed[14*16 +: 16] = 16'h4B80; // 15.0
        x_packed[15*16 +: 16] = 16'h4C00; // 16.0
        base_idx = 16'd100;
        load_valid = 1;
        @(posedge clk);
        load_valid = 0;

        // Start init
        @(posedge clk);
        start_init = 1;
        @(posedge clk);
        start_init = 0;

        // Wait for init done
        wait(init_done);
        @(posedge clk);
        $display("Init done. Max=%h (idx=%0d), Min=%h (idx=%0d)",
                 cur_max, cur_max_idx, cur_min, cur_min_idx);

        // Pop max (should be 16.0 at index 115)
        @(posedge clk);
        pop_max_req = 1;
        @(posedge clk);
        pop_max_req = 0;
        wait(pop_valid);
        $display("Pop max: value=%h, ch_idx=%0d, is_max=%b", pop_value, pop_channel_idx, pop_is_max);

        // Wait for maintenance
        wait(maintain_done);
        @(posedge clk);
        $display("After maintain: Max=%h (idx=%0d)", cur_max, cur_max_idx);

        // Pop min (should be 1.0 at index 100)
        @(posedge clk);
        pop_min_req = 1;
        @(posedge clk);
        pop_min_req = 0;
        wait(pop_valid);
        $display("Pop min: value=%h, ch_idx=%0d, is_max=%b", pop_value, pop_channel_idx, pop_is_max);

        #20;
        $display("Orizuru16 test complete.");
        $finish;
    end

endmodule
