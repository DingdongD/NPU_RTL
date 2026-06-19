`timescale 1ns/1ps

module tb_index_counter_16;

    parameter CP_IDX_W    = 8;
    parameter CP_ENTRIES  = 256;
    parameter INPUTS      = 16;
    parameter LOCAL_CNT_W = 5;

    reg  clk, rst_n, in_valid;
    wire in_ready;
    reg  [INPUTS*CP_IDX_W-1:0] idx_packed;
    wire event_valid;
    reg  event_ready;
    wire [CP_IDX_W-1:0] event_bin;
    wire [LOCAL_CNT_W-1:0] event_count;
    wire out_valid;

    index_counter_16 #(
        .CP_IDX_W(CP_IDX_W), .CP_ENTRIES(CP_ENTRIES),
        .INPUTS(INPUTS), .LOCAL_CNT_W(LOCAL_CNT_W)
    ) dut (
        .clk(clk), .rst_n(rst_n),
        .in_valid(in_valid),
        .in_ready(in_ready),
        .idx_packed_i(idx_packed),
        .event_valid(event_valid),
        .event_ready(event_ready),
        .event_bin_o(event_bin),
        .event_count_o(event_count),
        .out_valid(out_valid)
    );

    initial clk = 0;
    always #1 clk = ~clk;

    integer errors = 0;
    integer i;
    reg [LOCAL_CNT_W-1:0] expected [0:CP_ENTRIES-1];
    reg [LOCAL_CNT_W-1:0] got [0:CP_ENTRIES-1];

    always @(posedge clk) begin
        if (event_valid && event_ready) begin
            if (event_count !== {{(LOCAL_CNT_W-1){1'b0}}, 1'b1}) begin
                $display("ERROR: event_count got %0d expected 1", event_count);
                errors = errors + 1;
            end
            got[event_bin] <= got[event_bin] + event_count;
        end
    end

    task clear_scoreboards;
        integer ci;
        begin
            for (ci = 0; ci < CP_ENTRIES; ci = ci + 1) begin
                expected[ci] = 0;
                got[ci] = 0;
            end
        end
    endtask

    task drive_indices;
        begin
            wait (in_ready);
            @(posedge clk); in_valid = 1;
            @(posedge clk); in_valid = 0;
        end
    endtask

    task check_counts;
        integer ci;
        integer timeout;
        begin
            timeout = 0;
            while (!out_valid && timeout < 200) begin
                @(posedge clk);
                timeout = timeout + 1;
            end
            if (!out_valid) begin
                $display("ERROR: timeout waiting for out_valid");
                errors = errors + 1;
            end
            #0.1;
            for (ci = 0; ci < CP_ENTRIES; ci = ci + 1) begin
                if (got[ci] !== expected[ci]) begin
                    $display("ERROR: entry %0d got %0d expected %0d",
                             ci, got[ci], expected[ci]);
                    errors = errors + 1;
                end
            end
        end
    endtask

    initial begin
        $dumpfile("tb_index_counter_16.vcd");
        $dumpvars(0, tb_index_counter_16);

        rst_n = 0; in_valid = 0; idx_packed = 0; event_ready = 1;
        #4 rst_n = 1;

        // Test 1: All same index (0)
        clear_scoreboards;
        expected[0] = 16;
        for (i = 0; i < INPUTS; i = i + 1)
            idx_packed[i*CP_IDX_W +: CP_IDX_W] = 8'd0;
        drive_indices;
        check_counts;
        $display("Test 1 (all same) done");

        // Test 2: All different (0..15)
        clear_scoreboards;
        for (i = 0; i < INPUTS; i = i + 1) begin
            idx_packed[i*CP_IDX_W +: CP_IDX_W] = i[CP_IDX_W-1:0];
            expected[i] = 1;
        end
        drive_indices;
        check_counts;
        $display("Test 2 (all different) done");

        // Test 3: Mixed
        clear_scoreboards;
        for (i = 0; i < INPUTS; i = i + 1) begin
            idx_packed[i*CP_IDX_W +: CP_IDX_W] = (i % 4);
        end
        expected[0] = 4; expected[1] = 4; expected[2] = 4; expected[3] = 4;
        drive_indices;
        check_counts;
        $display("Test 3 (mixed) done");

        if (errors == 0)
            $display("PASS: All index_counter_16 tests passed.");
        else
            $display("FAIL: %0d errors.", errors);

        $finish;
    end

endmodule
