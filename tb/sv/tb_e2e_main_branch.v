`timescale 1ns/1ps

// Minimal end-to-end main branch test
// Directly drives mac_tree32 with known histogram + CP LUT values
// Verifies: Y* = sum(hist[j] * cp_lut[j]) = 14.5 = 0x4b40

module tb_e2e_main_branch;

    parameter FP16_W     = 16;
    parameter COUNT_W    = 16;
    parameter LANES      = 32;
    parameter CP_ENTRIES = 256;

    reg clk, rst_n;
    initial clk = 0;
    always #5 clk = ~clk;

    // ========== CP LUT from golden model ==========
    reg [FP16_W-1:0] cp_lut [0:CP_ENTRIES-1];
    reg [1023:0] cp_lut_path;
    initial begin
        if (!$value$plusargs("CP_LUT=%s", cp_lut_path))
            cp_lut_path = "../tb/mem/e2e_cp_lut.mem";
        $readmemh(cp_lut_path, cp_lut);
    end

    // ========== Histogram from golden model ==========
    // All 16 entries have count=1, rest are 0
    // Non-zero entries at: 7,19,37,49,64,82,105,126,140,159,171,180,202,216,230,253
    reg [COUNT_W-1:0] hist [0:CP_ENTRIES-1];
    integer hi;
    initial begin
        for (hi = 0; hi < CP_ENTRIES; hi = hi + 1) hist[hi] = 0;
        hist[  7] = 1; hist[ 19] = 1; hist[ 37] = 1; hist[ 49] = 1;
        hist[ 64] = 1; hist[ 82] = 1; hist[105] = 1; hist[126] = 1;
        hist[140] = 1; hist[159] = 1; hist[171] = 1; hist[180] = 1;
        hist[202] = 1; hist[216] = 1; hist[230] = 1; hist[253] = 1;
    end

    // ========== MAC Tree ==========
    reg  mac_clear, mac_valid;
    reg  [LANES*COUNT_W-1:0] mac_count_packed;
    reg  [LANES*FP16_W-1:0]  mac_lut_packed;
    wire [FP16_W-1:0] mac_sum;
    wire mac_ready;
    wire mac_out_valid;

    mac_tree32 #(
        .FP16_W(FP16_W), .COUNT_W(COUNT_W), .LANES(LANES)
    ) u_mac (
        .clk(clk), .rst_n(rst_n),
        .clear_i(mac_clear), .in_valid(mac_valid),
        .in_ready(mac_ready),
        .count_packed_i(mac_count_packed), .lut_val_packed_i(mac_lut_packed),
        .out_valid(mac_out_valid), .sum_o(mac_sum)
    );

    // ========== Test Sequence ==========
    integer pass, i, j;
    reg [FP16_W-1:0] golden;

    initial begin
        $dumpfile("tb_e2e_main_branch.vcd");
        $dumpvars(0, tb_e2e_main_branch);

        golden = 16'h4b40; // 14.5

        rst_n = 0; mac_clear = 0; mac_valid = 0;
        mac_count_packed = 0; mac_lut_packed = 0;

        repeat(4) @(posedge clk);
        rst_n = 1;
        @(posedge clk);

        // Clear accumulator
        mac_clear = 1;
        @(posedge clk);
        mac_clear = 0;
        @(posedge clk);

        // Debug: verify LUT loaded
        $display("[DBG] cp_lut[0]=0x%04h cp_lut[7]=0x%04h cp_lut[19]=0x%04h", cp_lut[0], cp_lut[7], cp_lut[19]);
        $display("[DBG] hist[7]=%0d hist[19]=%0d hist[37]=%0d", hist[7], hist[19], hist[37]);

        $display("\n[E2E] Main Branch: 8-pass MAC Tree Reduction");

        // 8 passes of 32 entries
        for (pass = 0; pass < 8; pass = pass + 1) begin
            // Pack inputs for this pass
            for (i = 0; i < LANES; i = i + 1) begin
                j = pass * LANES + i;
                mac_count_packed[i*COUNT_W +: COUNT_W] = hist[j];
                mac_lut_packed[i*FP16_W +: FP16_W]    = cp_lut[j];
            end

            wait (mac_ready);
            @(negedge clk);
            mac_valid = 1;
            @(negedge clk);
            mac_valid = 0;

            wait (mac_out_valid);
            @(posedge clk); #1;
            $display("  Pass %0d complete: sum_o=0x%04h", pass, mac_sum);
        end

        // Final result
        $display("\n[E2E] ========================================");
        $display("[E2E] Final Y*  = 0x%04h", mac_sum);
        $display("[E2E] Golden    = 0x%04h  (14.5)", golden);

        if (mac_sum == golden) begin
            $display("[E2E] >>> PASS: End-to-end main branch matches golden! <<<");
        end else begin
            // Check if close (within 1 ULP or rounding difference)
            $display("[E2E] >>> FAIL: Output 0x%04h != Golden 0x%04h <<<", mac_sum, golden);
            $fatal(1, "[E2E] Main branch mismatch");
        end

        $display("[E2E] ========================================\n");
        #100;
        $finish;
    end

endmodule
