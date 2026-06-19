`timescale 1ns/1ps

// Golden testbench for FP16 systolic array
// Tests: (1) Linear 4x4, (2) Tiled Linear 8x8@8x4, (3) CNN conv2d via im2col
module tb_fp16_systolic;

    parameter FP16_W  = 16;
    parameter ARRAY_I = 4;
    parameter ARRAY_J = 4;
    parameter MAX_DIM = 16;  // max matrix dimension for these tests

    reg clk, rst_n;
    initial clk = 0;
    always #5 clk = ~clk;

    // Systolic array signals
    reg  [ARRAY_I*FP16_W-1:0] act_data;
    reg  [ARRAY_J*FP16_W-1:0] b_col_data;
    reg                        en, acc_clear;
    wire [ARRAY_I*ARRAY_J*FP16_W-1:0] result_data;

    fp16_systolic_array #(
        .FP16_W(FP16_W), .ARRAY_I(ARRAY_I), .ARRAY_J(ARRAY_J)
    ) u_arr (
        .clk(clk), .rst_n(rst_n),
        .act_data(act_data), .b_col_data(b_col_data),
        .en(en), .acc_clear(acc_clear),
        .result_data(result_data)
    );

    // ============ Memory ============
    // Test 1: A[4x4], B[4x4], C_golden[4x4]
    reg [FP16_W-1:0] t1_a [0:15];
    reg [FP16_W-1:0] t1_b [0:15];
    reg [FP16_W-1:0] t1_c [0:15];

    // Test 2: A[8x8], B[8x4], C_golden[8x4]
    reg [FP16_W-1:0] t2_a [0:63];
    reg [FP16_W-1:0] t2_b [0:31];
    reg [FP16_W-1:0] t2_c [0:31];

    // Test 3: A[12x4], B[4x4], C_golden[12x4]
    reg [FP16_W-1:0] t3_a [0:47];
    reg [FP16_W-1:0] t3_b [0:15];
    reg [FP16_W-1:0] t3_c [0:47];

    initial begin
        $readmemh("tb/mem/gemm_t1_a.mem", t1_a);
        $readmemh("tb/mem/gemm_t1_b.mem", t1_b);
        $readmemh("tb/mem/gemm_t1_c.mem", t1_c);
        $readmemh("tb/mem/gemm_t2_a.mem", t2_a);
        $readmemh("tb/mem/gemm_t2_b.mem", t2_b);
        $readmemh("tb/mem/gemm_t2_c.mem", t2_c);
        $readmemh("tb/mem/gemm_t3_a.mem", t3_a);
        $readmemh("tb/mem/gemm_t3_b.mem", t3_b);
        $readmemh("tb/mem/gemm_t3_c.mem", t3_c);
    end

    // ============ Helper task: drive one GEMM ============
    integer pass_cnt, fail_cnt;
    integer ti, tj, tk, tm, tn;

    task drive_gemm;
        // Parameters passed via shared variables (Verilog-2001 limitation)
        // Uses: gM, gK, gN, gA[], gB[], gC[] (set before calling)
        input integer dM, dK, dN;
        begin
            pass_cnt = 0;
            fail_cnt = 0;

            // Tile over M and N
            for (tm = 0; tm < dM; tm = tm + ARRAY_I) begin
                for (tn = 0; tn < dN; tn = tn + ARRAY_J) begin
                    // Clear accumulators
                    acc_clear = 1;
                    @(posedge clk); #1;
                    acc_clear = 0;
                    @(posedge clk); #1;

                    // K sweep: keep en=1 throughout to avoid race condition
                    for (tk = 0; tk < dK; tk = tk + 1) begin
                        // Pack activations: A[tm+i][tk] for i = 0..ARRAY_I-1
                        for (ti = 0; ti < ARRAY_I; ti = ti + 1) begin
                            if (tm + ti < dM)
                                act_data[ti*FP16_W +: FP16_W] = ga[(tm+ti)*dK + tk];
                            else
                                act_data[ti*FP16_W +: FP16_W] = 16'h0;
                        end
                        // Pack weights: B[tk][tn+j] for j = 0..ARRAY_J-1
                        for (tj = 0; tj < ARRAY_J; tj = tj + 1) begin
                            if (tn + tj < dN)
                                b_col_data[tj*FP16_W +: FP16_W] = gb[tk*dN + (tn+tj)];
                            else
                                b_col_data[tj*FP16_W +: FP16_W] = 16'h0;
                        end

                        en = 1;
                        @(posedge clk); #1;
                    end
                    en = 0;

                    // Wait for last NBA to settle, then read
                    @(posedge clk); #1;

                    // Compare with golden
                    for (ti = 0; ti < ARRAY_I; ti = ti + 1) begin
                        for (tj = 0; tj < ARRAY_J; tj = tj + 1) begin
                            if (tm + ti < dM && tn + tj < dN) begin
                                got = result_data[(ti*ARRAY_J+tj)*FP16_W +: FP16_W];
                                exp = gc[(tm+ti)*dN + (tn+tj)];
                                // Treat +0 and -0 as equal
                                if (got == exp ||
                                    (got[14:0] == 15'h0 && exp[14:0] == 15'h0)) begin
                                    pass_cnt = pass_cnt + 1;
                                end else begin
                                    // Allow 1 ULP tolerance
                                    if (got == exp + 1 || got == exp - 1 ||
                                        got + 1 == exp || exp + 1 == got) begin
                                        pass_cnt = pass_cnt + 1;
                                        $display("  [%0d,%0d] 1-ULP: got=0x%04h exp=0x%04h",
                                                 tm+ti, tn+tj, got, exp);
                                    end else begin
                                        fail_cnt = fail_cnt + 1;
                                        $display("  FAIL [%0d,%0d]: got=0x%04h exp=0x%04h",
                                                 tm+ti, tn+tj, got, exp);
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
    endtask

    // Shared arrays for drive_gemm (flat, max 256 entries)
    reg [FP16_W-1:0] ga [0:255];
    reg [FP16_W-1:0] gb [0:255];
    reg [FP16_W-1:0] gc [0:255];
    reg [FP16_W-1:0] got, exp;

    integer idx;
    integer total_pass, total_fail;

    initial begin
        $dumpfile("tb_fp16_systolic.vcd");
        $dumpvars(0, tb_fp16_systolic);

        rst_n = 0; en = 0; acc_clear = 0;
        act_data = 0; b_col_data = 0;
        total_pass = 0; total_fail = 0;

        repeat (4) @(posedge clk);
        rst_n = 1;
        @(posedge clk);

        // ============ Test 1: Linear 4x4 @ 4x4 ============
        $display("\n========================================");
        $display("Test 1: Linear 4x4 @ 4x4 (single tile)");
        $display("========================================");

        for (idx = 0; idx < 16; idx = idx + 1) begin
            ga[idx] = t1_a[idx];
            gb[idx] = t1_b[idx];
            gc[idx] = t1_c[idx];
        end

        drive_gemm(4, 4, 4);
        $display("Test 1: %0d PASS, %0d FAIL", pass_cnt, fail_cnt);
        total_pass = total_pass + pass_cnt;
        total_fail = total_fail + fail_cnt;

        // ============ Test 2: Linear 8x8 @ 8x4 (tiled) ============
        $display("\n========================================");
        $display("Test 2: Linear 8x8 @ 8x4 (2 M-tiles)");
        $display("========================================");

        for (idx = 0; idx < 64; idx = idx + 1) ga[idx] = t2_a[idx];
        for (idx = 0; idx < 32; idx = idx + 1) gb[idx] = t2_b[idx];
        for (idx = 0; idx < 32; idx = idx + 1) gc[idx] = t2_c[idx];

        drive_gemm(8, 8, 4);
        $display("Test 2: %0d PASS, %0d FAIL", pass_cnt, fail_cnt);
        total_pass = total_pass + pass_cnt;
        total_fail = total_fail + fail_cnt;

        // ============ Test 3: CNN Conv2d via im2col ============
        $display("\n========================================");
        $display("Test 3: Conv2d im2col 12x4 @ 4x4 (3 M-tiles)");
        $display("========================================");

        for (idx = 0; idx < 48; idx = idx + 1) ga[idx] = t3_a[idx];
        for (idx = 0; idx < 16; idx = idx + 1) gb[idx] = t3_b[idx];
        for (idx = 0; idx < 48; idx = idx + 1) gc[idx] = t3_c[idx];

        drive_gemm(12, 4, 4);
        $display("Test 3: %0d PASS, %0d FAIL", pass_cnt, fail_cnt);
        total_pass = total_pass + pass_cnt;
        total_fail = total_fail + fail_cnt;

        // ============ Summary ============
        $display("\n========================================");
        $display("TOTAL: %0d PASS, %0d FAIL", total_pass, total_fail);
        if (total_fail == 0)
            $display(">>> ALL TESTS PASSED <<<");
        else
            $display(">>> SOME TESTS FAILED <<<");
        $display("========================================\n");

        #100;
        $finish;
    end

endmodule
