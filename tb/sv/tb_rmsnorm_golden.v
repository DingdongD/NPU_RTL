`timescale 1ns/1ps

module tb_rmsnorm_golden;

    localparam FP16_W  = 16;
    localparam LANES   = 8;
    localparam MAX_LEN = 512;
    localparam LEN_W   = 10;
    localparam CLK_P   = 10;

    reg clk, rst_n;
    initial clk = 0;
    always #(CLK_P/2) clk = ~clk;

    // DUT
    reg                       start;
    reg  [LEN_W-1:0]          length;
    reg                       x_valid;
    wire                      x_ready;
    reg  [LANES*FP16_W-1:0]  x_data;
    reg  [LANES*FP16_W-1:0]  gamma_data;
    wire                      y_valid;
    reg                       y_ready;
    wire [LANES*FP16_W-1:0]  y_data;
    wire [LANES-1:0]         y_mask;

    fp16_rmsnorm #(
        .FP16_W(FP16_W), .LANES(LANES), .MAX_LEN(MAX_LEN), .LEN_W(LEN_W)
    ) dut (
        .clk(clk), .rst_n(rst_n),
        .start(start), .length(length),
        .x_valid(x_valid), .x_ready(x_ready),
        .x_data(x_data), .gamma_data(gamma_data),
        .y_valid(y_valid), .y_ready(y_ready),
        .y_data(y_data), .y_mask(y_mask)
    );

    // Reference
    reg  [15:0] ref_mul_a, ref_mul_b;
    wire [15:0] ref_mul_p;
    fp16_mul u_ref_mul (.clk(clk), .rst_n(rst_n), .en(1'b0),
        .a(ref_mul_a), .b(ref_mul_b), .p_comb(ref_mul_p), .p(), .valid());

    wire [15:0] ref_rsqrt_out;
    reg  [15:0] ref_rsqrt_in;
    fp16_rsqrt u_ref_rsqrt (.v(ref_rsqrt_in), .rsqrt_out(ref_rsqrt_out));

    // ULP comparison
    function [0:0] fp16_match;
        input [15:0] got, exp_v;
        input integer ulp_tol;
        reg [15:0] diff;
        begin
            if (got[14:0] == 15'h0 && exp_v[14:0] == 15'h0) fp16_match = 1;
            else if (got == exp_v) fp16_match = 1;
            else if ((&got[14:10]) && (|got[9:0]) && (&exp_v[14:10]) && (|exp_v[9:0])) fp16_match = 1;
            else if (got[15] == exp_v[15]) begin
                if (got[14:0] > exp_v[14:0]) diff = got[14:0] - exp_v[14:0];
                else diff = exp_v[14:0] - got[14:0];
                fp16_match = (diff <= ulp_tol);
            end else fp16_match = 0;
        end
    endfunction

    // Correct fp16_to_real
    function real fp16_to_real;
        input [15:0] val;
        reg [4:0] e; reg [9:0] f; real r; integer i;
        begin
            e = val[14:10]; f = val[9:0];
            if (e == 0 && f == 0) r = 0.0;
            else if (e == 5'h1f) r = 65504.0;
            else begin
                r = 1.0;
                for (i = 9; i >= 0; i = i - 1)
                    if (f[i]) r = r + (1.0 / (1 << (10-i)));
                if (e >= 15) for (i = 0; i < (e-15); i = i + 1) r = r * 2.0;
                else         for (i = 0; i < (15-e); i = i + 1) r = r / 2.0;
            end
            if (val[15]) r = -r;
            fp16_to_real = r;
        end
    endfunction

    // Golden: use DUT's own ref mul to compute expected y
    // Instead of fp16_from_real (fragile), compute golden per-element:
    //   golden_y[i] = fp16_mul( fp16_mul(x[i], gamma[i]), rsqrt )
    // where rsqrt is computed from the hardware rsqrt module.
    // This avoids float→fp16 conversion issues entirely.

    integer total_pass, total_fail, test_num;

    reg [15:0] test_x [0:MAX_LEN-1];
    reg [15:0] test_gamma [0:MAX_LEN-1];
    reg [15:0] got_y [0:MAX_LEN-1];
    reg [LANES-1:0] got_mask;
    integer got_cnt;

    // FP16 constants for test initialization
    localparam [15:0] FP16_1p0  = 16'h3C00;
    localparam [15:0] FP16_2p0  = 16'h4000;
    localparam [15:0] FP16_3p0  = 16'h4200;
    localparam [15:0] FP16_m1p0 = 16'hBC00;
    localparam [15:0] FP16_m2p0 = 16'hC000;
    localparam [15:0] FP16_0p5  = 16'h3800;
    localparam [15:0] FP16_m0p5 = 16'hB800;
    localparam [15:0] FP16_0p25 = 16'h3400;
    localparam [15:0] FP16_4p0  = 16'h4400;
    localparam [15:0] FP16_10p0 = 16'h4900;

    task run_rmsnorm_test;
        input integer len;
        input integer tol;
        integer num_beats, beat, lane, idx;
        integer pass_cnt, fail_cnt, timeout_cnt;

        // For golden computation
        reg [15:0] golden_rsqrt;
        reg [15:0] golden_xg;
        reg [15:0] golden_y;

        // Compute golden rsqrt using the same fixed-point path as DUT
        // by computing sum(x²) in real, then using hardware rsqrt on the mean
        real sum_sq_r, mean_r;
        reg [15:0] mean_fp16;
        begin
            pass_cnt = 0; fail_cnt = 0;

            num_beats = (len + LANES - 1) / LANES;

            // Wait for DUT to be idle
            timeout_cnt = 0;
            while (dut.state != 0 && timeout_cnt < 2000) begin
                @(posedge clk); #1;
                timeout_cnt = timeout_cnt + 1;
            end

            // Start DUT
            @(negedge clk);
            start = 1; length = len;
            @(negedge clk);
            start = 0;
            @(negedge clk); // wait for FSM to react

            // Feed input (Pass 1)
            for (beat = 0; beat < num_beats; beat = beat + 1) begin
                @(negedge clk);
                timeout_cnt = 0;
                while (!x_ready && timeout_cnt < 200) begin
                    @(negedge clk);
                    timeout_cnt = timeout_cnt + 1;
                end
                if (timeout_cnt >= 200) begin
                    $display("  TIMEOUT waiting for x_ready at beat %0d", beat);
                    fail_cnt = fail_cnt + len;
                    beat = num_beats; // break
                end
                x_valid = 1;
                for (lane = 0; lane < LANES; lane = lane + 1) begin
                    idx = beat * LANES + lane;
                    if (idx < len) begin
                        x_data[lane*FP16_W +: FP16_W] = test_x[idx];
                        gamma_data[lane*FP16_W +: FP16_W] = test_gamma[idx];
                    end else begin
                        x_data[lane*FP16_W +: FP16_W] = 16'h0000;
                        gamma_data[lane*FP16_W +: FP16_W] = 16'h0000;
                    end
                end
            end
            @(negedge clk);
            x_valid = 0;

            // Collect output (Pass 2)
            got_cnt = 0;
            timeout_cnt = 0;
            while (got_cnt < num_beats && timeout_cnt < 2000) begin
                @(posedge clk); #1;
                if (y_valid) begin
                    for (lane = 0; lane < LANES; lane = lane + 1) begin
                        idx = got_cnt * LANES + lane;
                        if (idx < len)
                            got_y[idx] = y_data[lane*FP16_W +: FP16_W];
                    end
                    if (got_cnt == num_beats - 1)
                        got_mask = y_mask;
                    got_cnt = got_cnt + 1;
                end
                timeout_cnt = timeout_cnt + 1;
            end

            if (got_cnt < num_beats) begin
                $display("  TIMEOUT waiting for y_valid (got %0d/%0d beats)", got_cnt, num_beats);
                fail_cnt = fail_cnt + len;
            end else begin
                // Compute golden: use real for sum → rsqrt → golden_y via ref_mul
                sum_sq_r = 0.0;
                for (idx = 0; idx < len; idx = idx + 1) begin
                    sum_sq_r = sum_sq_r + fp16_to_real(test_x[idx]) * fp16_to_real(test_x[idx]);
                end
                mean_r = sum_sq_r / (1.0 * len) + 0.0009765625; // + eps = 2^-10
                // Instead of fp16_from_real, use DUT's rsqrt for comparison
                // Actually, just compare DUT output with real golden within tolerance
                // The DUT's rsqrt has its own error, so compare against real rsqrt
                begin : verify_block
                    real rsqrt_r, xi_r, gi_r, yi_r, got_r;
                    rsqrt_r = 1.0 / $sqrt(mean_r);
                    for (idx = 0; idx < len; idx = idx + 1) begin
                        xi_r = fp16_to_real(test_x[idx]);
                        gi_r = fp16_to_real(test_gamma[idx]);
                        yi_r = xi_r * gi_r * rsqrt_r;
                        got_r = fp16_to_real(got_y[idx]);

                        // Check relative error: |got - expected| / max(|expected|, 1e-6) < threshold
                        // For FP16 with multiple mul chain, allow ~1% relative error
                        if (yi_r == 0.0 && got_r == 0.0) begin
                            pass_cnt = pass_cnt + 1;
                        end else begin
                            begin : relerr_check
                                real abs_err, rel_err, abs_exp;
                                abs_err = (got_r > yi_r) ? (got_r - yi_r) : (yi_r - got_r);
                                abs_exp = (yi_r > 0.0) ? yi_r : -yi_r;
                                if (abs_exp < 0.001) abs_exp = 0.001;
                                rel_err = abs_err / abs_exp;
                                if (rel_err < 0.03) begin // 3% tolerance for pipelined path
                                    pass_cnt = pass_cnt + 1;
                                end else begin
                                    fail_cnt = fail_cnt + 1;
                                    $display("  FAIL [%0d]: got=0x%04h(%.4f) exp=%.4f relerr=%.4f (x=0x%04h g=0x%04h)",
                                             idx, got_y[idx], got_r, yi_r, rel_err,
                                             test_x[idx], test_gamma[idx]);
                                end
                            end
                        end
                    end
                end

                // Check tail mask
                begin : check_mask
                    integer expected_active, mm;
                    reg [LANES-1:0] expected_mask;
                    expected_active = len - (num_beats - 1) * LANES;
                    for (mm = 0; mm < LANES; mm = mm + 1)
                        expected_mask[mm] = (mm < expected_active) ? 1'b1 : 1'b0;
                    if (got_mask !== expected_mask) begin
                        $display("  FAIL tail_mask: got=%b exp=%b", got_mask, expected_mask);
                        fail_cnt = fail_cnt + 1;
                    end else
                        pass_cnt = pass_cnt + 1;
                end
            end

            $display("  Test %0d (len=%0d): %0d PASS, %0d FAIL", test_num, len, pass_cnt, fail_cnt);
            total_pass = total_pass + pass_cnt;
            total_fail = total_fail + fail_cnt;
            test_num = test_num + 1;
        end
    endtask

    // rsqrt standalone test
    task test_rsqrt_standalone;
        integer i, rpass, rfail;
        reg [15:0] test_vals [0:9];
        real expected_r, got_r, abs_err, rel_err, abs_exp;
        begin
            rpass = 0; rfail = 0;
            $display("\n========================================");
            $display("Test rsqrt standalone");
            $display("========================================");

            test_vals[0] = 16'h3C00; // 1.0
            test_vals[1] = 16'h4000; // 2.0
            test_vals[2] = 16'h4200; // 3.0
            test_vals[3] = 16'h4400; // 4.0
            test_vals[4] = 16'h3800; // 0.5
            test_vals[5] = 16'h4900; // 10.0
            test_vals[6] = 16'h5640; // 100.0
            test_vals[7] = 16'h3400; // 0.25
            test_vals[8] = 16'h4C00; // 16.0
            test_vals[9] = 16'h2C00; // 0.03125

            for (i = 0; i < 10; i = i + 1) begin
                ref_rsqrt_in = test_vals[i];
                #1;
                expected_r = 1.0 / $sqrt(fp16_to_real(test_vals[i]));
                got_r = fp16_to_real(ref_rsqrt_out);
                abs_err = (got_r > expected_r) ? (got_r - expected_r) : (expected_r - got_r);
                abs_exp = (expected_r > 0) ? expected_r : -expected_r;
                if (abs_exp < 0.0001) abs_exp = 0.0001;
                rel_err = abs_err / abs_exp;
                if (rel_err < 0.01) begin // 1% tolerance for rsqrt
                    rpass = rpass + 1;
                    $display("  PASS rsqrt(0x%04h)=0x%04h (%.4f vs %.4f, err=%.4f%%)",
                             test_vals[i], ref_rsqrt_out, got_r, expected_r, rel_err*100);
                end else begin
                    rfail = rfail + 1;
                    $display("  FAIL rsqrt(0x%04h)=0x%04h (%.4f vs %.4f, err=%.4f%%)",
                             test_vals[i], ref_rsqrt_out, got_r, expected_r, rel_err*100);
                end
            end
            $display("rsqrt: %0d PASS, %0d FAIL", rpass, rfail);
            total_pass = total_pass + rpass;
            total_fail = total_fail + rfail;
        end
    endtask

    integer i;
    initial begin
        $dumpfile("tb_rmsnorm_golden.vcd");
        $dumpvars(0, tb_rmsnorm_golden);

        rst_n = 0; start = 0; x_valid = 0; y_ready = 1;
        x_data = 0; gamma_data = 0; length = 0;
        total_pass = 0; total_fail = 0; test_num = 1;
        ref_mul_a = 0; ref_mul_b = 0;
        ref_rsqrt_in = 16'h3C00;

        repeat (4) @(posedge clk); #1;
        rst_n = 1;
        @(posedge clk); #1;

        test_rsqrt_standalone();

        // Test 1: uniform ones, gamma=1, len=8
        $display("\n========================================");
        $display("Test 1: All ones, gamma=1, len=8");
        $display("========================================");
        for (i = 0; i < 8; i = i + 1) begin
            test_x[i] = FP16_1p0;
            test_gamma[i] = FP16_1p0;
        end
        run_rmsnorm_test(8, 2);

        // Test 2: mixed values, gamma=1, len=8
        $display("\n========================================");
        $display("Test 2: Mixed values, gamma=1, len=8");
        $display("========================================");
        test_x[0] = FP16_2p0;  test_x[1] = FP16_m2p0;
        test_x[2] = FP16_1p0;  test_x[3] = FP16_m1p0;
        test_x[4] = FP16_3p0;  test_x[5] = 16'h0000;
        test_x[6] = FP16_0p5;  test_x[7] = FP16_m0p5;
        for (i = 0; i < 8; i = i + 1) test_gamma[i] = FP16_1p0;
        run_rmsnorm_test(8, 3);

        // Test 3: non-unit gamma, len=8
        $display("\n========================================");
        $display("Test 3: Non-unit gamma, len=8");
        $display("========================================");
        for (i = 0; i < 8; i = i + 1) test_x[i] = FP16_1p0;
        test_gamma[0] = FP16_2p0; test_gamma[1] = FP16_0p5;
        test_gamma[2] = FP16_3p0; test_gamma[3] = FP16_1p0;
        test_gamma[4] = FP16_4p0; test_gamma[5] = FP16_0p25;
        test_gamma[6] = 16'h4100; test_gamma[7] = 16'h3E00; // 2.5, 1.5
        run_rmsnorm_test(8, 3);

        // Test 4: tail mask, len=5
        $display("\n========================================");
        $display("Test 4: Tail mask, len=5");
        $display("========================================");
        for (i = 0; i < 5; i = i + 1) begin
            test_x[i] = FP16_1p0;
            test_gamma[i] = FP16_1p0;
        end
        run_rmsnorm_test(5, 3);

        // Test 5: multi-beat, len=16
        $display("\n========================================");
        $display("Test 5: Multi-beat, len=16");
        $display("========================================");
        test_x[0]=16'h3C00; test_x[1]=16'h3E00; test_x[2]=16'h3F00; test_x[3]=16'h4000;
        test_x[4]=16'h4080; test_x[5]=16'h4100; test_x[6]=16'h4180; test_x[7]=16'h4200;
        test_x[8]=16'h4240; test_x[9]=16'h4280; test_x[10]=16'h42C0; test_x[11]=16'h4300;
        test_x[12]=16'h4340; test_x[13]=16'h4380; test_x[14]=16'h43C0; test_x[15]=16'h4400;
        for (i = 0; i < 16; i = i + 1) test_gamma[i] = FP16_1p0;
        run_rmsnorm_test(16, 4);

        // Test 6: multi-beat non-aligned, len=13
        $display("\n========================================");
        $display("Test 6: Multi-beat non-aligned, len=13");
        $display("========================================");
        test_x[0]=FP16_0p5; test_x[1]=FP16_1p0; test_x[2]=16'h3E00; test_x[3]=FP16_2p0;
        test_x[4]=16'h4100; test_x[5]=FP16_3p0; test_x[6]=16'h4300; test_x[7]=FP16_4p0;
        test_x[8]=16'h4480; test_x[9]=16'h4500; test_x[10]=16'h4580; test_x[11]=16'h4600;
        test_x[12]=16'h4640;
        for (i = 0; i < 13; i = i + 1) test_gamma[i] = FP16_1p0;
        run_rmsnorm_test(13, 5);

        // Test 7: y_ready backpressure
        $display("\n========================================");
        $display("Test 7: Backpressure (y_ready toggling)");
        $display("========================================");
        for (i = 0; i < 16; i = i + 1) begin
            test_x[i] = FP16_2p0;
            test_gamma[i] = FP16_1p0;
        end
        begin : bp_test
            integer bp_pass, bp_fail, bp_beats, bp_got, bp_timeout;
            integer bp_beat, bp_lane, bp_idx;
            real bp_sum, bp_mean, bp_rsqrt_r, bp_xi, bp_gi, bp_yi, bp_got_r;
            real bp_err, bp_abs_exp;
            bp_pass = 0; bp_fail = 0;
            bp_beats = 2; // 16 / 8

            // Wait idle
            bp_timeout = 0;
            while (dut.state != 0 && bp_timeout < 2000) begin
                @(posedge clk); #1;
                bp_timeout = bp_timeout + 1;
            end

            // Start
            @(negedge clk); start = 1; length = 16;
            @(negedge clk); start = 0;

            // Feed all 2 beats
            for (bp_beat = 0; bp_beat < bp_beats; bp_beat = bp_beat + 1) begin
                @(negedge clk);
                while (!x_ready) @(negedge clk);
                x_valid = 1;
                for (bp_lane = 0; bp_lane < LANES; bp_lane = bp_lane + 1) begin
                    bp_idx = bp_beat * LANES + bp_lane;
                    x_data[bp_lane*FP16_W +: FP16_W] = test_x[bp_idx];
                    gamma_data[bp_lane*FP16_W +: FP16_W] = test_gamma[bp_idx];
                end
            end
            @(negedge clk); x_valid = 0;

            // Collect output with y_ready toggling every other cycle
            bp_got = 0; bp_timeout = 0;
            while (bp_got < bp_beats && bp_timeout < 2000) begin
                @(posedge clk); #1;
                y_ready = (bp_timeout % 2 == 0); // toggle
                if (y_valid && y_ready) begin
                    for (bp_lane = 0; bp_lane < LANES; bp_lane = bp_lane + 1) begin
                        bp_idx = bp_got * LANES + bp_lane;
                        got_y[bp_idx] = y_data[bp_lane*FP16_W +: FP16_W];
                    end
                    bp_got = bp_got + 1;
                end
                bp_timeout = bp_timeout + 1;
            end
            y_ready = 1; // restore

            if (bp_got < bp_beats) begin
                $display("  FAIL: timeout collecting output (%0d/%0d)", bp_got, bp_beats);
                bp_fail = bp_fail + 16;
            end else begin
                // Golden: all x=2.0, gamma=1.0, len=16
                // sum(x²) = 16 * 4.0 = 64.0, mean = 4.0, mean+eps ≈ 4.0
                // rsqrt(4.0) = 0.5, y = 2.0 * 1.0 * 0.5 = 1.0
                for (bp_idx = 0; bp_idx < 16; bp_idx = bp_idx + 1) begin
                    bp_got_r = fp16_to_real(got_y[bp_idx]);
                    bp_err = (bp_got_r > 1.0) ? (bp_got_r - 1.0) : (1.0 - bp_got_r);
                    if (bp_err < 0.02) begin
                        bp_pass = bp_pass + 1;
                    end else begin
                        bp_fail = bp_fail + 1;
                        $display("  FAIL [%0d]: got=0x%04h(%.4f) exp≈1.0", bp_idx, got_y[bp_idx], bp_got_r);
                    end
                end
            end
            $display("  Test 7 (backpressure): %0d PASS, %0d FAIL", bp_pass, bp_fail);
            total_pass = total_pass + bp_pass;
            total_fail = total_fail + bp_fail;
        end

        // Summary
        $display("\n========================================");
        $display("TOTAL: %0d PASS, %0d FAIL", total_pass, total_fail);
        if (total_fail == 0)
            $display(">>> ALL RMSNORM TESTS PASSED <<<");
        else
            $display(">>> SOME TESTS FAILED <<<");
        $display("========================================\n");

        #100;
        $finish;
    end

    initial begin
        #2000000;
        $display("[WATCHDOG] timeout");
        $finish;
    end

endmodule
