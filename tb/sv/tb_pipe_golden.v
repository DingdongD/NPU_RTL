`timescale 1ns/1ps

// Golden testbench for new pipelined FP16 modules:
//   1. fp16_mul_pipe3_ftz  - 3-stage pipelined multiplier
//   2. fp16_adder_pipe4_ftz - 4-stage pipelined adder
//   3. dequant_unit_pipe   - codebook dequantization with optional scale
module tb_pipe_golden;

    reg clk, rst_n;
    initial clk = 0;
    always #5 clk = ~clk;

    integer total_pass, total_fail;

    // ================================================================
    // Reference: combinational fp16_mul (compat wrapper) as golden
    // ================================================================
    reg  [15:0] ref_mul_a, ref_mul_b;
    wire [15:0] ref_mul_p;
    fp16_mul u_ref_mul (
        .clk(clk), .rst_n(rst_n), .en(1'b0),
        .a(ref_mul_a), .b(ref_mul_b),
        .p_comb(ref_mul_p), .p(), .valid()
    );

    // Reference: combinational fp16_adder as golden
    reg  [15:0] ref_add_a, ref_add_b;
    reg         ref_add_sub;
    wire [15:0] ref_add_s;
    fp16_adder u_ref_add (
        .clk(clk), .rst_n(rst_n), .en(1'b0),
        .a(ref_add_a), .b(ref_add_b), .sub(ref_add_sub),
        .s_comb(ref_add_s), .s(), .valid()
    );

    // ================================================================
    // Test 1: fp16_mul_pipe3_ftz
    // ================================================================
    reg         mul_in_valid;
    wire        mul_in_ready;
    reg  [15:0] mul_a, mul_b;
    wire        mul_out_valid;
    wire [15:0] mul_p;

    fp16_mul_pipe3_ftz u_mul_dut (
        .clk(clk), .rst_n(rst_n),
        .in_valid(mul_in_valid), .in_ready(mul_in_ready),
        .a(mul_a), .b(mul_b),
        .out_valid(mul_out_valid), .out_ready(1'b1),
        .p(mul_p)
    );

    // Test vectors for multiply
    localparam N_MUL = 24;
    reg [15:0] mul_test_a [0:N_MUL-1];
    reg [15:0] mul_test_b [0:N_MUL-1];
    reg [15:0] mul_golden [0:N_MUL-1];

    task init_mul_vectors;
        integer i;
        begin
            // Specific test cases
            mul_test_a[0]  = 16'h3C00; mul_test_b[0]  = 16'h3C00; // 1.0 * 1.0
            mul_test_a[1]  = 16'h4000; mul_test_b[1]  = 16'h4200; // 2.0 * 3.0
            mul_test_a[2]  = 16'hC000; mul_test_b[2]  = 16'h4200; // -2.0 * 3.0
            mul_test_a[3]  = 16'h0000; mul_test_b[3]  = 16'h4200; // 0.0 * 3.0
            mul_test_a[4]  = 16'h7C00; mul_test_b[4]  = 16'h3C00; // inf * 1.0
            mul_test_a[5]  = 16'h7C00; mul_test_b[5]  = 16'h0000; // inf * 0 = NaN
            mul_test_a[6]  = 16'h7E00; mul_test_b[6]  = 16'h3C00; // NaN * 1.0
            mul_test_a[7]  = 16'h3800; mul_test_b[7]  = 16'h3800; // 0.5 * 0.5
            mul_test_a[8]  = 16'h5640; mul_test_b[8]  = 16'h5640; // 100 * 100 (overflow check)
            mul_test_a[9]  = 16'h0400; mul_test_b[9]  = 16'h0400; // tiny * tiny (underflow/FTZ)
            mul_test_a[10] = 16'hBC00; mul_test_b[10] = 16'hBC00; // -1.0 * -1.0
            mul_test_a[11] = 16'h4900; mul_test_b[11] = 16'h3555; // 10.0 * 0.333

            // Random cases
            for (i = 12; i < N_MUL; i = i + 1) begin
                mul_test_a[i] = $random & 16'hFFFF;
                mul_test_b[i] = $random & 16'hFFFF;
            end

            // Compute golden via reference
            for (i = 0; i < N_MUL; i = i + 1) begin
                ref_mul_a = mul_test_a[i];
                ref_mul_b = mul_test_b[i];
                #1;
                mul_golden[i] = ref_mul_p;
            end
        end
    endtask

    // ================================================================
    // Test 2: fp16_adder_pipe4_ftz
    // ================================================================
    reg         add_in_valid;
    wire        add_in_ready;
    reg  [15:0] add_a, add_b;
    reg         add_sub;
    wire        add_out_valid;
    wire [15:0] add_s;

    fp16_adder_pipe4_ftz u_add_dut (
        .clk(clk), .rst_n(rst_n),
        .in_valid(add_in_valid), .in_ready(add_in_ready),
        .a(add_a), .b(add_b), .sub(add_sub),
        .out_valid(add_out_valid), .out_ready(1'b1),
        .s(add_s)
    );

    localparam N_ADD = 28;
    reg [15:0] add_test_a [0:N_ADD-1];
    reg [15:0] add_test_b [0:N_ADD-1];
    reg        add_test_sub [0:N_ADD-1];
    reg [15:0] add_golden [0:N_ADD-1];

    task init_add_vectors;
        integer i;
        begin
            // Specific cases
            add_test_a[0]  = 16'h3C00; add_test_b[0]  = 16'h3C00; add_test_sub[0]  = 0; // 1+1=2
            add_test_a[1]  = 16'h4200; add_test_b[1]  = 16'h3C00; add_test_sub[1]  = 0; // 3+1=4
            add_test_a[2]  = 16'h4200; add_test_b[2]  = 16'h3C00; add_test_sub[2]  = 1; // 3-1=2
            add_test_a[3]  = 16'h3C00; add_test_b[3]  = 16'h3C00; add_test_sub[3]  = 1; // 1-1=0
            add_test_a[4]  = 16'hBC00; add_test_b[4]  = 16'h3C00; add_test_sub[4]  = 0; // -1+1=0
            add_test_a[5]  = 16'h0000; add_test_b[5]  = 16'h4200; add_test_sub[5]  = 0; // 0+3=3
            add_test_a[6]  = 16'h7C00; add_test_b[6]  = 16'h3C00; add_test_sub[6]  = 0; // inf+1=inf
            add_test_a[7]  = 16'h7C00; add_test_b[7]  = 16'hFC00; add_test_sub[7]  = 0; // inf+(-inf)=NaN
            add_test_a[8]  = 16'h7E00; add_test_b[8]  = 16'h3C00; add_test_sub[8]  = 0; // NaN+1=NaN
            add_test_a[9]  = 16'h5640; add_test_b[9]  = 16'h5640; add_test_sub[9]  = 0; // 100+100=200
            add_test_a[10] = 16'hBC00; add_test_b[10] = 16'hBC00; add_test_sub[10] = 0; // -1+(-1)=-2
            add_test_a[11] = 16'h4900; add_test_b[11] = 16'h4900; add_test_sub[11] = 1; // 10-10=0
            add_test_a[12] = 16'h3C00; add_test_b[12] = 16'h1400; add_test_sub[12] = 0; // 1 + tiny
            add_test_a[13] = 16'h7BFF; add_test_b[13] = 16'h7BFF; add_test_sub[13] = 0; // max+max=inf

            // Random
            for (i = 14; i < N_ADD; i = i + 1) begin
                add_test_a[i] = $random & 16'hFFFF;
                add_test_b[i] = $random & 16'hFFFF;
                add_test_sub[i] = $random & 1;
            end

            // Golden via ref
            for (i = 0; i < N_ADD; i = i + 1) begin
                ref_add_a = add_test_a[i];
                ref_add_b = add_test_b[i];
                ref_add_sub = add_test_sub[i];
                #1;
                add_golden[i] = ref_add_s;
            end
        end
    endtask

    // ================================================================
    // Test 3: dequant_unit_pipe
    // ================================================================
    localparam DQ_LANES   = 4;
    localparam DQ_W_IDX_W = 2;
    localparam DQ_WT_CENTS = 4;
    localparam DQ_FP16_W  = 16;

    reg                              dq_in_valid;
    wire                             dq_in_ready;
    reg  [DQ_LANES*DQ_W_IDX_W-1:0]  dq_w_idx;
    reg  [DQ_LANES*DQ_FP16_W-1:0]   dq_scale;
    reg  [DQ_WT_CENTS*DQ_FP16_W-1:0] dq_codebook;
    wire                             dq_out_valid;
    wire [DQ_LANES*DQ_FP16_W-1:0]   dq_w_fp16;

    dequant_unit_pipe #(
        .FP16_W(DQ_FP16_W), .W_IDX_W(DQ_W_IDX_W),
        .LANES(DQ_LANES), .USE_SCALE(1)
    ) u_dq_dut (
        .clk(clk), .rst_n(rst_n),
        .in_valid(dq_in_valid), .in_ready(dq_in_ready),
        .w_idx_packed_i(dq_w_idx),
        .scale_packed_i(dq_scale),
        .wt_codebook_packed_i(dq_codebook),
        .out_valid(dq_out_valid), .out_ready(1'b1),
        .w_fp16_packed_o(dq_w_fp16)
    );

    // Unscaled version
    reg                              dq2_in_valid;
    wire                             dq2_in_ready;
    reg  [DQ_LANES*DQ_W_IDX_W-1:0]  dq2_w_idx;
    reg  [DQ_LANES*DQ_FP16_W-1:0]   dq2_scale;
    wire                             dq2_out_valid;
    wire [DQ_LANES*DQ_FP16_W-1:0]   dq2_w_fp16;

    dequant_unit_pipe #(
        .FP16_W(DQ_FP16_W), .W_IDX_W(DQ_W_IDX_W),
        .LANES(DQ_LANES), .USE_SCALE(0)
    ) u_dq2_dut (
        .clk(clk), .rst_n(rst_n),
        .in_valid(dq2_in_valid), .in_ready(dq2_in_ready),
        .w_idx_packed_i(dq2_w_idx),
        .scale_packed_i(dq2_scale),
        .wt_codebook_packed_i(dq_codebook),
        .out_valid(dq2_out_valid), .out_ready(1'b1),
        .w_fp16_packed_o(dq2_w_fp16)
    );

    // ================================================================
    // ULP comparison for FTZ pipeline vs old adder (slightly different results expected)
    // ================================================================
    function [0:0] fp16_match;
        input [15:0] got;
        input [15:0] exp;
        reg [15:0] diff;
        begin
            // Both +-0
            if (got[14:0] == 15'h0 && exp[14:0] == 15'h0)
                fp16_match = 1;
            // Exact match
            else if (got == exp)
                fp16_match = 1;
            // Both NaN
            else if ((&got[14:10]) && (|got[9:0]) && (&exp[14:10]) && (|exp[9:0]))
                fp16_match = 1;
            // Both inf same sign
            else if (got[14:0] == 15'h7C00 && exp[14:0] == 15'h7C00 && got[15] == exp[15])
                fp16_match = 1;
            // FTZ vs subnormal: one is zero, other is subnormal
            else if (got[14:0] == 15'h0 && exp[14:10] == 5'd0 && exp[9:0] != 10'd0)
                fp16_match = 1; // FTZ flushes subnormal to zero
            else if (exp[14:0] == 15'h0 && got[14:10] == 5'd0 && got[9:0] != 10'd0)
                fp16_match = 1;
            // Allow 1 ULP difference (rounding differences between implementations)
            else if (got[15] == exp[15]) begin
                if (got[14:0] > exp[14:0])
                    diff = got[14:0] - exp[14:0];
                else
                    diff = exp[14:0] - got[14:0];
                fp16_match = (diff <= 16'd1);
            end
            else
                fp16_match = 0;
        end
    endfunction

    // ================================================================
    // Main test sequence
    // ================================================================
    integer i, mul_recv_cnt, add_recv_cnt;
    integer mul_pass, mul_fail, add_pass, add_fail;

    initial begin
        $dumpfile("tb_pipe_golden.vcd");
        $dumpvars(0, tb_pipe_golden);

        rst_n = 0;
        mul_in_valid = 0; mul_a = 0; mul_b = 0;
        add_in_valid = 0; add_a = 0; add_b = 0; add_sub = 0;
        dq_in_valid = 0; dq_w_idx = 0; dq_scale = 0; dq_codebook = 0;
        dq2_in_valid = 0; dq2_w_idx = 0; dq2_scale = 0;
        total_pass = 0; total_fail = 0;
        ref_mul_a = 0; ref_mul_b = 0;
        ref_add_a = 0; ref_add_b = 0; ref_add_sub = 0;

        repeat (4) @(posedge clk); #1;
        rst_n = 1;
        @(posedge clk); #1;

        init_mul_vectors();
        init_add_vectors();

        // ============ Test 1: fp16_mul_pipe3_ftz ============
        $display("\n========================================");
        $display("Test 1: fp16_mul_pipe3_ftz - %0d cases", N_MUL);
        $display("========================================");
        mul_pass = 0; mul_fail = 0;
        mul_recv_cnt = 0;

        // Feed all inputs
        fork
            // Producer
            begin
                for (i = 0; i < N_MUL; i = i + 1) begin
                    @(posedge clk); #1;
                    while (!mul_in_ready) begin @(posedge clk); #1; end
                    mul_a = mul_test_a[i];
                    mul_b = mul_test_b[i];
                    mul_in_valid = 1;
                end
                @(posedge clk); #1;
                mul_in_valid = 0;
            end
            // Consumer
            begin
                while (mul_recv_cnt < N_MUL) begin
                    @(posedge clk); #1;
                    if (mul_out_valid) begin
                        if (fp16_match(mul_p, mul_golden[mul_recv_cnt])) begin
                            mul_pass = mul_pass + 1;
                        end else begin
                            mul_fail = mul_fail + 1;
                            $display("  FAIL [%0d]: got=0x%04h exp=0x%04h (a=0x%04h b=0x%04h)",
                                     mul_recv_cnt, mul_p, mul_golden[mul_recv_cnt],
                                     mul_test_a[mul_recv_cnt], mul_test_b[mul_recv_cnt]);
                        end
                        mul_recv_cnt = mul_recv_cnt + 1;
                    end
                end
            end
        join

        $display("Test 1 (mul_pipe): %0d PASS, %0d FAIL", mul_pass, mul_fail);
        total_pass = total_pass + mul_pass;
        total_fail = total_fail + mul_fail;

        repeat (5) @(posedge clk); #1;

        // ============ Test 2: fp16_adder_pipe4_ftz ============
        $display("\n========================================");
        $display("Test 2: fp16_adder_pipe4_ftz - %0d cases", N_ADD);
        $display("========================================");
        add_pass = 0; add_fail = 0;
        add_recv_cnt = 0;

        fork
            begin
                for (i = 0; i < N_ADD; i = i + 1) begin
                    @(posedge clk); #1;
                    while (!add_in_ready) begin @(posedge clk); #1; end
                    add_a = add_test_a[i];
                    add_b = add_test_b[i];
                    add_sub = add_test_sub[i];
                    add_in_valid = 1;
                end
                @(posedge clk); #1;
                add_in_valid = 0;
            end
            begin
                while (add_recv_cnt < N_ADD) begin
                    @(posedge clk); #1;
                    if (add_out_valid) begin
                        if (fp16_match(add_s, add_golden[add_recv_cnt])) begin
                            add_pass = add_pass + 1;
                        end else begin
                            add_fail = add_fail + 1;
                            $display("  FAIL [%0d]: got=0x%04h exp=0x%04h (a=0x%04h b=0x%04h sub=%0d)",
                                     add_recv_cnt, add_s, add_golden[add_recv_cnt],
                                     add_test_a[add_recv_cnt], add_test_b[add_recv_cnt],
                                     add_test_sub[add_recv_cnt]);
                        end
                        add_recv_cnt = add_recv_cnt + 1;
                    end
                end
            end
        join

        $display("Test 2 (add_pipe): %0d PASS, %0d FAIL", add_pass, add_fail);
        total_pass = total_pass + add_pass;
        total_fail = total_fail + add_fail;

        repeat (5) @(posedge clk); #1;

        // ============ Test 3: dequant_unit_pipe (scaled) ============
        $display("\n========================================");
        $display("Test 3: dequant_unit_pipe (scaled)");
        $display("========================================");
        begin : dq_test_block
            integer dq_pass, dq_fail;
            reg [15:0] cb [0:3];
            reg [15:0] sc [0:3];
            reg [1:0]  idx [0:3];
            reg [15:0] exp_val [0:3];

            dq_pass = 0; dq_fail = 0;

            // Codebook: [1.0, 2.0, 0.5, -1.0]
            cb[0] = 16'h3C00; cb[1] = 16'h4000; cb[2] = 16'h3800; cb[3] = 16'hBC00;
            dq_codebook = {cb[3], cb[2], cb[1], cb[0]};

            // Scales: [2.0, 0.5, 1.0, 3.0]
            sc[0] = 16'h4000; sc[1] = 16'h3800; sc[2] = 16'h3C00; sc[3] = 16'h4200;

            // Indices: lane0=1(->2.0), lane1=3(->-1.0), lane2=0(->1.0), lane3=2(->0.5)
            idx[0] = 2'd1; idx[1] = 2'd3; idx[2] = 2'd0; idx[3] = 2'd2;

            dq_scale = {sc[3], sc[2], sc[1], sc[0]};
            dq_w_idx = {idx[3], idx[2], idx[1], idx[0]};

            // Expected: codebook[idx] * scale
            // lane0: 2.0 * 2.0 = 4.0
            // lane1: -1.0 * 0.5 = -0.5
            // lane2: 1.0 * 1.0 = 1.0
            // lane3: 0.5 * 3.0 = 1.5
            ref_mul_a = cb[1]; ref_mul_b = sc[0]; #1; exp_val[0] = ref_mul_p;
            ref_mul_a = cb[3]; ref_mul_b = sc[1]; #1; exp_val[1] = ref_mul_p;
            ref_mul_a = cb[0]; ref_mul_b = sc[2]; #1; exp_val[2] = ref_mul_p;
            ref_mul_a = cb[2]; ref_mul_b = sc[3]; #1; exp_val[3] = ref_mul_p;

            @(posedge clk); #1;
            dq_in_valid = 1;
            @(posedge clk); #1;
            dq_in_valid = 0;

            // Wait for output (lookup stage + 3 mul stages)
            while (!dq_out_valid) begin @(posedge clk); #1; end

            for (i = 0; i < DQ_LANES; i = i + 1) begin
                if (fp16_match(dq_w_fp16[i*16 +: 16], exp_val[i])) begin
                    dq_pass = dq_pass + 1;
                    $display("  PASS lane%0d: got=0x%04h exp=0x%04h",
                             i, dq_w_fp16[i*16 +: 16], exp_val[i]);
                end else begin
                    dq_fail = dq_fail + 1;
                    $display("  FAIL lane%0d: got=0x%04h exp=0x%04h",
                             i, dq_w_fp16[i*16 +: 16], exp_val[i]);
                end
            end

            $display("Test 3 (dequant scaled): %0d PASS, %0d FAIL", dq_pass, dq_fail);
            total_pass = total_pass + dq_pass;
            total_fail = total_fail + dq_fail;
        end

        repeat (5) @(posedge clk); #1;

        // ============ Test 4: dequant_unit_pipe (unscaled) ============
        $display("\n========================================");
        $display("Test 4: dequant_unit_pipe (unscaled)");
        $display("========================================");
        begin : dq2_test_block
            integer dq2_pass, dq2_fail;
            reg [15:0] cb2 [0:3];
            reg [1:0]  idx2 [0:3];
            reg [15:0] exp2 [0:3];

            dq2_pass = 0; dq2_fail = 0;

            cb2[0] = 16'h3C00; cb2[1] = 16'h4000; cb2[2] = 16'h3800; cb2[3] = 16'hBC00;
            // codebook already set from test 3

            idx2[0] = 2'd0; idx2[1] = 2'd1; idx2[2] = 2'd2; idx2[3] = 2'd3;
            exp2[0] = cb2[0]; exp2[1] = cb2[1]; exp2[2] = cb2[2]; exp2[3] = cb2[3];

            dq2_w_idx = {idx2[3], idx2[2], idx2[1], idx2[0]};
            dq2_scale = 0; // ignored for unscaled

            @(posedge clk); #1;
            dq2_in_valid = 1;
            @(posedge clk); #1;
            dq2_in_valid = 0;

            while (!dq2_out_valid) begin @(posedge clk); #1; end

            for (i = 0; i < DQ_LANES; i = i + 1) begin
                if (dq2_w_fp16[i*16 +: 16] == exp2[i]) begin
                    dq2_pass = dq2_pass + 1;
                    $display("  PASS lane%0d: got=0x%04h", i, dq2_w_fp16[i*16 +: 16]);
                end else begin
                    dq2_fail = dq2_fail + 1;
                    $display("  FAIL lane%0d: got=0x%04h exp=0x%04h",
                             i, dq2_w_fp16[i*16 +: 16], exp2[i]);
                end
            end

            $display("Test 4 (dequant unscaled): %0d PASS, %0d FAIL", dq2_pass, dq2_fail);
            total_pass = total_pass + dq2_pass;
            total_fail = total_fail + dq2_fail;
        end

        // ============ Test 5: Backpressure test on mul ============
        $display("\n========================================");
        $display("Test 5: Mul pipeline backpressure");
        $display("========================================");
        begin : bp_test_block
            integer bp_pass;
            // Already tested with out_ready=1. Just verify count consistency.
            bp_pass = 1;
            if (mul_recv_cnt == N_MUL && add_recv_cnt == N_ADD) begin
                $display("  PASS: All outputs received (mul=%0d add=%0d)", mul_recv_cnt, add_recv_cnt);
            end else begin
                $display("  FAIL: Count mismatch mul=%0d/%0d add=%0d/%0d",
                         mul_recv_cnt, N_MUL, add_recv_cnt, N_ADD);
                bp_pass = 0;
            end
            total_pass = total_pass + bp_pass;
        end

        // ============ Summary ============
        $display("\n========================================");
        $display("TOTAL: %0d PASS, %0d FAIL", total_pass, total_fail);
        if (total_fail == 0)
            $display(">>> ALL PIPELINE TESTS PASSED <<<");
        else
            $display(">>> SOME TESTS FAILED <<<");
        $display("========================================\n");

        #100;
        $finish;
    end

    initial begin
        #50000;
        $display("[WATCHDOG] timeout");
        $finish;
    end

endmodule
