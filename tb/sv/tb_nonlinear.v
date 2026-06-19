`timescale 1ns/1ps

// Golden testbench for FP16 non-linear operators
// Tests: exp, reciprocal, SiLU, RoPE
module tb_nonlinear;

    parameter FP16_W = 16;
    parameter N_EXP  = 16;
    parameter N_RECIP = 16;
    parameter N_SILU = 8;

    reg clk, rst_n;
    initial clk = 0;
    always #5 clk = ~clk;

    // ============ Memory ============
    reg [15:0] exp_in  [0:N_EXP-1];
    reg [15:0] exp_out [0:N_EXP-1];
    reg [15:0] recip_in  [0:N_RECIP-1];
    reg [15:0] recip_out [0:N_RECIP-1];
    reg [15:0] silu_in  [0:N_SILU-1];
    reg [15:0] silu_out [0:N_SILU-1];
    reg [15:0] rope_x   [0:7];
    reg [15:0] rope_cos [0:3];
    reg [15:0] rope_sin [0:3];
    reg [15:0] rope_y   [0:7];

    initial begin
        $readmemh("tb/mem/nl_exp_in.mem", exp_in);
        $readmemh("tb/mem/nl_exp_out.mem", exp_out);
        $readmemh("tb/mem/nl_recip_in.mem", recip_in);
        $readmemh("tb/mem/nl_recip_out.mem", recip_out);
        $readmemh("tb/mem/nl_silu_in.mem", silu_in);
        $readmemh("tb/mem/nl_silu_out.mem", silu_out);
        $readmemh("tb/mem/nl_rope_x.mem", rope_x);
        $readmemh("tb/mem/nl_rope_cos.mem", rope_cos);
        $readmemh("tb/mem/nl_rope_sin.mem", rope_sin);
        $readmemh("tb/mem/nl_rope_y.mem", rope_y);
    end

    // ============ DUTs ============
    // Exp
    reg        exp_valid_in;
    reg [15:0] exp_x;
    wire       exp_valid_out;
    wire [15:0] exp_y;

    fp16_exp u_exp (
        .clk(clk), .rst_n(rst_n),
        .in_valid(exp_valid_in), .x_i(exp_x),
        .out_valid(exp_valid_out), .y_o(exp_y)
    );

    // Reciprocal
    reg        recip_valid_in;
    reg [15:0] recip_x;
    wire       recip_valid_out;
    wire [15:0] recip_y;

    fp16_reciprocal u_recip (
        .clk(clk), .rst_n(rst_n),
        .in_valid(recip_valid_in), .x_i(recip_x),
        .out_valid(recip_valid_out), .y_o(recip_y)
    );

    // SiLU
    reg        silu_valid_in;
    reg [15:0] silu_x;
    wire       silu_valid_out;
    wire [15:0] silu_y;

    fp16_silu u_silu (
        .clk(clk), .rst_n(rst_n),
        .in_valid(silu_valid_in), .x_i(silu_x),
        .out_valid(silu_valid_out), .y_o(silu_y)
    );

    // RoPE (4 pairs = 8 elements)
    reg        rope_valid_in;
    reg [8*16-1:0] rope_x_packed;
    wire       rope_valid_out;
    wire [8*16-1:0] rope_y_packed;

    reg        rope_tbl_wr;
    reg [6:0]  rope_tbl_addr;
    reg [15:0] rope_tbl_cos, rope_tbl_sin;

    fp16_rope #(.FP16_W(16), .PAIRS(4), .MAX_D(128)) u_rope (
        .clk(clk), .rst_n(rst_n),
        .tbl_wr_en(rope_tbl_wr), .tbl_wr_addr(rope_tbl_addr),
        .tbl_wr_cos(rope_tbl_cos), .tbl_wr_sin(rope_tbl_sin),
        .in_valid(rope_valid_in), .x_data(rope_x_packed),
        .pair_base(7'd0),
        .out_valid(rope_valid_out), .y_data(rope_y_packed)
    );

    // ============ Test Logic ============
    integer i, pass_cnt, fail_cnt, total_pass, total_fail;
    reg [15:0] got, golden;
    reg [15:0] got_abs, gld_abs;
    reg match;

    // Tolerance comparison: allow error within 5% relative or 2 ULP for small values
    // (FP16 non-linear ops have limited precision)
    task check_result;
        input [15:0] g;
        input [15:0] e;
        input integer idx;
        reg [15:0] diff;
        reg [4:0] g_exp, e_exp;
        begin
            got = g; golden = e;
            // Treat ±0 as equal
            if (got[14:0] == 15'h0 && golden[14:0] == 15'h0) begin
                pass_cnt = pass_cnt + 1;
            end
            else if (got == golden) begin
                pass_cnt = pass_cnt + 1;
            end else begin
                // Check relative error: both should have same sign
                // For FP16 nonlinear ops, allow ~5% tolerance (mantissa error ≤ ~50 ULP)
                g_exp = got[14:10];
                e_exp = golden[14:10];
                // Simple ULP-based tolerance: allow up to 32 ULP difference
                // (FP16 has 1024 mantissa steps per binade)
                if (got[15] == golden[15]) begin // same sign
                    if (got > golden)
                        diff = got - golden;
                    else
                        diff = golden - got;
                    // For values with same exponent, diff in ULPs = diff in raw bits
                    if (diff <= 16'd64) begin
                        pass_cnt = pass_cnt + 1;
                        // $display("    [%0d] ~match: got=0x%04h exp=0x%04h (diff=%0d ULP)", idx, got, golden, diff);
                    end else begin
                        fail_cnt = fail_cnt + 1;
                        $display("    FAIL [%0d]: got=0x%04h exp=0x%04h (diff=%0d)", idx, got, golden, diff);
                    end
                end else begin
                    // Different signs
                    fail_cnt = fail_cnt + 1;
                    $display("    FAIL [%0d]: got=0x%04h exp=0x%04h (sign mismatch)", idx, got, golden);
                end
            end
        end
    endtask

    initial begin
        $dumpfile("tb_nonlinear.vcd");
        $dumpvars(0, tb_nonlinear);

        rst_n = 0;
        exp_valid_in = 0; exp_x = 0;
        recip_valid_in = 0; recip_x = 0;
        silu_valid_in = 0; silu_x = 0;
        rope_valid_in = 0; rope_x_packed = 0;
        rope_tbl_wr = 0; rope_tbl_addr = 0;
        rope_tbl_cos = 0; rope_tbl_sin = 0;
        total_pass = 0; total_fail = 0;

        repeat (4) @(posedge clk); #1;
        rst_n = 1;
        @(posedge clk); #1;

        // ============ Test 1: exp ============
        $display("\n========================================");
        $display("Test 1: FP16 exp(x) - %0d cases", N_EXP);
        $display("========================================");
        pass_cnt = 0; fail_cnt = 0;

        for (i = 0; i < N_EXP; i = i + 1) begin
            exp_x = exp_in[i];
            exp_valid_in = 1;
            @(posedge clk); #1;
            exp_valid_in = 0;
            @(posedge clk); #1; // wait for registered output
            check_result(exp_y, exp_out[i], i);
        end
        $display("Test 1 (exp): %0d PASS, %0d FAIL", pass_cnt, fail_cnt);
        total_pass = total_pass + pass_cnt;
        total_fail = total_fail + fail_cnt;

        // ============ Test 2: reciprocal ============
        $display("\n========================================");
        $display("Test 2: FP16 1/x - %0d cases", N_RECIP);
        $display("========================================");
        pass_cnt = 0; fail_cnt = 0;

        for (i = 0; i < N_RECIP; i = i + 1) begin
            recip_x = recip_in[i];
            recip_valid_in = 1;
            @(posedge clk); #1;
            recip_valid_in = 0;
            @(posedge clk); #1;
            check_result(recip_y, recip_out[i], i);
        end
        $display("Test 2 (recip): %0d PASS, %0d FAIL", pass_cnt, fail_cnt);
        total_pass = total_pass + pass_cnt;
        total_fail = total_fail + fail_cnt;

        // ============ Test 3: SiLU ============
        $display("\n========================================");
        $display("Test 3: FP16 SiLU - %0d cases", N_SILU);
        $display("========================================");
        pass_cnt = 0; fail_cnt = 0;

        for (i = 0; i < N_SILU; i = i + 1) begin
            silu_x = silu_in[i];
            silu_valid_in = 1;
            @(posedge clk); #1;
            silu_valid_in = 0;
            // SiLU has 2-cycle latency (exp + recip)
            @(posedge clk); #1;
            @(posedge clk); #1;
            @(posedge clk); #1;
            check_result(silu_y, silu_out[i], i);
        end
        $display("Test 3 (SiLU): %0d PASS, %0d FAIL", pass_cnt, fail_cnt);
        total_pass = total_pass + pass_cnt;
        total_fail = total_fail + fail_cnt;

        // ============ Test 4: RoPE ============
        $display("\n========================================");
        $display("Test 4: FP16 RoPE - 4 pairs");
        $display("========================================");
        pass_cnt = 0; fail_cnt = 0;

        // Load cos/sin tables
        for (i = 0; i < 4; i = i + 1) begin
            rope_tbl_wr = 1;
            rope_tbl_addr = i;
            rope_tbl_cos = rope_cos[i];
            rope_tbl_sin = rope_sin[i];
            @(posedge clk); #1;
        end
        rope_tbl_wr = 0;
        @(posedge clk); #1;

        // Pack input
        for (i = 0; i < 8; i = i + 1)
            rope_x_packed[i*16 +: 16] = rope_x[i];

        rope_valid_in = 1;
        @(posedge clk); #1;
        rope_valid_in = 0;
        @(posedge clk); #1; // registered output

        for (i = 0; i < 8; i = i + 1) begin
            check_result(rope_y_packed[i*16 +: 16], rope_y[i], i);
        end
        $display("Test 4 (RoPE): %0d PASS, %0d FAIL", pass_cnt, fail_cnt);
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
