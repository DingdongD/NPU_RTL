`timescale 1ns/1ps

// Trace test: 4x4 array, Test 1 only, with per-step PE[0][1] probes
module tb_systolic_trace;

    parameter FP16_W = 16;

    reg clk, rst_n;
    initial clk = 0;
    always #5 clk = ~clk;

    reg [4*FP16_W-1:0] act_data;
    reg [4*FP16_W-1:0] b_col_data;
    reg en, acc_clear;
    wire [16*FP16_W-1:0] result_data;

    fp16_systolic_array #(.FP16_W(16), .ARRAY_I(4), .ARRAY_J(4)) u_arr (
        .clk(clk), .rst_n(rst_n),
        .act_data(act_data), .b_col_data(b_col_data),
        .en(en), .acc_clear(acc_clear),
        .result_data(result_data)
    );

    // Probe PE[0][1]
    wire [15:0] pe01_result = u_arr.row[0].col[1].u_pe.result;
    wire [15:0] pe01_prod   = u_arr.row[0].col[1].u_pe.product;
    wire [15:0] pe01_anext  = u_arr.row[0].col[1].u_pe.acc_next;
    wire [15:0] pe01_act    = u_arr.row[0].col[1].u_pe.act_in;
    wire [15:0] pe01_bin    = u_arr.row[0].col[1].u_pe.b_in;

    // A[4x4] and B[4x4] from test 1
    reg [15:0] A [0:15];
    reg [15:0] B [0:15];
    initial begin
        $readmemh("tb/mem/gemm_t1_a.mem", A);
        $readmemh("tb/mem/gemm_t1_b.mem", B);
    end

    integer k, i, j;

    initial begin
        rst_n = 0; en = 0; acc_clear = 0;
        act_data = 0; b_col_data = 0;
        #20; rst_n = 1;

        @(posedge clk);
        acc_clear = 1;
        @(posedge clk);
        acc_clear = 0;
        @(posedge clk);

        $display("After clear: pe01_result=0x%04h", pe01_result);

        // K sweep: 4 steps
        for (k = 0; k < 4; k = k + 1) begin
            // Pack A column k (4 rows)
            for (i = 0; i < 4; i = i + 1)
                act_data[i*16 +: 16] = A[i*4 + k];
            // Pack B row k (4 cols)
            for (j = 0; j < 4; j = j + 1)
                b_col_data[j*16 +: 16] = B[k*4 + j];

            $display("k=%0d: act[0]=0x%04h (A[0][%0d]), b[1]=0x%04h (B[%0d][1])",
                     k, act_data[15:0], k, b_col_data[31:16], k);

            en = 1;
            @(posedge clk); #1;
            $display("  posedge+#1: pe01 act=0x%04h b=0x%04h prod=0x%04h result=0x%04h",
                     pe01_act, pe01_bin, pe01_prod, pe01_result);
        end
        en = 0;

        @(posedge clk); #1;
        $display("\nFinal PE[0][1] = 0x%04h (expect 0x3a00 = 0.75)", pe01_result);
        $display("Final PE[0][0] = 0x%04h (expect 0x3e00 = 1.5)",
                 result_data[0*16 +: 16]);
        $display("Final PE[0][2] = 0x%04h (expect 0x3800 = 0.5)",
                 result_data[2*16 +: 16]);

        $finish;
    end

endmodule
