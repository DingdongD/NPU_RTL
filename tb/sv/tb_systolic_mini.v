`timescale 1ns/1ps

// Minimal 2x2 systolic test with full trace
module tb_systolic_mini;

    parameter FP16_W = 16;

    reg clk, rst_n;
    initial clk = 0;
    always #5 clk = ~clk;

    reg [2*FP16_W-1:0] act_data;
    reg [2*FP16_W-1:0] b_col_data;
    reg en, acc_clear;
    wire [4*FP16_W-1:0] result_data;

    fp16_systolic_array #(
        .FP16_W(FP16_W), .ARRAY_I(2), .ARRAY_J(2)
    ) u_arr (
        .clk(clk), .rst_n(rst_n),
        .act_data(act_data), .b_col_data(b_col_data),
        .en(en), .acc_clear(acc_clear),
        .result_data(result_data)
    );

    // Probes into PE[0][1]
    wire [15:0] pe01_product  = u_arr.row[0].col[1].u_pe.product;
    wire [15:0] pe01_accnext  = u_arr.row[0].col[1].u_pe.acc_next;
    wire [15:0] pe01_result   = u_arr.row[0].col[1].u_pe.result;
    wire        pe01_en       = u_arr.row[0].col[1].u_pe.en;
    wire [15:0] pe01_act      = u_arr.row[0].col[1].u_pe.act_in;
    wire [15:0] pe01_bin      = u_arr.row[0].col[1].u_pe.b_in;

    // Compute: C[0][1] = A[0][0]*B[0][1] + A[0][1]*B[1][1]
    //        = 1.0*(-1.0) + 2.0*0.5 = -1.0 + 1.0 = 0.0
    initial begin
        rst_n = 0; en = 0; acc_clear = 0;
        act_data = 0; b_col_data = 0;
        #20; rst_n = 1;

        @(posedge clk);
        acc_clear = 1;
        @(posedge clk);
        acc_clear = 0;
        @(posedge clk);

        $display("After clear: PE[0][1] result=0x%04h", pe01_result);

        // k=0: A = [1.0, 3.0], B = [2.0, -1.0]
        // PE[0][0]: 1.0*2.0=2.0, PE[0][1]: 1.0*(-1.0)=-1.0
        act_data[15:0]  = 16'h3C00;  // row 0: 1.0
        act_data[31:16] = 16'h4200;  // row 1: 3.0
        b_col_data[15:0]  = 16'h4000;  // col 0: 2.0
        b_col_data[31:16] = 16'hBC00;  // col 1: -1.0

        $display("k=0 data set: act[0]=0x%04h b[1]=0x%04h", act_data[15:0], b_col_data[31:16]);

        en = 1;
        @(posedge clk); #1;
        $display("k=0 posedge+#1: pe01 act=0x%04h b=0x%04h prod=0x%04h accnext=0x%04h result=0x%04h en=%b",
                 pe01_act, pe01_bin, pe01_product, pe01_accnext, pe01_result, pe01_en);

        // k=1: A = [2.0, 0.5], B = [0.5, 0.5]
        // PE[0][1]: 2.0*0.5=1.0, acc = -1.0+1.0=0.0
        act_data[15:0]  = 16'h4000;  // row 0: 2.0
        act_data[31:16] = 16'h3800;  // row 1: 0.5
        b_col_data[15:0]  = 16'h3800;  // col 0: 0.5
        b_col_data[31:16] = 16'h3800;  // col 1: 0.5

        @(posedge clk); #1;
        $display("k=1 posedge+#1: pe01 act=0x%04h b=0x%04h prod=0x%04h accnext=0x%04h result=0x%04h en=%b",
                 pe01_act, pe01_bin, pe01_product, pe01_accnext, pe01_result, pe01_en);

        en = 0;
        @(posedge clk); #1;
        $display("Final: PE[0][1] result=0x%04h (expect 0x0000 = 0.0)", pe01_result);

        // Also check PE[0][0]: 1.0*2.0 + 2.0*0.5 = 2.0+1.0 = 3.0
        $display("Final: PE[0][0] result=0x%04h (expect 0x4200 = 3.0)",
                 result_data[15:0]);
        // PE[1][0]: 3.0*2.0 + 0.5*0.5 = 6.0+0.25 = 6.25
        $display("Final: PE[1][0] result=0x%04h (expect 0x4640 = 6.25)",
                 result_data[2*FP16_W +: FP16_W]);

        $finish;
    end

endmodule
