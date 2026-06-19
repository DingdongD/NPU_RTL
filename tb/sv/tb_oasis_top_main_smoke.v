`timescale 1ns/1ps

module tb_oasis_top_main_smoke;
    localparam PE_LINES = 16;
    localparam FP16_W = 16;
    localparam W_IDX_W = 4;

    reg clk;
    reg rst_n;
    initial clk = 1'b0;
    always #5 clk = ~clk;

    reg cmd_valid;
    wire cmd_ready;
    reg [15:0] cmd_K;
    reg [15:0] cmd_N;
    reg [15:0] cmd_outlier_k;
    wire done;
    wire [31:0] status;

    wire mem_rd_req;
    reg mem_rd_grant;
    wire [31:0] mem_rd_addr;
    wire [15:0] mem_rd_len;
    reg mem_rd_valid;
    reg [255:0] mem_rd_data;

    wire mem_wr_req;
    reg mem_wr_grant;
    wire [31:0] mem_wr_addr;
    wire [255:0] mem_wr_data;

    reg lut_cfg_valid;
    reg [1:0] lut_cfg_sel;
    reg [7:0] lut_cfg_addr;
    reg [15:0] lut_cfg_data;

    reg wbuf_cfg_valid;
    reg [$clog2(PE_LINES)-1:0] wbuf_cfg_line;
    reg [$clog2(512)-1:0] wbuf_cfg_addr;
    reg [16*W_IDX_W-1:0] wbuf_cfg_data;

    reg act_valid;
    wire act_ready;
    reg [15:0] act_data_i;
    reg [15:0] act_ch_i;

    oasis_top u_dut (
        .clk(clk),
        .rst_n(rst_n),
        .cmd_valid(cmd_valid),
        .cmd_ready(cmd_ready),
        .cmd_K(cmd_K),
        .cmd_N(cmd_N),
        .cmd_outlier_k(cmd_outlier_k),
        .done(done),
        .status(status),
        .mem_rd_req(mem_rd_req),
        .mem_rd_grant(mem_rd_grant),
        .mem_rd_addr(mem_rd_addr),
        .mem_rd_len(mem_rd_len),
        .mem_rd_valid(mem_rd_valid),
        .mem_rd_data(mem_rd_data),
        .mem_wr_req(mem_wr_req),
        .mem_wr_grant(mem_wr_grant),
        .mem_wr_addr(mem_wr_addr),
        .mem_wr_data(mem_wr_data),
        .lut_cfg_valid(lut_cfg_valid),
        .lut_cfg_sel(lut_cfg_sel),
        .lut_cfg_addr(lut_cfg_addr),
        .lut_cfg_data(lut_cfg_data),
        .wbuf_cfg_valid(wbuf_cfg_valid),
        .wbuf_cfg_line(wbuf_cfg_line),
        .wbuf_cfg_addr(wbuf_cfg_addr),
        .wbuf_cfg_data(wbuf_cfg_data),
        .act_valid(act_valid),
        .act_ready(act_ready),
        .act_data_i(act_data_i),
        .act_ch_i(act_ch_i)
    );

    integer i;
    integer timeout;
    reg [255:0] expected_word;

    task cfg_lut;
        input [1:0] sel;
        input [7:0] addr;
        input [15:0] data;
        begin
            @(negedge clk);
            lut_cfg_valid = 1'b1;
            lut_cfg_sel = sel;
            lut_cfg_addr = addr;
            lut_cfg_data = data;
            @(negedge clk);
            lut_cfg_valid = 1'b0;
        end
    endtask

    task issue_cmd_expect_done;
        input [15:0] k;
        input [15:0] n;
        input [15:0] outlier_k;
        input [31:0] exp_status;
        integer wait_count;
        begin
            wait (cmd_ready);
            @(negedge clk);
            cmd_K = k;
            cmd_N = n;
            cmd_outlier_k = outlier_k;
            cmd_valid = 1'b1;
            @(negedge clk);
            cmd_valid = 1'b0;
            wait_count = 0;
            while (!done && wait_count < 20) begin
                @(posedge clk);
                wait_count = wait_count + 1;
            end
            if (!done)
                $fatal(1, "expected immediate done for unsupported command");
            if (status !== exp_status)
                $fatal(1, "unexpected unsupported status=%h expected=%h", status, exp_status);
            @(posedge clk);
        end
    endtask

    initial begin
        expected_word = {16{16'h4c00}};

        rst_n = 1'b0;
        cmd_valid = 1'b0;
        cmd_K = 16'd0;
        cmd_N = 16'd0;
        cmd_outlier_k = 16'd0;
        mem_rd_grant = 1'b0;
        mem_rd_valid = 1'b0;
        mem_rd_data = 256'h0;
        mem_wr_grant = 1'b0;
        lut_cfg_valid = 1'b0;
        lut_cfg_sel = 2'd0;
        lut_cfg_addr = 8'd0;
        lut_cfg_data = 16'h0;
        wbuf_cfg_valid = 1'b0;
        wbuf_cfg_line = {($clog2(PE_LINES)){1'b0}};
        wbuf_cfg_addr = {($clog2(512)){1'b0}};
        wbuf_cfg_data = {(16*W_IDX_W){1'b0}};
        act_valid = 1'b0;
        act_data_i = 16'h0000;
        act_ch_i = 16'd0;

        repeat (5) @(posedge clk);
        rst_n = 1'b1;
        repeat (3) @(posedge clk);

        // CP_LUT[0] = 1.0; all other entries stay reset to 0.
        cfg_lut(2'd0, 8'd0, 16'h3c00);

        // Activation boundary/codebook defaults keep negative input at aidx=0.
        cfg_lut(2'd1, 8'd0, 16'h0000);
        cfg_lut(2'd3, 8'd0, 16'h0000);

        issue_cmd_expect_done(16'd1, 16'd16, 16'd1, 32'h8000_0002);
        issue_cmd_expect_done(16'd1, 16'd17, 16'd0, 32'h8000_0004);

        // Each PE line uses weight index 0 for all 16 local lanes at K=1.
        for (i = 0; i < PE_LINES; i = i + 1) begin
            @(negedge clk);
            wbuf_cfg_valid = 1'b1;
            wbuf_cfg_line = i[$clog2(PE_LINES)-1:0];
            wbuf_cfg_addr = 0;
            wbuf_cfg_data = {(16*W_IDX_W){1'b0}};
            @(negedge clk);
            wbuf_cfg_valid = 1'b0;
        end

        wait (cmd_ready);
        @(negedge clk);
        cmd_K = 16'd1;
        cmd_N = 16'd16;
        cmd_outlier_k = 16'd0;
        cmd_valid = 1'b1;
        @(negedge clk);
        cmd_valid = 1'b0;

        timeout = 0;
        while (!act_ready && timeout < 200) begin
            @(posedge clk);
            timeout = timeout + 1;
        end
        if (!act_ready)
            $fatal(1, "oasis_top did not assert act_ready");

        @(negedge clk);
        act_data_i = 16'hbc00; // -1.0, below zero boundary -> aidx 0
        act_ch_i = 16'd0;
        act_valid = 1'b1;
        @(negedge clk);
        act_valid = 1'b0;

        timeout = 0;
        while (!mem_wr_req && timeout < 2000) begin
            @(posedge clk);
            timeout = timeout + 1;
        end
        if (!mem_wr_req)
            $fatal(1, "oasis_top did not produce mem_wr_req");

        if (mem_wr_addr !== 32'h0)
            $fatal(1, "unexpected mem_wr_addr=%h", mem_wr_addr);
        if (mem_wr_data !== expected_word) begin
            $display("DBG aib_wr_ptr=%0d aib0=%0d hist0=%0d mac0=%h main_valid=%b",
                     u_dut.aib_wr_ptr,
                     u_dut.act_idx_buf[0],
                     u_dut.pe_gen[0].u_pe.u_hist.hist[0][0],
                     u_dut.pe_gen[0].u_pe.main_result_o,
                     u_dut.pe_main_result_valid);
            $fatal(1, "unexpected mem_wr_data=%h expected=%h", mem_wr_data, expected_word);
        end

        @(negedge clk);
        mem_wr_grant = 1'b1;
        @(negedge clk);
        mem_wr_grant = 1'b0;

        timeout = 0;
        while (!done && timeout < 50) begin
            @(posedge clk);
            timeout = timeout + 1;
        end
        if (!done)
            $fatal(1, "oasis_top did not assert done after write grant");
        if (status !== 32'h0000_0001)
            $fatal(1, "unexpected status=%h", status);

        $display("tb_oasis_top_main_smoke PASS");
        #20;
        $finish;
    end
endmodule
