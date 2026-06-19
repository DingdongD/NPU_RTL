`timescale 1ns/1ps
`include "npu_isa.vh"

module llm_core_manager_tb;
    reg clk;
    reg rst_n;
    reg [255:0] cmd;
    reg cmd_valid;
    wire cmd_ready;
    wire busy;
    wire done;
    wire error;
    wire [7:0] active_op;
    wire [1:0] active_engine;

    wire mat_start;
    reg mat_busy;
    reg mat_done;
    wire [15:0] mat_m;
    wire [31:0] mat_n;
    wire [15:0] mat_k;
    wire mat_has_bias;
    wire [31:0] mat_src0, mat_src1, mat_dst, mat_aux0, mat_aux1;

    wire vpu_start;
    reg vpu_busy;
    reg vpu_done;
    wire [7:0] vpu_op;
    wire [15:0] vpu_m;
    wire [31:0] vpu_n;
    wire [15:0] vpu_k;
    wire [31:0] vpu_src0, vpu_src1, vpu_dst, vpu_aux0, vpu_aux1;

    wire dma_start;
    reg dma_busy;
    reg dma_done;
    wire [7:0] dma_subop;
    wire [31:0] dma_src, dma_dst, dma_len;

    integer errors;

    llm_core_manager dut (
        .clk(clk), .rst_n(rst_n),
        .cmd(cmd), .cmd_valid(cmd_valid), .cmd_ready(cmd_ready),
        .busy(busy), .done(done), .error(error),
        .active_op(active_op), .active_engine(active_engine),
        .mat_start(mat_start), .mat_busy(mat_busy), .mat_done(mat_done),
        .mat_m(mat_m), .mat_n(mat_n), .mat_k(mat_k), .mat_has_bias(mat_has_bias),
        .mat_src0(mat_src0), .mat_src1(mat_src1), .mat_dst(mat_dst),
        .mat_aux0(mat_aux0), .mat_aux1(mat_aux1),
        .vpu_start(vpu_start), .vpu_busy(vpu_busy), .vpu_done(vpu_done),
        .vpu_op(vpu_op), .vpu_m(vpu_m), .vpu_n(vpu_n), .vpu_k(vpu_k),
        .vpu_src0(vpu_src0), .vpu_src1(vpu_src1), .vpu_dst(vpu_dst),
        .vpu_aux0(vpu_aux0), .vpu_aux1(vpu_aux1),
        .dma_start(dma_start), .dma_busy(dma_busy), .dma_done(dma_done),
        .dma_subop(dma_subop), .dma_src(dma_src), .dma_dst(dma_dst), .dma_len(dma_len)
    );

    initial begin
        clk = 1'b0;
        forever #5 clk = ~clk;
    end

    initial begin
        #200000;
        $display("FAIL: simulation timeout");
        $finish;
    end

    function [255:0] make_cmd;
        input [7:0] op;
        input [7:0] flags;
        input [15:0] m;
        input [31:0] n;
        input [31:0] src0;
        input [31:0] src1;
        input [31:0] dst;
        input [31:0] aux0;
        input [31:0] aux1;
        input [31:0] k;
        begin
            make_cmd = {op, flags, m, n, src0, src1, dst, aux0, aux1, k};
        end
    endfunction

    task fail;
        input [1023:0] msg;
        begin
            errors = errors + 1;
            $display("FAIL: %0s", msg);
        end
    endtask

    task issue_cmd;
        input [255:0] c;
        integer guard;
        begin : issue_body
            guard = 0;
            @(negedge clk);
            cmd = c;
            cmd_valid = 1'b1;
            #1;
            while (!cmd_ready) begin
                @(negedge clk);
                #1;
                guard = guard + 1;
                if (guard == 40) begin
                    fail("timeout waiting for cmd_ready");
                    cmd_valid = 1'b0;
                    cmd = 256'd0;
                    disable issue_body;
                end
            end
            @(negedge clk);
            cmd_valid = 1'b0;
            cmd = 256'd0;
        end
    endtask

    task wait_done_pulse;
        integer guard;
        begin
            guard = 0;
            while (!done && guard < 40) begin
                @(posedge clk);
                #1;
                guard = guard + 1;
            end
            if (!done) fail("timeout waiting for manager done");
            @(posedge clk);
        end
    endtask

    initial begin
        errors = 0;
        rst_n = 1'b0;
        cmd = 256'd0;
        cmd_valid = 1'b0;
        mat_busy = 1'b0;
        mat_done = 1'b0;
        vpu_busy = 1'b0;
        vpu_done = 1'b0;
        dma_busy = 1'b0;
        dma_done = 1'b0;

        repeat (4) @(posedge clk);
        rst_n = 1'b1;
        @(posedge clk);

        $display("TEST: matmul backpressure");
        @(negedge clk);
        mat_busy = 1'b1;
        cmd = make_cmd(`OP_MATMUL, 8'h01, 16'd3, 32'd17, 32'h10, 32'h20,
                       32'h30, 32'h40, 32'h50, 32'd64);
        cmd_valid = 1'b1;
        #1;
        if (cmd_ready) fail("matmul command accepted while mat engine busy");
        @(negedge clk);
        mat_busy = 1'b0;
        #1;
        while (!cmd_ready) begin
            @(negedge clk);
            #1;
        end
        @(negedge clk);
        cmd_valid = 1'b0;
        cmd = 256'd0;
        repeat (20) begin
            if (mat_start) begin end
            else begin
                @(posedge clk);
                #1;
            end
        end
        if (!mat_start) fail("timeout waiting for mat_start");
        if (!mat_start) fail("mat_start did not pulse");
        if (mat_m != 16'd3 || mat_n != 32'd17 || mat_k != 16'd64)
            fail("matmul dimensions were not latched");
        if (!mat_has_bias || mat_src0 != 32'h10 || mat_src1 != 32'h20 ||
            mat_dst != 32'h30 || mat_aux0 != 32'h40 || mat_aux1 != 32'h50)
            fail("matmul command fields were not latched");
        mat_done = 1'b1;
        @(posedge clk);
        #1;
        mat_done = 1'b0;
        wait_done_pulse();

        $display("TEST: softmax dispatch");
        issue_cmd(make_cmd(`OP_SOFTMAX, 8'h00, 16'd0, 32'd0, 32'h100,
                           32'd0, 32'h200, 32'h300, 32'd0, 32'd128));
        repeat (20) begin
            if (vpu_start) begin end
            else begin
                @(posedge clk);
                #1;
            end
        end
        if (!vpu_start) fail("timeout waiting for vpu_start");
        if (!vpu_start) fail("vpu_start did not pulse for softmax");
        if (vpu_op != `OP_SOFTMAX || vpu_k != 16'd128 ||
            vpu_src0 != 32'h100 || vpu_dst != 32'h200 || vpu_aux0 != 32'h300)
            fail("softmax VPU fields were not latched");
        vpu_done = 1'b1;
        @(posedge clk);
        #1;
        vpu_done = 1'b0;
        wait_done_pulse();

        $display("TEST: dma dispatch");
        issue_cmd(make_cmd(`OP_DMA, 8'h02, 16'd0, 32'd0, 32'h1110,
                           32'd0, 32'h2220, 32'd0, 32'd0, 32'd33));
        repeat (20) begin
            if (dma_start) begin end
            else begin
                @(posedge clk);
                #1;
            end
        end
        if (!dma_start) fail("timeout waiting for dma_start");
        if (!dma_start) fail("dma_start did not pulse");
        if (dma_subop != 8'h02 || dma_src != 32'h1110 ||
            dma_dst != 32'h2220 || dma_len != 32'd33)
            fail("DMA fields were not latched");
        dma_done = 1'b1;
        @(posedge clk);
        #1;
        dma_done = 1'b0;
        wait_done_pulse();

        $display("TEST: illegal opcode");
        issue_cmd(make_cmd(8'hfe, 8'h00, 16'd0, 32'd0, 32'd0,
                           32'd0, 32'd0, 32'd0, 32'd0, 32'd0));
        wait_done_pulse();
        if (!error) fail("illegal opcode did not raise error");
        if (mat_start || vpu_start || dma_start) fail("illegal opcode launched an engine");

        if (errors == 0) begin
            $display("llm_core_manager_tb PASS");
        end else begin
            $display("llm_core_manager_tb FAIL errors=%0d", errors);
        end
        $finish;
    end
endmodule
