// Self-checking TB for attention (one head). Loads q,K,V,exp LUT, golden out.
`timescale 1ns/1ps
`include "attn_params.vh"
module attention_tb;
    localparam HD = `ATTN_HD, L = `ATTN_L;

    reg clk = 0, rst_n = 0, start = 0;
    always #5 clk = ~clk;

    reg [15:0] qmem  [0:HD-1];
    reg [15:0] kmem  [0:L*HD-1];
    reg [15:0] vmem  [0:L*HD-1];
    reg [15:0] elut  [0:65535];
    reg [15:0] oref  [0:HD-1];
    reg [15:0] omem  [0:HD-1];

    wire [31:0] q_addr, k_addr, v_addr, elut_addr, o_addr;
    wire [15:0] q_data, k_data, v_data, elut_data, o_data;
    wire        o_we, busy, done;

    assign q_data    = qmem[q_addr];
    assign k_data    = kmem[k_addr];
    assign v_data    = vmem[v_addr];
    assign elut_data = elut[elut_addr[15:0]];

    attention #(.AW(32), .SEQ_MAX(512), .HD_MAX(128)) dut (
        .clk(clk), .rst_n(rst_n), .start(start),
        .L(L[15:0]), .HD(HD[15:0]), .inv_sqrt_hd(`ATTN_INVSQRT),
        .q_addr(q_addr), .q_data(q_data),
        .k_addr(k_addr), .k_data(k_data),
        .v_addr(v_addr), .v_data(v_data),
        .elut_addr(elut_addr), .elut_data(elut_data),
        .o_we(o_we), .o_addr(o_addr), .o_data(o_data),
        .busy(busy), .done(done)
    );

    always @(posedge clk) if (o_we) omem[o_addr] <= o_data;

    integer i, errors;
    initial begin
        $readmemh("../test_vectors/attn_q.hex", qmem);
        $readmemh("../test_vectors/attn_k.hex", kmem);
        $readmemh("../test_vectors/attn_v.hex", vmem);
        $readmemh("../test_vectors/exp_lut.hex", elut);
        $readmemh("../test_vectors/attn_o.hex", oref);
        @(negedge clk); rst_n = 1;
        @(negedge clk); start = 1;
        @(negedge clk); start = 0;
        wait (done);
        @(posedge clk);
        errors = 0;
        for (i = 0; i < HD; i = i + 1)
            if (omem[i] !== oref[i]) begin
                errors = errors + 1;
                if (errors <= 20) $display("MISMATCH o[%0d] got=%h exp=%h", i, omem[i], oref[i]);
            end
        $display("attention: HD=%0d L=%0d, %0d errors", HD, L, errors);
        if (errors == 0) $display("RESULT: PASS"); else $display("RESULT: FAIL");
        $finish;
    end
    initial begin #50000000 $display("TIMEOUT"); $finish; end
endmodule
