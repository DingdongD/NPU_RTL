// Self-checking TB for rope_stream.
`timescale 1ns/1ps
`include "rope_params.vh"
module rope_stream_tb;
    localparam HD = `ROPE_HD;
    localparam HALF = HD/2;

    reg clk = 0, rst_n = 0, start = 0;
    always #5 clk = ~clk;

    reg [15:0] qmem  [0:HD-1];
    reg [15:0] cmem  [0:HALF-1];
    reg [15:0] smem  [0:HALF-1];
    reg [15:0] yref  [0:HD-1];
    reg [15:0] ymem  [0:HD-1];

    wire [31:0] qa_addr, qb_addr, cs_addr, y_addr;
    wire [15:0] qa_data, qb_data, cos_data, sin_data, y_data;
    wire        y_we, busy, done;

    assign qa_data  = qmem[qa_addr];
    assign qb_data  = qmem[qb_addr];
    assign cos_data = cmem[cs_addr];
    assign sin_data = smem[cs_addr];

    rope_stream #(.AW(32)) dut (
        .clk(clk), .rst_n(rst_n), .start(start), .HD(HD[15:0]),
        .qa_addr(qa_addr), .qa_data(qa_data),
        .qb_addr(qb_addr), .qb_data(qb_data),
        .cs_addr(cs_addr), .cos_data(cos_data), .sin_data(sin_data),
        .y_we(y_we), .y_addr(y_addr), .y_data(y_data),
        .busy(busy), .done(done)
    );

    always @(posedge clk) if (y_we) ymem[y_addr] <= y_data;

    integer i, errors, writes;
    initial begin
        $readmemh("../test_vectors/rope_q.hex", qmem);
        $readmemh("../test_vectors/rope_cos.hex", cmem);
        $readmemh("../test_vectors/rope_sin.hex", smem);
        $readmemh("../test_vectors/rope_y.hex", yref);
        writes = 0;
        @(negedge clk); rst_n = 1;
        @(negedge clk); start = 1;
        @(negedge clk); start = 0;
        wait (done);
        @(posedge clk);
        errors = 0;
        for (i = 0; i < HD; i = i + 1)
            if (ymem[i] !== yref[i]) begin
                errors = errors + 1;
                if (errors <= 20) $display("MISMATCH y[%0d] got=%h exp=%h", i, ymem[i], yref[i]);
            end
        if (writes != HD) begin
            errors = errors + 1;
            $display("WRITE_COUNT_MISMATCH got=%0d exp=%0d", writes, HD);
        end
        $display("rope_stream: HD=%0d, %0d errors", HD, errors);
        if (errors == 0) $display("RESULT: PASS"); else $display("RESULT: FAIL");
        $finish;
    end

    always @(posedge clk) if (y_we) writes <= writes + 1;
    initial begin #2000000 $display("TIMEOUT"); $finish; end
endmodule
