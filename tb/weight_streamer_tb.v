// Self-checking TB: stream a 896-byte weight row from the DRAM model through
// weight_streamer into an on-chip buffer and verify byte-exact reconstruction.
`timescale 1ns/1ps
module weight_streamer_tb;
    localparam AW=32, BEAT=8, K=896, BASE=64, NBEATS=K/BEAT;

    reg clk = 0, rst_n = 0, start = 0;
    always #5 clk = ~clk;

    wire dreq, dack, bwe, busy, done;
    wire [AW-1:0] daddr, baddr;
    wire [BEAT*8-1:0] ddata;
    wire [7:0] bdata;
    reg  [7:0] bufm [0:K-1];

    dram_model #(.AW(AW), .BEAT_BYTES(BEAT), .LAT(4), .MEM_BYTES(2048)) u_dram (
        .clk(clk), .req(dreq), .addr(daddr), .ack(dack), .data(ddata));
    weight_streamer #(.AW(AW), .BEAT_BYTES(BEAT)) u_ws (
        .clk(clk), .rst_n(rst_n), .start(start), .base(BASE[AW-1:0]), .nbeats(NBEATS),
        .dram_req(dreq), .dram_addr(daddr), .dram_ack(dack), .dram_data(ddata),
        .buf_we(bwe), .buf_addr(baddr), .buf_data(bdata), .busy(busy), .done(done));

    always @(posedge clk) if (bwe) bufm[baddr] <= bdata;

    integer i, errors;
    initial begin
        for (i = 0; i < 2048; i = i + 1) u_dram.mem[i] = i[7:0];   // known pattern
        @(negedge clk); rst_n = 1;
        @(negedge clk); start = 1;
        @(negedge clk); start = 0;
        wait (done);
        @(posedge clk);
        errors = 0;
        for (i = 0; i < K; i = i + 1)
            if (bufm[i] !== ((BASE + i) & 8'hFF)) begin
                errors = errors + 1;
                if (errors <= 10) $display("MISMATCH buf[%0d]=%h exp=%h", i, bufm[i], (BASE+i)&8'hFF);
            end
        $display("weight_streamer: streamed %0d bytes from DRAM base %0d, %0d errors", K, BASE, errors);
        if (errors == 0) $display("RESULT: PASS"); else $display("RESULT: FAIL");
        $finish;
    end
    initial begin #1000000 $display("TIMEOUT"); $finish; end
endmodule
