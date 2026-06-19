// Round-trip TB: axi_writer writes 600 beats (3 bursts) into axi_dram, then
// axi_reader reads them back and must match (verifies the AXI4 write protocol +
// burst split + the slave's AW/W/B path).
`timescale 1ns/1ps
module axi_writer_tb;
    localparam AW=32, DW=64, DEPTH=1024, NB=600, BASE=7;

    reg clk=0, rst_n=0, wstart=0, rstart=0;
    always #5 clk=~clk;

    // write side
    wire awvalid, awready, wvalid, wready, wlast, bvalid, bready, wbusy, wdone;
    wire [AW-1:0] awaddr; wire [7:0] awlen; wire [DW-1:0] wdata;
    wire [31:0] widx; reg [DW-1:0] wb [0:NB-1];
    // read side
    wire arvalid, arready, rvalid, rready, rlast, rbusy, rdone, bufwe;
    wire [AW-1:0] araddr; wire [7:0] arlen; wire [DW-1:0] rdata, bufdata; wire [31:0] bufidx;
    reg [DW-1:0] capt [0:NB-1];

    axi_dram #(.AW(AW), .DW(DW), .DEPTH(DEPTH), .LAT(3)) u_dram (
        .clk(clk), .rst_n(rst_n),
        .arvalid(arvalid), .arready(arready), .araddr(araddr), .arlen(arlen),
        .rvalid(rvalid), .rready(rready), .rdata(rdata), .rlast(rlast),
        .awvalid(awvalid), .awready(awready), .awaddr(awaddr), .awlen(awlen),
        .wvalid(wvalid), .wready(wready), .wdata(wdata), .wlast(wlast),
        .bvalid(bvalid), .bready(bready));

    axi_writer #(.AW(AW), .DW(DW)) u_wr (
        .clk(clk), .rst_n(rst_n), .start(wstart), .base(BASE[AW-1:0]), .nbeats(NB),
        .buf_idx(widx), .buf_data(wb[widx]),
        .awvalid(awvalid), .awready(awready), .awaddr(awaddr), .awlen(awlen),
        .wvalid(wvalid), .wready(wready), .wdata(wdata), .wlast(wlast),
        .bvalid(bvalid), .bready(bready), .busy(wbusy), .done(wdone));

    axi_reader #(.AW(AW), .DW(DW)) u_rd (
        .clk(clk), .rst_n(rst_n), .start(rstart), .base(BASE[AW-1:0]), .nbeats(NB),
        .arvalid(arvalid), .arready(arready), .araddr(araddr), .arlen(arlen),
        .rvalid(rvalid), .rready(rready), .rdata(rdata), .rlast(rlast),
        .buf_we(bufwe), .buf_idx(bufidx), .buf_data(bufdata), .busy(rbusy), .done(rdone));

    always @(posedge clk) if (bufwe) capt[bufidx] <= bufdata;

    integer i, errors;
    initial begin
        for (i=0; i<NB; i=i+1) wb[i] = 64'hC0DE_0000 + i;   // pattern
        @(negedge clk); rst_n=1;
        @(negedge clk); wstart=1;
        @(negedge clk); wstart=0;
        wait (wdone);
        @(negedge clk); rstart=1;
        @(negedge clk); rstart=0;
        wait (rdone);
        @(posedge clk);
        errors=0;
        for (i=0; i<NB; i=i+1)
            if (capt[i] !== wb[i]) begin
                errors=errors+1;
                if (errors<=10) $display("MISMATCH beat[%0d] got=%h exp=%h", i, capt[i], wb[i]);
            end
        $display("axi_writer: round-trip %0d beats (3 bursts), %0d errors", NB, errors);
        if (errors==0) $display("RESULT: PASS"); else $display("RESULT: FAIL");
        $finish;
    end
    initial begin #500000 $display("TIMEOUT"); $finish; end
endmodule
