// Self-checking TB: axi_reader reads 600 beats (3 AXI bursts) from axi_dram and
// must reconstruct them exactly (verifies the AXI4 read protocol + burst split).
`timescale 1ns/1ps
module axi_reader_tb;
    localparam AW=32, DW=64, DEPTH=1024, NB=600, BASE=10;

    reg clk=0, rst_n=0, start=0;
    always #5 clk=~clk;

    wire arvalid, arready, rvalid, rready, rlast, busy, done, bufwe;
    wire [AW-1:0] araddr; wire [7:0] arlen;
    wire [DW-1:0] rdata, bufdata;
    wire [31:0] bufidx;
    reg [DW-1:0] capt [0:NB-1];

    axi_dram #(.AW(AW), .DW(DW), .DEPTH(DEPTH), .LAT(4)) u_dram (
        .clk(clk), .rst_n(rst_n),
        .arvalid(arvalid), .arready(arready), .araddr(araddr), .arlen(arlen),
        .rvalid(rvalid), .rready(rready), .rdata(rdata), .rlast(rlast),
        .awvalid(1'b0), .awready(), .awaddr({AW{1'b0}}), .awlen(8'd0),
        .wvalid(1'b0), .wready(), .wdata({DW{1'b0}}), .wlast(1'b0),
        .bvalid(), .bready(1'b1));

    axi_reader #(.AW(AW), .DW(DW)) u_rd (
        .clk(clk), .rst_n(rst_n), .start(start), .base(BASE[AW-1:0]), .nbeats(NB),
        .arvalid(arvalid), .arready(arready), .araddr(araddr), .arlen(arlen),
        .rvalid(rvalid), .rready(rready), .rdata(rdata), .rlast(rlast),
        .buf_we(bufwe), .buf_idx(bufidx), .buf_data(bufdata), .busy(busy), .done(done));

    always @(posedge clk) if (bufwe) capt[bufidx] <= bufdata;

    integer i, errors;
    initial begin
        for (i=0; i<DEPTH; i=i+1) u_dram.mem[i] = i;       // pattern: mem[i]=i
        @(negedge clk); rst_n=1;
        @(negedge clk); start=1;
        @(negedge clk); start=0;
        wait (done);
        @(posedge clk);
        errors=0;
        for (i=0; i<NB; i=i+1)
            if (capt[i] !== (BASE+i)) begin
                errors=errors+1;
                if (errors<=10) $display("MISMATCH beat[%0d] got=%0d exp=%0d", i, capt[i], BASE+i);
            end
        $display("axi_reader: %0d beats (3 bursts), %0d errors", NB, errors);
        if (errors==0) $display("RESULT: PASS"); else $display("RESULT: FAIL");
        $finish;
    end
    initial begin #500000 $display("TIMEOUT"); $finish; end
endmodule
