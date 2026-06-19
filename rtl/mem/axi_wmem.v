// axi_wmem : read-only AXI4 slave fronting the INT8 weight DRAM. Beat-addressed,
// 1 beat = 8 INT8 (DW=64). On FPGA this is the DDR controller (MIG) holding the
// 488MB weight image; here the backend is the DPI buffer (Verilator) or an
// on-chip array (iverilog, tiny model only). Read latency LAT models DRAM.
//
// Beat A returns the 8 bytes at byte address A*8, little-endian (byte 0 in LSB),
// matching the byte-stream weight image. All matmul tile/column bases are
// 8-aligned (every K is a multiple of 8), so weight tiles map to whole beats.
`timescale 1ns/1ps
module axi_wmem #(
    parameter AW  = 32,
    parameter WSZ = 1<<20,      // iverilog backend size in bytes (tiny only)
    parameter LAT = 8
) (
    input  wire          clk,
    input  wire          rst_n,
    input  wire          arvalid,
    output reg           arready,
    input  wire [AW-1:0] araddr,    // beat address (1 beat = 8 INT8)
    input  wire [7:0]    arlen,      // beats - 1
    output reg           rvalid,
    input  wire          rready,
    output reg  [63:0]   rdata,
    output reg           rlast
);
`ifdef VERILATOR
    import "DPI-C" function byte unsigned get_wmem(input int unsigned addr);
`else
    reg [7:0] wmem [0:WSZ-1];       // INT8 weights (TB-loaded)
`endif
    // one 64-bit beat (8 INT8) at beat address `a`
    function [63:0] beat;
        input [AW-1:0] a;
        reg [AW-1:0] bb; integer i;
        begin
            bb = a << 3;            // byte base = a*8
            beat = 64'd0;
            for (i = 0; i < 8; i = i + 1)
`ifdef VERILATOR
                beat[i*8 +: 8] = get_wmem(bb + i[AW-1:0]);
`else
                beat[i*8 +: 8] = wmem[bb + i[AW-1:0]];
`endif
        end
    endfunction

    localparam R_IDLE=2'd0, R_WAIT=2'd1, R_DATA=2'd2;
    reg [1:0]    rstate;
    reg [AW-1:0] raddr;
    reg [8:0]    rcnt;              // beats remaining (incl current)
    reg [7:0]    rlatc;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rstate<=R_IDLE; arready<=0; rvalid<=0; rlast<=0; rdata<=0; raddr<=0; rcnt<=0; rlatc<=0;
        end else begin
            arready <= (rstate==R_IDLE);
            case (rstate)
                R_IDLE: if (arvalid && arready) begin
                    raddr<=araddr; rcnt<=arlen+9'd1; rlatc<=LAT[7:0];
                    arready<=0; rstate<=R_WAIT;
                end
                R_WAIT: if (rlatc==0) begin
                    rdata<=beat(raddr); rvalid<=1; rlast<=(rcnt==9'd1); rstate<=R_DATA;
                end else rlatc<=rlatc-8'd1;
                R_DATA: if (rvalid && rready) begin
                    if (rcnt==9'd1) begin rvalid<=0; rlast<=0; rstate<=R_IDLE; end
                    else begin
                        raddr<=raddr+1; rcnt<=rcnt-9'd1;
                        rdata<=beat(raddr+1); rlast<=(rcnt==9'd2);
                    end
                end
            endcase
        end
    end
endmodule
