// axi_reader : AXI4 read-burst master. Reads `nbeats` beats starting at beat
// address `base` from an AXI slave, emitting each beat to a buffer write port
// (buf_idx 0..nbeats-1). Splits into <=256-beat AXI bursts. This is the AXI
// upgrade of weight_streamer -- prefetches weights/KV/ucode from DRAM into an
// on-chip buffer so the compute FSMs see low-latency local reads.
`timescale 1ns/1ps
module axi_reader #(
    parameter AW = 32,
    parameter DW = 64
) (
    input  wire          clk,
    input  wire          rst_n,
    input  wire          start,
    input  wire [AW-1:0] base,           // beat address
    input  wire [31:0]   nbeats,
    // AXI master read
    output reg           arvalid,
    input  wire          arready,
    output reg  [AW-1:0] araddr,
    output reg  [7:0]    arlen,
    input  wire          rvalid,
    output reg           rready,
    input  wire [DW-1:0] rdata,
    input  wire          rlast,
    // buffer write
    output reg           buf_we,
    output reg  [31:0]   buf_idx,
    output reg  [DW-1:0] buf_data,
    output reg           busy,
    output reg           done
);
    localparam IDLE=2'd0, ARQ=2'd1, RD=2'd2, DN=2'd3;
    reg [1:0]  st;
    reg [31:0] rem, addr, widx;
    reg [8:0]  bcnt;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st<=IDLE; arvalid<=0; rready<=0; buf_we<=0; busy<=0; done<=0;
            araddr<=0; arlen<=0; buf_idx<=0; buf_data<=0; rem<=0; addr<=0; widx<=0; bcnt<=0;
        end else begin
            done<=0; buf_we<=0;
            case (st)
                IDLE: if (start) begin
                    rem<=nbeats; addr<=base; widx<=0; busy<=1; st<=ARQ;
                end
                ARQ: begin
                    arvalid<=1;
                    araddr <= addr;
                    arlen  <= (rem >= 32'd256) ? 8'd255 : (rem[7:0] - 8'd1);
                    if (arvalid && arready) begin
                        arvalid<=0; rready<=1;
                        bcnt <= (rem >= 32'd256) ? 9'd256 : rem[8:0];
                        st<=RD;
                    end
                end
                RD: if (rvalid && rready) begin
                    buf_we<=1; buf_idx<=widx; buf_data<=rdata; widx<=widx+1;
                    if (rlast) begin
                        rready<=0;
                        addr <= addr + bcnt;
                        rem  <= rem - bcnt;
                        st   <= (rem == bcnt) ? DN : ARQ;
                    end
                end
                DN: begin busy<=0; done<=1; st<=IDLE; end
            endcase
        end
    end
endmodule
