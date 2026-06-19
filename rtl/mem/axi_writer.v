// axi_writer : AXI4 write-burst master. Writes `nbeats` beats starting at beat
// address `base` to an AXI slave, sourcing each beat from a buffer read port
// (drives buf_idx 0..nbeats-1, samples buf_data). Splits into <=256-beat AXI
// bursts. Used to evict the KV cache (K from RoPE, V copy) to DRAM.
`timescale 1ns/1ps
module axi_writer #(
    parameter AW = 32,
    parameter DW = 64
) (
    input  wire          clk,
    input  wire          rst_n,
    input  wire          start,
    input  wire [AW-1:0] base,           // beat address
    input  wire [31:0]   nbeats,
    // buffer read (source)
    output reg  [31:0]   buf_idx,
    input  wire [DW-1:0] buf_data,
    // AXI master write
    output reg           awvalid,
    input  wire          awready,
    output reg  [AW-1:0] awaddr,
    output reg  [7:0]    awlen,
    output reg           wvalid,
    input  wire          wready,
    output reg  [DW-1:0] wdata,
    output reg           wlast,
    input  wire          bvalid,
    output reg           bready,
    output reg           busy,
    output reg           done
);
    localparam IDLE=2'd0, AWQ=2'd1, WR=2'd2, BRESP=2'd3;
    reg [1:0]  st;
    reg [31:0] rem, addr;
    reg [8:0]  bcnt;                      // beats remaining in current burst

    // present buffer data for the current beat combinationally
    always @(*) wdata = buf_data;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st<=IDLE; awvalid<=0; wvalid<=0; wlast<=0; bready<=0; busy<=0; done<=0;
            awaddr<=0; awlen<=0; buf_idx<=0; rem<=0; addr<=0; bcnt<=0;
        end else begin
            done<=0;
            case (st)
                IDLE: if (start) begin
                    rem<=nbeats; addr<=base; buf_idx<=0; busy<=1; st<=AWQ;
                end
                AWQ: begin
                    awvalid<=1;
                    awaddr <= addr;
                    awlen  <= (rem >= 32'd256) ? 8'd255 : (rem[7:0] - 8'd1);
                    if (awvalid && awready) begin
                        awvalid<=0; wvalid<=1;
                        bcnt  <= (rem >= 32'd256) ? 9'd256 : rem[8:0];
                        wlast <= ((rem >= 32'd256) ? 9'd256 : rem[8:0]) == 9'd1;
                        st<=WR;
                    end
                end
                WR: if (wvalid && wready) begin
                    if (bcnt==9'd1) begin                 // last beat of burst
                        wvalid<=0; wlast<=0; bready<=1;
                        addr <= addr + (rem >= 32'd256 ? 32'd256 : rem);
                        rem  <= rem - (rem >= 32'd256 ? 32'd256 : rem);
                        st<=BRESP;
                    end else begin
                        buf_idx<=buf_idx+1; bcnt<=bcnt-9'd1;
                        wlast<=(bcnt==9'd2);
                    end
                end
                BRESP: if (bvalid && bready) begin
                    bready<=0;
                    if (rem==0) begin busy<=0; done<=1; st<=IDLE; end
                    else begin buf_idx<=buf_idx+1; st<=AWQ; end
                end
            endcase
        end
    end
endmodule
