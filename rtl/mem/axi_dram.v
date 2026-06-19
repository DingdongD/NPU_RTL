// axi_dram : behavioral AXI4 DRAM slave (simplified AXI4-MM: AR/R read bursts,
// AW/W/B write bursts, single outstanding, fixed beat width, configurable read
// latency). Beat-addressed internal memory (TB-loadable). On FPGA this is
// replaced by the DDR/HBM controller (MIG), which presents the same AXI.
`timescale 1ns/1ps
module axi_dram #(
    parameter AW = 32,
    parameter DW = 64,
    parameter DEPTH = 4096,
    parameter LAT = 4
) (
    input  wire            clk,
    input  wire            rst_n,
    // read address channel
    input  wire            arvalid,
    output reg             arready,
    input  wire [AW-1:0]   araddr,        // beat address
    input  wire [7:0]      arlen,         // beats - 1
    // read data channel
    output reg             rvalid,
    input  wire            rready,
    output reg  [DW-1:0]   rdata,
    output reg             rlast,
    // write address channel
    input  wire            awvalid,
    output reg             awready,
    input  wire [AW-1:0]   awaddr,
    input  wire [7:0]      awlen,
    // write data channel
    input  wire            wvalid,
    output reg             wready,
    input  wire [DW-1:0]   wdata,
    input  wire            wlast,
    // write response channel
    output reg             bvalid,
    input  wire            bready
);
    reg [DW-1:0] mem [0:DEPTH-1];

    // ---------- read ----------
    localparam R_IDLE=2'd0, R_WAIT=2'd1, R_DATA=2'd2;
    reg [1:0]  rstate;
    reg [AW-1:0] raddr;
    reg [8:0]  rcnt;          // beats remaining (incl current)
    reg [7:0]  rlatc;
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
                    rdata<=mem[raddr]; rvalid<=1; rlast<=(rcnt==9'd1); rstate<=R_DATA;
                end else rlatc<=rlatc-8'd1;
                R_DATA: if (rvalid && rready) begin
                    if (rcnt==9'd1) begin rvalid<=0; rlast<=0; rstate<=R_IDLE; end
                    else begin
                        raddr<=raddr+1; rcnt<=rcnt-9'd1;
                        rdata<=mem[raddr+1]; rlast<=(rcnt==9'd2);
                    end
                end
            endcase
        end
    end

    // ---------- write ----------
    localparam W_IDLE=2'd0, W_DATA=2'd1, W_RESP=2'd2;
    reg [1:0]  wstate;
    reg [AW-1:0] waddr;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wstate<=W_IDLE; awready<=0; wready<=0; bvalid<=0; waddr<=0;
        end else begin
            awready <= (wstate==W_IDLE);
            case (wstate)
                W_IDLE: if (awvalid && awready) begin
                    waddr<=awaddr; awready<=0; wready<=1; wstate<=W_DATA;
                end
                W_DATA: if (wvalid && wready) begin
                    mem[waddr]<=wdata; waddr<=waddr+1;
                    if (wlast) begin wready<=0; bvalid<=1; wstate<=W_RESP; end
                end
                W_RESP: if (bvalid && bready) begin bvalid<=0; wstate<=W_IDLE; end
            endcase
        end
    end
endmodule
