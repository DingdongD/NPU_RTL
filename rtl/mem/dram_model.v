// dram_model : behavioral external memory (sim only; replace with DDR/HBM MIG
// IP on FPGA). Byte-addressed, returns BEAT_BYTES bytes per read after LAT
// cycles of latency. Pipelined (one request/cycle). The weight image is loaded
// into `mem` by the testbench.
`timescale 1ns/1ps
module dram_model #(
    parameter AW = 32,
    parameter BEAT_BYTES = 8,
    parameter LAT = 4,
    parameter MEM_BYTES = 8192
) (
    input  wire                     clk,
    input  wire                     req,
    input  wire [AW-1:0]            addr,        // BEAT_BYTES-aligned byte addr
    output wire                     ack,
    output wire [BEAT_BYTES*8-1:0]  data
);
    reg [7:0] mem [0:MEM_BYTES-1];

    reg [LAT:0]   vpipe;
    reg [AW-1:0]  apipe [0:LAT];
    integer i;
    always @(posedge clk) begin
        vpipe[0] <= req;
        apipe[0] <= addr;
        for (i = 1; i <= LAT; i = i + 1) begin
            vpipe[i] <= vpipe[i-1];
            apipe[i] <= apipe[i-1];
        end
    end
    assign ack = vpipe[LAT];

    wire [AW-1:0] ra = apipe[LAT];
    genvar g;
    generate
        for (g = 0; g < BEAT_BYTES; g = g + 1) begin : rd
            assign data[g*8 +: 8] = mem[ra + g];
        end
    endgenerate
endmodule
