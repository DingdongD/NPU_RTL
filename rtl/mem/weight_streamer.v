// weight_streamer : DMA that streams INT8 weights from external DRAM into an
// on-chip buffer. Reads `nbeats` beats (BEAT_BYTES INT8 each) from DRAM starting
// at `base`, unpacks each beat into byte-wide writes. This is what feeds the
// matmul_engine's weight buffer; for prefill (M>1) a row is reused M times from
// the buffer, so each weight is read from DRAM once (the bandwidth win).
// A real deployment double-buffers to overlap fetch with compute.
`timescale 1ns/1ps
module weight_streamer #(
    parameter AW = 32,
    parameter BEAT_BYTES = 8
) (
    input  wire                    clk,
    input  wire                    rst_n,
    input  wire                    start,
    input  wire [AW-1:0]           base,        // DRAM byte base
    input  wire [31:0]             nbeats,      // number of beats to fetch
    // DRAM read interface
    output reg                     dram_req,
    output reg  [AW-1:0]           dram_addr,
    input  wire                    dram_ack,
    input  wire [BEAT_BYTES*8-1:0] dram_data,
    // on-chip buffer write (one INT8/cycle)
    output reg                     buf_we,
    output reg  [AW-1:0]           buf_addr,
    output reg  [7:0]              buf_data,
    output reg                     busy,
    output reg                     done
);
    localparam S_IDLE=3'd0, S_REQ=3'd1, S_WAIT=3'd2, S_UNPACK=3'd3, S_FIN=3'd4;
    reg [2:0]  state;
    reg [31:0] beat, nbeats_r;
    reg [AW-1:0] base_r;
    reg [BEAT_BYTES*8-1:0] beatdata;
    reg [$clog2(BEAT_BYTES):0] bi;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state<=S_IDLE; busy<=0; done<=0; dram_req<=0; buf_we<=0;
            beat<=0; bi<=0; dram_addr<=0; buf_addr<=0; buf_data<=0; beatdata<=0;
            nbeats_r<=0; base_r<=0;
        end else begin
            done<=0; buf_we<=0; dram_req<=0;
            case (state)
                S_IDLE: if (start) begin
                    base_r<=base; nbeats_r<=nbeats; beat<=0; busy<=1; state<=S_REQ;
                end
                S_REQ: begin
                    dram_req<=1;
                    dram_addr<=base_r + beat*BEAT_BYTES;
                    state<=S_WAIT;
                end
                S_WAIT: if (dram_ack) begin
                    beatdata<=dram_data; bi<=0; state<=S_UNPACK;
                end
                S_UNPACK: begin
                    buf_we<=1;
                    buf_addr<=beat*BEAT_BYTES + bi;
                    buf_data<=beatdata[bi*8 +: 8];
                    if (bi == BEAT_BYTES-1) begin
                        if (beat == nbeats_r-1) state<=S_FIN;   // last write lands this cycle
                        else begin beat<=beat+1; state<=S_REQ; end
                    end else bi<=bi+1;
                end
                S_FIN: begin busy<=0; done<=1; state<=S_IDLE; end
                default: state<=S_IDLE;
            endcase
        end
    end
endmodule
