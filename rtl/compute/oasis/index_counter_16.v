`timescale 1ns/1ps

// 16-input sparse index event generator.
//
// Accepts one packed vector of concat indices, then emits one sparse
// (bin_idx, count=1) event per input lane. This avoids the expensive 256-bin
// packed local-count vector and lets the histogram update only touched bins.
module index_counter_16 #(
    parameter CP_IDX_W    = 8,
    parameter CP_ENTRIES  = 256,
    parameter INPUTS      = 16,
    parameter LOCAL_CNT_W = 5
)(
    input  wire                         clk,
    input  wire                         rst_n,
    input  wire                         in_valid,
    output wire                         in_ready,
    input  wire [INPUTS*CP_IDX_W-1:0]   idx_packed_i,

    output reg                          event_valid,
    input  wire                         event_ready,
    output wire [CP_IDX_W-1:0]          event_bin_o,
    output wire [LOCAL_CNT_W-1:0]       event_count_o,

    output reg                          out_valid
);

    localparam S_IDLE = 2'd0;
    localparam S_EMIT = 2'd1;
    localparam S_DONE = 2'd2;

    reg [1:0] state;
    reg [INPUTS*CP_IDX_W-1:0] idx_q;
    reg [$clog2(INPUTS+1)-1:0] lane;

    assign in_ready = (state == S_IDLE);
    assign event_bin_o = idx_q[lane*CP_IDX_W +: CP_IDX_W];
    assign event_count_o = {{(LOCAL_CNT_W-1){1'b0}}, 1'b1};

    wire event_fire = event_valid & event_ready;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE;
            idx_q <= {(INPUTS*CP_IDX_W){1'b0}};
            lane <= {($clog2(INPUTS+1)){1'b0}};
            event_valid <= 1'b0;
            out_valid <= 1'b0;
        end else begin
            out_valid <= 1'b0;
            case (state)
                S_IDLE: begin
                    event_valid <= 1'b0;
                    if (in_valid) begin
                        idx_q <= idx_packed_i;
                        lane <= {($clog2(INPUTS+1)){1'b0}};
                        event_valid <= 1'b1;
                        state <= S_EMIT;
                    end
                end

                S_EMIT: begin
                    if (event_fire) begin
                        if (lane == INPUTS-1) begin
                            event_valid <= 1'b0;
                            state <= S_DONE;
                        end else begin
                            lane <= lane + 1'b1;
                        end
                    end
                end

                S_DONE: begin
                    out_valid <= 1'b1;
                    state <= S_IDLE;
                end

                default: begin
                    event_valid <= 1'b0;
                    state <= S_IDLE;
                end
            endcase
        end
    end
endmodule
