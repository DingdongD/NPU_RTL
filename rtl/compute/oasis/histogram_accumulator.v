`timescale 1ns/1ps

// Sparse-event histogram accumulator.
//
// Updates one touched bin per accepted event. This removes the previous
// 256-bin packed local-count input and the associated wide mux fabric.
module histogram_accumulator #(
    parameter CP_ENTRIES   = 256,
    parameter LOCAL_CNT_W  = 5,
    parameter NUM_COUNTERS = 32,
    parameter HIST_W       = 16
)(
    input  wire                          clk,
    input  wire                          rst_n,

    input  wire                          hist_clear,
    input  wire                          event_valid,
    output wire                          event_ready,
    input  wire [$clog2(CP_ENTRIES)-1:0] event_bin_i,
    input  wire [LOCAL_CNT_W-1:0]        event_count_i,

    input  wire                          read_en,
    input  wire [$clog2(CP_ENTRIES)-1:0] read_base_addr,
    output reg  [32*HIST_W-1:0]          read_data_o,
    output reg                           read_valid_o,

    output wire                          hist_ready
);

    localparam READ_LANES = NUM_COUNTERS;
    localparam BANK_DEPTH = CP_ENTRIES / READ_LANES;
    localparam ADDR_W = $clog2(CP_ENTRIES);
    localparam BANK_W = (READ_LANES <= 1) ? 1 : $clog2(READ_LANES);
    localparam ROW_W = (BANK_DEPTH <= 1) ? 1 : $clog2(BANK_DEPTH);
    localparam S_CLEAR = 1'b0;
    localparam S_READY = 1'b1;

    reg state;
    reg [ADDR_W-1:0] clear_idx;
    reg [HIST_W-1:0] hist [0:READ_LANES-1][0:BANK_DEPTH-1];

    wire [BANK_W-1:0] clear_bank = (READ_LANES <= 1) ? {BANK_W{1'b0}} :
        clear_idx[BANK_W-1:0];
    wire [ROW_W-1:0] clear_row = (BANK_DEPTH <= 1) ? {ROW_W{1'b0}} :
        clear_idx[ADDR_W-1:BANK_W];
    wire [BANK_W-1:0] event_bank = (READ_LANES <= 1) ? {BANK_W{1'b0}} :
        event_bin_i[BANK_W-1:0];
    wire [ROW_W-1:0] event_row = (BANK_DEPTH <= 1) ? {ROW_W{1'b0}} :
        event_bin_i[ADDR_W-1:BANK_W];
    wire [ROW_W-1:0] read_row = (BANK_DEPTH <= 1) ? {ROW_W{1'b0}} :
        read_base_addr[ADDR_W-1:BANK_W];
    wire event_fire = event_valid & event_ready;

    assign hist_ready = (state == S_READY);
    assign event_ready = (state == S_READY);

    integer r;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_CLEAR;
            clear_idx <= {ADDR_W{1'b0}};
            read_data_o <= {(32*HIST_W){1'b0}};
            read_valid_o <= 1'b0;
        end else begin
            read_valid_o <= 1'b0;

            case (state)
                S_CLEAR: begin
                    hist[clear_bank][clear_row] <= {HIST_W{1'b0}};
                    if (clear_idx == CP_ENTRIES-1) begin
                        clear_idx <= {ADDR_W{1'b0}};
                        state <= S_READY;
                    end else begin
                        clear_idx <= clear_idx + 1'b1;
                    end
                end

                S_READY: begin
                    if (hist_clear) begin
                        clear_idx <= {ADDR_W{1'b0}};
                        state <= S_CLEAR;
                    end else if (event_fire) begin
                        hist[event_bank][event_row] <= hist[event_bank][event_row] +
                            {{(HIST_W-LOCAL_CNT_W){1'b0}}, event_count_i};
                    end

                    read_valid_o <= read_en;
                    if (read_en) begin
                        for (r = 0; r < READ_LANES; r = r + 1)
                            read_data_o[r*HIST_W +: HIST_W] <=
                                hist[r][read_row];
                    end
                end
            endcase
        end
    end
endmodule
