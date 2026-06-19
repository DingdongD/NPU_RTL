`timescale 1ns/1ps

// OASIS PE Line: one of 16 processing lines
// Contains: weight index buffer, concat units (time-multiplexed),
//           index counters, histogram accumulator, MAC tree,
//           dequant unit, error MACs, merge slice
module pe_line #(
    parameter A_IDX_W             = 4,
    parameter W_IDX_W             = 4,
    parameter FP16_W              = 16,
    parameter CP_IDX_W            = A_IDX_W + W_IDX_W,
    parameter CP_ENTRIES          = (1 << CP_IDX_W),
    parameter INDEX_COUNTERS_LINE = 32,
    parameter IC_INPUTS           = 16,
    parameter MAC_TREE_INPUTS     = 32,
    parameter ERR_MACS            = 8,
    parameter CHANNEL_IDX_W       = 16,
    parameter COUNT_W             = 16,
    parameter K_MAX               = 4096,
    parameter WBUF_DEPTH          = 512  // 2KB / 4-bit = entries
)(
    input  wire                          clk,
    input  wire                          rst_n,

    // === Main branch: activation index stream ===
    input  wire                          aidx_valid,
    output wire                          aidx_ready,
    input  wire [A_IDX_W-1:0]            aidx_i,

    // === Weight index buffer write (from mem controller) ===
    input  wire                          wbuf_wr_en,
    input  wire [$clog2(WBUF_DEPTH)-1:0] wbuf_wr_addr,
    input  wire [IC_INPUTS*W_IDX_W-1:0]  wbuf_wr_data,

    // === Weight index buffer read address (sequenced by controller) ===
    input  wire                          wbuf_rd_en,
    input  wire [$clog2(WBUF_DEPTH)-1:0] wbuf_rd_addr,

    // === LUT interface ===
    input  wire                          lut_rd_valid,
    input  wire [MAC_TREE_INPUTS*FP16_W-1:0] lut_rd_data,
    input  wire [CP_IDX_W-1:0]           hist_rd_base_addr,

    // === Histogram control ===
    input  wire                          hist_clear,

    // === MAC tree control ===
    input  wire                          mac_clear,

    // === Outlier branch inputs ===
    input  wire                          outlier_valid,
    input  wire [FP16_W-1:0]             residual_i,
    input  wire [ERR_MACS*W_IDX_W-1:0]   outlier_w_idx_i,
    input  wire [ERR_MACS*FP16_W-1:0]    outlier_scale_i,
    input  wire [(1<<W_IDX_W)*FP16_W-1:0] wt_codebook_i,

    // === Results ===
    output wire                          main_in_ready,
    output wire                          main_result_valid,
    output wire [FP16_W-1:0]             main_result_o,
    output wire                          err_result_valid,
    output wire [ERR_MACS*FP16_W-1:0]    err_result_o,
    output wire                          merge_valid,
    output wire [ERR_MACS*FP16_W-1:0]    merge_result_o
);

    localparam LOCAL_CNT_W = 5;

    // ============ Weight Index Buffer (register-based for MVP) ============
    reg [IC_INPUTS*W_IDX_W-1:0] wbuf [0:WBUF_DEPTH-1];
    reg [IC_INPUTS*W_IDX_W-1:0] wbuf_rd_data;
    reg [A_IDX_W-1:0]           aidx_rd_q;
    reg                         wbuf_rd_valid_q;
    reg                         ic_in_valid_q;
    reg                         ic_pipe_busy;
    wire                        ic_in_ready;
    wire                        ic_out_valid;
    wire                        ic_event_valid;
    wire                        ic_event_ready;
    wire [CP_IDX_W-1:0]         ic_event_bin;
    wire [LOCAL_CNT_W-1:0]      ic_event_count;
    wire                        hist_ready;
    wire                        aidx_fire = aidx_valid & wbuf_rd_en & aidx_ready;

    integer wi;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wbuf_rd_data    <= {(IC_INPUTS*W_IDX_W){1'b0}};
            aidx_rd_q       <= {A_IDX_W{1'b0}};
            wbuf_rd_valid_q <= 1'b0;
            ic_in_valid_q   <= 1'b0;
            ic_pipe_busy    <= 1'b0;
        end else begin
            wbuf_rd_valid_q <= aidx_fire;
            ic_in_valid_q   <= wbuf_rd_valid_q;
            if (aidx_fire)
                ic_pipe_busy <= 1'b1;
            else if (ic_out_valid)
                ic_pipe_busy <= 1'b0;
            if (wbuf_wr_en)
                wbuf[wbuf_wr_addr] <= wbuf_wr_data;
            if (aidx_fire) begin
                wbuf_rd_data <= wbuf[wbuf_rd_addr];
                aidx_rd_q    <= aidx_i;
            end
        end
    end

    // ============ Concat (time-multiplexed: process IC_INPUTS per cycle) ============
    wire [IC_INPUTS*CP_IDX_W-1:0] concat_out;
    genvar g;
    generate
        for (g = 0; g < IC_INPUTS; g = g + 1) begin : concat_gen
            wire [W_IDX_W-1:0] w_idx = wbuf_rd_data[g*W_IDX_W +: W_IDX_W];
            concat_unit #(.A_IDX_W(A_IDX_W), .W_IDX_W(W_IDX_W)) u_concat (
                .clk(clk), .rst_n(rst_n),
                .en(wbuf_rd_valid_q),
                .a_idx_i(aidx_rd_q),
                .w_idx_i(w_idx),
                .concat_idx_o(concat_out[g*CP_IDX_W +: CP_IDX_W])
            );
        end
    endgenerate

    assign aidx_ready = !ic_pipe_busy & ic_in_ready & hist_ready;

    // ============ Index Counter ============

    index_counter_16 #(
        .CP_IDX_W(CP_IDX_W), .CP_ENTRIES(CP_ENTRIES),
        .INPUTS(IC_INPUTS), .LOCAL_CNT_W(LOCAL_CNT_W)
    ) u_ic (
        .clk(clk), .rst_n(rst_n),
        .in_valid(ic_in_valid_q),
        .in_ready(ic_in_ready),
        .idx_packed_i(concat_out),
        .event_valid(ic_event_valid),
        .event_ready(ic_event_ready),
        .event_bin_o(ic_event_bin),
        .event_count_o(ic_event_count),
        .out_valid(ic_out_valid)
    );

    // ============ Histogram Accumulator ============
    wire [32*COUNT_W-1:0] hist_rd_data;
    wire hist_rd_valid;
    wire mac_in_ready;
    reg  mac_pending;
    wire mac_line_ready = mac_in_ready & !mac_pending;
    wire mac_read_fire = lut_rd_valid & mac_line_ready;
    reg [MAC_TREE_INPUTS*FP16_W-1:0] lut_rd_data_q;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            lut_rd_data_q <= {(MAC_TREE_INPUTS*FP16_W){1'b0}};
            mac_pending <= 1'b0;
        end else if (hist_clear | mac_clear) begin
            mac_pending <= 1'b0;
        end else begin
            if (mac_read_fire) begin
                lut_rd_data_q <= lut_rd_data;
                mac_pending <= 1'b1;
            end
            if (hist_rd_valid)
                mac_pending <= 1'b0;
        end
    end

    assign main_in_ready = mac_line_ready & hist_ready;

    histogram_accumulator #(
        .CP_ENTRIES(CP_ENTRIES), .LOCAL_CNT_W(LOCAL_CNT_W),
        .NUM_COUNTERS(MAC_TREE_INPUTS), .HIST_W(COUNT_W)
    ) u_hist (
        .clk(clk), .rst_n(rst_n),
        .hist_clear(hist_clear),
        .event_valid(ic_event_valid),
        .event_ready(ic_event_ready),
        .event_bin_i(ic_event_bin),
        .event_count_i(ic_event_count),
        .read_en(mac_read_fire),
        .read_base_addr(hist_rd_base_addr),
        .read_data_o(hist_rd_data),
        .read_valid_o(hist_rd_valid),
        .hist_ready(hist_ready)
    );

    // ============ MAC Tree ============
    mac_tree32 #(
        .FP16_W(FP16_W), .COUNT_W(COUNT_W), .LANES(MAC_TREE_INPUTS)
    ) u_mac (
        .clk(clk), .rst_n(rst_n),
        .clear_i(mac_clear),
        .in_valid(hist_rd_valid),
        .in_ready(mac_in_ready),
        .count_packed_i(hist_rd_data),
        .lut_val_packed_i(lut_rd_data_q),
        .out_valid(main_result_valid),
        .sum_o(main_result_o)
    );

    // ============ Dequant Unit ============
    wire dq_valid;
    wire [ERR_MACS*FP16_W-1:0] dq_w_fp16;

    dequant_unit #(
        .FP16_W(FP16_W), .W_IDX_W(W_IDX_W), .CHANNEL_IDX_W(CHANNEL_IDX_W),
        .LANES(ERR_MACS)
    ) u_dequant (
        .clk(clk), .rst_n(rst_n),
        .in_valid(outlier_valid),
        .in_ready(),
        .w_idx_packed_i(outlier_w_idx_i),
        .scale_packed_i(outlier_scale_i),
        .wt_codebook_packed_i(wt_codebook_i),
        .out_valid(dq_valid),
        .out_ready(1'b1),
        .w_fp16_packed_o(dq_w_fp16)
    );

    // ============ Error MAC ============
    fp16_error_mac #(
        .FP16_W(FP16_W), .LANES(ERR_MACS)
    ) u_err_mac (
        .clk(clk), .rst_n(rst_n),
        .acc_clear(mac_clear),
        .in_valid(dq_valid),
        .residual_i(residual_i),
        .w_fp16_packed_i(dq_w_fp16),
        .out_valid(err_result_valid),
        .acc_packed_o(err_result_o)
    );

    // ============ Merge ============
    // Expand main result to LANES width (broadcast same value)
    wire [ERR_MACS*FP16_W-1:0] main_expanded;
    generate
        for (g = 0; g < ERR_MACS; g = g + 1) begin : main_expand
            assign main_expanded[g*FP16_W +: FP16_W] = main_result_o;
        end
    endgenerate

    merge_unit #(
        .FP16_W(FP16_W), .LANES(ERR_MACS)
    ) u_merge (
        .clk(clk), .rst_n(rst_n),
        .main_valid(main_result_valid),
        .main_result_i(main_expanded),
        .err_valid(err_result_valid),
        .err_result_i(err_result_o),
        .out_valid(merge_valid),
        .result_o(merge_result_o)
    );

endmodule
