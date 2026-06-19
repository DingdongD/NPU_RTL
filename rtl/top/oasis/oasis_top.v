`timescale 1ns/1ps

// OASIS Top-Level Accelerator
// W4A4 LUT-GEMM with dual-branch (main + outlier error compensation)
// MVP configuration: fixed W4A4, K=N=4096
module oasis_top #(
    parameter PE_LINES           = 16,
    parameter FP16_W             = 16,
    parameter A_IDX_W            = 4,
    parameter W_IDX_W            = 4,
    parameter CP_IDX_W           = A_IDX_W + W_IDX_W,
    parameter CP_ENTRIES         = (1 << CP_IDX_W),
    parameter ACT_CENTROIDS      = (1 << A_IDX_W),
    parameter WT_CENTROIDS       = (1 << W_IDX_W),
    parameter CHANNEL_IDX_W      = 16,
    parameter COUNT_W            = 16,
    parameter K_MAX              = 4096,
    parameter N_MAX              = 4096,
    parameter CLUSTER_UNITS      = 4,
    parameter ERR_MACS_PER_LINE  = 8,
    parameter MAC_TREE_INPUTS    = 32
)(
    input  wire         clk,
    input  wire         rst_n,

    // ===== Host command interface =====
    input  wire         cmd_valid,
    output reg          cmd_ready,
    input  wire [15:0]  cmd_K,
    input  wire [15:0]  cmd_N,
    input  wire [15:0]  cmd_outlier_k,

    output reg          done,
    output reg  [31:0]  status,

    // ===== External memory interface (simplified) =====
    output reg          mem_rd_req,
    input  wire         mem_rd_grant,
    output reg  [31:0]  mem_rd_addr,
    output reg  [15:0]  mem_rd_len,
    input  wire         mem_rd_valid,
    input  wire [255:0] mem_rd_data,

    output reg          mem_wr_req,
    input  wire         mem_wr_grant,
    output reg  [31:0]  mem_wr_addr,
    output reg  [255:0] mem_wr_data,

    // ===== LUT configuration port =====
    input  wire         lut_cfg_valid,
    input  wire [1:0]   lut_cfg_sel,
    input  wire [7:0]   lut_cfg_addr,
    input  wire [FP16_W-1:0] lut_cfg_data,

    // ===== Weight-index buffer configuration port =====
    input  wire         wbuf_cfg_valid,
    input  wire [$clog2(PE_LINES)-1:0] wbuf_cfg_line,
    input  wire [$clog2(512)-1:0]      wbuf_cfg_addr,
    input  wire [16*W_IDX_W-1:0]       wbuf_cfg_data,

    // ===== Activation input (from output buffer / external) =====
    input  wire         act_valid,
    output wire         act_ready,
    input  wire [FP16_W-1:0] act_data_i,
    input  wire [CHANNEL_IDX_W-1:0] act_ch_i
);

    // ===================== Global FSM =====================
    localparam S_RESET             = 4'd0;
    localparam S_IDLE              = 4'd1;
    localparam S_LOAD_CONFIG       = 4'd2;
    localparam S_ACT_QUANT         = 4'd3;
    localparam S_CONCAT            = 4'd4;
    localparam S_INDEX_COUNT       = 4'd5;
    localparam S_REDUCTION         = 4'd6;
    localparam S_OUTLIER_DETECT    = 4'd7;
    localparam S_OUTLIER_COMP      = 4'd8;
    localparam S_MERGE             = 4'd9;
    localparam S_WRITEBACK         = 4'd10;
    localparam S_DONE              = 4'd11;

    reg [3:0] state;
    reg [15:0] K_reg, N_reg, outlier_k_reg;
    reg [15:0] cycle_cnt;
    reg [CP_IDX_W-1:0] reduction_base_q;
    reg [255:0] result_word_q;

    wire act_fire = act_valid & act_ready;

    // ===================== Cartesian Product LUT (shared) =====================
    wire [MAC_TREE_INPUTS*FP16_W-1:0] lut_batch_data;
    wire lut_batch_valid;
    wire [PE_LINES-1:0] pe_main_ready;
    wire [PE_LINES-1:0] pe_main_result_valid;
    wire [PE_LINES*FP16_W-1:0] pe_main_result_packed;
    wire all_pe_main_ready = &pe_main_ready;
    wire all_pe_main_result_valid = &pe_main_result_valid;
    wire reduction_fire = (state == S_REDUCTION) & all_pe_main_ready;
    reg all_pe_main_result_valid_q;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            all_pe_main_result_valid_q <= 1'b0;
            reduction_base_q <= {CP_IDX_W{1'b0}};
        end else begin
            all_pe_main_result_valid_q <= all_pe_main_result_valid;
            if (reduction_fire)
                reduction_base_q <= cycle_cnt[CP_IDX_W-1:0];
        end
    end

    cartesian_product_lut #(
        .A_IDX_W(A_IDX_W), .W_IDX_W(W_IDX_W), .FP16_W(FP16_W),
        .BATCH_RD(MAC_TREE_INPUTS)
    ) u_lut (
        .clk(clk), .rst_n(rst_n),
        .cfg_wr_en(lut_cfg_valid),
        .cfg_wr_sel(lut_cfg_sel),
        .cfg_wr_addr(lut_cfg_addr),
        .cfg_wr_data(lut_cfg_data),
        .batch_rd_en(reduction_fire),
        .batch_rd_base(cycle_cnt[7:0]),
        .batch_rd_data(lut_batch_data),
        .batch_rd_valid(lut_batch_valid),
        .single_rd_en(1'b0),
        .single_rd_sel(2'd0),
        .single_rd_addr(4'd0),
        .single_rd_data(),
        .single_rd_valid()
    );

    // ===================== Clustering Units =====================
    wire [CLUSTER_UNITS-1:0] cu_out_valid;
    wire [CLUSTER_UNITS-1:0] cu_in_ready;
    wire [CLUSTER_UNITS-1:0] cu_out_ready;
    wire [A_IDX_W-1:0]      cu_a_idx [0:CLUSTER_UNITS-1];
    wire [CLUSTER_UNITS*A_IDX_W-1:0] cu_a_idx_packed;

    // Round-robin assignment of activations to clustering units
    reg [$clog2(CLUSTER_UNITS)-1:0] cu_sel;
    wire [CLUSTER_UNITS-1:0] cu_in_valid;
    wire selected_cu_ready = cu_in_ready[cu_sel];
    assign act_ready = (state == S_ACT_QUANT) & selected_cu_ready;

    reg [ACT_CENTROIDS*FP16_W-1:0]     act_centroid_packed;
    reg [(ACT_CENTROIDS-1)*FP16_W-1:0] act_boundary_packed;
    reg [WT_CENTROIDS*FP16_W-1:0]      wt_codebook_packed;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            act_centroid_packed <= {(ACT_CENTROIDS*FP16_W){1'b0}};
            act_boundary_packed <= {((ACT_CENTROIDS-1)*FP16_W){1'b0}};
            wt_codebook_packed  <= {(WT_CENTROIDS*FP16_W){1'b0}};
        end else if (lut_cfg_valid) begin
            case (lut_cfg_sel)
                2'd1:
                    act_centroid_packed[lut_cfg_addr[$clog2(ACT_CENTROIDS)-1:0]*FP16_W +: FP16_W] <= lut_cfg_data;
                2'd2:
                    wt_codebook_packed[lut_cfg_addr[$clog2(WT_CENTROIDS)-1:0]*FP16_W +: FP16_W] <= lut_cfg_data;
                2'd3: begin
                    if (lut_cfg_addr < (ACT_CENTROIDS-1))
                        act_boundary_packed[lut_cfg_addr[$clog2(ACT_CENTROIDS)-1:0]*FP16_W +: FP16_W] <= lut_cfg_data;
                end
                default: begin
                end
            endcase
        end
    end

    genvar ci;
    generate
        for (ci = 0; ci < CLUSTER_UNITS; ci = ci + 1) begin : cu_gen
            assign cu_in_valid[ci] = act_valid & act_ready & (cu_sel == ci);

            clustering_unit #(
                .FP16_W(FP16_W), .A_IDX_W(A_IDX_W)
            ) u_cu (
                .clk(clk), .rst_n(rst_n),
                .in_valid(cu_in_valid[ci]),
                .in_ready(cu_in_ready[ci]),
                .x_i(act_data_i),
                .cfg_load(state == S_LOAD_CONFIG),
                .centroid_packed_i(act_centroid_packed),
                .boundary_packed_i(act_boundary_packed),
                .out_valid(cu_out_valid[ci]),
                .out_ready(cu_out_ready[ci]),
                .a_idx_o(cu_a_idx[ci]),
                .q_x_o()
            );
            assign cu_a_idx_packed[ci*A_IDX_W +: A_IDX_W] = cu_a_idx[ci];
        end
    endgenerate

    // ===================== Activation Index Buffer =====================
    // 16KB, packed 4-bit indices
    localparam AIB_DEPTH = K_MAX;
    reg [A_IDX_W-1:0] act_idx_buf [0:AIB_DEPTH-1];
    reg [CHANNEL_IDX_W-1:0] aib_wr_ptr;
    reg [CHANNEL_IDX_W-1:0] aib_rd_ptr;

    // Write one completed clustering result per cycle. Completion can be
    // out-of-order across the parallel CUs, so use a priority accept.
    reg [CLUSTER_UNITS-1:0] cu_out_ready_r;
    reg [A_IDX_W-1:0]       cu_a_idx_accept;
    reg                     cu_accept_valid;
    integer cui;
    always @(*) begin
        cu_out_ready_r = {CLUSTER_UNITS{1'b0}};
        cu_a_idx_accept = {A_IDX_W{1'b0}};
        cu_accept_valid = 1'b0;
        for (cui = 0; cui < CLUSTER_UNITS; cui = cui + 1) begin
            if (!cu_accept_valid && cu_out_valid[cui]) begin
                cu_out_ready_r[cui] = 1'b1;
                cu_a_idx_accept = cu_a_idx_packed[cui*A_IDX_W +: A_IDX_W];
                cu_accept_valid = 1'b1;
            end
        end
    end

    assign cu_out_ready = cu_out_ready_r;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            aib_wr_ptr <= 0;
        else if (state == S_LOAD_CONFIG)
            aib_wr_ptr <= 0;
        else if (cu_accept_valid) begin
            act_idx_buf[aib_wr_ptr] <= cu_a_idx_accept;
            aib_wr_ptr <= aib_wr_ptr + 1;
        end
    end

    // Broadcast read
    wire [A_IDX_W-1:0] broadcast_aidx = act_idx_buf[aib_rd_ptr];

    // ===================== PE Lines =====================
    wire [PE_LINES-1:0] pe_aidx_ready;
    wire all_pe_aidx_ready = &pe_aidx_ready;
    wire concat_fire = (state == S_CONCAT) & all_pe_aidx_ready;
    wire [PE_LINES-1:0] pe_merge_valid;
    wire [ERR_MACS_PER_LINE*FP16_W-1:0] pe_merge_result [0:PE_LINES-1];

    genvar pi;
    generate
        for (pi = 0; pi < PE_LINES; pi = pi + 1) begin : pe_gen
            pe_line #(
                .A_IDX_W(A_IDX_W), .W_IDX_W(W_IDX_W), .FP16_W(FP16_W),
                .ERR_MACS(ERR_MACS_PER_LINE), .CHANNEL_IDX_W(CHANNEL_IDX_W),
                .COUNT_W(COUNT_W)
            ) u_pe (
                .clk(clk), .rst_n(rst_n),
                .aidx_valid(concat_fire),
                .aidx_ready(pe_aidx_ready[pi]),
                .aidx_i(broadcast_aidx),
                .wbuf_wr_en(wbuf_cfg_valid & (wbuf_cfg_line == pi)),
                .wbuf_wr_addr(wbuf_cfg_addr),
                .wbuf_wr_data(wbuf_cfg_data),
                .wbuf_rd_en(concat_fire),
                .wbuf_rd_addr(aib_rd_ptr[$clog2(512)-1:0]),
                .lut_rd_valid(lut_batch_valid),
                .lut_rd_data(lut_batch_data),
                .hist_rd_base_addr(reduction_base_q),
                .hist_clear(state == S_LOAD_CONFIG),
                .mac_clear(state == S_LOAD_CONFIG),
                .outlier_valid(1'b0),
                .residual_i(16'h0),
                .outlier_w_idx_i({(ERR_MACS_PER_LINE*W_IDX_W){1'b0}}),
                .outlier_scale_i({(ERR_MACS_PER_LINE*FP16_W){1'b0}}),
                .wt_codebook_i(wt_codebook_packed),
                .main_in_ready(pe_main_ready[pi]),
                .main_result_valid(pe_main_result_valid[pi]),
                .main_result_o(pe_main_result_packed[pi*FP16_W +: FP16_W]),
                .err_result_valid(),
                .err_result_o(),
                .merge_valid(pe_merge_valid[pi]),
                .merge_result_o(pe_merge_result[pi])
            );
        end
    endgenerate

    // ===================== Global FSM =====================
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state        <= S_RESET;
            cmd_ready    <= 1'b0;
            done         <= 1'b0;
            status       <= 32'h0;
            K_reg        <= 16'd4096;
            N_reg        <= 16'd4096;
            outlier_k_reg <= 16'd0;
            cycle_cnt    <= 16'd0;
            cu_sel       <= 0;
            aib_rd_ptr   <= 0;
            mem_rd_req   <= 1'b0;
            mem_rd_addr  <= 32'h0;
            mem_rd_len   <= 16'h0;
            mem_wr_req   <= 1'b0;
            mem_wr_addr  <= 32'h0;
            mem_wr_data  <= 256'h0;
        end else begin
            done <= 1'b0;

            case (state)
                S_RESET: begin
                    state <= S_IDLE;
                    cmd_ready <= 1'b1;
                end

                S_IDLE: begin
                    cmd_ready <= 1'b1;
                    if (cmd_valid) begin
                        if (cmd_outlier_k != 16'd0) begin
                            status <= 32'h8000_0002; // outlier branch is not wired yet
                            done   <= 1'b1;
                        end else if (cmd_K == 16'd0 || cmd_K > K_MAX[15:0]) begin
                            status <= 32'h8000_0003; // invalid K for this top
                            done   <= 1'b1;
                        end else if (cmd_N == 16'd0 || cmd_N > PE_LINES[15:0]) begin
                            status <= 32'h8000_0004; // N tiling is not wired yet
                            done   <= 1'b1;
                        end else begin
                            K_reg        <= cmd_K;
                            N_reg        <= cmd_N;
                            outlier_k_reg <= cmd_outlier_k;
                            cmd_ready    <= 1'b0;
                            cycle_cnt    <= 16'd0;
                            mem_wr_req   <= 1'b0;
                            state        <= S_LOAD_CONFIG;
                        end
                    end
                end

                S_LOAD_CONFIG: begin
                    // Wait for LUT configuration to complete
                    // In MVP, assume config is preloaded via lut_cfg port
                    state <= S_ACT_QUANT;
                    aib_wr_ptr <= 0;
                end

                S_ACT_QUANT: begin
                    // Stream activations through clustering units
                    if (act_fire) begin
                        cu_sel <= cu_sel + 1;
                    end
                    // Done when all K activations are quantized
                    if (aib_wr_ptr >= K_reg) begin
                        aib_rd_ptr <= 0;
                        cycle_cnt  <= 0;
                        state      <= S_CONCAT;
                    end
                end

                S_CONCAT: begin
                    // Broadcast activation indices to PE lines
                    if (concat_fire) begin
                        aib_rd_ptr <= aib_rd_ptr + 1;
                        if (aib_rd_ptr >= K_reg - 1) begin
                            cycle_cnt <= 0;
                            state     <= S_INDEX_COUNT;
                        end
                    end
                end

                S_INDEX_COUNT: begin
                    // Drain pe_line read -> concat -> index_count -> histogram
                    // pipeline after the final activation index is issued.
                    cycle_cnt <= cycle_cnt + 1;
                    if (all_pe_aidx_ready && cycle_cnt >= 16'd1) begin
                        cycle_cnt <= 0;
                        state     <= S_REDUCTION;
                    end
                end

                S_REDUCTION: begin
                    // Feed histogram to MAC tree in 32-entry chunks
                    if (reduction_fire)
                        cycle_cnt <= cycle_cnt + MAC_TREE_INPUTS;
                    if (reduction_fire && cycle_cnt + MAC_TREE_INPUTS >= CP_ENTRIES) begin
                        state <= S_MERGE;
                    end
                end

                S_MERGE: begin
                    // Outlier compensation is disabled in this main-branch top.
                    // Wait for the final accumulated main result from all PE lines,
                    // then expose one 256-bit result word on the write channel.
                    if (all_pe_main_result_valid_q) begin
                        result_word_q <= pe_main_result_packed;
                        state <= S_WRITEBACK;
                    end
                end

                S_WRITEBACK: begin
                    mem_wr_addr <= 32'h0;
                    mem_wr_data <= result_word_q;
                    mem_wr_req <= 1'b1;
                    if (mem_wr_grant) begin
                        mem_wr_req <= 1'b0;
                        state      <= S_DONE;
                    end
                end

                S_DONE: begin
                    done      <= 1'b1;
                    status    <= 32'h0000_0001; // success
                    state     <= S_IDLE;
                    cmd_ready <= 1'b1;
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
