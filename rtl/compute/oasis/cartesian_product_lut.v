`timescale 1ns/1ps

// Cartesian Product LUT: stores C_A[a] * C_W[w] for all (a,w) pairs
// Implemented as register file for multi-port read
// Also holds activation/weight codebooks and boundary LUT
module cartesian_product_lut #(
    parameter A_IDX_W      = 4,
    parameter W_IDX_W      = 4,
    parameter FP16_W       = 16,
    parameter CP_ENTRIES   = (1 << (A_IDX_W + W_IDX_W)),  // 256 for W4A4
    parameter ACT_CENTS    = (1 << A_IDX_W),               // 16
    parameter WT_CENTS     = (1 << W_IDX_W),               // 16
    parameter BATCH_RD     = 32  // MAC tree reads 32 entries per cycle
)(
    input  wire                       clk,
    input  wire                       rst_n,

    // Configuration write port
    input  wire                       cfg_wr_en,
    input  wire [1:0]                 cfg_wr_sel,  // 0=CP_LUT, 1=act_codebook, 2=wt_codebook, 3=boundary
    input  wire [$clog2(CP_ENTRIES)-1:0] cfg_wr_addr,
    input  wire [FP16_W-1:0]         cfg_wr_data,

    // Batch read for MAC tree reduction
    input  wire                       batch_rd_en,
    input  wire [$clog2(CP_ENTRIES)-1:0] batch_rd_base,
    output reg  [BATCH_RD*FP16_W-1:0]  batch_rd_data,
    output reg                        batch_rd_valid,

    // Single-entry read (for dequant, error calc)
    input  wire                       single_rd_en,
    input  wire [1:0]                 single_rd_sel,
    input  wire [$clog2(ACT_CENTS)-1:0] single_rd_addr,
    output reg  [FP16_W-1:0]         single_rd_data,
    output reg                        single_rd_valid
);

    // Storage
    reg [FP16_W-1:0] cp_lut      [0:CP_ENTRIES-1];
    reg [FP16_W-1:0] act_codebook[0:ACT_CENTS-1];
    reg [FP16_W-1:0] wt_codebook [0:WT_CENTS-1];
    reg [FP16_W-1:0] boundary    [0:ACT_CENTS-2]; // ACT_CENTS-1 boundaries

    // Write
    integer wi;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (wi = 0; wi < CP_ENTRIES; wi = wi + 1) cp_lut[wi] <= 16'h0;
            for (wi = 0; wi < ACT_CENTS; wi = wi + 1) act_codebook[wi] <= 16'h0;
            for (wi = 0; wi < WT_CENTS; wi = wi + 1)  wt_codebook[wi] <= 16'h0;
            for (wi = 0; wi < ACT_CENTS-1; wi = wi + 1) boundary[wi] <= 16'h0;
        end else if (cfg_wr_en) begin
            case (cfg_wr_sel)
                2'd0: cp_lut[cfg_wr_addr]      <= cfg_wr_data;
                2'd1: act_codebook[cfg_wr_addr[$clog2(ACT_CENTS)-1:0]] <= cfg_wr_data;
                2'd2: wt_codebook[cfg_wr_addr[$clog2(WT_CENTS)-1:0]]   <= cfg_wr_data;
                2'd3: boundary[cfg_wr_addr[$clog2(ACT_CENTS)-1:0]]     <= cfg_wr_data;
            endcase
        end
    end

    // Batch read: 32 consecutive CP_LUT entries
    integer ri;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            batch_rd_data  <= {(BATCH_RD*FP16_W){1'b0}};
            batch_rd_valid <= 1'b0;
        end else begin
            batch_rd_valid <= batch_rd_en;
            if (batch_rd_en) begin
                for (ri = 0; ri < BATCH_RD; ri = ri + 1)
                    batch_rd_data[ri*FP16_W +: FP16_W] <= cp_lut[batch_rd_base + ri];
            end
        end
    end

    // Single read
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            single_rd_data  <= 16'h0;
            single_rd_valid <= 1'b0;
        end else begin
            single_rd_valid <= single_rd_en;
            if (single_rd_en) begin
                case (single_rd_sel)
                    2'd0: single_rd_data <= cp_lut[single_rd_addr];
                    2'd1: single_rd_data <= act_codebook[single_rd_addr];
                    2'd2: single_rd_data <= wt_codebook[single_rd_addr];
                    2'd3: single_rd_data <= boundary[single_rd_addr];
                endcase
            end
        end
    end

endmodule
