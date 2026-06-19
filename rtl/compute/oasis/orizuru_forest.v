`timescale 1ns/1ps

// Three-level Orizuru forest: 256 + 16 + 1 = 273 orizuru16 units
// Level 0: 256 units × 16 leaves = 4096 activations
// Level 1: 16 units, each fed by 16 Level-0 winners
// Level 2: 1 unit, fed by 16 Level-1 winners
// Produces global top-k max and bottom-k min outliers
module orizuru_forest #(
    parameter FP16_W        = 16,
    parameter K_MAX         = 4096,
    parameter CHANNEL_IDX_W = 16,
    parameter N             = 16,    // inputs per orizuru unit
    parameter L0_UNITS      = 256,   // K_MAX / N
    parameter L1_UNITS      = 16,    // L0_UNITS / N
    parameter L2_UNITS      = 1
)(
    input  wire                            clk,
    input  wire                            rst_n,

    // Load activations (streamed in groups of N)
    input  wire                            load_valid,
    input  wire [$clog2(L0_UNITS)-1:0]     load_unit_sel,
    input  wire [N*FP16_W-1:0]             load_data_i,
    input  wire [CHANNEL_IDX_W-1:0]        load_base_idx_i,

    // Control
    input  wire                            start_init,
    output wire                            init_done,

    // Pop interface
    input  wire                            pop_max_req,
    input  wire                            pop_min_req,
    output wire                            pop_valid,
    output wire                            pop_is_max,
    output wire [FP16_W-1:0]              pop_value_o,
    output wire [CHANNEL_IDX_W-1:0]       pop_channel_idx_o,

    output wire                            ready
);

    // ===================== Level 0: 256 units =====================
    wire [FP16_W-1:0]        l0_max_val   [0:L0_UNITS-1];
    wire [CHANNEL_IDX_W-1:0] l0_max_idx   [0:L0_UNITS-1];
    wire [FP16_W-1:0]        l0_min_val   [0:L0_UNITS-1];
    wire [CHANNEL_IDX_W-1:0] l0_min_idx   [0:L0_UNITS-1];
    wire                     l0_init_done [0:L0_UNITS-1];
    wire [L0_UNITS-1:0]      l0_init_done_vec;

    // Load demux
    wire [L0_UNITS-1:0] l0_load_valid;

    genvar g;
    generate
        for (g = 0; g < L0_UNITS; g = g + 1) begin : l0_gen
            assign l0_load_valid[g] = load_valid & (load_unit_sel == g);

            orizuru16 #(
                .FP16_W(FP16_W), .N(N), .CHANNEL_IDX_W(CHANNEL_IDX_W)
            ) u_l0 (
                .clk(clk), .rst_n(rst_n),
                .load_valid(l0_load_valid[g]),
                .x_packed_i(load_data_i),
                .base_idx_i(load_base_idx_i),
                .start_init(start_init),
                .init_done(l0_init_done[g]),
                .pop_max_req(1'b0), .pop_min_req(1'b0),
                .pop_valid(), .pop_is_max(),
                .pop_value_o(), .pop_channel_idx_o(),
                .maintain_req(1'b0), .maintain_done(),
                .current_max_o(l0_max_val[g]),
                .current_max_idx_o(l0_max_idx[g]),
                .current_min_o(l0_min_val[g]),
                .current_min_idx_o(l0_min_idx[g])
            );
            assign l0_init_done_vec[g] = l0_init_done[g];
        end
    endgenerate

    // ===================== Level 1: 16 units =====================
    // Each Level 1 unit takes 16 Level-0 winners
    wire [FP16_W-1:0]        l1_max_val   [0:L1_UNITS-1];
    wire [CHANNEL_IDX_W-1:0] l1_max_idx   [0:L1_UNITS-1];
    wire [FP16_W-1:0]        l1_min_val   [0:L1_UNITS-1];
    wire [CHANNEL_IDX_W-1:0] l1_min_idx   [0:L1_UNITS-1];
    wire                     l1_init_done [0:L1_UNITS-1];
    wire [L1_UNITS-1:0]      l1_init_done_vec;

    // Wait for all L0 to be done before starting L1
    wire all_l0_done = &l0_init_done_vec;

    generate
        for (g = 0; g < L1_UNITS; g = g + 1) begin : l1_gen
            // Pack 16 L0 max winners as input
            wire [N*FP16_W-1:0] l1_input;
            genvar h;
            for (h = 0; h < N; h = h + 1) begin : l1_pack
                assign l1_input[h*FP16_W +: FP16_W] = l0_max_val[g*N + h];
            end

            orizuru16 #(
                .FP16_W(FP16_W), .N(N), .CHANNEL_IDX_W(CHANNEL_IDX_W)
            ) u_l1 (
                .clk(clk), .rst_n(rst_n),
                .load_valid(all_l0_done),
                .x_packed_i(l1_input),
                .base_idx_i({CHANNEL_IDX_W{1'b0}}),
                .start_init(all_l0_done),
                .init_done(l1_init_done[g]),
                .pop_max_req(1'b0), .pop_min_req(1'b0),
                .pop_valid(), .pop_is_max(),
                .pop_value_o(), .pop_channel_idx_o(),
                .maintain_req(1'b0), .maintain_done(),
                .current_max_o(l1_max_val[g]),
                .current_max_idx_o(l1_max_idx[g]),
                .current_min_o(l1_min_val[g]),
                .current_min_idx_o(l1_min_idx[g])
            );
            assign l1_init_done_vec[g] = l1_init_done[g];
        end
    endgenerate

    // ===================== Level 2: 1 unit =====================
    wire all_l1_done = &l1_init_done_vec;

    wire [N*FP16_W-1:0] l2_input;
    generate
        for (g = 0; g < N; g = g + 1) begin : l2_pack
            assign l2_input[g*FP16_W +: FP16_W] = l1_max_val[g];
        end
    endgenerate

    orizuru16 #(
        .FP16_W(FP16_W), .N(N), .CHANNEL_IDX_W(CHANNEL_IDX_W)
    ) u_l2 (
        .clk(clk), .rst_n(rst_n),
        .load_valid(all_l1_done),
        .x_packed_i(l2_input),
        .base_idx_i({CHANNEL_IDX_W{1'b0}}),
        .start_init(all_l1_done),
        .init_done(init_done),
        .pop_max_req(pop_max_req),
        .pop_min_req(pop_min_req),
        .pop_valid(pop_valid),
        .pop_is_max(pop_is_max),
        .pop_value_o(pop_value_o),
        .pop_channel_idx_o(pop_channel_idx_o),
        .maintain_req(1'b0),
        .maintain_done(),
        .current_max_o(),
        .current_max_idx_o(),
        .current_min_o(),
        .current_min_idx_o()
    );

    assign ready = init_done;

endmodule
