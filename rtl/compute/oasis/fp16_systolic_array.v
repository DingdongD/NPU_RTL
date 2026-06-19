`timescale 1ns/1ps

// FP16 Weight-Stationary Systolic Array
// C[M,N] = A[M,K] x B[K,N]
// ARRAY_I rows x ARRAY_J columns of FP16 PEs
// Each cycle: PE[i][j].acc += A[i][k] * B[k][j]
module fp16_systolic_array #(
    parameter FP16_W  = 16,
    parameter ARRAY_I = 4,    // parallel output rows
    parameter ARRAY_J = 4     // parallel output columns
)(
    input  wire                              clk,
    input  wire                              rst_n,

    // Activation inputs: A[i][k], one per row
    input  wire [ARRAY_I*FP16_W-1:0]         act_data,

    // Weight inputs: B[k][j], one per column
    input  wire [ARRAY_J*FP16_W-1:0]         b_col_data,

    // Control
    input  wire                              en,         // valid data
    input  wire                              acc_clear,  // clear all accumulators

    // Results: C[i][j] packed row-major
    output wire [ARRAY_I*ARRAY_J*FP16_W-1:0] result_data,
    output wire                              result_valid,
    output wire                              in_ready
);

    genvar gi, gj;
    wire [ARRAY_I*ARRAY_J-1:0] pe_ready;
    wire [ARRAY_I*ARRAY_J-1:0] pe_valid;
    generate
        for (gi = 0; gi < ARRAY_I; gi = gi + 1) begin : row
            for (gj = 0; gj < ARRAY_J; gj = gj + 1) begin : col
                localparam integer PE_IDX = gi*ARRAY_J+gj;
                fp16_ws_pe #(.FP16_W(FP16_W)) u_pe (
                    .clk       (clk),
                    .rst_n     (rst_n),
                    .act_in    (act_data  [gi*FP16_W +: FP16_W]),
                    .b_in      (b_col_data[gj*FP16_W +: FP16_W]),
                    .en        (en & in_ready),
                    .in_ready  (pe_ready[PE_IDX]),
                    .acc_clear (acc_clear),
                    .result    (result_data[PE_IDX*FP16_W +: FP16_W]),
                    .result_valid(pe_valid[PE_IDX])
                );
            end
        end
    endgenerate

    assign in_ready = &pe_ready;
    assign result_valid = &pe_valid;

endmodule
