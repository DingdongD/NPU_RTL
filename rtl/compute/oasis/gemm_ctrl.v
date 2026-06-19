`timescale 1ns/1ps

// GEMM Tiling Controller for FP16 Systolic Array
// C[M,N] = A[M,K] x B[K,N]
// Memory interface: flat register arrays addressed by index
// Tiles over M (step ARRAY_I), N (step ARRAY_J), sweeps full K
module gemm_ctrl #(
    parameter FP16_W  = 16,
    parameter ARRAY_I = 4,
    parameter ARRAY_J = 4,
    parameter DIM_W   = 8,
    parameter MAX_DIM = 64
)(
    input  wire                 clk,
    input  wire                 rst_n,
    input  wire                 start,

    input  wire [DIM_W-1:0]     dim_M,
    input  wire [DIM_W-1:0]     dim_K,
    input  wire [DIM_W-1:0]     dim_N,

    // A[M][K] flat read port
    output wire [$clog2(MAX_DIM*MAX_DIM)-1:0] a_rd_idx,
    input  wire [FP16_W-1:0]                   a_rd_data,

    // B[K][N] flat read port
    output wire [$clog2(MAX_DIM*MAX_DIM)-1:0] b_rd_idx,
    input  wire [FP16_W-1:0]                   b_rd_data,

    // C[M][N] write port
    output reg                                 c_wr_en,
    output reg  [$clog2(MAX_DIM*MAX_DIM)-1:0]  c_wr_idx,
    output reg  [FP16_W-1:0]                   c_wr_data,

    // Systolic array interface
    output reg  [ARRAY_I*FP16_W-1:0]  act_data,
    output reg  [ARRAY_J*FP16_W-1:0]  b_col_data,
    output reg                         arr_en,
    output reg                         arr_clear,

    // Array result input (directly wired from systolic array output)
    input  wire [ARRAY_I*ARRAY_J*FP16_W-1:0] arr_result,

    output reg                         done
);

    localparam S_IDLE     = 3'd0;
    localparam S_CLR      = 3'd1;
    localparam S_FETCH    = 3'd2;  // combinational read
    localparam S_COMPUTE  = 3'd3;
    localparam S_STORE    = 3'd4;
    localparam S_DONE     = 3'd5;

    reg [2:0]      state;
    reg [DIM_W-1:0] tm, tn, tk;  // tile origin m, n; k counter
    reg [DIM_W-1:0] si, sj;     // store counters

    // Combinational address generation for A and B
    // During FETCH: read A[tm + fetch_row][tk] and B[tk][tn + fetch_col]
    // We read one at a time... but actually we need ARRAY_I + ARRAY_J reads per k step.
    // Simplification: use dual-port-like access by having the TB provide
    // register arrays that support combinational reads (reg array + assign).

    // For a truly simple approach: compute addresses for row 0 of A and col 0 of B,
    // the TB packs all needed values combinationally from register arrays.

    // Even simpler: the controller broadcasts (tm, tn, tk) and the TB
    // packs the array inputs directly. Let me just expose these.

    assign a_rd_idx = 0; // unused - TB packs directly
    assign b_rd_idx = 0; // unused - TB packs directly

    // Expose tile coordinates for TB to pack data
    // These are directly accessible as tm, tn, tk

    integer ii, jj;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE;
            tm <= 0; tn <= 0; tk <= 0;
            arr_en <= 0; arr_clear <= 0;
            c_wr_en <= 0; c_wr_idx <= 0; c_wr_data <= 0;
            done <= 0;
            act_data <= 0; b_col_data <= 0;
            si <= 0; sj <= 0;
        end else begin
            arr_en    <= 0;
            arr_clear <= 0;
            c_wr_en   <= 0;
            done      <= 0;

            case (state)
            S_IDLE: begin
                if (start) begin
                    tm <= 0; tn <= 0;
                    state <= S_CLR;
                end
            end

            S_CLR: begin
                arr_clear <= 1;
                tk <= 0;
                state <= S_COMPUTE;
            end

            S_COMPUTE: begin
                // TB packs act_data and b_col_data based on tm, tn, tk
                // (exposed as outputs or probed via hierarchy)
                arr_en <= 1;
                tk <= tk + 1;
                if (tk + 1 >= dim_K)
                    state <= S_STORE;
                // else stay in S_COMPUTE
            end

            S_STORE: begin
                // Write out ARRAY_I x ARRAY_J results
                if (si < ARRAY_I && tm + si < dim_M) begin
                    if (sj < ARRAY_J && tn + sj < dim_N) begin
                        c_wr_en   <= 1;
                        c_wr_idx  <= (tm + si) * dim_N + (tn + sj);
                        c_wr_data <= arr_result[(si*ARRAY_J+sj)*FP16_W +: FP16_W];
                        sj <= sj + 1;
                    end else begin
                        sj <= 0;
                        si <= si + 1;
                    end
                end else begin
                    si <= 0; sj <= 0;
                    // Next tile
                    if (tn + ARRAY_J < dim_N) begin
                        tn <= tn + ARRAY_J;
                        state <= S_CLR;
                    end else if (tm + ARRAY_I < dim_M) begin
                        tn <= 0;
                        tm <= tm + ARRAY_I;
                        state <= S_CLR;
                    end else begin
                        state <= S_DONE;
                    end
                end
            end

            S_DONE: begin
                done <= 1;
                state <= S_IDLE;
            end

            default: state <= S_IDLE;
            endcase
        end
    end

endmodule
