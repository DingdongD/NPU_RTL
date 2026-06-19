`timescale 1ns/1ps

// Activation non-uniform quantization: maps FP16 activation to nearest centroid index
// Uses precomputed boundaries with binary search (4 levels for W4A4)
module clustering_unit #(
    parameter FP16_W        = 16,
    parameter A_IDX_W       = 4,
    parameter ACT_CENTROIDS = (1 << A_IDX_W)  // 16
)(
    input  wire                      clk,
    input  wire                      rst_n,

    // Streaming interface
    input  wire                      in_valid,
    output wire                      in_ready,
    input  wire [FP16_W-1:0]         x_i,

    // Codebook configuration (loaded at layer/token start)
    input  wire                      cfg_load,
    input  wire [ACT_CENTROIDS*FP16_W-1:0]   centroid_packed_i,
    input  wire [(ACT_CENTROIDS-1)*FP16_W-1:0] boundary_packed_i,

    // Output
    output reg                       out_valid,
    input  wire                      out_ready,
    output reg  [A_IDX_W-1:0]        a_idx_o,
    output reg  [FP16_W-1:0]         q_x_o   // quantized value = centroid[a_idx]
);

    // State machine
    localparam S_IDLE      = 3'd0;
    localparam S_LOAD      = 3'd1;
    localparam S_COMPARE   = 3'd2;
    localparam S_OUTPUT    = 3'd3;

    reg [2:0] state;

    // Boundary and centroid storage
    reg [FP16_W-1:0] boundary  [0:ACT_CENTROIDS-2];
    reg [FP16_W-1:0] centroid  [0:ACT_CENTROIDS-1];

    // Binary search registers
    reg [A_IDX_W:0] lo, hi;
    reg [A_IDX_W:0] mid;
    reg [A_IDX_W-1:0] result_idx;
    reg [FP16_W-1:0]  x_reg;
    reg [2:0] level;

    assign in_ready = (state == S_IDLE) || (state == S_COMPARE && level == 0);

    // FP16 comparison: x < boundary[mid]
    // For FP16: handle sign, then magnitude
    wire [FP16_W-1:0] bound_val = boundary[mid[$clog2(ACT_CENTROIDS-1)-1:0]];

    wire x_sign = x_reg[15];
    wire b_sign = bound_val[15];
    wire [14:0] x_mag = x_reg[14:0];
    wire [14:0] b_mag = bound_val[14:0];

    reg x_lt_b;
    always @(*) begin
        if (x_sign != b_sign)
            x_lt_b = x_sign; // negative < positive
        else if (!x_sign)
            x_lt_b = (x_mag < b_mag);
        else
            x_lt_b = (x_mag > b_mag); // negative: larger magnitude is more negative
    end

    // Load codebook
    integer li;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (li = 0; li < ACT_CENTROIDS; li = li + 1) centroid[li] <= 16'h0;
            for (li = 0; li < ACT_CENTROIDS-1; li = li + 1) boundary[li] <= 16'h0;
        end else if (cfg_load) begin
            for (li = 0; li < ACT_CENTROIDS; li = li + 1)
                centroid[li] <= centroid_packed_i[li*FP16_W +: FP16_W];
            for (li = 0; li < ACT_CENTROIDS-1; li = li + 1)
                boundary[li] <= boundary_packed_i[li*FP16_W +: FP16_W];
        end
    end

    // FSM
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state      <= S_IDLE;
            out_valid  <= 1'b0;
            a_idx_o    <= {A_IDX_W{1'b0}};
            q_x_o      <= 16'h0;
            lo         <= 0;
            hi         <= 0;
            mid        <= 0;
            level      <= 0;
            result_idx <= 0;
            x_reg      <= 16'h0;
        end else begin
            case (state)
                S_IDLE: begin
                    out_valid <= 1'b0;
                    if (in_valid) begin
                        x_reg <= x_i;
                        lo    <= 0;
                        hi    <= ACT_CENTROIDS - 1;
                        mid   <= (ACT_CENTROIDS - 1) >> 1;
                        level <= A_IDX_W;
                        state <= S_COMPARE;
                    end
                end

                S_COMPARE: begin
                    if (level == 0) begin
                        result_idx <= lo[A_IDX_W-1:0];
                        state      <= S_OUTPUT;
                    end else begin
                        if (x_lt_b) begin
                            hi <= mid;
                        end else begin
                            lo <= mid + 1;
                        end
                        // Next mid
                        if (x_lt_b)
                            mid <= (lo + mid) >> 1;
                        else
                            mid <= (mid + 1 + hi) >> 1;
                        level <= level - 1;
                    end
                end

                S_OUTPUT: begin
                    a_idx_o   <= result_idx;
                    q_x_o     <= centroid[result_idx];
                    out_valid <= 1'b1;
                    if (out_ready) begin
                        out_valid <= 1'b0;
                        state     <= S_IDLE;
                    end
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
