`timescale 1ns/1ps

// Orizuru16: 16-input dynamic top-k max/min detection unit
// Two-fold binary tournament tree with shared leaves
// Supports: load, init, pop max/min, maintain after pop
module orizuru16 #(
    parameter FP16_W        = 16,
    parameter N             = 16,
    parameter IDX_W         = 4,    // log2(N)
    parameter CHANNEL_IDX_W = 16
)(
    input  wire                      clk,
    input  wire                      rst_n,

    // Load N input values
    input  wire                      load_valid,
    input  wire [N*FP16_W-1:0]       x_packed_i,
    input  wire [CHANNEL_IDX_W-1:0]  base_idx_i,

    // Control
    input  wire                      start_init,
    output reg                       init_done,

    input  wire                      pop_max_req,
    input  wire                      pop_min_req,
    output reg                       pop_valid,
    output reg                       pop_is_max,
    output reg  [FP16_W-1:0]         pop_value_o,
    output reg  [CHANNEL_IDX_W-1:0]  pop_channel_idx_o,

    input  wire                      maintain_req,
    output reg                       maintain_done,

    // Current winners (for hierarchical forest)
    output wire [FP16_W-1:0]         current_max_o,
    output wire [CHANNEL_IDX_W-1:0]  current_max_idx_o,
    output wire [FP16_W-1:0]         current_min_o,
    output wire [CHANNEL_IDX_W-1:0]  current_min_idx_o
);

    // Leaves
    reg [FP16_W-1:0] leaf [0:N-1];
    reg              leaf_valid [0:N-1]; // mask

    // Tree selectors: 15 nodes for N=16, 4 levels
    // Node numbering: root=0, children of node i are 2i+1, 2i+2
    // Leaf node j connects to internal node (N-2+j) parent area
    // Actually for a 16-leaf tree: level 0 (root) = 1 node, level 1 = 2, level 2 = 4, level 3 = 8
    // Total internal = 15
    localparam NODES = N - 1; // 15
    localparam [4:0] NODES_M1_5 = NODES - 1; // 14, 5-bit for parent calc

    reg max_sel [0:NODES-1]; // 0=left child, 1=right child
    reg min_sel [0:NODES-1];

    // State machine
    localparam S_IDLE           = 4'd0;
    localparam S_LOAD           = 4'd1;
    localparam S_INIT_MAX       = 4'd2;
    localparam S_INIT_MIN       = 4'd3;
    localparam S_READY          = 4'd4;
    localparam S_POP_MAX        = 4'd5;
    localparam S_POP_MIN        = 4'd6;
    localparam S_MAINTAIN_MAX   = 4'd7;
    localparam S_MAINTAIN_MIN   = 4'd8;

    reg [3:0] state;
    reg [3:0] init_level; // current level being initialized (bottom-up)
    reg [3:0] init_node;  // node index within level
    reg [3:0] maint_level;

    // Base index for global channel computation
    reg [CHANNEL_IDX_W-1:0] base_idx_reg;

    // Trace path from root to leaf using selectors
    // Max tree: root winner path
    wire [IDX_W-1:0] max_leaf_idx;
    assign max_leaf_idx = {max_sel[0],
                           max_sel[max_sel[0] ? 2 : 1],
                           max_sel[max_sel[0] ? (max_sel[2] ? 6 : 5) : (max_sel[1] ? 4 : 3)],
                           max_sel[max_sel[0] ?
                                   (max_sel[2] ? (max_sel[6] ? 14 : 13) : (max_sel[5] ? 12 : 11)) :
                                   (max_sel[1] ? (max_sel[4] ? 10 : 9)  : (max_sel[3] ? 8  : 7))]};

    wire [IDX_W-1:0] min_leaf_idx;
    assign min_leaf_idx = {min_sel[0],
                           min_sel[min_sel[0] ? 2 : 1],
                           min_sel[min_sel[0] ? (min_sel[2] ? 6 : 5) : (min_sel[1] ? 4 : 3)],
                           min_sel[min_sel[0] ?
                                   (min_sel[2] ? (min_sel[6] ? 14 : 13) : (min_sel[5] ? 12 : 11)) :
                                   (min_sel[1] ? (min_sel[4] ? 10 : 9)  : (min_sel[3] ? 8  : 7))]};

    assign current_max_o     = leaf[max_leaf_idx];
    assign current_max_idx_o = base_idx_reg + {{(CHANNEL_IDX_W-IDX_W){1'b0}}, max_leaf_idx};
    assign current_min_o     = leaf[min_leaf_idx];
    assign current_min_idx_o = base_idx_reg + {{(CHANNEL_IDX_W-IDX_W){1'b0}}, min_leaf_idx};

    // Helper: compare two children of a node and set selector
    // For init, we process bottom-up level by level
    // node_idx -> left child = 2*node_idx+1, right child = 2*node_idx+2
    // Leaf indices: node_idx >= NODES means it's leaf (node_idx - NODES)

    // Get the "winner value" at a node for max/min tree by tracing selectors down
    // This is complex combinationally for arbitrary node; for init we do it level by level

    // Simplified approach: store winner values at each node
    reg [FP16_W-1:0]  max_winner [0:NODES-1];
    reg               max_winner_valid [0:NODES-1];
    reg [FP16_W-1:0]  min_winner [0:NODES-1];
    reg               min_winner_valid [0:NODES-1];

    // Compare function
    wire [FP16_W-1:0] left_val, right_val;
    wire              left_vld, right_vld;
    reg [3:0]         cur_node;

    // Get left/right child values
    wire [4:0] left_child  = {cur_node, 1'b0} + 5'd1;  // 2*cur_node + 1
    wire [4:0] right_child = {cur_node, 1'b0} + 5'd2;  // 2*cur_node + 2

    wire left_is_leaf  = (left_child >= NODES);
    wire right_is_leaf = (right_child >= NODES);

    // Mux to get child values depending on whether they're leaves or internal nodes
    wire [FP16_W-1:0] left_max_val  = left_is_leaf  ? leaf[left_child - NODES]  : max_winner[left_child];
    wire              left_max_vld  = left_is_leaf  ? leaf_valid[left_child - NODES] : max_winner_valid[left_child];
    wire [FP16_W-1:0] right_max_val = right_is_leaf ? leaf[right_child - NODES] : max_winner[right_child];
    wire              right_max_vld = right_is_leaf ? leaf_valid[right_child - NODES] : max_winner_valid[right_child];

    wire [FP16_W-1:0] left_min_val  = left_is_leaf  ? leaf[left_child - NODES]  : min_winner[left_child];
    wire              left_min_vld  = left_is_leaf  ? leaf_valid[left_child - NODES] : min_winner_valid[left_child];
    wire [FP16_W-1:0] right_min_val = right_is_leaf ? leaf[right_child - NODES] : min_winner[right_child];
    wire              right_min_vld = right_is_leaf ? leaf_valid[right_child - NODES] : min_winner_valid[right_child];

    // Comparator
    wire sel_right_max, sel_right_min, eq;
    fp16_minmax_cmp u_cmp (
        .a_i(left_max_val), .b_i(right_max_val),
        .a_valid_i(left_max_vld), .b_valid_i(right_max_vld),
        .select_right_for_max_o(sel_right_max),
        .select_right_for_min_o(),
        .equal_o(eq)
    );

    wire sel_right_min_w;
    fp16_minmax_cmp u_cmp_min (
        .a_i(left_min_val), .b_i(right_min_val),
        .a_valid_i(left_min_vld), .b_valid_i(right_min_vld),
        .select_right_for_max_o(),
        .select_right_for_min_o(sel_right_min_w),
        .equal_o()
    );

    // FSM
    integer ii;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE;
            init_done <= 1'b0;
            pop_valid <= 1'b0;
            maintain_done <= 1'b0;
            pop_is_max <= 1'b0;
            pop_value_o <= 16'h0;
            pop_channel_idx_o <= 0;
            base_idx_reg <= 0;
            cur_node <= 0;
            init_level <= 0;
            maint_level <= 0;
            for (ii = 0; ii < N; ii = ii + 1) begin
                leaf[ii] <= 16'h0;
                leaf_valid[ii] <= 1'b0;
            end
            for (ii = 0; ii < NODES; ii = ii + 1) begin
                max_sel[ii] <= 1'b0;
                min_sel[ii] <= 1'b0;
                max_winner[ii] <= 16'h0;
                max_winner_valid[ii] <= 1'b0;
                min_winner[ii] <= 16'h0;
                min_winner_valid[ii] <= 1'b0;
            end
        end else begin
            pop_valid <= 1'b0;
            init_done <= 1'b0;
            maintain_done <= 1'b0;

            case (state)
                S_IDLE: begin
                    if (load_valid) begin
                        base_idx_reg <= base_idx_i;
                        for (ii = 0; ii < N; ii = ii + 1) begin
                            leaf[ii] <= x_packed_i[ii*FP16_W +: FP16_W];
                            leaf_valid[ii] <= 1'b1;
                        end
                        state <= S_LOAD;
                    end
                end

                S_LOAD: begin
                    if (start_init) begin
                        // Start bottom-up init: process all NODES-1 down to 0
                        cur_node <= NODES - 1; // start at bottom-most internal node (14)
                        init_level <= 4'd3;
                        state <= S_INIT_MAX;
                    end
                end

                S_INIT_MAX: begin
                    // Process cur_node for max tree
                    max_sel[cur_node] <= sel_right_max;
                    max_winner[cur_node] <= sel_right_max ? right_max_val : left_max_val;
                    max_winner_valid[cur_node] <= sel_right_max ? right_max_vld : left_max_vld;

                    // Also do min tree in same pass
                    min_sel[cur_node] <= sel_right_min_w;
                    min_winner[cur_node] <= sel_right_min_w ? right_min_val : left_min_val;
                    min_winner_valid[cur_node] <= sel_right_min_w ? right_min_vld : left_min_vld;

                    // Advance to next node
                    if (cur_node == 4'd0) begin
                        // Done with all levels
                        init_done <= 1'b1;
                        state <= S_READY;
                    end else begin
                        cur_node <= cur_node - 4'd1;
                    end
                end

                S_READY: begin
                    if (pop_max_req) begin
                        pop_valid <= 1'b1;
                        pop_is_max <= 1'b1;
                        pop_value_o <= current_max_o;
                        pop_channel_idx_o <= current_max_idx_o;
                        // Mask the leaf
                        leaf_valid[max_leaf_idx] <= 1'b0;
                        // Start maintenance from the leaf's parent up to root
                        // Parent of leaf max_leaf_idx: (NODES + max_leaf_idx - 1) / 2
                        // Parent of leaf j: node (NODES_M1 + j) / 2
                        cur_node <= (NODES_M1_5 + {1'b0, max_leaf_idx}) >> 1;
                        maint_level <= 4'd0;
                        state <= S_MAINTAIN_MAX;
                    end else if (pop_min_req) begin
                        pop_valid <= 1'b1;
                        pop_is_max <= 1'b0;
                        pop_value_o <= current_min_o;
                        pop_channel_idx_o <= current_min_idx_o;
                        leaf_valid[min_leaf_idx] <= 1'b0;
                        cur_node <= (NODES_M1_5 + {1'b0, min_leaf_idx}) >> 1;
                        maint_level <= 4'd0;
                        state <= S_MAINTAIN_MIN;
                    end
                end

                S_MAINTAIN_MAX: begin
                    // Re-compare children of cur_node for both trees
                    max_sel[cur_node] <= sel_right_max;
                    max_winner[cur_node] <= sel_right_max ? right_max_val : left_max_val;
                    max_winner_valid[cur_node] <= sel_right_max ? right_max_vld : left_max_vld;

                    min_sel[cur_node] <= sel_right_min_w;
                    min_winner[cur_node] <= sel_right_min_w ? right_min_val : left_min_val;
                    min_winner_valid[cur_node] <= sel_right_min_w ? right_min_vld : left_min_vld;

                    if (cur_node == 4'd0) begin
                        maintain_done <= 1'b1;
                        state <= S_READY;
                    end else begin
                        cur_node <= (cur_node - 4'd1) >> 1; // move to parent
                    end
                end

                S_MAINTAIN_MIN: begin
                    max_sel[cur_node] <= sel_right_max;
                    max_winner[cur_node] <= sel_right_max ? right_max_val : left_max_val;
                    max_winner_valid[cur_node] <= sel_right_max ? right_max_vld : left_max_vld;

                    min_sel[cur_node] <= sel_right_min_w;
                    min_winner[cur_node] <= sel_right_min_w ? right_min_val : left_min_val;
                    min_winner_valid[cur_node] <= sel_right_min_w ? right_min_vld : left_min_vld;

                    if (cur_node == 4'd0) begin
                        maintain_done <= 1'b1;
                        state <= S_READY;
                    end else begin
                        cur_node <= (cur_node - 4'd1) >> 1;
                    end
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
