`timescale 1ns/1ps

// FP16 min/max comparator for Orizuru tree
// Handles masked inputs, tie-breaking (left child preferred)
module fp16_minmax_cmp (
    input  wire [15:0] a_i,
    input  wire [15:0] b_i,
    input  wire        a_valid_i,
    input  wire        b_valid_i,
    output wire        select_right_for_max_o,
    output wire        select_right_for_min_o,
    output wire        equal_o
);

    wire        a_sign = a_i[15];
    wire [4:0]  a_exp  = a_i[14:10];
    wire [9:0]  a_frac = a_i[9:0];
    wire        b_sign = b_i[15];
    wire [4:0]  b_exp  = b_i[14:10];
    wire [9:0]  b_frac = b_i[9:0];

    // Magnitude comparison (unsigned on {exp, frac})
    wire [14:0] a_mag = a_i[14:0];
    wire [14:0] b_mag = b_i[14:0];

    // Determine a > b for actual numeric value
    reg a_gt_b;
    always @(*) begin
        if (a_sign != b_sign) begin
            // +0 vs -0 treated as equal below
            a_gt_b = b_sign; // positive > negative
        end else if (!a_sign) begin
            // Both positive: larger magnitude is larger
            a_gt_b = (a_mag > b_mag);
        end else begin
            // Both negative: smaller magnitude is larger
            a_gt_b = (a_mag < b_mag);
        end
    end

    wire both_zero = (~|a_mag) & (~|b_mag);
    assign equal_o = (a_i == b_i) | both_zero;

    // For max tree: select right child as max winner
    // If a invalid, right wins. If b invalid, left wins.
    // On tie, select left (i.e., do NOT select right).
    wire a_wins_max = a_gt_b | equal_o; // tie -> left wins
    assign select_right_for_max_o = (!a_valid_i & b_valid_i) |
                                    (a_valid_i & b_valid_i & ~a_wins_max);

    // For min tree: select right child as min winner
    // a < b means a is the min -> don't select right. On tie, left wins.
    wire a_wins_min = (~a_gt_b) | equal_o;
    assign select_right_for_min_o = (!a_valid_i & b_valid_i) |
                                    (a_valid_i & b_valid_i & ~a_wins_min);

endmodule
