`timescale 1ns/1ps

// Concatenates activation index and weight index into a CP LUT address
module concat_unit #(
    parameter A_IDX_W = 4,
    parameter W_IDX_W = 4
)(
    input  wire                         clk,
    input  wire                         rst_n,
    input  wire                         en,
    input  wire [A_IDX_W-1:0]           a_idx_i,
    input  wire [W_IDX_W-1:0]           w_idx_i,
    output reg  [A_IDX_W+W_IDX_W-1:0]  concat_idx_o
);
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            concat_idx_o <= {(A_IDX_W+W_IDX_W){1'b0}};
        else if (en)
            concat_idx_o <= {a_idx_i, w_idx_i};
    end
endmodule
