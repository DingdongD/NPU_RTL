`timescale 1ns/1ps

// FP16 error compensation MAC: accumulates residual * dequantized_weight
// Uses FP16 multiply + FP16 accumulate
module fp16_error_mac #(
    parameter FP16_W = 16,
    parameter LANES  = 8
)(
    input  wire                      clk,
    input  wire                      rst_n,

    input  wire                      acc_clear,
    input  wire                      in_valid,

    // Residual is broadcast to all lanes
    input  wire [FP16_W-1:0]         residual_i,
    // One dequantized weight per lane
    input  wire [LANES*FP16_W-1:0]   w_fp16_packed_i,

    output reg                       out_valid,
    output reg  [LANES*FP16_W-1:0]   acc_packed_o
);

    reg [FP16_W-1:0] accum [0:LANES-1];

    genvar g;
    generate
        for (g = 0; g < LANES; g = g + 1) begin : mac_lane
            wire [FP16_W-1:0] w_val = w_fp16_packed_i[g*FP16_W +: FP16_W];

            // residual * weight
            wire [FP16_W-1:0] prod;
            fp16_mul u_mul (
                .clk(clk), .rst_n(rst_n), .en(1'b0),
                .a(residual_i), .b(w_val),
                .p_comb(prod), .p(), .valid()
            );

            // accum + prod
            wire [FP16_W-1:0] acc_next;
            fp16_adder u_add (
                .clk(clk), .rst_n(rst_n), .en(1'b0),
                .a(accum[g]), .b(prod), .sub(1'b0),
                .s_comb(acc_next), .s(), .valid()
            );

            always @(posedge clk or negedge rst_n) begin
                if (!rst_n)
                    accum[g] <= 16'h0;
                else if (acc_clear)
                    accum[g] <= 16'h0;
                else if (in_valid)
                    accum[g] <= acc_next;
            end
        end
    endgenerate

    // Output
    integer i;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_valid     <= 1'b0;
            acc_packed_o  <= {(LANES*FP16_W){1'b0}};
        end else begin
            out_valid <= in_valid;
            for (i = 0; i < LANES; i = i + 1)
                acc_packed_o[i*FP16_W +: FP16_W] <= accum[i];
        end
    end

endmodule
