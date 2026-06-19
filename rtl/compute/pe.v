// pe : one processing element of the FP16 systolic array (output-stationary).
// MACs the activation arriving from the left with the weight arriving from the
// top into an FP16 accumulator, and forwards both to the right / below (1-cycle
// hop -> the systolic skew). Pure FP16 (fp16_mul_f16 + fp16_add), no fp32.
`timescale 1ns/1ps
module pe (
    input  wire        clk,
    input  wire        clr,        // clear accumulator & pipeline regs
    input  wire        en,         // advance one MAC + hop
    input  wire [15:0] a_in,       // from left
    input  wire [15:0] w_in,       // from top
    output reg  [15:0] a_out,      // to right (registered)
    output reg  [15:0] w_out,      // to below (registered)
    output reg  [15:0] acc         // FP16 accumulator
);
    wire [15:0] prod, sum;
    fp16_mul_f16 u_mul (.a(a_in), .b(w_in), .y(prod));
    fp16_add     u_add (.a(acc),  .b(prod), .y(sum));

    always @(posedge clk) begin
        if (clr) begin
            acc <= 16'd0; a_out <= 16'd0; w_out <= 16'd0;
        end else if (en) begin
            acc   <= sum;          // acc + a_in*w_in   (fp16)
            a_out <= a_in;
            w_out <= w_in;
        end
    end
endmodule
