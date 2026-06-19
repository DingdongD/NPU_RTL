`timescale 1ns/1ps

// FP16 Weight-Stationary Processing Element.
// Registered ASIC datapath: FP16 multiply pipeline followed by FP16 accumulator
// add pipeline. The accumulator feedback is exposed through in_ready.
module fp16_ws_pe #(
    parameter FP16_W = 16
)(
    input  wire                clk,
    input  wire                rst_n,
    input  wire [FP16_W-1:0]   act_in,
    input  wire [FP16_W-1:0]   b_in,
    input  wire                en,
    output wire                in_ready,
    input  wire                acc_clear,
    output reg  [FP16_W-1:0]   result,
    output reg                 result_valid
);
    localparam S_IDLE = 2'd0;
    localparam S_BUSY = 2'd1;

    reg [1:0] state;
    assign in_ready = (state == S_IDLE);
    wire accept = en & in_ready;

    wire [FP16_W-1:0] product;
    wire product_valid;
    fp16_mul_pipe3_ftz u_mul (
        .clk(clk), .rst_n(rst_n),
        .in_valid(accept), .in_ready(),
        .a(act_in), .b(b_in),
        .out_valid(product_valid), .out_ready(1'b1),
        .p(product)
    );

    wire [FP16_W-1:0] acc_next;
    wire acc_valid;
    fp16_adder_pipe4_ftz u_add (
        .clk(clk), .rst_n(rst_n),
        .in_valid(product_valid), .in_ready(),
        .a(result), .b(product), .sub(1'b0),
        .out_valid(acc_valid), .out_ready(1'b1),
        .s(acc_next)
    );

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE;
            result <= 16'h0000;
            result_valid <= 1'b0;
        end else begin
            result_valid <= 1'b0;
            if (acc_clear) begin
                state <= S_IDLE;
                result <= 16'h0000;
            end else begin
                if (accept)
                    state <= S_BUSY;
                if (acc_valid) begin
                    result <= acc_next;
                    result_valid <= 1'b1;
                    state <= S_IDLE;
                end
            end
        end
    end
endmodule
