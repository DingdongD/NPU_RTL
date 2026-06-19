// argmax : scan N fp16 values, output the index of the maximum.
// Used for greedy next-token selection over the vocab logits.
//
// Semantics:
// - One input value is consumed per cycle from a combinational/read-through
//   memory interface at in_addr.
// - Ties keep the first index.
// - +0 and -0 compare equal.
// - Quiet/signaling NaNs are ignored. If every value is NaN or N is zero,
//   out_idx remains zero.
`timescale 1ns/1ps
module argmax #(
    parameter AW = 32
) (
    input  wire          clk,
    input  wire          rst_n,
    input  wire          start,
    input  wire [31:0]   N,            // vocab (151936) > 16 bits
    output wire [AW-1:0] in_addr,
    input  wire [15:0]   in_data,
    output reg  [31:0]   out_idx,
    output reg           busy,
    output reg           done
);
    localparam S_IDLE=2'd0, S_RUN=2'd1, S_DONE=2'd2;
    reg [1:0]  state;
    reg [31:0] Nr, i;
    reg [15:0] maxv;
    reg        max_valid;
    assign in_addr = i;

    function is_nan16;
        input [15:0] x;
        begin
            is_nan16 = (x[14:10] == 5'h1f) && (x[9:0] != 10'h000);
        end
    endfunction

    function is_zero16;
        input [15:0] x;
        begin
            is_zero16 = (x[14:0] == 15'h0000);
        end
    endfunction

    function fp16_gt;
        input [15:0] a;
        input [15:0] b;
        begin
            if (is_nan16(a) || is_nan16(b))
                fp16_gt = 1'b0;
            else if (is_zero16(a) && is_zero16(b))
                fp16_gt = 1'b0;
            else if (a[15] != b[15])
                fp16_gt = b[15];
            else if (a[15])
                fp16_gt = (a[14:0] < b[14:0]);
            else
                fp16_gt = (a[14:0] > b[14:0]);
        end
    endfunction

    wire data_is_valid = !is_nan16(in_data);
    wire take_data = data_is_valid && (!max_valid || fp16_gt(in_data, maxv));

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state<=S_IDLE; busy<=0; done<=0; i<=0; Nr<=0; maxv<=16'hFC00; out_idx<=0; max_valid<=0;
        end else begin
            done<=0;
            case (state)
                S_IDLE: if (start) begin
                    Nr<=N; i<=0; maxv<=16'hFC00; out_idx<=0; max_valid<=0;
                    if (N == 32'd0) begin
                        busy<=1'b1;
                        state<=S_DONE;
                    end else begin
                        busy<=1'b1;
                        state<=S_RUN;
                    end
                end
                S_RUN: begin
                    if (take_data) begin maxv<=in_data; out_idx<=i; max_valid<=1'b1; end
                    if (i==Nr-32'd1) state<=S_DONE; else i<=i+32'd1;
                end
                S_DONE: begin busy<=0; done<=1; state<=S_IDLE; end
                default: state<=S_IDLE;
            endcase
        end
    end
endmodule
