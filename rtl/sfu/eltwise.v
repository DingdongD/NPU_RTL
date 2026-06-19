// eltwise : element-wise binary op over two length-K fp16 vectors.
//   mode=0 : residual add   y = fp16( fp32(a) + fp32(b) )   (correctly-rounded)
//   mode=1 : SwiGLU multiply y = fp16( a * b )
// Explicit valid waits around pipelined FP units for ASIC-friendly timing.
`timescale 1ns/1ps
module eltwise #(
    parameter AW = 32
) (
    input  wire          clk,
    input  wire          rst_n,
    input  wire          start,
    input  wire [15:0]   K,
    input  wire          mode,          // 0=add, 1=mul
    output wire [AW-1:0] a_addr,
    input  wire [15:0]   a_data,
    output wire [AW-1:0] b_addr,
    input  wire [15:0]   b_data,
    output reg           y_we,
    output reg  [AW-1:0] y_addr,
    output reg  [15:0]   y_data,
    output reg           busy,
    output reg           done
);
    localparam S_IDLE=2'd0, S_ISSUE=2'd1, S_WAIT=2'd2, S_DONE=2'd3;
    reg [1:0]  state;
    reg [15:0] Kr, ki;
    reg        mode_r;

    assign a_addr = ki;
    assign b_addr = ki;

    wire [31:0] af, bf;
    fp16_to_fp32 u_aw  (.a(a_data), .y(af));
    fp16_to_fp32 u_bw  (.a(b_data), .y(bf));

    reg        mul_valid;
    wire       mul_out_valid;
    wire [31:0] prod;
    fp16_mul_pipe3 u_mul (
        .clk(clk), .rst_n(rst_n), .in_valid(mul_valid),
        .a(a_data), .b(b_data), .out_valid(mul_out_valid), .y(prod)
    );

    reg        add_valid;
    wire       add_out_valid;
    wire [31:0] sum;
    fp32_add_pipe4 u_add (
        .clk(clk), .rst_n(rst_n), .in_valid(add_valid),
        .a(af), .b(bf), .out_valid(add_out_valid), .y(sum)
    );
    wire [31:0]  res = mode_r ? prod : sum;
    wire [15:0]  y16;
    fp32_to_fp16 u_y (.a(res), .y(y16));

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state<=S_IDLE; busy<=0; done<=0; y_we<=0; ki<=0; Kr<=0; mode_r<=0;
            mul_valid<=0; add_valid<=0;
            y_addr<={AW{1'b0}}; y_data<=0;
        end else begin
            done<=0; y_we<=0; mul_valid<=0; add_valid<=0;
            case (state)
                S_IDLE: if (start) begin
                    Kr<=K; mode_r<=mode; ki<=0; busy<=1; state<=S_ISSUE;
                end
                S_ISSUE: begin
                    if (mode_r) mul_valid<=1'b1;
                    else add_valid<=1'b1;
                    state<=S_WAIT;
                end
                S_WAIT: begin
                    if ((mode_r && mul_out_valid) || (!mode_r && add_out_valid)) begin
                        y_we<=1; y_addr<=ki; y_data<=y16;
                        if (ki==Kr-16'd1) state<=S_DONE;
                        else begin ki<=ki+16'd1; state<=S_ISSUE; end
                    end
                end
                S_DONE: begin busy<=0; done<=1; state<=S_IDLE; end
                default: state<=S_IDLE;
            endcase
        end
    end
endmodule
