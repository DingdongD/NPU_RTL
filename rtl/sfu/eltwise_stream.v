// eltwise_stream : high-throughput element-wise binary op.
//
// Same math contract as eltwise.v, but operands are registered before entering
// the pipelined FP unit so a new element can be issued every cycle.
`timescale 1ns/1ps
module eltwise_stream #(
    parameter AW = 32
) (
    input  wire          clk,
    input  wire          rst_n,
    input  wire          start,
    input  wire [15:0]   K,
    input  wire          mode,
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
    localparam S_IDLE  = 2'd0;
    localparam S_RUN   = 2'd1;
    localparam S_DRAIN = 2'd2;
    localparam S_DONE  = 2'd3;

    reg [1:0]  state;
    reg [15:0] Kr, ki, out_count;
    reg        mode_r;
    reg [15:0] a_r, b_r;

    wire [15:0] mem_idx = (ki < Kr) ? ki : (Kr - 16'd1);
    assign a_addr = {{(AW-16){1'b0}}, mem_idx};
    assign b_addr = {{(AW-16){1'b0}}, mem_idx};

    wire [31:0] af, bf;
    fp16_to_fp32 u_aw (.a(a_r), .y(af));
    fp16_to_fp32 u_bw (.a(b_r), .y(bf));

    reg        mul_valid;
    wire       mul_out_valid;
    wire [31:0] prod;
    fp16_mul_pipe3 u_mul (
        .clk(clk), .rst_n(rst_n), .in_valid(mul_valid),
        .a(a_r), .b(b_r), .out_valid(mul_out_valid), .y(prod)
    );

    reg        add_valid;
    wire       add_out_valid;
    wire [31:0] sum;
    fp32_add_pipe4 u_add (
        .clk(clk), .rst_n(rst_n), .in_valid(add_valid),
        .a(af), .b(bf), .out_valid(add_out_valid), .y(sum)
    );

    wire        pipe_out_valid = mode_r ? mul_out_valid : add_out_valid;
    wire [31:0] res = mode_r ? prod : sum;
    wire [15:0] y16;
    fp32_to_fp16 u_y (.a(res), .y(y16));

    wire accept_elem = (state == S_RUN) && (ki < Kr);
    wire in_output_phase = (state == S_RUN) || (state == S_DRAIN);
    wire output_fire = in_output_phase && pipe_out_valid && (out_count < Kr);
    wire last_output = output_fire && (out_count == Kr - 16'd1);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state<=S_IDLE; busy<=0; done<=0; y_we<=0; ki<=0; Kr<=0; out_count<=0; mode_r<=0;
            a_r<=0; b_r<=0; mul_valid<=0; add_valid<=0; y_addr<={AW{1'b0}}; y_data<=0;
        end else begin
            done<=0; y_we<=0; mul_valid<=0; add_valid<=0;

            if (output_fire) begin
                y_we<=1'b1;
                y_addr<={{(AW-16){1'b0}}, out_count};
                y_data<=y16;
                out_count<=out_count + 16'd1;
            end

            case (state)
                S_IDLE: if (start) begin
                    Kr<=K; mode_r<=mode; ki<=0; out_count<=0; busy<=1; state<=S_RUN;
                end

                S_RUN: begin
                    if (accept_elem) begin
                        a_r<=a_data;
                        b_r<=b_data;
                        if (mode_r) mul_valid<=1'b1;
                        else add_valid<=1'b1;
                        if (ki == Kr - 16'd1)
                            state<=S_DRAIN;
                        ki<=ki+16'd1;
                    end
                end

                S_DRAIN: begin
                    if (last_output)
                        state<=S_DONE;
                end

                S_DONE: begin busy<=0; done<=1; state<=S_IDLE; end
                default: state<=S_IDLE;
            endcase
        end
    end
endmodule
