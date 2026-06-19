`timescale 1ns/1ps

// 32-input weighted-sum MAC tree for OASIS main branch reduction.
// Computes one accepted batch:
//   batch_sum = sum_j fp16(count[j]) * lut_val[j]
//   accum     = accum + batch_sum
// The FP16 multiply/add datapath is fully registered. Because the accumulator is
// a feedback dependency, this module exposes in_ready and accepts one batch at a
// time rather than pretending to sustain one feedback update per cycle.
module mac_tree32 #(
    parameter FP16_W  = 16,
    parameter COUNT_W = 16,
    parameter LANES   = 32
)(
    input  wire                       clk,
    input  wire                       rst_n,
    input  wire                       clear_i,
    input  wire                       in_valid,
    output wire                       in_ready,
    input  wire [LANES*COUNT_W-1:0]   count_packed_i,
    input  wire [LANES*FP16_W-1:0]    lut_val_packed_i,
    output reg                        out_valid,
    output reg  [FP16_W-1:0]          sum_o
);
    localparam S_IDLE = 2'd0;
    localparam S_BUSY = 2'd1;

    reg [1:0] state;
    assign in_ready = (state == S_IDLE);
    wire accept = in_valid & in_ready;

    wire [FP16_W-1:0] cnt_fp16 [0:LANES-1];
    wire [FP16_W-1:0] prod     [0:LANES-1];
    wire [LANES-1:0]  prod_valid;

    genvar g;
    generate
        for (g = 0; g < LANES; g = g + 1) begin : lane_mul
            int_to_fp16 #(.INT_W(COUNT_W)) u_i2f (
                .int_val (count_packed_i[g*COUNT_W +: COUNT_W]),
                .fp16_val(cnt_fp16[g])
            );

            fp16_mul_pipe3_ftz u_mul (
                .clk(clk), .rst_n(rst_n),
                .in_valid(accept), .in_ready(),
                .a(cnt_fp16[g]),
                .b(lut_val_packed_i[g*FP16_W +: FP16_W]),
                .out_valid(prod_valid[g]), .out_ready(1'b1),
                .p(prod[g])
            );
        end
    endgenerate

    wire prod_valid_all = &prod_valid;

    wire [FP16_W-1:0] l0 [0:15];
    wire [15:0]       l0_valid;
    generate
        for (g = 0; g < 16; g = g + 1) begin : add_l0
            fp16_adder_pipe4_ftz u_add (
                .clk(clk), .rst_n(rst_n),
                .in_valid(prod_valid_all), .in_ready(),
                .a(prod[2*g]), .b(prod[2*g+1]), .sub(1'b0),
                .out_valid(l0_valid[g]), .out_ready(1'b1),
                .s(l0[g])
            );
        end
    endgenerate

    wire l0_valid_all = &l0_valid;
    wire [FP16_W-1:0] l1 [0:7];
    wire [7:0]        l1_valid;
    generate
        for (g = 0; g < 8; g = g + 1) begin : add_l1
            fp16_adder_pipe4_ftz u_add (
                .clk(clk), .rst_n(rst_n),
                .in_valid(l0_valid_all), .in_ready(),
                .a(l0[2*g]), .b(l0[2*g+1]), .sub(1'b0),
                .out_valid(l1_valid[g]), .out_ready(1'b1),
                .s(l1[g])
            );
        end
    endgenerate

    wire l1_valid_all = &l1_valid;
    wire [FP16_W-1:0] l2 [0:3];
    wire [3:0]        l2_valid;
    generate
        for (g = 0; g < 4; g = g + 1) begin : add_l2
            fp16_adder_pipe4_ftz u_add (
                .clk(clk), .rst_n(rst_n),
                .in_valid(l1_valid_all), .in_ready(),
                .a(l1[2*g]), .b(l1[2*g+1]), .sub(1'b0),
                .out_valid(l2_valid[g]), .out_ready(1'b1),
                .s(l2[g])
            );
        end
    endgenerate

    wire l2_valid_all = &l2_valid;
    wire [FP16_W-1:0] l3 [0:1];
    wire [1:0]        l3_valid;
    generate
        for (g = 0; g < 2; g = g + 1) begin : add_l3
            fp16_adder_pipe4_ftz u_add (
                .clk(clk), .rst_n(rst_n),
                .in_valid(l2_valid_all), .in_ready(),
                .a(l2[2*g]), .b(l2[2*g+1]), .sub(1'b0),
                .out_valid(l3_valid[g]), .out_ready(1'b1),
                .s(l3[g])
            );
        end
    endgenerate

    wire l3_valid_all = &l3_valid;
    wire [FP16_W-1:0] tree_sum;
    wire              tree_valid;
    fp16_adder_pipe4_ftz u_add_final (
        .clk(clk), .rst_n(rst_n),
        .in_valid(l3_valid_all), .in_ready(),
        .a(l3[0]), .b(l3[1]), .sub(1'b0),
        .out_valid(tree_valid), .out_ready(1'b1),
        .s(tree_sum)
    );

    reg [FP16_W-1:0] accum;
    wire [FP16_W-1:0] accum_next;
    wire              accum_valid;
    fp16_adder_pipe4_ftz u_accum_add (
        .clk(clk), .rst_n(rst_n),
        .in_valid(tree_valid), .in_ready(),
        .a(accum), .b(tree_sum), .sub(1'b0),
        .out_valid(accum_valid), .out_ready(1'b1),
        .s(accum_next)
    );

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE;
            accum <= 16'h0000;
            sum_o <= 16'h0000;
            out_valid <= 1'b0;
        end else begin
            out_valid <= 1'b0;
            if (clear_i) begin
                state <= S_IDLE;
                accum <= 16'h0000;
                sum_o <= 16'h0000;
            end else begin
                if (accept)
                    state <= S_BUSY;
                if (accum_valid) begin
                    accum <= accum_next;
                    sum_o <= accum_next;
                    out_valid <= 1'b1;
                    state <= S_IDLE;
                end
            end
        end
    end
endmodule
