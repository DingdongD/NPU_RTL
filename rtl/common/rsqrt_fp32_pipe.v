// rsqrt_fp32_pipe : ASIC-oriented sequential/pipelined 1/sqrt(x).
// Reuses one fp32_mul_pipe3 and one fp32_add_pipe4 for the same operation chain
// as rsqrt_fp32: seed + three Newton-Raphson iterations.
`timescale 1ns/1ps
module rsqrt_fp32_pipe (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        in_valid,
    input  wire [31:0] x,
    output reg         out_valid,
    output reg  [31:0] y
);
    localparam [31:0] HALF   = 32'h3F000000;
    localparam [31:0] THREEH = 32'h3FC00000;

    localparam S_IDLE      = 5'd0;
    localparam S_WAIT_HALF = 5'd1;
    localparam S_MUL_YY    = 5'd2;
    localparam S_WAIT_YY   = 5'd3;
    localparam S_MUL_AT    = 5'd4;
    localparam S_WAIT_AT   = 5'd5;
    localparam S_ADD_AS    = 5'd6;
    localparam S_WAIT_AS   = 5'd7;
    localparam S_MUL_Y     = 5'd8;
    localparam S_WAIT_Y    = 5'd9;
    localparam S_DONE      = 5'd10;

    reg [4:0]  state;
    reg [1:0]  iter;
    reg [31:0] half_x, y_cur, yy, at;

    reg        mul_valid, add_valid;
    reg [31:0] mul_a, mul_b, add_a, add_b;
    wire       mul_out_valid, add_out_valid;
    wire [31:0] mul_y, add_y;

    fp32_mul_pipe3 u_mul (
        .clk(clk), .rst_n(rst_n), .in_valid(mul_valid),
        .a(mul_a), .b(mul_b), .out_valid(mul_out_valid), .y(mul_y)
    );

    fp32_add_pipe4 u_add (
        .clk(clk), .rst_n(rst_n), .in_valid(add_valid),
        .a(add_a), .b(add_b), .out_valid(add_out_valid), .y(add_y)
    );

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE;
            iter <= 2'd0;
            half_x <= 32'd0;
            y_cur <= 32'd0;
            yy <= 32'd0;
            at <= 32'd0;
            mul_valid <= 1'b0;
            add_valid <= 1'b0;
            mul_a <= 32'd0;
            mul_b <= 32'd0;
            add_a <= 32'd0;
            add_b <= 32'd0;
            out_valid <= 1'b0;
            y <= 32'd0;
        end else begin
            mul_valid <= 1'b0;
            add_valid <= 1'b0;
            out_valid <= 1'b0;

            case (state)
                S_IDLE: begin
                    if (in_valid) begin
                        y_cur <= 32'h5f3759df - {1'b0, x[31:1]};
                        mul_a <= HALF;
                        mul_b <= x;
                        mul_valid <= 1'b1;
                        state <= S_WAIT_HALF;
                    end
                end

                S_WAIT_HALF: begin
                    if (mul_out_valid) begin
                        half_x <= mul_y;
                        iter <= 2'd0;
                        state <= S_MUL_YY;
                    end
                end

                S_MUL_YY: begin
                    mul_a <= y_cur;
                    mul_b <= y_cur;
                    mul_valid <= 1'b1;
                    state <= S_WAIT_YY;
                end

                S_WAIT_YY: begin
                    if (mul_out_valid) begin
                        yy <= mul_y;
                        state <= S_MUL_AT;
                    end
                end

                S_MUL_AT: begin
                    mul_a <= half_x;
                    mul_b <= yy;
                    mul_valid <= 1'b1;
                    state <= S_WAIT_AT;
                end

                S_WAIT_AT: begin
                    if (mul_out_valid) begin
                        at <= mul_y;
                        state <= S_ADD_AS;
                    end
                end

                S_ADD_AS: begin
                    add_a <= THREEH;
                    add_b <= {~at[31], at[30:0]};
                    add_valid <= 1'b1;
                    state <= S_WAIT_AS;
                end

                S_WAIT_AS: begin
                    if (add_out_valid) begin
                        mul_a <= y_cur;
                        mul_b <= add_y;
                        mul_valid <= 1'b1;
                        state <= S_WAIT_Y;
                    end
                end

                S_WAIT_Y: begin
                    if (mul_out_valid) begin
                        y_cur <= mul_y;
                        if (iter == 2'd2) begin
                            y <= mul_y;
                            state <= S_DONE;
                        end else begin
                            iter <= iter + 2'd1;
                            state <= S_MUL_YY;
                        end
                    end
                end

                S_DONE: begin
                    out_valid <= 1'b1;
                    state <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
