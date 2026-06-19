// fp32_recip_pipe : Newton-Raphson reciprocal for positive FP32 values.
//
// Based on the common floating-point reciprocal form:
//   D  = normalized divisor in [0.5, 1)
//   x0 = 48/17 - (32/17) * D
//   x_{n+1} = x_n * (2 - D * x_n)
//
// The output is x_N scaled by the original exponent. This block is intended
// for positive softmax denominators; zero returns +inf and inf returns +0.
`timescale 1ns/1ps
module fp32_recip_pipe (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        in_valid,
    input  wire [31:0] x,
    output reg         out_valid,
    output reg  [31:0] y
);
    localparam [31:0] C1  = 32'h4034B4B5; // 48/17
    localparam [31:0] C2N = 32'hBFF0F0F1; // -32/17
    localparam [31:0] TWO = 32'h40000000;

    localparam S_IDLE         = 5'd0;
    localparam S_SEED_MUL_W   = 5'd1;
    localparam S_SEED_MUL_C   = 5'd2;
    localparam S_SEED_ADD_W   = 5'd3;
    localparam S_SEED_ADD_C   = 5'd4;
    localparam S_ITER_MUL_I   = 5'd5;
    localparam S_ITER_MUL_W   = 5'd6;
    localparam S_ITER_MUL_C   = 5'd7;
    localparam S_ITER_ADD_W   = 5'd8;
    localparam S_ITER_ADD_C   = 5'd9;
    localparam S_ITER_UPD_W   = 5'd10;
    localparam S_ITER_UPD_C   = 5'd11;
    localparam S_SCALE_W      = 5'd12;
    localparam S_SCALE_C      = 5'd13;
    localparam S_DONE         = 5'd14;

    reg [4:0]  state;
    reg [1:0]  iter;
    reg [31:0] d_norm, scale, x_cur;

    reg        mul_valid, add_valid;
    reg [31:0] mul_a, mul_b, add_a, add_b;
    wire       mul_out_valid, add_out_valid;
    wire [31:0] mul_y, add_y;

    wire [7:0] x_exp = x[30:23];
    wire [7:0] scale_exp = 8'd253 - x_exp;
    wire x_zero = (x[30:0] == 31'd0);
    wire x_inf  = (x_exp == 8'hFF) && (x[22:0] == 23'd0);
    wire x_nan  = (x_exp == 8'hFF) && (x[22:0] != 23'd0);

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
            state<=S_IDLE; iter<=0; d_norm<=0; scale<=0; x_cur<=0;
            mul_valid<=0; add_valid<=0;
            mul_a<=0; mul_b<=0; add_a<=0; add_b<=0; out_valid<=0; y<=0;
        end else begin
            mul_valid<=0; add_valid<=0; out_valid<=0;
            case (state)
                S_IDLE: begin
                    if (in_valid) begin
                        if (x_zero) begin
                            y <= 32'h7F800000;
                            state <= S_DONE;
                        end else if (x_inf) begin
                            y <= 32'h00000000;
                            state <= S_DONE;
                        end else if (x_nan || x[31]) begin
                            y <= 32'h7FC00000;
                            state <= S_DONE;
                        end else begin
                            d_norm <= {1'b0, 8'd126, x[22:0]};
                            scale  <= {1'b0, scale_exp, 23'd0};
                            mul_a <= C2N;
                            mul_b <= {1'b0, 8'd126, x[22:0]};
                            mul_valid <= 1'b1;
                            state <= S_SEED_MUL_W;
                        end
                    end
                end

                S_SEED_MUL_W: begin
                    if (mul_out_valid)
                        state <= S_SEED_MUL_C;
                end

                S_SEED_MUL_C: begin
                    add_a <= C1;
                    add_b <= mul_y;
                    add_valid <= 1'b1;
                    state <= S_SEED_ADD_W;
                end

                S_SEED_ADD_W: begin
                    if (add_out_valid)
                        state <= S_SEED_ADD_C;
                end

                S_SEED_ADD_C: begin
                    x_cur <= add_y;
                    iter <= 2'd0;
                    state <= S_ITER_MUL_I;
                end

                S_ITER_MUL_I: begin
                    mul_a <= d_norm;
                    mul_b <= x_cur;
                    mul_valid <= 1'b1;
                    state <= S_ITER_MUL_W;
                end

                S_ITER_MUL_W: begin
                    if (mul_out_valid)
                        state <= S_ITER_MUL_C;
                end

                S_ITER_MUL_C: begin
                    add_a <= TWO;
                    add_b <= {~mul_y[31], mul_y[30:0]};
                    add_valid <= 1'b1;
                    state <= S_ITER_ADD_W;
                end

                S_ITER_ADD_W: begin
                    if (add_out_valid)
                        state <= S_ITER_ADD_C;
                end

                S_ITER_ADD_C: begin
                    mul_a <= x_cur;
                    mul_b <= add_y;
                    mul_valid <= 1'b1;
                    state <= S_ITER_UPD_W;
                end

                S_ITER_UPD_W: begin
                    if (mul_out_valid)
                        state <= S_ITER_UPD_C;
                end

                S_ITER_UPD_C: begin
                    x_cur <= mul_y;
                    if (iter == 2'd3) begin
                        mul_a <= mul_y;
                        mul_b <= scale;
                        mul_valid <= 1'b1;
                        state <= S_SCALE_W;
                    end else begin
                        iter <= iter + 2'd1;
                        state <= S_ITER_MUL_I;
                    end
                end

                S_SCALE_W: begin
                    if (mul_out_valid)
                        state <= S_SCALE_C;
                end

                S_SCALE_C: begin
                    y <= mul_y;
                    state <= S_DONE;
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
