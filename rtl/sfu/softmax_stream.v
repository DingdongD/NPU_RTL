// softmax_stream : stable FP16 vector softmax with streaming output pass.
//
// Max and denominator reductions match softmax.v exactly. The final pass
// streams x-max through the add pipe, uses the exp LUT one cycle later, and
// keeps the reciprocal multiply pipe full.
`timescale 1ns/1ps
module softmax_stream #(
    parameter AW = 32
) (
    input  wire          clk,
    input  wire          rst_n,
    input  wire          start,
    input  wire [15:0]   K,
    output wire [AW-1:0] x_addr,
    input  wire [15:0]   x_data,
    output wire [AW-1:0] elut_addr,
    input  wire [15:0]   elut_data,
    output reg           y_we,
    output reg  [AW-1:0] y_addr,
    output reg  [15:0]   y_data,
    output reg           busy,
    output reg           done
);
    localparam S_IDLE       = 4'd0;
    localparam S_MAX        = 4'd1;
    localparam S_DSUB_DEN_I = 4'd2;
    localparam S_DSUB_DEN_W = 4'd3;
    localparam S_DEN_I      = 4'd4;
    localparam S_DEN_W      = 4'd5;
    localparam S_RSQ_I      = 4'd6;
    localparam S_RSQ_W      = 4'd7;
    localparam S_RECIP_I    = 4'd8;
    localparam S_RECIP_W    = 4'd9;
    localparam S_OUT_RUN    = 4'd10;
    localparam S_OUT_DRAIN  = 4'd11;
    localparam S_DONE       = 4'd12;

    reg [3:0]  state;
    reg [15:0] Kr, ki, out_count, elut_idx_r;
    reg [31:0] maxv, denom, recip, rs_r;
    reg        exp_valid_d;

    wire [15:0] mem_idx = (ki < Kr) ? ki : (Kr - 16'd1);
    assign x_addr = {{(AW-16){1'b0}}, mem_idx};
    assign elut_addr = {{(AW-16){1'b0}}, elut_idx_r};

    wire [31:0] xf, ew;
    fp16_to_fp32 u_xf (.a(x_data), .y(xf));
    fp16_to_fp32 u_ew (.a(elut_data), .y(ew));

    reg        add_valid;
    reg [31:0] add_a, add_b;
    wire       add_out_valid;
    wire [31:0] add_y;
    fp32_add_pipe4 u_add (
        .clk(clk), .rst_n(rst_n), .in_valid(add_valid),
        .a(add_a), .b(add_b), .out_valid(add_out_valid), .y(add_y)
    );

    reg        mul_valid;
    reg [31:0] mul_a, mul_b;
    wire       mul_out_valid;
    wire [31:0] mul_y;
    fp32_mul_pipe3 u_mul (
        .clk(clk), .rst_n(rst_n), .in_valid(mul_valid),
        .a(mul_a), .b(mul_b), .out_valid(mul_out_valid), .y(mul_y)
    );

    reg        rs_valid;
    reg [31:0] rs_x;
    wire       rs_out_valid;
    wire [31:0] rs_y;
    rsqrt_fp32_pipe u_rs (
        .clk(clk), .rst_n(rst_n), .in_valid(rs_valid),
        .x(rs_x), .out_valid(rs_out_valid), .y(rs_y)
    );

    wire [15:0] d16, y16;
    fp32_to_fp16 u_d16 (.a(add_y), .y(d16));
    fp32_to_fp16 u_y   (.a(mul_y), .y(y16));

    wire x_gt_max = (xf != maxv) &&
        ((xf[31] != maxv[31]) ? maxv[31]
         : (xf[31] ? (xf[30:0] < maxv[30:0])
                   : (xf[30:0] > maxv[30:0])));

    wire accept_out = (state == S_OUT_RUN) && (ki < Kr);
    wire in_output_phase = (state == S_OUT_RUN) || (state == S_OUT_DRAIN);
    wire dsub_out_fire = in_output_phase && add_out_valid;
    wire output_fire = in_output_phase && mul_out_valid && (out_count < Kr);
    wire last_output = output_fire && (out_count == Kr - 16'd1);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state<=S_IDLE; busy<=0; done<=0; y_we<=0;
            Kr<=0; ki<=0; out_count<=0; elut_idx_r<=0;
            maxv<=32'hFF800000; denom<=0; recip<=0; rs_r<=0; exp_valid_d<=0;
            add_valid<=0; add_a<=0; add_b<=0; mul_valid<=0; mul_a<=0; mul_b<=0;
            rs_valid<=0; rs_x<=0; y_addr<={AW{1'b0}}; y_data<=0;
        end else begin
            done<=0; y_we<=0; add_valid<=0; mul_valid<=0; rs_valid<=0;
            exp_valid_d<=dsub_out_fire;

            if (dsub_out_fire)
                elut_idx_r<=d16;

            if (exp_valid_d) begin
                mul_a<=ew;
                mul_b<=recip;
                mul_valid<=1'b1;
            end

            if (output_fire) begin
                y_we<=1'b1;
                y_addr<={{(AW-16){1'b0}}, out_count};
                y_data<=y16;
                out_count<=out_count + 16'd1;
            end

            case (state)
                S_IDLE: if (start) begin
                    Kr<=K; ki<=0; out_count<=0; maxv<=32'hFF800000; denom<=0;
                    exp_valid_d<=0; busy<=1; state<=S_MAX;
                end

                S_MAX: begin
                    if (x_gt_max) maxv<=xf;
                    if (ki==Kr-16'd1) begin ki<=0; denom<=0; state<=S_DSUB_DEN_I; end
                    else ki<=ki+16'd1;
                end

                S_DSUB_DEN_I: begin
                    add_a<=xf; add_b<={~maxv[31], maxv[30:0]}; add_valid<=1'b1;
                    state<=S_DSUB_DEN_W;
                end
                S_DSUB_DEN_W: if (add_out_valid) begin
                    elut_idx_r<=d16; state<=S_DEN_I;
                end

                S_DEN_I: begin
                    add_a<=denom; add_b<=ew; add_valid<=1'b1;
                    state<=S_DEN_W;
                end
                S_DEN_W: if (add_out_valid) begin
                    denom<=add_y;
                    if (ki==Kr-16'd1) begin ki<=0; state<=S_RSQ_I; end
                    else begin ki<=ki+16'd1; state<=S_DSUB_DEN_I; end
                end

                S_RSQ_I: begin rs_x<=denom; rs_valid<=1'b1; state<=S_RSQ_W; end
                S_RSQ_W: if (rs_out_valid) begin rs_r<=rs_y; state<=S_RECIP_I; end

                S_RECIP_I: begin mul_a<=rs_r; mul_b<=rs_r; mul_valid<=1'b1; state<=S_RECIP_W; end
                S_RECIP_W: if (mul_out_valid) begin
                    recip<=mul_y; ki<=0; out_count<=0; exp_valid_d<=0; state<=S_OUT_RUN;
                end

                S_OUT_RUN: begin
                    if (accept_out) begin
                        add_a<=xf;
                        add_b<={~maxv[31], maxv[30:0]};
                        add_valid<=1'b1;
                        if (ki == Kr - 16'd1)
                            state<=S_OUT_DRAIN;
                        ki<=ki+16'd1;
                    end
                end

                S_OUT_DRAIN: begin
                    if (last_output)
                        state<=S_DONE;
                end

                S_DONE: begin busy<=0; done<=1; state<=S_IDLE; end
                default: state<=S_IDLE;
            endcase
        end
    end
endmodule
