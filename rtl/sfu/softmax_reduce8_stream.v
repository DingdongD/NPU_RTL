// softmax_reduce8_stream : stable FP16 softmax with 8-way denominator reduction.
//
// Max scan matches softmax.v. Denominator accumulation changes FP32 reduction
// order to 8 interleaved partial sums:
//   denom_part[k % 8] += exp_lut(fp16(x[k] - max))
//   denom = denom_part[0] + ... + denom_part[7]
// The final output pass is streamed as in softmax_stream.v.
`timescale 1ns/1ps
module softmax_reduce8_stream #(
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
    localparam S_IDLE       = 5'd0;
    localparam S_MAX        = 5'd1;
    localparam S_DEN_RUN    = 5'd2;
    localparam S_DEN_DRAIN  = 5'd3;
    localparam S_FOLD_ISSUE = 5'd4;
    localparam S_FOLD_WAIT  = 5'd5;
    localparam S_RSQ_I      = 5'd6;
    localparam S_RSQ_W      = 5'd7;
    localparam S_RECIP_I    = 5'd8;
    localparam S_RECIP_W    = 5'd9;
    localparam S_OUT_RUN    = 5'd10;
    localparam S_OUT_DRAIN  = 5'd11;
    localparam S_DONE       = 5'd12;

    localparam DSUB_TAG_TAP = 5;
    localparam DEN_TAG_TAP  = 5;

    reg [4:0]  state;
    reg [15:0] Kr, ki, den_out_count, out_count, elut_idx_r;
    reg [3:0]  fold_idx;
    reg [31:0] maxv, denom, recip, rs_r;
    reg [31:0] den_part [0:7];
    reg [2:0]  dsub_lane_t [0:6];
    reg [2:0]  den_lane_r;
    reg [2:0]  den_lane_t [0:6];
    reg        exp_valid_d;
    integer ti;

    wire [15:0] mem_idx = (ki < Kr) ? ki : (Kr - 16'd1);
    assign x_addr = {{(AW-16){1'b0}}, mem_idx};
    assign elut_addr = {{(AW-16){1'b0}}, elut_idx_r};

    wire [2:0] lane_now = ki[2:0];
    wire [31:0] den_lane_acc = den_part[den_lane_r];
    wire [31:0] fold_val = (fold_idx < 4'd8) ? den_part[fold_idx[2:0]] : 32'd0;

    wire [31:0] xf, ew;
    fp16_to_fp32 u_xf (.a(x_data), .y(xf));
    fp16_to_fp32 u_ew (.a(elut_data), .y(ew));

    reg        dsub_valid;
    reg [31:0] dsub_a, dsub_b;
    wire       dsub_out_valid;
    wire [31:0] dsub_y;
    fp32_add_pipe4 u_dsub (
        .clk(clk), .rst_n(rst_n), .in_valid(dsub_valid),
        .a(dsub_a), .b(dsub_b), .out_valid(dsub_out_valid), .y(dsub_y)
    );

    reg        den_valid;
    reg [31:0] den_a, den_b;
    wire       den_out_valid;
    wire [31:0] den_y;
    fp32_add_pipe4 u_den (
        .clk(clk), .rst_n(rst_n), .in_valid(den_valid),
        .a(den_a), .b(den_b), .out_valid(den_out_valid), .y(den_y)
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
    fp32_to_fp16 u_d16 (.a(dsub_y), .y(d16));
    fp32_to_fp16 u_y   (.a(mul_y), .y(y16));

    wire x_gt_max = (xf != maxv) &&
        ((xf[31] != maxv[31]) ? maxv[31]
         : (xf[31] ? (xf[30:0] < maxv[30:0])
                   : (xf[30:0] > maxv[30:0])));

    wire accept_den = (state == S_DEN_RUN) && (ki < Kr);
    wire in_den_phase = (state == S_DEN_RUN) || (state == S_DEN_DRAIN);
    wire dsub_den_fire = in_den_phase && dsub_out_valid;
    wire den_fire = in_den_phase && den_out_valid && (den_out_count < Kr);
    wire last_den = den_fire && (den_out_count == Kr - 16'd1);

    wire accept_out = (state == S_OUT_RUN) && (ki < Kr);
    wire in_output_phase = (state == S_OUT_RUN) || (state == S_OUT_DRAIN);
    wire dsub_out_fire = in_output_phase && dsub_out_valid;
    wire output_fire = in_output_phase && mul_out_valid && (out_count < Kr);
    wire last_output = output_fire && (out_count == Kr - 16'd1);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state<=S_IDLE; busy<=0; done<=0; y_we<=0;
            Kr<=0; ki<=0; den_out_count<=0; out_count<=0; elut_idx_r<=0; fold_idx<=0;
            maxv<=32'hFF800000; denom<=0; recip<=0; rs_r<=0; exp_valid_d<=0; den_lane_r<=0;
            dsub_valid<=0; dsub_a<=0; dsub_b<=0; den_valid<=0; den_a<=0; den_b<=0;
            mul_valid<=0; mul_a<=0; mul_b<=0; rs_valid<=0; rs_x<=0;
            y_addr<={AW{1'b0}}; y_data<=0;
            for (ti = 0; ti < 8; ti = ti + 1)
                den_part[ti]<=0;
            for (ti = 0; ti < 7; ti = ti + 1) begin
                dsub_lane_t[ti]<=0;
                den_lane_t[ti]<=0;
            end
        end else begin
            done<=0; y_we<=0; dsub_valid<=0; den_valid<=0; mul_valid<=0; rs_valid<=0;
            exp_valid_d<=dsub_den_fire || dsub_out_fire;

            for (ti = 6; ti > 0; ti = ti - 1) begin
                dsub_lane_t[ti]<=dsub_lane_t[ti-1];
                den_lane_t[ti]<=den_lane_t[ti-1];
            end
            dsub_lane_t[0]<=accept_den ? lane_now : 3'd0;
            den_lane_t[0]<=exp_valid_d ? den_lane_r : 3'd0;

            if (dsub_den_fire) begin
                elut_idx_r<=d16;
                den_lane_r<=dsub_lane_t[DSUB_TAG_TAP];
            end else if (dsub_out_fire) begin
                elut_idx_r<=d16;
            end

            if (exp_valid_d) begin
                if (in_den_phase) begin
                    den_a<=den_lane_acc;
                    den_b<=ew;
                    den_valid<=1'b1;
                end else if (in_output_phase) begin
                    mul_a<=ew;
                    mul_b<=recip;
                    mul_valid<=1'b1;
                end
            end

            if (den_fire) begin
                den_part[den_lane_t[DEN_TAG_TAP]]<=den_y;
                den_out_count<=den_out_count + 16'd1;
            end

            if (output_fire) begin
                y_we<=1'b1;
                y_addr<={{(AW-16){1'b0}}, out_count};
                y_data<=y16;
                out_count<=out_count + 16'd1;
            end

            case (state)
                S_IDLE: if (start) begin
                    Kr<=K; ki<=0; den_out_count<=0; out_count<=0; maxv<=32'hFF800000; denom<=0;
                    exp_valid_d<=0; fold_idx<=0;
                    for (ti = 0; ti < 8; ti = ti + 1)
                        den_part[ti]<=0;
                    busy<=1; state<=S_MAX;
                end

                S_MAX: begin
                    if (x_gt_max) maxv<=xf;
                    if (ki==Kr-16'd1) begin ki<=0; den_out_count<=0; state<=S_DEN_RUN; end
                    else ki<=ki+16'd1;
                end

                S_DEN_RUN: begin
                    if (accept_den) begin
                        dsub_a<=xf; dsub_b<={~maxv[31], maxv[30:0]}; dsub_valid<=1'b1;
                        if (ki == Kr - 16'd1)
                            state<=S_DEN_DRAIN;
                        ki<=ki+16'd1;
                    end
                end

                S_DEN_DRAIN: begin
                    if (last_den) begin
                        denom<=0; fold_idx<=0; exp_valid_d<=0; state<=S_FOLD_ISSUE;
                    end
                end

                S_FOLD_ISSUE: begin
                    den_a<=denom; den_b<=fold_val; den_valid<=1'b1; state<=S_FOLD_WAIT;
                end
                S_FOLD_WAIT: if (den_out_valid) begin
                    denom<=den_y;
                    if (fold_idx == 4'd7)
                        state<=S_RSQ_I;
                    else begin
                        fold_idx<=fold_idx + 4'd1;
                        state<=S_FOLD_ISSUE;
                    end
                end

                S_RSQ_I: begin rs_x<=denom; rs_valid<=1'b1; state<=S_RSQ_W; end
                S_RSQ_W: if (rs_out_valid) begin rs_r<=rs_y; state<=S_RECIP_I; end

                S_RECIP_I: begin mul_a<=rs_r; mul_b<=rs_r; mul_valid<=1'b1; state<=S_RECIP_W; end
                S_RECIP_W: if (mul_out_valid) begin
                    recip<=mul_y; ki<=0; out_count<=0; exp_valid_d<=0; state<=S_OUT_RUN;
                end

                S_OUT_RUN: begin
                    if (accept_out) begin
                        dsub_a<=xf;
                        dsub_b<={~maxv[31], maxv[30:0]};
                        dsub_valid<=1'b1;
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
