`timescale 1ns/1ps

// ============================================================
// FP16 RMSNorm - high-frequency oriented 2-pass implementation
//   y[i] = x[i] * gamma[i] * rsqrt(mean(x^2) + eps)
//
// Compared with the previous draft, this version changes:
//   1) flat element buffer  -> beat-wise wide buffers x_buf/gamma_buf
//   2) Pass1 x^2 path      -> pipelined FP16 mul + fixed conversion + registered reduction
//   3) mean computation    -> fixed-point divide by N, then fixed48->FP16
//   4) eps + rsqrt         -> multi-cycle/stall-free sequence with pipelined FP units
//   5) Pass2 output        -> two FP16 mul pipelines with y_ready backpressure
//   6) tail handling       -> mask is delayed through the same valid/ready pipe as data
//
// Notes:
//   * Uses FTZ FP16 primitives: fp16_mul_pipe3_ftz (in fp16_mul.v)
//     and fp16_adder_pipe4_ftz (in fp16_adder.v).
//   * Uses SystemVerilog-style indexed part-selects/arrays; compile with -g2012 if using Icarus.
//   * Buffers are beat-wise: one memory word stores LANES FP16 values.
//     Because Pass1 and Pass2 do not overlap, one read/write port per buffer is enough.
// ============================================================
module fp16_rmsnorm #(
    parameter FP16_W  = 16,
    parameter LANES   = 8,
    parameter MAX_LEN = 512,
    parameter LEN_W   = 10,
    parameter [15:0] FP16_EPS = 16'h1400   // 2^-10 ~= 9.765625e-4
)(
    input  wire                       clk,
    input  wire                       rst_n,

    input  wire                       start,
    input  wire [LEN_W-1:0]           length,

    // Input stream: one beat contains LANES elements.
    input  wire                       x_valid,
    output wire                       x_ready,
    input  wire [LANES*FP16_W-1:0]    x_data,
    input  wire [LANES*FP16_W-1:0]    gamma_data,

    // Output stream: y_mask marks valid lanes on the final beat.
    output wire                       y_valid,
    input  wire                       y_ready,
    output wire [LANES*FP16_W-1:0]    y_data,
    output wire [LANES-1:0]           y_mask
);

    // This RTL assumes FP16_W=16 because the FP primitives are FP16.
    localparam BUF_DEPTH = (MAX_LEN + LANES - 1) / LANES;
    localparam BEAT_W    = $clog2(BUF_DEPTH + 1);
    localparam [LEN_W-1:0] MAX_LEN_VAL = MAX_LEN;

    localparam S_IDLE    = 3'd0;
    localparam S_PASS1   = 3'd1;
    localparam S_COMPUTE = 3'd2;
    localparam S_PASS2   = 3'd3;

    localparam C_DIV_START  = 3'd0;
    localparam C_DIV_WAIT   = 3'd1;
    localparam C_EPS_FIRE   = 3'd2;
    localparam C_EPS_WAIT   = 3'd3;
    localparam C_RSQ_FIRE   = 3'd4;
    localparam C_RSQ_WAIT   = 3'd5;

    reg [2:0]        state;
    reg [2:0]        compute_step;
    reg [LEN_W-1:0]  len_reg;
    reg [BEAT_W-1:0] num_beats;

    // ------------------------------------------------------------
    // Utility functions
    // ------------------------------------------------------------
    function [LEN_W-1:0] clamp_len;
        input [LEN_W-1:0] len_i;
        begin
            if (len_i == {LEN_W{1'b0}})
                clamp_len = {{(LEN_W-1){1'b0}}, 1'b1};
            else if (len_i > MAX_LEN_VAL)
                clamp_len = MAX_LEN_VAL;
            else
                clamp_len = len_i;
        end
    endfunction

    function [BEAT_W-1:0] ceil_beats;
        input [LEN_W-1:0] len_i;
        reg [LEN_W:0] tmp;
        begin
            tmp = {1'b0, len_i} + (LANES - 1);
            ceil_beats = tmp / LANES;
        end
    endfunction

    function [LANES-1:0] lane_mask_for_beat;
        input [LEN_W-1:0]  len_i;
        input [BEAT_W-1:0] beat_i;
        integer mi;
        reg [LEN_W:0] base;
        begin
            base = beat_i * LANES;
            for (mi = 0; mi < LANES; mi = mi + 1) begin
                lane_mask_for_beat[mi] = ((base + mi) < len_i) ? 1'b1 : 1'b0;
            end
        end
    endfunction

    wire [LEN_W-1:0]  start_len_eff   = clamp_len(length);
    wire [BEAT_W-1:0] start_num_beats = ceil_beats(start_len_eff);

    // ------------------------------------------------------------
    // Beat-wise buffers. One word stores LANES packed FP16 values.
    // ------------------------------------------------------------
    reg [LANES*FP16_W-1:0] x_buf     [0:BUF_DEPTH-1];
    reg [LANES*FP16_W-1:0] gamma_buf [0:BUF_DEPTH-1];

    // ------------------------------------------------------------
    // Pass1: accept x/gamma, buffer them, compute sum(x^2).
    // ------------------------------------------------------------
    reg [BEAT_W-1:0] p1_wr_ptr;
    reg [BEAT_W-1:0] p1_acc_count;

    wire [LANES-1:0] p1_in_mask = lane_mask_for_beat(len_reg, p1_wr_ptr);

    wire [LANES-1:0] sq_in_ready_vec;
    wire [LANES-1:0] sq_out_valid_vec;
    wire [15:0]      sq_out [0:LANES-1];

    wire             p1_mask_in_ready;
    wire             p1_mask_out_valid;
    wire [LANES-1:0] p1_mask_out;
    wire             p1_mask_busy;

    wire p1_can_accept = (state == S_PASS1) && (p1_wr_ptr < num_beats);
    wire p1_sq_ready_all = &sq_in_ready_vec;
    wire p1_x_fire = x_valid && x_ready;

    assign x_ready = p1_can_accept && p1_sq_ready_all && p1_mask_in_ready;

    // Delay the lane mask by the same 3-cycle latency as fp16_mul_pipe3_ftz.
    rv_delay_pipe #(
        .WIDTH (LANES),
        .STAGES(3)
    ) u_p1_mask_delay (
        .clk       (clk),
        .rst_n     (rst_n),
        .in_valid  (p1_x_fire),
        .in_ready  (p1_mask_in_ready),
        .in_data   (p1_in_mask),
        .out_valid (p1_mask_out_valid),
        .out_ready (1'b1),
        .out_data  (p1_mask_out),
        .busy      (p1_mask_busy)
    );

    genvar g;
    generate
        for (g = 0; g < LANES; g = g + 1) begin : P1_SQUARE
            wire [15:0] xi = x_data[g*FP16_W +: FP16_W];
            fp16_mul_pipe3_ftz u_sq (
                .clk       (clk),
                .rst_n     (rst_n),
                .in_valid  (p1_x_fire),
                .in_ready  (sq_in_ready_vec[g]),
                .a         (xi),
                .b         (xi),
                .out_valid (sq_out_valid_vec[g]),
                .out_ready (1'b1),
                .p         (sq_out[g])
            );
        end
    endgenerate

    wire p1_sq_valid = (&sq_out_valid_vec) && p1_mask_out_valid;

    wire [31:0] sq_fixed_comb [0:LANES-1];
    generate
        for (g = 0; g < LANES; g = g + 1) begin : P1_CVT
            fp16_to_fixed32 u_cvt (
                .fp16_in   (sq_out[g]),
                .fixed_out (sq_fixed_comb[g])
            );
        end
    endgenerate

    reg        p1_cvt_valid;
    reg [LANES-1:0] p1_cvt_mask;
    reg [31:0] p1_fixed_reg [0:LANES-1];

    reg        p1_sum_valid;
    reg [47:0] p1_lane_sum_reg;
    reg [47:0] p1_lane_sum_tmp;

    reg [47:0] acc_sum_sq;

    // ------------------------------------------------------------
    // Compute: mean_fixed = acc_sum_sq / len_reg; mean_fp16 + eps; rsqrt.
    // ------------------------------------------------------------
    wire div_start = (state == S_COMPUTE) && (compute_step == C_DIV_START) && div_ready;
    wire div_ready;
    wire div_valid;
    wire [47:0] div_quotient;

    uint_divider_iter #(
        .WIDTH(48),
        .DIV_W(LEN_W)
    ) u_mean_div (
        .clk      (clk),
        .rst_n    (rst_n),
        .start    (div_start),
        .dividend (acc_sum_sq),
        .divisor  (len_reg),
        .ready    (div_ready),
        .valid    (div_valid),
        .quotient (div_quotient)
    );

    reg [47:0] mean_fixed_reg;
    wire [15:0] mean_fp16;
    fixed48_to_fp16 u_mean2fp (
        .fixed_in (mean_fixed_reg),
        .fp16_out (mean_fp16)
    );

    wire eps_in_valid = (state == S_COMPUTE) && (compute_step == C_EPS_FIRE);
    wire eps_in_ready;
    wire eps_out_valid;
    wire [15:0] mean_eps_fp16;

    fp16_adder_pipe4_ftz u_eps_add (
        .clk       (clk),
        .rst_n     (rst_n),
        .in_valid  (eps_in_valid),
        .in_ready  (eps_in_ready),
        .a         (mean_fp16),
        .b         (FP16_EPS),
        .sub       (1'b0),
        .out_valid (eps_out_valid),
        .out_ready (1'b1),
        .s         (mean_eps_fp16)
    );

    reg [15:0] mean_eps_reg;
    wire rsqrt_in_ready;
    wire rsqrt_start = (state == S_COMPUTE) && (compute_step == C_RSQ_FIRE) && rsqrt_in_ready;
    wire rsqrt_out_valid;
    wire [15:0] rsqrt_out;

    fp16_rsqrt_seq_pipe u_rsqrt_seq (
        .clk       (clk),
        .rst_n     (rst_n),
        .in_valid  (rsqrt_start),
        .in_ready  (rsqrt_in_ready),
        .v_i       (mean_eps_reg),
        .out_valid (rsqrt_out_valid),
        .out_ready (1'b1),
        .y_o       (rsqrt_out)
    );

    reg [15:0] rsqrt_reg;

    // ------------------------------------------------------------
    // Pass2: y = x * gamma * rsqrt_reg.
    // Data pipeline: fp16_mul_pipe3_ftz + fp16_mul_pipe3_ftz = 6 cycles.
    // Mask pipeline: same 6-cycle stallable valid/ready pipe.
    // ------------------------------------------------------------
    reg [BEAT_W-1:0] p2_rd_ptr;

    wire [BEAT_W-1:0] p2_rd_eff = (p2_rd_ptr < num_beats) ? p2_rd_ptr :
                                  (num_beats != {BEAT_W{1'b0}} ? (num_beats - 1'b1) : {BEAT_W{1'b0}});

    wire [LANES*FP16_W-1:0] p2_x_word     = x_buf[p2_rd_eff];
    wire [LANES*FP16_W-1:0] p2_gamma_word = gamma_buf[p2_rd_eff];
    wire [LANES-1:0]        p2_in_mask    = lane_mask_for_beat(len_reg, p2_rd_ptr);

    wire [LANES-1:0] xg_in_ready_vec;
    wire [LANES-1:0] xg_out_valid_vec;
    wire [LANES-1:0] sc_in_ready_vec;
    wire [LANES-1:0] sc_out_valid_vec;
    wire [15:0]      xg_out [0:LANES-1];
    wire [15:0]      sc_out [0:LANES-1];

    wire xg_in_ready_all  = &xg_in_ready_vec;
    wire xg_out_valid_all = &xg_out_valid_vec;
    wire sc_in_ready_all  = &sc_in_ready_vec;
    wire sc_out_valid_all = &sc_out_valid_vec;

    wire p2_mask_in_ready;
    wire p2_mask_out_valid;
    wire [LANES-1:0] p2_mask_out;
    wire p2_mask_busy;

    wire p2_feed = (state == S_PASS2) &&
                   (p2_rd_ptr < num_beats) &&
                   xg_in_ready_all &&
                   p2_mask_in_ready;

    rv_delay_pipe #(
        .WIDTH (LANES),
        .STAGES(6)
    ) u_p2_mask_delay (
        .clk       (clk),
        .rst_n     (rst_n),
        .in_valid  (p2_feed),
        .in_ready  (p2_mask_in_ready),
        .in_data   (p2_in_mask),
        .out_valid (p2_mask_out_valid),
        .out_ready (y_ready),
        .out_data  (p2_mask_out),
        .busy      (p2_mask_busy)
    );

    generate
        for (g = 0; g < LANES; g = g + 1) begin : P2_MUL
            fp16_mul_pipe3_ftz u_xg (
                .clk       (clk),
                .rst_n     (rst_n),
                .in_valid  (p2_feed),
                .in_ready  (xg_in_ready_vec[g]),
                .a         (p2_x_word[g*FP16_W +: FP16_W]),
                .b         (p2_gamma_word[g*FP16_W +: FP16_W]),
                .out_valid (xg_out_valid_vec[g]),
                .out_ready (sc_in_ready_all),
                .p         (xg_out[g])
            );

            fp16_mul_pipe3_ftz u_scale (
                .clk       (clk),
                .rst_n     (rst_n),
                .in_valid  (xg_out_valid_all),
                .in_ready  (sc_in_ready_vec[g]),
                .a         (xg_out[g]),
                .b         (rsqrt_reg),
                .out_valid (sc_out_valid_vec[g]),
                .out_ready (y_ready),
                .p         (sc_out[g])
            );
        end
    endgenerate

    genvar yo;
    generate
        for (yo = 0; yo < LANES; yo = yo + 1) begin : PACK_Y
            assign y_data[yo*FP16_W +: FP16_W] = sc_out[yo];
        end
    endgenerate

    assign y_valid = sc_out_valid_all && p2_mask_out_valid;
    assign y_mask  = p2_mask_out;

    wire p2_done = (state == S_PASS2) &&
                   (p2_rd_ptr >= num_beats) &&
                   !p2_mask_busy;

    // ------------------------------------------------------------
    // Main sequential control
    // ------------------------------------------------------------
    integer ii;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state          <= S_IDLE;
            compute_step   <= C_DIV_START;
            len_reg        <= {LEN_W{1'b0}};
            num_beats      <= {BEAT_W{1'b0}};
            p1_wr_ptr      <= {BEAT_W{1'b0}};
            p1_acc_count   <= {BEAT_W{1'b0}};
            p1_cvt_valid   <= 1'b0;
            p1_cvt_mask    <= {LANES{1'b0}};
            p1_sum_valid   <= 1'b0;
            p1_lane_sum_reg <= 48'd0;
            acc_sum_sq     <= 48'd0;
            mean_fixed_reg <= 48'd0;
            mean_eps_reg   <= 16'h0000;
            rsqrt_reg      <= 16'h3C00;
            p2_rd_ptr      <= {BEAT_W{1'b0}};
            for (ii = 0; ii < LANES; ii = ii + 1)
                p1_fixed_reg[ii] <= 32'd0;
        end else begin
            // Default Pass1 post-square pipeline movement. It is harmless outside S_PASS1
            // because no new square outputs arrive once the square pipes are drained.
            p1_cvt_valid <= p1_sq_valid;
            if (p1_sq_valid) begin
                p1_cvt_mask <= p1_mask_out;
                for (ii = 0; ii < LANES; ii = ii + 1)
                    p1_fixed_reg[ii] <= sq_fixed_comb[ii];
            end

            p1_sum_valid <= p1_cvt_valid;
            if (p1_cvt_valid) begin
                p1_lane_sum_tmp = 48'd0;
                for (ii = 0; ii < LANES; ii = ii + 1) begin
                    if (p1_cvt_mask[ii])
                        p1_lane_sum_tmp = p1_lane_sum_tmp + {16'd0, p1_fixed_reg[ii]};
                end
                p1_lane_sum_reg <= p1_lane_sum_tmp;
            end

            case (state)
            // -------------------- IDLE --------------------
            S_IDLE: begin
                if (start) begin
                    len_reg        <= start_len_eff;
                    num_beats      <= start_num_beats;
                    p1_wr_ptr      <= {BEAT_W{1'b0}};
                    p1_acc_count   <= {BEAT_W{1'b0}};
                    acc_sum_sq     <= 48'd0;
                    p1_cvt_valid   <= 1'b0;
                    p1_sum_valid   <= 1'b0;
                    compute_step   <= C_DIV_START;
                    p2_rd_ptr      <= {BEAT_W{1'b0}};
                    state          <= S_PASS1;
                end
            end

            // -------------------- PASS1 --------------------
            S_PASS1: begin
                if (p1_x_fire) begin
                    x_buf[p1_wr_ptr]     <= x_data;
                    gamma_buf[p1_wr_ptr] <= gamma_data;
                    p1_wr_ptr            <= p1_wr_ptr + 1'b1;
                end

                if (p1_sum_valid) begin
                    acc_sum_sq   <= acc_sum_sq + p1_lane_sum_reg;
                    p1_acc_count <= p1_acc_count + 1'b1;

                    if ((p1_acc_count + 1'b1) >= num_beats && (p1_wr_ptr >= num_beats)) begin
                        state        <= S_COMPUTE;
                        compute_step <= C_DIV_START;
                    end
                end
            end

            // -------------------- COMPUTE --------------------
            S_COMPUTE: begin
                case (compute_step)
                C_DIV_START: begin
                    if (div_ready)
                        compute_step <= C_DIV_WAIT;
                end

                C_DIV_WAIT: begin
                    if (div_valid) begin
                        mean_fixed_reg <= div_quotient;
                        compute_step   <= C_EPS_FIRE;
                    end
                end

                C_EPS_FIRE: begin
                    if (eps_in_ready)
                        compute_step <= C_EPS_WAIT;
                end

                C_EPS_WAIT: begin
                    if (eps_out_valid) begin
                        mean_eps_reg <= mean_eps_fp16;
                        compute_step <= C_RSQ_FIRE;
                    end
                end

                C_RSQ_FIRE: begin
                    if (rsqrt_in_ready)
                        compute_step <= C_RSQ_WAIT;
                end

                C_RSQ_WAIT: begin
                    if (rsqrt_out_valid) begin
                        rsqrt_reg <= rsqrt_out;
                        p2_rd_ptr <= {BEAT_W{1'b0}};
                        state     <= S_PASS2;
                    end
                end

                default: compute_step <= C_DIV_START;
                endcase
            end

            // -------------------- PASS2 --------------------
            S_PASS2: begin
                if (p2_feed)
                    p2_rd_ptr <= p2_rd_ptr + 1'b1;

                if (p2_done)
                    state <= S_IDLE;
            end

            default: begin
                state <= S_IDLE;
            end
            endcase
        end
    end

endmodule

// ============================================================
// Generic stallable ready/valid delay pipe.
// STAGES must be >= 1.
// ============================================================
module rv_delay_pipe #(
    parameter WIDTH  = 8,
    parameter STAGES = 3
)(
    input  wire             clk,
    input  wire             rst_n,
    input  wire             in_valid,
    output wire             in_ready,
    input  wire [WIDTH-1:0] in_data,
    output wire             out_valid,
    input  wire             out_ready,
    output wire [WIDTH-1:0] out_data,
    output wire             busy
);
    reg [WIDTH-1:0] data_pipe  [0:STAGES-1];
    reg [STAGES-1:0] valid_pipe;
    wire [STAGES-1:0] ready_pipe;

    genvar i;
    generate
        for (i = 0; i < STAGES; i = i + 1) begin : READY_GEN
            if (i == STAGES-1) begin : LAST
                assign ready_pipe[i] = !valid_pipe[i] || out_ready;
            end else begin : MID
                assign ready_pipe[i] = !valid_pipe[i] || ready_pipe[i+1];
            end
        end
    endgenerate

    assign in_ready  = ready_pipe[0];
    assign out_valid = valid_pipe[STAGES-1];
    assign out_data  = data_pipe[STAGES-1];
    assign busy      = |valid_pipe;

    integer si;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_pipe <= {STAGES{1'b0}};
            for (si = 0; si < STAGES; si = si + 1)
                data_pipe[si] <= {WIDTH{1'b0}};
        end else begin
            for (si = STAGES-1; si >= 0; si = si - 1) begin
                if (ready_pipe[si]) begin
                    if (si == 0) begin
                        valid_pipe[si] <= in_valid;
                        if (in_valid)
                            data_pipe[si] <= in_data;
                    end else begin
                        valid_pipe[si] <= valid_pipe[si-1];
                        if (valid_pipe[si-1])
                            data_pipe[si] <= data_pipe[si-1];
                    end
                end
            end
        end
    end
endmodule

// ============================================================
// Iterative unsigned divider: quotient = dividend / divisor.
// One bit per cycle. Used once per RMSNorm vector, so latency is acceptable.
// ============================================================
module uint_divider_iter #(
    parameter WIDTH = 48,
    parameter DIV_W = 10
)(
    input  wire                 clk,
    input  wire                 rst_n,
    input  wire                 start,
    input  wire [WIDTH-1:0]     dividend,
    input  wire [DIV_W-1:0]     divisor,
    output wire                 ready,
    output reg                  valid,
    output reg  [WIDTH-1:0]     quotient
);
    localparam CNT_W = $clog2(WIDTH + 1);

    reg busy;
    reg [WIDTH-1:0] dividend_shreg;
    reg [WIDTH-1:0] quotient_next;
    reg [WIDTH:0]   rem;
    reg [WIDTH:0]   rem_shift;
    reg [WIDTH:0]   divisor_ext;
    reg [CNT_W-1:0] count;

    assign ready = !busy;

    always @(*) begin
        divisor_ext = {{(WIDTH+1-DIV_W){1'b0}}, divisor};
        rem_shift   = {rem[WIDTH-1:0], dividend_shreg[WIDTH-1]};
        quotient_next = quotient;
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            busy          <= 1'b0;
            valid         <= 1'b0;
            quotient      <= {WIDTH{1'b0}};
            dividend_shreg <= {WIDTH{1'b0}};
            rem           <= {(WIDTH+1){1'b0}};
            count         <= {CNT_W{1'b0}};
        end else begin
            valid <= 1'b0;
            if (start && !busy) begin
                if (divisor == {DIV_W{1'b0}}) begin
                    quotient <= {WIDTH{1'b1}};
                    valid    <= 1'b1;
                    busy     <= 1'b0;
                end else begin
                    busy           <= 1'b1;
                    dividend_shreg <= dividend;
                    quotient       <= {WIDTH{1'b0}};
                    rem            <= {(WIDTH+1){1'b0}};
                    count          <= WIDTH;
                end
            end else if (busy) begin
                dividend_shreg <= {dividend_shreg[WIDTH-2:0], 1'b0};
                if (rem_shift >= divisor_ext) begin
                    rem      <= rem_shift - divisor_ext;
                    quotient <= {quotient[WIDTH-2:0], 1'b1};
                end else begin
                    rem      <= rem_shift;
                    quotient <= {quotient[WIDTH-2:0], 1'b0};
                end

                if (count == {{(CNT_W-1){1'b0}}, 1'b1}) begin
                    busy  <= 1'b0;
                    valid <= 1'b1;
                end
                count <= count - 1'b1;
            end
        end
    end
endmodule

// ============================================================
// FP16 -> unsigned 32-bit fixed-point, Q16.16.
// Input is expected non-negative. Subnormal values are flushed to zero.
// ============================================================
module fp16_to_fixed32 (
    input  wire [15:0] fp16_in,
    output reg  [31:0] fixed_out
);
    wire [4:0]  exp_f  = fp16_in[14:10];
    wire [9:0]  frac_f = fp16_in[9:0];
    wire        is_special = &exp_f;
    wire        is_zero    = (exp_f == 5'd0);
    wire [10:0] mantissa11 = {1'b1, frac_f};

    always @(*) begin
        if (is_zero) begin
            fixed_out = 32'd0;
        end else if (is_special) begin
            fixed_out = 32'hFFFF_FFFF;
        end else if (exp_f >= 5'd9) begin
            if ((exp_f - 5'd9) > 5'd21)
                fixed_out = 32'hFFFF_FFFF;
            else
                fixed_out = {21'd0, mantissa11} << (exp_f - 5'd9);
        end else begin
            fixed_out = {21'd0, mantissa11} >> (5'd9 - exp_f);
        end
    end
endmodule

// ============================================================
// Unsigned Q16.16 fixed-point -> FP16, RNE rounding, FTZ output.
// ============================================================
module fixed48_to_fp16 (
    input  wire [47:0] fixed_in,
    output reg  [15:0] fp16_out
);
    reg [5:0] msb_pos;
    reg       found;
    integer k;

    reg signed [8:0] exp_biased;
    reg [5:0] shift_amt;
    reg [47:0] shifted;
    reg [10:0] mant11;
    reg guard_bit;
    reg sticky_bit;
    reg [11:0] mant_round;
    reg signed [8:0] exp_final;
    integer sk;

    always @(*) begin
        msb_pos = 6'd0;
        found   = 1'b0;
        for (k = 47; k >= 0; k = k - 1) begin
            if (!found && fixed_in[k]) begin
                msb_pos = k[5:0];
                found   = 1'b1;
            end
        end
    end

    always @(*) begin
        fp16_out   = 16'h0000;
        exp_biased = 9'sd0;
        shift_amt  = 6'd0;
        shifted    = 48'd0;
        mant11     = 11'd0;
        guard_bit  = 1'b0;
        sticky_bit = 1'b0;
        mant_round = 12'd0;
        exp_final  = 9'sd0;

        if (!found) begin
            fp16_out = 16'h0000;
        end else begin
            // Q16.16: bit msb_pos has value 2^(msb_pos-16).
            // FP16 biased exponent = (msb_pos - 16) + 15 = msb_pos - 1.
            exp_biased = $signed({3'b000, msb_pos}) - 9'sd1;

            if (msb_pos >= 6'd10) begin
                shift_amt = msb_pos - 6'd10;
                shifted   = fixed_in >> shift_amt;
                mant11    = shifted[10:0];

                if (shift_amt != 6'd0) begin
                    guard_bit = fixed_in[shift_amt - 1'b1];
                    sticky_bit = 1'b0;
                    for (sk = 0; sk < 48; sk = sk + 1) begin
                        if (sk < (shift_amt - 1'b1))
                            sticky_bit = sticky_bit | fixed_in[sk];
                    end
                end
            end else begin
                shifted = fixed_in << (6'd10 - msb_pos);
                mant11  = shifted[10:0];
            end

            mant_round = {1'b0, mant11} + {11'd0, (guard_bit & (sticky_bit | mant11[0]))};
            exp_final  = exp_biased + (mant_round[11] ? 9'sd1 : 9'sd0);

            if (exp_final >= 9'sd31)
                fp16_out = 16'h7C00;
            else if (exp_final <= 9'sd0)
                fp16_out = 16'h0000; // FTZ
            else if (mant_round[11])
                fp16_out = {1'b0, exp_final[4:0], 10'd0};
            else
                fp16_out = {1'b0, exp_final[4:0], mant_round[9:0]};
        end
    end
endmodule

// ============================================================
// Initial FP16 rsqrt estimate LUT.
// v must be non-negative. Special handling is also provided for robustness.
// ============================================================
module fp16_rsqrt_lut (
    input  wire [15:0] v,
    output wire [15:0] y0
);
    wire        v_sign = v[15];
    wire [4:0]  v_exp  = v[14:10];
    wire [9:0]  v_frac = v[9:0];
    wire        v_is_zero    = (v_exp == 5'd0) && (v_frac == 10'd0);
    wire        v_is_special = &v_exp;

    wire signed [5:0] e_signed = $signed({1'b0, v_exp}) - 6'sd15;
    wire              e_odd    = e_signed[0];

    reg [15:0] lut_even;
    reg [15:0] lut_odd;

    always @(*) begin
        case (v_frac[9:6])
            4'h0: begin lut_even = 16'h3C00; lut_odd = 16'h399A; end
            4'h1: begin lut_even = 16'h3BA0; lut_odd = 16'h3940; end
            4'h2: begin lut_even = 16'h3B60; lut_odd = 16'h38F0; end
            4'h3: begin lut_even = 16'h3B20; lut_odd = 16'h38A8; end
            4'h4: begin lut_even = 16'h3AE0; lut_odd = 16'h3868; end
            4'h5: begin lut_even = 16'h3AA0; lut_odd = 16'h3828; end
            4'h6: begin lut_even = 16'h3A68; lut_odd = 16'h37F0; end
            4'h7: begin lut_even = 16'h3A30; lut_odd = 16'h37B8; end
            4'h8: begin lut_even = 16'h3A00; lut_odd = 16'h3788; end
            4'h9: begin lut_even = 16'h39D0; lut_odd = 16'h3758; end
            4'hA: begin lut_even = 16'h39A0; lut_odd = 16'h3728; end
            4'hB: begin lut_even = 16'h3970; lut_odd = 16'h3700; end
            4'hC: begin lut_even = 16'h3948; lut_odd = 16'h36D8; end
            4'hD: begin lut_even = 16'h3920; lut_odd = 16'h36B0; end
            4'hE: begin lut_even = 16'h38F8; lut_odd = 16'h3690; end
            4'hF: begin lut_even = 16'h38D0; lut_odd = 16'h3668; end
            default: begin lut_even = 16'h3C00; lut_odd = 16'h399A; end
        endcase
    end

    wire [15:0] lut_sel = e_odd ? lut_odd : lut_even;
    wire [4:0]  lut_exp = lut_sel[14:10];
    wire signed [6:0] e_ext  = {e_signed[5], e_signed};
    wire signed [6:0] half_e = e_odd ? ((e_ext - 7'sd1) >>> 1) : (e_ext >>> 1);
    wire signed [6:0] adj_exp = $signed({2'b0, lut_exp}) - half_e;

    assign y0 = v_sign      ? 16'h7E00 :
                v_is_zero   ? 16'h7C00 :
                v_is_special ? 16'h0000 :
                (adj_exp <= 7'sd0)  ? 16'h0000 :
                (adj_exp >= 7'sd31) ? 16'h7BFF :
                {1'b0, adj_exp[4:0], lut_sel[9:0]};
endmodule

// ============================================================
// Sequential FP16 rsqrt using pipelined FP units.
//   y_{n+1} = y_n * (3 - v * y_n^2) * 0.5
// Two Newton iterations. One operation is issued at a time.
// ============================================================
module fp16_rsqrt_seq_pipe (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        in_valid,
    output wire        in_ready,
    input  wire [15:0] v_i,
    output reg         out_valid,
    input  wire        out_ready,
    output reg  [15:0] y_o
);
    localparam R_IDLE       = 5'd0;
    localparam R_MUL1_FIRE  = 5'd1;   // y*y
    localparam R_MUL1_WAIT  = 5'd2;
    localparam R_MUL2_FIRE  = 5'd3;   // v*y2
    localparam R_MUL2_WAIT  = 5'd4;
    localparam R_SUB1_FIRE  = 5'd5;   // 3 - v*y2
    localparam R_SUB1_WAIT  = 5'd6;
    localparam R_MUL3_FIRE  = 5'd7;   // y*corr
    localparam R_MUL3_WAIT  = 5'd8;
    localparam R_MUL4_FIRE  = 5'd9;   // *0.5
    localparam R_MUL4_WAIT  = 5'd10;
    localparam R_MUL5_FIRE  = 5'd11;  // y*y
    localparam R_MUL5_WAIT  = 5'd12;
    localparam R_MUL6_FIRE  = 5'd13;  // v*y2
    localparam R_MUL6_WAIT  = 5'd14;
    localparam R_SUB2_FIRE  = 5'd15;
    localparam R_SUB2_WAIT  = 5'd16;
    localparam R_MUL7_FIRE  = 5'd17;
    localparam R_MUL7_WAIT  = 5'd18;
    localparam R_MUL8_FIRE  = 5'd19;
    localparam R_MUL8_WAIT  = 5'd20;
    localparam R_DONE_HOLD  = 5'd21;

    localparam [15:0] FP16_THREE = 16'h4200;
    localparam [15:0] FP16_HALF  = 16'h3800;

    reg [4:0]  rstate;
    reg [15:0] v_reg;
    reg [15:0] y_reg;
    reg [15:0] tmp_reg;

    wire [15:0] y0_lut;
    fp16_rsqrt_lut u_lut (.v(v_i), .y0(y0_lut));

    wire [4:0]  v_exp  = v_i[14:10];
    wire [9:0]  v_frac = v_i[9:0];
    wire        v_sign = v_i[15];
    wire        v_is_zero = (v_exp == 5'd0) && (v_frac == 10'd0);
    wire        v_is_inf  = (v_exp == 5'h1f) && (v_frac == 10'd0);
    wire        v_is_nan  = (v_exp == 5'h1f) && (v_frac != 10'd0);

    assign in_ready = (rstate == R_IDLE) && (!out_valid || out_ready);

    reg [15:0] mul_a;
    reg [15:0] mul_b;
    always @(*) begin
        mul_a = 16'h0000;
        mul_b = 16'h0000;
        case (rstate)
            R_MUL1_FIRE: begin mul_a = y_reg;   mul_b = y_reg;      end
            R_MUL2_FIRE: begin mul_a = v_reg;   mul_b = tmp_reg;    end
            R_MUL3_FIRE: begin mul_a = y_reg;   mul_b = tmp_reg;    end
            R_MUL4_FIRE: begin mul_a = tmp_reg; mul_b = FP16_HALF;  end
            R_MUL5_FIRE: begin mul_a = y_reg;   mul_b = y_reg;      end
            R_MUL6_FIRE: begin mul_a = v_reg;   mul_b = tmp_reg;    end
            R_MUL7_FIRE: begin mul_a = y_reg;   mul_b = tmp_reg;    end
            R_MUL8_FIRE: begin mul_a = tmp_reg; mul_b = FP16_HALF;  end
            default: ;
        endcase
    end

    wire mul_fire_state = (rstate == R_MUL1_FIRE) || (rstate == R_MUL2_FIRE) ||
                          (rstate == R_MUL3_FIRE) || (rstate == R_MUL4_FIRE) ||
                          (rstate == R_MUL5_FIRE) || (rstate == R_MUL6_FIRE) ||
                          (rstate == R_MUL7_FIRE) || (rstate == R_MUL8_FIRE);
    wire mul_in_ready;
    wire mul_out_valid;
    wire [15:0] mul_out;

    fp16_mul_pipe3_ftz u_mul (
        .clk       (clk),
        .rst_n     (rst_n),
        .in_valid  (mul_fire_state),
        .in_ready  (mul_in_ready),
        .a         (mul_a),
        .b         (mul_b),
        .out_valid (mul_out_valid),
        .out_ready (1'b1),
        .p         (mul_out)
    );

    wire sub_fire_state = (rstate == R_SUB1_FIRE) || (rstate == R_SUB2_FIRE);
    wire sub_in_ready;
    wire sub_out_valid;
    wire [15:0] sub_out;

    fp16_adder_pipe4_ftz u_sub (
        .clk       (clk),
        .rst_n     (rst_n),
        .in_valid  (sub_fire_state),
        .in_ready  (sub_in_ready),
        .a         (FP16_THREE),
        .b         (tmp_reg),
        .sub       (1'b1),
        .out_valid (sub_out_valid),
        .out_ready (1'b1),
        .s         (sub_out)
    );

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rstate    <= R_IDLE;
            v_reg     <= 16'h0000;
            y_reg     <= 16'h0000;
            tmp_reg   <= 16'h0000;
            out_valid <= 1'b0;
            y_o       <= 16'h0000;
        end else begin
            if (out_valid && out_ready)
                out_valid <= 1'b0;

            case (rstate)
            R_IDLE: begin
                if (in_valid && in_ready) begin
                    if (v_sign || v_is_nan) begin
                        y_o       <= 16'h7E00;
                        out_valid <= 1'b1;
                    end else if (v_is_zero) begin
                        y_o       <= 16'h7C00;
                        out_valid <= 1'b1;
                    end else if (v_is_inf) begin
                        y_o       <= 16'h0000;
                        out_valid <= 1'b1;
                    end else begin
                        v_reg  <= v_i;
                        y_reg  <= y0_lut;
                        rstate <= R_MUL1_FIRE;
                    end
                end
            end

            R_MUL1_FIRE: if (mul_in_ready) rstate <= R_MUL1_WAIT;
            R_MUL1_WAIT: if (mul_out_valid) begin tmp_reg <= mul_out; rstate <= R_MUL2_FIRE; end
            R_MUL2_FIRE: if (mul_in_ready) rstate <= R_MUL2_WAIT;
            R_MUL2_WAIT: if (mul_out_valid) begin tmp_reg <= mul_out; rstate <= R_SUB1_FIRE; end
            R_SUB1_FIRE: if (sub_in_ready) rstate <= R_SUB1_WAIT;
            R_SUB1_WAIT: if (sub_out_valid) begin tmp_reg <= sub_out; rstate <= R_MUL3_FIRE; end
            R_MUL3_FIRE: if (mul_in_ready) rstate <= R_MUL3_WAIT;
            R_MUL3_WAIT: if (mul_out_valid) begin tmp_reg <= mul_out; rstate <= R_MUL4_FIRE; end
            R_MUL4_FIRE: if (mul_in_ready) rstate <= R_MUL4_WAIT;
            R_MUL4_WAIT: if (mul_out_valid) begin y_reg <= mul_out; rstate <= R_MUL5_FIRE; end

            R_MUL5_FIRE: if (mul_in_ready) rstate <= R_MUL5_WAIT;
            R_MUL5_WAIT: if (mul_out_valid) begin tmp_reg <= mul_out; rstate <= R_MUL6_FIRE; end
            R_MUL6_FIRE: if (mul_in_ready) rstate <= R_MUL6_WAIT;
            R_MUL6_WAIT: if (mul_out_valid) begin tmp_reg <= mul_out; rstate <= R_SUB2_FIRE; end
            R_SUB2_FIRE: if (sub_in_ready) rstate <= R_SUB2_WAIT;
            R_SUB2_WAIT: if (sub_out_valid) begin tmp_reg <= sub_out; rstate <= R_MUL7_FIRE; end
            R_MUL7_FIRE: if (mul_in_ready) rstate <= R_MUL7_WAIT;
            R_MUL7_WAIT: if (mul_out_valid) begin tmp_reg <= mul_out; rstate <= R_MUL8_FIRE; end
            R_MUL8_FIRE: if (mul_in_ready) rstate <= R_MUL8_WAIT;
            R_MUL8_WAIT: if (mul_out_valid) begin
                y_o       <= mul_out;
                out_valid <= 1'b1;
                rstate    <= R_DONE_HOLD;
            end

            R_DONE_HOLD: begin
                if (!out_valid || out_ready)
                    rstate <= R_IDLE;
            end

            default: rstate <= R_IDLE;
            endcase
        end
    end
endmodule

// ============================================================
// Combinational FP16 rsqrt (kept for testbench reference)
// ============================================================
module fp16_rsqrt (
    input  wire [15:0] v,
    output wire [15:0] rsqrt_out
);
    wire [4:0]  v_exp  = v[14:10];
    wire [9:0]  v_frac = v[9:0];
    wire        v_sign = v[15];
    wire        v_is_zero = (v_exp == 5'd0) && (v_frac == 10'd0);
    wire        v_is_inf  = (v_exp == 5'h1f) && (v_frac == 10'd0);
    wire        v_is_nan  = (v_exp == 5'h1f) && (v_frac != 10'd0);

    // Get initial y0 from LUT module
    wire [15:0] y0;
    fp16_rsqrt_lut u_lut (.v(v), .y0(y0));

    localparam [15:0] FP16_THREE = 16'h4200;
    localparam [15:0] FP16_HALF  = 16'h3800;

    // Newton iteration 1
    wire [15:0] y0_sq;
    fp16_mul u1a (.clk(1'b0),.rst_n(1'b1),.en(1'b0),.a(y0),.b(y0),.p_comb(y0_sq),.p(),.valid());
    wire [15:0] v_y0sq;
    fp16_mul u1b (.clk(1'b0),.rst_n(1'b1),.en(1'b0),.a(v),.b(y0_sq),.p_comb(v_y0sq),.p(),.valid());
    wire [15:0] c1;
    fp16_adder u1c (.clk(1'b0),.rst_n(1'b1),.en(1'b0),.a(FP16_THREE),.b(v_y0sq),.sub(1'b1),.s_comb(c1),.s(),.valid());
    wire [15:0] y0c;
    fp16_mul u1d (.clk(1'b0),.rst_n(1'b1),.en(1'b0),.a(y0),.b(c1),.p_comb(y0c),.p(),.valid());
    wire [15:0] y1;
    fp16_mul u1e (.clk(1'b0),.rst_n(1'b1),.en(1'b0),.a(y0c),.b(FP16_HALF),.p_comb(y1),.p(),.valid());

    // Newton iteration 2
    wire [15:0] y1_sq;
    fp16_mul u2a (.clk(1'b0),.rst_n(1'b1),.en(1'b0),.a(y1),.b(y1),.p_comb(y1_sq),.p(),.valid());
    wire [15:0] v_y1sq;
    fp16_mul u2b (.clk(1'b0),.rst_n(1'b1),.en(1'b0),.a(v),.b(y1_sq),.p_comb(v_y1sq),.p(),.valid());
    wire [15:0] c2;
    fp16_adder u2c (.clk(1'b0),.rst_n(1'b1),.en(1'b0),.a(FP16_THREE),.b(v_y1sq),.sub(1'b1),.s_comb(c2),.s(),.valid());
    wire [15:0] y1c;
    fp16_mul u2d (.clk(1'b0),.rst_n(1'b1),.en(1'b0),.a(y1),.b(c2),.p_comb(y1c),.p(),.valid());
    wire [15:0] y2;
    fp16_mul u2e (.clk(1'b0),.rst_n(1'b1),.en(1'b0),.a(y1c),.b(FP16_HALF),.p_comb(y2),.p(),.valid());

    assign rsqrt_out = v_is_zero ? 16'h7C00 :
                       v_is_inf  ? 16'h0000 :
                       v_is_nan  ? 16'h7E00 :
                       v_sign    ? 16'h7E00 :
                       y2;
endmodule
