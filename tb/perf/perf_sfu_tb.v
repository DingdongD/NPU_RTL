// Simulation-only SFU performance harness.
//
// Measures accepted start edge -> first y_we / last y_we / done edge cycles.
// The backing memories in this harness are combinational arrays, matching the
// existing golden TBs. For ASIC SRAM/ROM timing, add explicit read latency in
// the DUT or in a latency-aware memory wrapper and re-run this same harness.
`timescale 1ns/1ps

module perf_sfu_tb;
    localparam OP_SILU      = 0;
    localparam OP_RMSNORM   = 1;
    localparam OP_LAYERNORM = 2;
    localparam OP_ELTWISE   = 3;
    localparam OP_ROPE      = 4;
    localparam OP_SOFTMAX   = 5;
    localparam OP_EMBED     = 6;
    localparam OP_ARGMAX    = 7;
    localparam OP_PWL_FP    = 8;
    localparam OP_PWL_INT   = 9;
    localparam OP_PWL_FP_STREAM = 10;
    localparam OP_RMSNORM_STREAM = 11;
    localparam OP_LAYERNORM_STREAM = 12;
    localparam OP_ELTWISE_STREAM = 13;
    localparam OP_ROPE_STREAM = 14;
    localparam OP_SOFTMAX_STREAM = 15;
    localparam OP_RMSNORM_REDUCE8_STREAM = 16;
    localparam OP_LAYERNORM_REDUCE8_STREAM = 17;
    localparam OP_SOFTMAX_REDUCE8_STREAM = 18;
    localparam OP_SOFTMAX_POOL_REDUCE8_STREAM = 19;
    localparam OP_SOFTMAX_POOL4_REDUCE32_STREAM = 20;

    localparam MAX_K = 8192;

    reg clk = 1'b0;
    reg rst_n = 1'b0;
    always #5 clk = ~clk;

    integer op;
    integer k_arg;
    integer hd_arg;
    integer mode_arg;
    integer i;

    reg start = 1'b0;

    reg [15:0] xmem [0:MAX_K-1];
    reg [15:0] gmem [0:MAX_K-1];
    reg [15:0] bmem [0:MAX_K-1];
    reg [15:0] qmem [0:MAX_K-1];
    reg [15:0] cmem [0:(MAX_K/2)-1];
    reg [15:0] smem [0:(MAX_K/2)-1];
    reg [15:0] lut  [0:65535];
    reg [7:0]  xmem_i8 [0:MAX_K-1];

    wire silu_start = start && (op == OP_SILU);
    wire rms_start  = start && (op == OP_RMSNORM);
    wire ln_start   = start && (op == OP_LAYERNORM);
    wire elt_start  = start && (op == OP_ELTWISE);
    wire rope_start = start && (op == OP_ROPE);
    wire sm_start   = start && (op == OP_SOFTMAX);
    wire emb_start  = start && (op == OP_EMBED);
    wire arg_start  = start && (op == OP_ARGMAX);
    wire pwl_start  = start && (op == OP_PWL_FP);
    wire pwli_start = start && (op == OP_PWL_INT);
    wire pwls_start = start && (op == OP_PWL_FP_STREAM);
    wire rmss_start = start && (op == OP_RMSNORM_STREAM);
    wire lns_start  = start && (op == OP_LAYERNORM_STREAM);
    wire elts_start = start && (op == OP_ELTWISE_STREAM);
    wire ropes_start = start && (op == OP_ROPE_STREAM);
    wire sms_start = start && (op == OP_SOFTMAX_STREAM);
    wire rms8_start = start && (op == OP_RMSNORM_REDUCE8_STREAM);
    wire ln8_start = start && (op == OP_LAYERNORM_REDUCE8_STREAM);
    wire sm8_start = start && (op == OP_SOFTMAX_REDUCE8_STREAM);
    wire smp8_start = start && (op == OP_SOFTMAX_POOL_REDUCE8_STREAM);
    wire smp4_start = start && (op == OP_SOFTMAX_POOL4_REDUCE32_STREAM);

    wire [31:0] silu_x_addr, silu_lut_addr, silu_y_addr;
    wire [15:0] silu_y_data;
    wire silu_y_we, silu_busy, silu_done;
    silu u_silu (
        .clk(clk), .rst_n(rst_n), .start(silu_start), .K(k_arg[15:0]),
        .x_addr(silu_x_addr), .x_data(xmem[silu_x_addr[12:0]]),
        .lut_addr(silu_lut_addr), .lut_data(lut[silu_lut_addr[15:0]]),
        .y_we(silu_y_we), .y_addr(silu_y_addr), .y_data(silu_y_data),
        .busy(silu_busy), .done(silu_done)
    );

    wire [31:0] rms_x_addr, rms_g_addr, rms_y_addr;
    wire [15:0] rms_y_data;
    wire rms_y_we, rms_busy, rms_done;
    rmsnorm u_rms (
        .clk(clk), .rst_n(rst_n), .start(rms_start), .K(k_arg[15:0]),
        .inv_k(32'h3c800000), .eps(32'h358637bd),
        .x_addr(rms_x_addr), .x_data(xmem[rms_x_addr[12:0]]),
        .g_addr(rms_g_addr), .g_data(gmem[rms_g_addr[12:0]]),
        .y_we(rms_y_we), .y_addr(rms_y_addr), .y_data(rms_y_data),
        .busy(rms_busy), .done(rms_done)
    );

    wire [31:0] rmss_x_addr, rmss_g_addr, rmss_y_addr;
    wire [15:0] rmss_y_data;
    wire rmss_y_we, rmss_busy, rmss_done;
    rmsnorm_stream u_rmss (
        .clk(clk), .rst_n(rst_n), .start(rmss_start), .K(k_arg[15:0]),
        .inv_k(32'h3c800000), .eps(32'h358637bd),
        .x_addr(rmss_x_addr), .x_data(xmem[rmss_x_addr[12:0]]),
        .g_addr(rmss_g_addr), .g_data(gmem[rmss_g_addr[12:0]]),
        .y_we(rmss_y_we), .y_addr(rmss_y_addr), .y_data(rmss_y_data),
        .busy(rmss_busy), .done(rmss_done)
    );

    wire [31:0] rms8_x_addr, rms8_g_addr, rms8_y_addr;
    wire [15:0] rms8_y_data;
    wire rms8_y_we, rms8_busy, rms8_done;
    rmsnorm_reduce8_stream u_rms8 (
        .clk(clk), .rst_n(rst_n), .start(rms8_start), .K(k_arg[15:0]),
        .inv_k(32'h3c800000), .eps(32'h358637bd),
        .x_addr(rms8_x_addr), .x_data(xmem[rms8_x_addr[12:0]]),
        .g_addr(rms8_g_addr), .g_data(gmem[rms8_g_addr[12:0]]),
        .y_we(rms8_y_we), .y_addr(rms8_y_addr), .y_data(rms8_y_data),
        .busy(rms8_busy), .done(rms8_done)
    );

    wire [31:0] ln_x_addr, ln_g_addr, ln_b_addr, ln_y_addr;
    wire [15:0] ln_y_data;
    wire ln_y_we, ln_busy, ln_done;
    layernorm u_ln (
        .clk(clk), .rst_n(rst_n), .start(ln_start), .K(k_arg[15:0]),
        .inv_k(32'h3c800000), .eps(32'h358637bd),
        .x_addr(ln_x_addr), .x_data(xmem[ln_x_addr[12:0]]),
        .g_addr(ln_g_addr), .g_data(gmem[ln_g_addr[12:0]]),
        .b_addr(ln_b_addr), .b_data(bmem[ln_b_addr[12:0]]),
        .y_we(ln_y_we), .y_addr(ln_y_addr), .y_data(ln_y_data),
        .busy(ln_busy), .done(ln_done)
    );

    wire [31:0] lns_x_addr, lns_g_addr, lns_b_addr, lns_y_addr;
    wire [15:0] lns_y_data;
    wire lns_y_we, lns_busy, lns_done;
    layernorm_stream u_lns (
        .clk(clk), .rst_n(rst_n), .start(lns_start), .K(k_arg[15:0]),
        .inv_k(32'h3c800000), .eps(32'h358637bd),
        .x_addr(lns_x_addr), .x_data(xmem[lns_x_addr[12:0]]),
        .g_addr(lns_g_addr), .g_data(gmem[lns_g_addr[12:0]]),
        .b_addr(lns_b_addr), .b_data(bmem[lns_b_addr[12:0]]),
        .y_we(lns_y_we), .y_addr(lns_y_addr), .y_data(lns_y_data),
        .busy(lns_busy), .done(lns_done)
    );

    wire [31:0] ln8_x_addr, ln8_g_addr, ln8_b_addr, ln8_y_addr;
    wire [15:0] ln8_y_data;
    wire ln8_y_we, ln8_busy, ln8_done;
    layernorm_reduce8_stream u_ln8 (
        .clk(clk), .rst_n(rst_n), .start(ln8_start), .K(k_arg[15:0]),
        .inv_k(32'h3c800000), .eps(32'h358637bd),
        .x_addr(ln8_x_addr), .x_data(xmem[ln8_x_addr[12:0]]),
        .g_addr(ln8_g_addr), .g_data(gmem[ln8_g_addr[12:0]]),
        .b_addr(ln8_b_addr), .b_data(bmem[ln8_b_addr[12:0]]),
        .y_we(ln8_y_we), .y_addr(ln8_y_addr), .y_data(ln8_y_data),
        .busy(ln8_busy), .done(ln8_done)
    );

    wire [31:0] elt_a_addr, elt_b_addr, elt_y_addr;
    wire [15:0] elt_y_data;
    wire elt_y_we, elt_busy, elt_done;
    eltwise u_elt (
        .clk(clk), .rst_n(rst_n), .start(elt_start), .K(k_arg[15:0]),
        .mode(mode_arg[0]),
        .a_addr(elt_a_addr), .a_data(xmem[elt_a_addr[12:0]]),
        .b_addr(elt_b_addr), .b_data(gmem[elt_b_addr[12:0]]),
        .y_we(elt_y_we), .y_addr(elt_y_addr), .y_data(elt_y_data),
        .busy(elt_busy), .done(elt_done)
    );

    wire [31:0] elts_a_addr, elts_b_addr, elts_y_addr;
    wire [15:0] elts_y_data;
    wire elts_y_we, elts_busy, elts_done;
    eltwise_stream u_elts (
        .clk(clk), .rst_n(rst_n), .start(elts_start), .K(k_arg[15:0]),
        .mode(mode_arg[0]),
        .a_addr(elts_a_addr), .a_data(xmem[elts_a_addr[12:0]]),
        .b_addr(elts_b_addr), .b_data(gmem[elts_b_addr[12:0]]),
        .y_we(elts_y_we), .y_addr(elts_y_addr), .y_data(elts_y_data),
        .busy(elts_busy), .done(elts_done)
    );

    wire [31:0] rope_qa_addr, rope_qb_addr, rope_cs_addr, rope_y_addr;
    wire [15:0] rope_y_data;
    wire rope_y_we, rope_busy, rope_done;
    rope u_rope (
        .clk(clk), .rst_n(rst_n), .start(rope_start), .HD(hd_arg[15:0]),
        .qa_addr(rope_qa_addr), .qa_data(qmem[rope_qa_addr[12:0]]),
        .qb_addr(rope_qb_addr), .qb_data(qmem[rope_qb_addr[12:0]]),
        .cs_addr(rope_cs_addr), .cos_data(cmem[rope_cs_addr[11:0]]),
        .sin_data(smem[rope_cs_addr[11:0]]),
        .y_we(rope_y_we), .y_addr(rope_y_addr), .y_data(rope_y_data),
        .busy(rope_busy), .done(rope_done)
    );

    wire [31:0] ropes_qa_addr, ropes_qb_addr, ropes_cs_addr, ropes_y_addr;
    wire [15:0] ropes_y_data;
    wire ropes_y_we, ropes_busy, ropes_done;
    rope_stream u_ropes (
        .clk(clk), .rst_n(rst_n), .start(ropes_start), .HD(hd_arg[15:0]),
        .qa_addr(ropes_qa_addr), .qa_data(qmem[ropes_qa_addr[12:0]]),
        .qb_addr(ropes_qb_addr), .qb_data(qmem[ropes_qb_addr[12:0]]),
        .cs_addr(ropes_cs_addr), .cos_data(cmem[ropes_cs_addr[11:0]]),
        .sin_data(smem[ropes_cs_addr[11:0]]),
        .y_we(ropes_y_we), .y_addr(ropes_y_addr), .y_data(ropes_y_data),
        .busy(ropes_busy), .done(ropes_done)
    );

    wire [31:0] sm_x_addr, sm_lut_addr, sm_y_addr;
    wire [15:0] sm_y_data;
    wire sm_y_we, sm_busy, sm_done;
    softmax u_softmax (
        .clk(clk), .rst_n(rst_n), .start(sm_start), .K(k_arg[15:0]),
        .x_addr(sm_x_addr), .x_data(xmem[sm_x_addr[12:0]]),
        .elut_addr(sm_lut_addr), .elut_data(lut[sm_lut_addr[15:0]]),
        .y_we(sm_y_we), .y_addr(sm_y_addr), .y_data(sm_y_data),
        .busy(sm_busy), .done(sm_done)
    );

    wire [31:0] sms_x_addr, sms_lut_addr, sms_y_addr;
    wire [15:0] sms_y_data;
    wire sms_y_we, sms_busy, sms_done;
    softmax_stream u_softmaxs (
        .clk(clk), .rst_n(rst_n), .start(sms_start), .K(k_arg[15:0]),
        .x_addr(sms_x_addr), .x_data(xmem[sms_x_addr[12:0]]),
        .elut_addr(sms_lut_addr), .elut_data(lut[sms_lut_addr[15:0]]),
        .y_we(sms_y_we), .y_addr(sms_y_addr), .y_data(sms_y_data),
        .busy(sms_busy), .done(sms_done)
    );

    wire [31:0] sm8_x_addr, sm8_lut_addr, sm8_y_addr;
    wire [15:0] sm8_y_data;
    wire sm8_y_we, sm8_busy, sm8_done;
    softmax_reduce8_stream u_softmax8 (
        .clk(clk), .rst_n(rst_n), .start(sm8_start), .K(k_arg[15:0]),
        .x_addr(sm8_x_addr), .x_data(xmem[sm8_x_addr[12:0]]),
        .elut_addr(sm8_lut_addr), .elut_data(lut[sm8_lut_addr[15:0]]),
        .y_we(sm8_y_we), .y_addr(sm8_y_addr), .y_data(sm8_y_data),
        .busy(sm8_busy), .done(sm8_done)
    );

    wire [31:0] smp8_x_addr, smp8_v_addr, smp8_lut_addr, smp8_y_addr;
    wire [15:0] smp8_y_data;
    wire smp8_y_we, smp8_busy, smp8_done;
    softmax_pool_reduce8_stream u_softmax_pool8 (
        .clk(clk), .rst_n(rst_n), .start(smp8_start), .K(k_arg[15:0]),
        .x_addr(smp8_x_addr), .x_data(xmem[smp8_x_addr[12:0]]),
        .v_addr(smp8_v_addr), .v_data(gmem[smp8_v_addr[12:0]]),
        .elut_addr(smp8_lut_addr), .elut_data(lut[smp8_lut_addr[15:0]]),
        .y_we(smp8_y_we), .y_addr(smp8_y_addr), .y_data(smp8_y_data),
        .busy(smp8_busy), .done(smp8_done)
    );

    wire [31:0] smp4_x0_addr, smp4_x1_addr, smp4_x2_addr, smp4_x3_addr;
    wire [31:0] smp4_v0_addr, smp4_v1_addr, smp4_v2_addr, smp4_v3_addr;
    wire [31:0] smp4_e0_addr, smp4_e1_addr, smp4_e2_addr, smp4_e3_addr, smp4_y_addr;
    wire [15:0] smp4_y_data;
    wire smp4_y_we, smp4_busy, smp4_done;
    softmax_pool4_reduce32_stream u_softmax_pool4 (
        .clk(clk), .rst_n(rst_n), .start(smp4_start), .K(k_arg[15:0]),
        .x0_addr(smp4_x0_addr), .x1_addr(smp4_x1_addr), .x2_addr(smp4_x2_addr), .x3_addr(smp4_x3_addr),
        .x0_data(xmem[smp4_x0_addr[12:0]]), .x1_data(xmem[smp4_x1_addr[12:0]]),
        .x2_data(xmem[smp4_x2_addr[12:0]]), .x3_data(xmem[smp4_x3_addr[12:0]]),
        .v0_addr(smp4_v0_addr), .v1_addr(smp4_v1_addr), .v2_addr(smp4_v2_addr), .v3_addr(smp4_v3_addr),
        .v0_data(gmem[smp4_v0_addr[12:0]]), .v1_data(gmem[smp4_v1_addr[12:0]]),
        .v2_data(gmem[smp4_v2_addr[12:0]]), .v3_data(gmem[smp4_v3_addr[12:0]]),
        .elut0_addr(smp4_e0_addr), .elut1_addr(smp4_e1_addr), .elut2_addr(smp4_e2_addr), .elut3_addr(smp4_e3_addr),
        .elut0_data(lut[smp4_e0_addr[15:0]]), .elut1_data(lut[smp4_e1_addr[15:0]]),
        .elut2_data(lut[smp4_e2_addr[15:0]]), .elut3_data(lut[smp4_e3_addr[15:0]]),
        .y_we(smp4_y_we), .y_addr(smp4_y_addr), .y_data(smp4_y_data),
        .busy(smp4_busy), .done(smp4_done)
    );

    wire [31:0] emb_e_addr, emb_y_addr;
    wire [15:0] emb_y_data;
    wire emb_y_we, emb_busy, emb_done;
    embed u_embed (
        .clk(clk), .rst_n(rst_n), .start(emb_start), .tid(32'd0), .H(k_arg[15:0]),
        .e_addr(emb_e_addr), .e_data(xmem[emb_e_addr[12:0]]),
        .y_we(emb_y_we), .y_addr(emb_y_addr), .y_data(emb_y_data),
        .busy(emb_busy), .done(emb_done)
    );

    wire [31:0] arg_in_addr, arg_out_idx;
    wire arg_busy, arg_done;
    argmax u_argmax (
        .clk(clk), .rst_n(rst_n), .start(arg_start), .N(k_arg[31:0]),
        .in_addr(arg_in_addr), .in_data(xmem[arg_in_addr[12:0]]),
        .out_idx(arg_out_idx), .busy(arg_busy), .done(arg_done)
    );

    wire [31:0] pwl_x_addr, pwl_y_addr;
    wire [15:0] pwl_y_data;
    wire pwl_y_we, pwl_busy, pwl_done;
    pwl_activation u_pwl (
        .clk(clk), .rst_n(rst_n), .start(pwl_start), .K(k_arg[15:0]), .act(mode_arg[1:0]),
        .x_addr(pwl_x_addr), .x_data(xmem[pwl_x_addr[12:0]]),
        .y_we(pwl_y_we), .y_addr(pwl_y_addr), .y_data(pwl_y_data),
        .busy(pwl_busy), .done(pwl_done)
    );

    wire [31:0] pwli_x_addr, pwli_y_addr;
    wire signed [31:0] pwli_y_data;
    wire pwli_y_we, pwli_busy, pwli_done;
    pwl_activation_int u_pwli (
        .clk(clk), .rst_n(rst_n), .start(pwli_start), .K(k_arg[15:0]), .act(mode_arg[1:0]),
        .x_addr(pwli_x_addr), .x_data(xmem_i8[pwli_x_addr[12:0]]),
        .y_we(pwli_y_we), .y_addr(pwli_y_addr), .y_data(pwli_y_data),
        .busy(pwli_busy), .done(pwli_done)
    );

    wire [31:0] pwls_x_addr, pwls_y_addr;
    wire [15:0] pwls_y_data;
    wire pwls_y_we, pwls_busy, pwls_done;
    pwl_activation_stream u_pwls (
        .clk(clk), .rst_n(rst_n), .start(pwls_start), .K(k_arg[15:0]), .act(mode_arg[1:0]),
        .x_addr(pwls_x_addr), .x_data(xmem[pwls_x_addr[12:0]]),
        .y_we(pwls_y_we), .y_addr(pwls_y_addr), .y_data(pwls_y_data),
        .busy(pwls_busy), .done(pwls_done)
    );

    wire result_valid_sel =
        (op == OP_SILU)      ? silu_y_we :
        (op == OP_RMSNORM)   ? rms_y_we  :
        (op == OP_LAYERNORM) ? ln_y_we   :
        (op == OP_ELTWISE)   ? elt_y_we  :
        (op == OP_ROPE)      ? rope_y_we :
        (op == OP_SOFTMAX)   ? sm_y_we   :
        (op == OP_EMBED)     ? emb_y_we  :
        (op == OP_ARGMAX)    ? arg_done  :
        (op == OP_PWL_FP)    ? pwl_y_we  :
        (op == OP_PWL_INT)   ? pwli_y_we :
        (op == OP_PWL_FP_STREAM) ? pwls_y_we :
        (op == OP_RMSNORM_STREAM) ? rmss_y_we :
        (op == OP_LAYERNORM_STREAM) ? lns_y_we :
        (op == OP_ELTWISE_STREAM) ? elts_y_we :
        (op == OP_ROPE_STREAM) ? ropes_y_we :
        (op == OP_SOFTMAX_STREAM) ? sms_y_we :
        (op == OP_RMSNORM_REDUCE8_STREAM) ? rms8_y_we :
        (op == OP_LAYERNORM_REDUCE8_STREAM) ? ln8_y_we :
        (op == OP_SOFTMAX_REDUCE8_STREAM) ? sm8_y_we :
        (op == OP_SOFTMAX_POOL_REDUCE8_STREAM) ? smp8_y_we :
        (op == OP_SOFTMAX_POOL4_REDUCE32_STREAM) ? smp4_y_we : 1'b0;

    wire done_sel =
        (op == OP_SILU)      ? silu_done :
        (op == OP_RMSNORM)   ? rms_done  :
        (op == OP_LAYERNORM) ? ln_done   :
        (op == OP_ELTWISE)   ? elt_done  :
        (op == OP_ROPE)      ? rope_done :
        (op == OP_SOFTMAX)   ? sm_done   :
        (op == OP_EMBED)     ? emb_done  :
        (op == OP_ARGMAX)    ? arg_done  :
        (op == OP_PWL_FP)    ? pwl_done  :
        (op == OP_PWL_INT)   ? pwli_done :
        (op == OP_PWL_FP_STREAM) ? pwls_done :
        (op == OP_RMSNORM_STREAM) ? rmss_done :
        (op == OP_LAYERNORM_STREAM) ? lns_done :
        (op == OP_ELTWISE_STREAM) ? elts_done :
        (op == OP_ROPE_STREAM) ? ropes_done :
        (op == OP_SOFTMAX_STREAM) ? sms_done :
        (op == OP_RMSNORM_REDUCE8_STREAM) ? rms8_done :
        (op == OP_LAYERNORM_REDUCE8_STREAM) ? ln8_done :
        (op == OP_SOFTMAX_REDUCE8_STREAM) ? sm8_done :
        (op == OP_SOFTMAX_POOL_REDUCE8_STREAM) ? smp8_done :
        (op == OP_SOFTMAX_POOL4_REDUCE32_STREAM) ? smp4_done : 1'b0;

    integer gcycle;
    integer start_cycle;
    integer first_y_cycle;
    integer last_y_cycle;
    integer done_cycle;
    integer y_count;
    integer first_seen;

    always @(posedge clk) begin
        #1;
        if (!rst_n) begin
            gcycle = 0;
            start_cycle = -1;
            first_y_cycle = -1;
            last_y_cycle = -1;
            done_cycle = -1;
            y_count = 0;
            first_seen = 0;
        end else begin
            if (start) begin
                start_cycle = gcycle;
                first_y_cycle = -1;
                last_y_cycle = -1;
                done_cycle = -1;
                y_count = 0;
                first_seen = 0;
            end
            if (result_valid_sel) begin
                if (!first_seen) begin
                    first_y_cycle = gcycle;
                    first_seen = 1;
                end
                last_y_cycle = gcycle;
                y_count = y_count + 1;
            end
            if (done_sel)
                done_cycle = gcycle;
            gcycle = gcycle + 1;
        end
    end

    task print_perf;
        begin
            $display("PERF op=%0d K=%0d HD=%0d mode=%0d mem_model=async_comb_lut start_to_first_y=%0d start_to_last_y=%0d start_to_done=%0d y_count=%0d",
                     op, k_arg, hd_arg, mode_arg,
                     first_y_cycle - start_cycle,
                     last_y_cycle - start_cycle,
                     done_cycle - start_cycle,
                     y_count);
        end
    endtask

    initial begin
        op = OP_SILU;
        k_arg = 128;
        hd_arg = 64;
        mode_arg = 0;
        if (!$value$plusargs("OP=%d", op)) op = OP_SILU;
        if (!$value$plusargs("K=%d", k_arg)) k_arg = 128;
        if (!$value$plusargs("HD=%d", hd_arg)) hd_arg = 64;
        if (!$value$plusargs("MODE=%d", mode_arg)) mode_arg = 0;

        if (k_arg > MAX_K || hd_arg > MAX_K) begin
            $display("FATAL: K/HD exceeds MAX_K=%0d", MAX_K);
            $finish;
        end

        for (i = 0; i < MAX_K; i = i + 1) begin
            xmem[i] = 16'h3c00 + i[15:0];
            xmem_i8[i] = i[7:0];
            gmem[i] = 16'h3c00;
            bmem[i] = 16'h0000;
            qmem[i] = 16'h3c00 + i[15:0];
        end
        for (i = 0; i < MAX_K/2; i = i + 1) begin
            cmem[i] = 16'h3c00;
            smem[i] = 16'h0000;
        end
        for (i = 0; i < 65536; i = i + 1)
            lut[i] = 16'h3c00;

        repeat (4) @(posedge clk);
        rst_n = 1'b1;
        @(negedge clk);
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;

        wait (done_sel);
        @(posedge clk);
        print_perf();
        $finish;
    end

    initial begin
        #200000000;
        $display("TIMEOUT");
        $finish;
    end
endmodule
