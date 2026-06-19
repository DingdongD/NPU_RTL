// MLP-block integration: wires the REAL verified RTL blocks (rmsnorm, 3x
// matmul_engine, silu, 2x eltwise) through dedicated buffers and sequences them
// to compute one Qwen2 SwiGLU MLP. Output is checked bit-exact vs the model.
`timescale 1ns/1ps
`include "mlp_params.vh"
module mlp_block_tb;
    localparam H = `MLP_H, FF = `MLP_FF;

    reg clk = 0, rst_n = 0;
    always #5 clk = ~clk;

    // ---- buffers ----
    reg [15:0] hid   [0:H-1];
    reg [15:0] gmem  [0:H-1];     // post_ln gamma
    reg [15:0] xn    [0:H-1];
    reg [7:0]  Wg    [0:FF*H-1];
    reg [31:0] sg    [0:FF-1];
    reg [15:0] gate  [0:FF-1];
    reg [15:0] slut  [0:65535];
    reg [15:0] gates [0:FF-1];
    reg [7:0]  Wu    [0:FF*H-1];
    reg [31:0] su    [0:FF-1];
    reg [15:0] up    [0:FF-1];
    reg [15:0] actm  [0:FF-1];
    reg [7:0]  Wd    [0:H*FF-1];
    reg [31:0] sd    [0:H-1];
    reg [15:0] down  [0:H-1];
    reg [15:0] omem  [0:H-1];
    reg [15:0] oref  [0:H-1];

    // ---- controller ----
    reg [2:0] sel; reg go;
    wire st_rms  = go && (sel==0);
    wire st_mg   = go && (sel==1);
    wire st_silu = go && (sel==2);
    wire st_mu   = go && (sel==3);
    wire st_mul  = go && (sel==4);
    wire st_md   = go && (sel==5);
    wire st_add  = go && (sel==6);

    // ===== rmsnorm =====
    wire [31:0] rms_x_a, rms_g_a, rms_y_a; wire [15:0] rms_y_d; wire rms_we, rms_dn;
    rmsnorm u_rms(.clk(clk),.rst_n(rst_n),.start(st_rms),.K(H[15:0]),
        .inv_k(`MLP_INVK),.eps(`MLP_EPS),
        .x_addr(rms_x_a),.x_data(hid[rms_x_a]),.g_addr(rms_g_a),.g_data(gmem[rms_g_a]),
        .y_we(rms_we),.y_addr(rms_y_a),.y_data(rms_y_d),.busy(),.done(rms_dn));

    // ===== matmul gate =====
    wire [31:0] mg_x,mg_w,mg_s,mg_b,mg_y; wire [15:0] mg_yd; wire mg_we,mg_dn;
    matmul_engine u_mg(.clk(clk),.rst_n(rst_n),.start(st_mg),
        .M(16'd1),.N(FF[15:0]),.K(H[15:0]),.has_bias(1'b0),
        .x_addr(mg_x),.x_data(xn[mg_x]),.w_addr(mg_w),.w_data(Wg[mg_w]),
        .s_addr(mg_s),.s_data(sg[mg_s]),.b_addr(mg_b),.b_data(32'd0),
        .y_we(mg_we),.y_addr(mg_y),.y_data(mg_yd),.busy(),.done(mg_dn));

    // ===== silu(gate) =====
    wire [31:0] si_x,si_l,si_y; wire [15:0] si_yd; wire si_we,si_dn;
    silu u_silu(.clk(clk),.rst_n(rst_n),.start(st_silu),.K(FF[15:0]),
        .x_addr(si_x),.x_data(gate[si_x]),.lut_addr(si_l),.lut_data(slut[si_l[15:0]]),
        .y_we(si_we),.y_addr(si_y),.y_data(si_yd),.busy(),.done(si_dn));

    // ===== matmul up =====
    wire [31:0] mu_x,mu_w,mu_s,mu_b,mu_y; wire [15:0] mu_yd; wire mu_we,mu_dn;
    matmul_engine u_mu(.clk(clk),.rst_n(rst_n),.start(st_mu),
        .M(16'd1),.N(FF[15:0]),.K(H[15:0]),.has_bias(1'b0),
        .x_addr(mu_x),.x_data(xn[mu_x]),.w_addr(mu_w),.w_data(Wu[mu_w]),
        .s_addr(mu_s),.s_data(su[mu_s]),.b_addr(mu_b),.b_data(32'd0),
        .y_we(mu_we),.y_addr(mu_y),.y_data(mu_yd),.busy(),.done(mu_dn));

    // ===== eltwise mul (gate*up) =====
    wire [31:0] ml_a,ml_b,ml_y; wire [15:0] ml_yd; wire ml_we,ml_dn;
    eltwise u_mul(.clk(clk),.rst_n(rst_n),.start(st_mul),.K(FF[15:0]),.mode(1'b1),
        .a_addr(ml_a),.a_data(gates[ml_a]),.b_addr(ml_b),.b_data(up[ml_b]),
        .y_we(ml_we),.y_addr(ml_y),.y_data(ml_yd),.busy(),.done(ml_dn));

    // ===== matmul down =====
    wire [31:0] md_x,md_w,md_s,md_b,md_y; wire [15:0] md_yd; wire md_we,md_dn;
    matmul_engine u_md(.clk(clk),.rst_n(rst_n),.start(st_md),
        .M(16'd1),.N(H[15:0]),.K(FF[15:0]),.has_bias(1'b0),
        .x_addr(md_x),.x_data(actm[md_x]),.w_addr(md_w),.w_data(Wd[md_w]),
        .s_addr(md_s),.s_data(sd[md_s]),.b_addr(md_b),.b_data(32'd0),
        .y_we(md_we),.y_addr(md_y),.y_data(md_yd),.busy(),.done(md_dn));

    // ===== eltwise add (residual) =====
    wire [31:0] ad_a,ad_b,ad_y; wire [15:0] ad_yd; wire ad_we,ad_dn;
    eltwise u_add(.clk(clk),.rst_n(rst_n),.start(st_add),.K(H[15:0]),.mode(1'b0),
        .a_addr(ad_a),.a_data(hid[ad_a]),.b_addr(ad_b),.b_data(down[ad_b]),
        .y_we(ad_we),.y_addr(ad_y),.y_data(ad_yd),.busy(),.done(ad_dn));

    // ---- writes into dedicated buffers (one block active at a time) ----
    always @(posedge clk) begin
        if (rms_we) xn[rms_y_a]   <= rms_y_d;
        if (mg_we)  gate[mg_y]    <= mg_yd;
        if (si_we)  gates[si_y]   <= si_yd;
        if (mu_we)  up[mu_y]      <= mu_yd;
        if (ml_we)  actm[ml_y]    <= ml_yd;
        if (md_we)  down[md_y]    <= md_yd;
        if (ad_we)  omem[ad_y]    <= ad_yd;
    end

    wire done_sel = (sel==0)?rms_dn : (sel==1)?mg_dn : (sel==2)?si_dn :
                    (sel==3)?mu_dn  : (sel==4)?ml_dn : (sel==5)?md_dn : ad_dn;

    task run_op(input [2:0] s);
        begin
            @(negedge clk); sel = s; go = 1;
            @(negedge clk); go = 0;
            wait (done_sel);
            @(posedge clk);
        end
    endtask

    integer i, errors;
    initial begin
        $readmemh("../test_vectors/mlp_hidden.hex", hid);
        $readmemh("../test_vectors/mlp_postln.hex", gmem);
        $readmemh("../test_vectors/mlp_wgate.hex", Wg);
        $readmemh("../test_vectors/mlp_sgate.hex", sg);
        $readmemh("../test_vectors/mlp_wup.hex", Wu);
        $readmemh("../test_vectors/mlp_sup.hex", su);
        $readmemh("../test_vectors/mlp_wdown.hex", Wd);
        $readmemh("../test_vectors/mlp_sdown.hex", sd);
        $readmemh("../test_vectors/mlp_silu_lut.hex", slut);
        $readmemh("../test_vectors/mlp_out.hex", oref);
        go = 0; sel = 0;
        @(negedge clk); rst_n = 1;
        run_op(0); run_op(1); run_op(2); run_op(3); run_op(4); run_op(5); run_op(6);
        errors = 0;
        for (i = 0; i < H; i = i + 1)
            if (omem[i] !== oref[i]) begin
                errors = errors + 1;
                if (errors <= 20) $display("MISMATCH out[%0d] got=%h exp=%h", i, omem[i], oref[i]);
            end
        $display("mlp_block: H=%0d FF=%0d, %0d errors", H, FF, errors);
        if (errors == 0) $display("RESULT: PASS"); else $display("RESULT: FAIL");
        $finish;
    end
    initial begin #4000000000 $display("TIMEOUT"); $finish; end
endmodule
