// npu_top : full NPU. A flat instruction stream (sw/compile.py) drives an
// integrated fetch/decode/dispatch sequencer that runs the compute blocks
// (systolic_matmul, rmsnorm, rope, attention, silu, eltwise, embed, argmax)
// against shared memories. Each instruction carries base addresses into the
// activation SRAM (and weight/param/embed memories); the active block's
// relative addresses are offset by those bases. Runs a whole model forward.
//
// Memories are behavioral (sim). Weights INT8 (wmem), embedding/params/LUTs
// fp16. Activations, K/V, and logits all live in the activation SRAM `act`.
`timescale 1ns/1ps
`include "npu_isa.vh"
module npu_top #(
    parameter AW    = 32,
    parameter ACTSZ = 16384,
    parameter WSZ   = 1<<20,
    parameter EMSZ  = 1<<16,
    parameter PSZ   = 8192,
    parameter NINST = 4096,
    parameter KC    = 0,              // K-cache base in act address space
    parameter VC    = 0,              // V-cache base (== KC + KVSZ)
    parameter KVSZ  = 1,              // total K (== V) size = nlayers*Hkv*MAXT*head_dim
    parameter KVHEAD = 1              // one head's max K|V prefetch = MAXT*head_dim
) (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    input  wire [31:0] inv_k,         // fp32 1/hidden  (RMSNorm)
    input  wire [31:0] eps,           // fp32 eps
    input  wire [31:0] inv_sqrt_hd,   // fp32 1/sqrt(head_dim) (attention)
    output reg  [31:0] out_token,     // last ARGMAX result
    output reg         done
);
    // ---------------- memories ----------------
    // Weights live in DRAM (u_wdram, an AXI slave) and stream to the matmul over
    // AXI; the 488MB image is held by DPI under Verilator, an on-chip array under
    // iverilog (tiny only). Instructions likewise live in DRAM (u_ucode).
    reg [15:0]  act  [0:ACTSZ-1];     // activations / K,V / logits  (fp16)
    reg [15:0]  emem [0:EMSZ-1];      // fp16 embedding table
    reg [15:0]  pmem [0:PSZ-1];       // fp16 params: gamma/scale/bias/cos/sin
    reg [15:0]  slut [0:65535];       // SiLU LUT
    reg [15:0]  elut [0:65535];       // exp LUT
    // instructions live in DRAM (u_ucode below) and are fetched over AXI.

    // ---------------- sequencer ----------------
    // S_KVP*: prefetch this attention head's K then V from KV DRAM into kbuf/vbuf.
    // S_ATTNGO: launch attention (reads the buffers). S_KVEV*: evict a KV-targeted
    // RoPE's output (K or V) from evbuf to KV DRAM before advancing.
    localparam S_FETCH=4'd0, S_FWAIT=4'd1, S_DISP=4'd2, S_WAIT=4'd3, S_HALT=4'd4,
               S_KVPKW=4'd5, S_KVPVW=4'd6, S_ATTNGO=4'd7, S_KVEVW=4'd8;
    reg [3:0]   state;
    reg [31:0]  pc;
    reg [255:0] instr;
    wire [7:0]  op       = `I_OP(instr);
    wire        f_bias   = instr[240];        // I_FLAGS bit 0 = has_bias
    wire [15:0] iM = `I_M(instr);             // <=512
    wire [31:0] iN = `I_N(instr);             // up to vocab 151936
    wire [31:0] iK = `I_K(instr);             // <=4864 (low 16b used by blocks)
    wire [31:0] src0=`I_SRC0(instr), src1=`I_SRC1(instr), dst=`I_DST(instr),
                aux0=`I_AUX0(instr), aux1=`I_AUX1(instr);
    wire dispatch = (state == S_DISP);

    // ---------------- ucode in DRAM, fetched over AXI ----------------
    // Each 256-bit instruction is 4x 64-bit beats; the AXI master reads 4 beats
    // at pc*4 from the ucode DRAM and the FSM reassembles them into `instr`.
    wire        f_arvalid, f_arready, f_rvalid, f_rready, f_rlast, f_busy, f_done, f_bufwe;
    wire [31:0] f_araddr, f_bufidx;
    wire [7:0]  f_arlen;
    wire [63:0] f_rdata, f_bufdata;
    wire        fetch_start = (state==S_FETCH) && (start || pc!=0);
    axi_dram #(.AW(32), .DW(64), .DEPTH(NINST*4), .LAT(4)) u_ucode (
        .clk(clk), .rst_n(rst_n),
        .arvalid(f_arvalid), .arready(f_arready), .araddr(f_araddr), .arlen(f_arlen),
        .rvalid(f_rvalid), .rready(f_rready), .rdata(f_rdata), .rlast(f_rlast),
        .awvalid(1'b0), .awready(), .awaddr(32'd0), .awlen(8'd0),
        .wvalid(1'b0), .wready(), .wdata(64'd0), .wlast(1'b0),
        .bvalid(), .bready(1'b1));
    axi_reader #(.AW(32), .DW(64)) u_fetch (
        .clk(clk), .rst_n(rst_n), .start(fetch_start), .base(pc<<2), .nbeats(32'd4),
        .arvalid(f_arvalid), .arready(f_arready), .araddr(f_araddr), .arlen(f_arlen),
        .rvalid(f_rvalid), .rready(f_rready), .rdata(f_rdata), .rlast(f_rlast),
        .buf_we(f_bufwe), .buf_idx(f_bufidx), .buf_data(f_bufdata), .busy(f_busy), .done(f_done));

    // ---------------- KV cache in DRAM (AXI prefetch + evict) ----------------
    // K|V live in u_kv (a writable AXI DRAM, 16-bit beats): K at [0,KVSZ), V at
    // [KVSZ,2*KVSZ). KV-targeted RoPE writes are staged in evbuf and evicted via
    // an AXI write burst; before each attention head the K then V slice is
    // prefetched via AXI reads into kbuf/vbuf (attention then reads them locally).
    reg  [15:0] kbuf [0:KVHEAD-1];    // prefetched K for the current attn head
    reg  [15:0] vbuf [0:KVHEAD-1];    // prefetched V
    reg  [15:0] evbuf [0:255];        // RoPE output staged for eviction (<= head_dim)
    wire kv_wr = (op==`OP_ROPE) && (dst >= KC) && (dst < VC + KVSZ);     // K|V cache target
    wire [AW-1:0] ev_base = (dst >= VC) ? (KVSZ + dst - VC) : (dst - KC); // beat addr in u_kv
    reg          kv_rd_go, kv_w_go;
    reg  [AW-1:0] kv_rd_base; reg [31:0] kv_rd_nbeats;
    wire         kr_arvalid,kr_arready,kr_rvalid,kr_rready,kr_rlast,kr_done,kr_bufwe;
    wire [AW-1:0] kr_araddr; wire [7:0] kr_arlen; wire [15:0] kr_rdata,kr_bufdata; wire [31:0] kr_bufidx;
    wire         kw_awvalid,kw_awready,kw_wvalid,kw_wready,kw_wlast,kw_bvalid,kw_bready,kw_done;
    wire [AW-1:0] kw_awaddr; wire [7:0] kw_awlen; wire [15:0] kw_wdata; wire [31:0] kw_widx;
    axi_dram #(.AW(AW), .DW(16), .DEPTH(2*KVSZ), .LAT(6)) u_kv (
        .clk(clk), .rst_n(rst_n),
        .arvalid(kr_arvalid),.arready(kr_arready),.araddr(kr_araddr),.arlen(kr_arlen),
        .rvalid(kr_rvalid),.rready(kr_rready),.rdata(kr_rdata),.rlast(kr_rlast),
        .awvalid(kw_awvalid),.awready(kw_awready),.awaddr(kw_awaddr),.awlen(kw_awlen),
        .wvalid(kw_wvalid),.wready(kw_wready),.wdata(kw_wdata),.wlast(kw_wlast),
        .bvalid(kw_bvalid),.bready(kw_bready));
    axi_reader #(.AW(AW), .DW(16)) u_kvrd (
        .clk(clk),.rst_n(rst_n),.start(kv_rd_go),.base(kv_rd_base),.nbeats(kv_rd_nbeats),
        .arvalid(kr_arvalid),.arready(kr_arready),.araddr(kr_araddr),.arlen(kr_arlen),
        .rvalid(kr_rvalid),.rready(kr_rready),.rdata(kr_rdata),.rlast(kr_rlast),
        .buf_we(kr_bufwe),.buf_idx(kr_bufidx),.buf_data(kr_bufdata),.busy(),.done(kr_done));
    axi_writer #(.AW(AW), .DW(16)) u_kvwr (
        .clk(clk),.rst_n(rst_n),.start(kv_w_go),.base(ev_base),.nbeats({16'd0,iM}),
        .buf_idx(kw_widx),.buf_data(evbuf[kw_widx[7:0]]),
        .awvalid(kw_awvalid),.awready(kw_awready),.awaddr(kw_awaddr),.awlen(kw_awlen),
        .wvalid(kw_wvalid),.wready(kw_wready),.wdata(kw_wdata),.wlast(kw_wlast),
        .bvalid(kw_bvalid),.bready(kw_bready),.busy(),.done(kw_done));

    // per-block start
    wire st_mm   = dispatch && (op==`OP_MATMUL);
    wire st_rms  = dispatch && (op==`OP_RMSNORM);
    wire st_rope = dispatch && (op==`OP_ROPE);
    wire st_attn = (state==S_ATTNGO);          // launched after K/V prefetch

    wire st_silu = dispatch && (op==`OP_SILU);
    wire st_elt  = dispatch && (op==`OP_EMUL || op==`OP_EADD);
    wire st_emb  = dispatch && (op==`OP_EMBED);
    wire st_am   = dispatch && (op==`OP_ARGMAX);
    wire st_ln   = dispatch && (op==`OP_LAYERNORM);

    // ---------------- block port wires ----------------
    wire [AW-1:0] mm_x,mm_s,mm_b,mm_y;       wire [15:0] mm_yd; wire mm_we,mm_dn;
    // matmul <-> weight DRAM (AXI read)
    wire          w_arvalid,w_arready,w_rvalid,w_rready,w_rlast;
    wire [AW-1:0] w_araddr; wire [7:0] w_arlen; wire [63:0] w_rdata;
    wire [AW-1:0] rms_x,rms_g,rms_y;         wire [15:0] rms_yd; wire rms_we,rms_dn;
    wire [AW-1:0] ln_x,ln_g,ln_b,ln_y;       wire [15:0] ln_yd; wire ln_we,ln_dn;
    wire [AW-1:0] rp_qa,rp_qb,rp_cs,rp_y;    wire [15:0] rp_yd; wire rp_we,rp_dn;
    wire [AW-1:0] at_q,at_k,at_v,at_el,at_o; wire [15:0] at_od; wire at_we,at_dn;
    wire [AW-1:0] si_x,si_l,si_y;            wire [15:0] si_yd; wire si_we,si_dn;
    wire [AW-1:0] el_a,el_b,el_y;            wire [15:0] el_yd; wire el_we,el_dn;
    wire [AW-1:0] em_e,em_y;                 wire [15:0] em_yd; wire em_we,em_dn;
    wire [AW-1:0] am_in;                     wire am_dn; wire [31:0] am_idx;

    // shared-memory read data (async)
    wire [15:0] ra0_d, ra1_d, ra2_d;        // act read ports
    wire [15:0] pr0_d, pr1_d;               // param read ports
    reg  [AW-1:0] ra0, ra1, ra2, pr0, pr1, ema;
    assign ra0_d = act[ra0]; assign ra1_d = act[ra1]; assign ra2_d = act[ra2];
    assign pr0_d = pmem[pr0]; assign pr1_d = pmem[pr1];
    wire [15:0] em_d = emem[ema];

    // ---------------- weight DRAM (AXI slave) ----------------
    axi_wmem #(.AW(AW), .WSZ(WSZ), .LAT(8)) u_wdram (
        .clk(clk), .rst_n(rst_n),
        .arvalid(w_arvalid), .arready(w_arready), .araddr(w_araddr), .arlen(w_arlen),
        .rvalid(w_rvalid), .rready(w_rready), .rdata(w_rdata), .rlast(w_rlast));

    // ---------------- compute blocks ----------------
    systolic_matmul #(.AW(AW)) u_mm (
        .clk(clk),.rst_n(rst_n),.start(st_mm),.M(iM),.N(iN),.K(iK[15:0]),.has_bias(f_bias),
        .wbase(src1),.x_addr(mm_x),.x_data(ra0_d),
        .s_addr(mm_s),.s_data(pr0_d),.b_addr(mm_b),.b_data(pr1_d),
        .arvalid(w_arvalid),.arready(w_arready),.araddr(w_araddr),.arlen(w_arlen),
        .rvalid(w_rvalid),.rready(w_rready),.rdata(w_rdata),.rlast(w_rlast),
        .y_we(mm_we),.y_addr(mm_y),.y_data(mm_yd),.busy(),.done(mm_dn));
    rmsnorm #(.AW(AW)) u_rms (
        .clk(clk),.rst_n(rst_n),.start(st_rms),.K(iK[15:0]),.inv_k(inv_k),.eps(eps),
        .x_addr(rms_x),.x_data(ra0_d),.g_addr(rms_g),.g_data(pr0_d),
        .y_we(rms_we),.y_addr(rms_y),.y_data(rms_yd),.busy(),.done(rms_dn));
    layernorm #(.AW(AW)) u_ln (                              // GPT-2 LayerNorm (+ beta)
        .clk(clk),.rst_n(rst_n),.start(st_ln),.K(iK[15:0]),.inv_k(inv_k),.eps(eps),
        .x_addr(ln_x),.x_data(ra0_d),.g_addr(ln_g),.g_data(pr0_d),.b_addr(ln_b),.b_data(pr1_d),
        .y_we(ln_we),.y_addr(ln_y),.y_data(ln_yd),.busy(),.done(ln_dn));
    rope #(.AW(AW)) u_rope (
        .clk(clk),.rst_n(rst_n),.start(st_rope),.HD(iM),
        .qa_addr(rp_qa),.qa_data(ra0_d),.qb_addr(rp_qb),.qb_data(ra1_d),
        .cs_addr(rp_cs),.cos_data(pr0_d),.sin_data(pr1_d),
        .y_we(rp_we),.y_addr(rp_y),.y_data(rp_yd),.busy(),.done(rp_dn));
    attention #(.AW(AW)) u_attn (                            // K/V served from DRAM prefetch
        .clk(clk),.rst_n(rst_n),.start(st_attn),.L(iN[15:0]),.HD(iM),.inv_sqrt_hd(inv_sqrt_hd),
        .q_addr(at_q),.q_data(ra0_d),.k_addr(at_k),.k_data(kbuf[at_k]),.v_addr(at_v),.v_data(vbuf[at_v]),
        .elut_addr(at_el),.elut_data(elut[at_el[15:0]]),
        .o_we(at_we),.o_addr(at_o),.o_data(at_od),.busy(),.done(at_dn));
    silu #(.AW(AW)) u_silu (
        .clk(clk),.rst_n(rst_n),.start(st_silu),.K(iK[15:0]),
        .x_addr(si_x),.x_data(ra0_d),.lut_addr(si_l),.lut_data(slut[si_l[15:0]]),
        .y_we(si_we),.y_addr(si_y),.y_data(si_yd),.busy(),.done(si_dn));
    eltwise #(.AW(AW)) u_elt (
        .clk(clk),.rst_n(rst_n),.start(st_elt),.K(iK[15:0]),.mode(op==`OP_EMUL),
        .a_addr(el_a),.a_data(ra0_d),.b_addr(el_b),.b_data(ra1_d),
        .y_we(el_we),.y_addr(el_y),.y_data(el_yd),.busy(),.done(el_dn));
    embed #(.AW(AW)) u_emb (
        .clk(clk),.rst_n(rst_n),.start(st_emb),.tid(src0),.H(iM),
        .e_addr(em_e),.e_data(em_d),
        .y_we(em_we),.y_addr(em_y),.y_data(em_yd),.busy(),.done(em_dn));
    argmax #(.AW(AW)) u_am (
        .clk(clk),.rst_n(rst_n),.start(st_am),.N(iN),
        .in_addr(am_in),.in_data(ra0_d),.out_idx(am_idx),.busy(),.done(am_dn));

    // ---------------- address routing (base + relative) ----------------
    always @(*) begin
        ra0=0; ra1=0; ra2=0; pr0=0; pr1=0; ema=0;
        case (op)
            `OP_MATMUL:  begin ra0=src0+mm_x; pr0=aux0+mm_s; pr1=aux1+mm_b; end
            `OP_RMSNORM: begin ra0=src0+rms_x; pr0=aux0+rms_g; end
            `OP_LAYERNORM: begin ra0=src0+ln_x; pr0=aux0+ln_g; pr1=aux1+ln_b; end
            `OP_ROPE:    begin ra0=src0+rp_qa; ra1=src0+rp_qb; pr0=aux0+rp_cs; pr1=aux1+rp_cs; end
            `OP_ATTN:    begin ra0=src0+at_q; end   // K/V come from kbuf/vbuf (DRAM prefetch)
            `OP_SILU:    begin ra0=src0+si_x; end
            `OP_EMUL,`OP_EADD: begin ra0=src0+el_a; ra1=src1+el_b; end
            `OP_EMBED:   begin ema=aux0+em_e; end
            `OP_ARGMAX:  begin ra0=src0+am_in; end
            default: ;
        endcase
    end

    // ---------------- activation write (one active block) ----------------
    reg [AW-1:0] wa; reg [15:0] wd; reg we;
    always @(*) begin
        we=0; wa=0; wd=0;
        case (op)
            `OP_MATMUL:  begin we=mm_we; wa=dst+mm_y; wd=mm_yd; end
            `OP_RMSNORM: begin we=rms_we; wa=dst+rms_y; wd=rms_yd; end
            `OP_LAYERNORM: begin we=ln_we; wa=dst+ln_y; wd=ln_yd; end
            `OP_ROPE:    begin we=rp_we; wa=dst+rp_y; wd=rp_yd; end
            `OP_ATTN:    begin we=at_we; wa=dst+at_o; wd=at_od; end
            `OP_SILU:    begin we=si_we; wa=dst+si_y; wd=si_yd; end
            `OP_EMUL,`OP_EADD: begin we=el_we; wa=dst+el_y; wd=el_yd; end
            `OP_EMBED:   begin we=em_we; wa=dst+em_y; wd=em_yd; end
            default: ;
        endcase
    end
    // KV-cache writes are evicted to DRAM (u_kv), not the activation SRAM
    wire kv_supp = (wa >= KC) && (wa < VC + KVSZ);
    always @(posedge clk) if (we && !kv_supp) act[wa] <= wd;

    // muxed done for the active op
    reg done_active;
    always @(*) begin
        case (op)
            `OP_MATMUL: done_active=mm_dn;  `OP_RMSNORM: done_active=rms_dn;
            `OP_LAYERNORM: done_active=ln_dn;
            `OP_ROPE:   done_active=rp_dn;   `OP_ATTN:   done_active=at_dn;
            `OP_SILU:   done_active=si_dn;   `OP_EMUL,`OP_EADD: done_active=el_dn;
            `OP_EMBED:  done_active=em_dn;   `OP_ARGMAX: done_active=am_dn;
            default:    done_active=1'b1;
        endcase
    end

    // ---------------- sequencer FSM ----------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state<=S_FETCH; pc<=0; instr<=0; done<=0; out_token<=0;
            kv_rd_go<=0; kv_w_go<=0; kv_rd_base<=0; kv_rd_nbeats<=0;
        end else begin
            kv_rd_go<=0; kv_w_go<=0;
            case (state)
                S_FETCH: if (start || pc!=0) state <= S_FWAIT;   // fetch_start issues the AXI read
                S_FWAIT: begin                                   // reassemble instr from 4 beats
                    if (f_bufwe) instr[f_bufidx*64 +: 64] <= f_bufdata;
                    if (f_done)  state <= S_DISP;
                end
                S_DISP: if (op==`OP_DONE) begin done<=1; state<=S_HALT; end
                        else if (op==`OP_ATTN) begin           // prefetch this head's K, then V
                            kv_rd_base<=src1-KC; kv_rd_nbeats<=iN*iM; kv_rd_go<=1; state<=S_KVPKW;
                        end else state<=S_WAIT;
                S_KVPKW: begin                                   // K -> kbuf
                    if (kr_bufwe) kbuf[kr_bufidx] <= kr_bufdata;
                    if (kr_done) begin kv_rd_base<=KVSZ+aux0-VC; kv_rd_go<=1; state<=S_KVPVW; end
                end
                S_KVPVW: begin                                   // V -> vbuf
                    if (kr_bufwe) vbuf[kr_bufidx] <= kr_bufdata;
                    if (kr_done) state<=S_ATTNGO;
                end
                S_ATTNGO: state<=S_WAIT;                          // st_attn launches attention
                S_WAIT: begin
                    if (op==`OP_ROPE && rp_we) evbuf[rp_y[7:0]] <= rp_yd;   // stage for eviction
                    if (done_active) begin
                        if (op==`OP_ARGMAX) out_token<=am_idx;
                        if (kv_wr) begin kv_w_go<=1; state<=S_KVEVW; end     // evict K|V to DRAM
                        else begin pc<=pc+1; state<=S_FETCH; end
                    end
                end
                S_KVEVW: if (kw_done) begin pc<=pc+1; state<=S_FETCH; end
                S_HALT: ;
                default: state<=S_FETCH;
            endcase
        end
    end
endmodule
