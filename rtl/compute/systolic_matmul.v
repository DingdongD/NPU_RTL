// systolic_matmul : W8A16 matmul engine built on the FP16 systolic array.
// Per R×C output tile it:
//   1. loads R activation rows into xbuf, and *prefetches* the C weight columns
//      of this tile from DRAM over an AXI read burst into wbeat (overlapping the
//      activation load -- the prefetch buffer hides DRAM latency).
//   2. dequantizes the streamed INT8 weights to FP16 (wf = fp16(int8(q)*scale))
//      into wbuf, clears the array, feeds skewed zero-padded streams.
//   3. drains acc[i][j], adds bias (fp16), writes Y.
// Weights stream from DRAM via AXI (axi_wmem); a tile is C*K contiguous bytes =
// C*K/8 beats at byte base wbase + nt*C*K (all 8-aligned). scale/bias are FP16.
`timescale 1ns/1ps
module systolic_matmul #(
    parameter AW = 32,
    parameter R = 4,
    parameter C = 4,
    parameter KMAX = 5120
) (
    input  wire          clk,
    input  wire          rst_n,
    input  wire          start,
    input  wire [15:0]   M,
    input  wire [31:0]   N,            // up to vocab (151936) > 16 bits
    input  wire [15:0]   K,
    input  wire          has_bias,
    input  wire [AW-1:0] wbase,        // absolute byte base of this matmul's weights
    output wire [AW-1:0] x_addr,
    input  wire [15:0]   x_data,        // fp16 activation
    output wire [AW-1:0] s_addr,
    input  wire [15:0]   s_data,        // fp16 per-channel scale
    output wire [AW-1:0] b_addr,
    input  wire [15:0]   b_data,        // fp16 per-channel bias
    // AXI4 read master -> weight DRAM (axi_wmem)
    output wire          arvalid,
    input  wire          arready,
    output wire [AW-1:0] araddr,
    output wire [7:0]    arlen,
    input  wire          rvalid,
    output wire          rready,
    input  wire [63:0]   rdata,
    input  wire          rlast,
    output reg           y_we,
    output reg  [AW-1:0] y_addr,
    output reg  [15:0]   y_data,
    output reg           busy,
    output reg           done
);
    localparam WB = (C*KMAX)/8;       // max weight beats per tile
	    localparam IDLE=4'd0, WREQ=4'd1, LX=4'd2, LWAIT=4'd3, LW=4'd4,
	               CLRA=4'd5, FPREP=4'd6, FEED=4'd7, WR=4'd8, DN=4'd9;
    reg [3:0]  state;
    reg [15:0] Mr, Kr;
    reg [31:0] Nr;
    reg        bias_r;
    reg [15:0] li, lj, lk, wi, wj;
    reg [31:0] nt, ntn;               // N can require >16 bits
    reg [15:0] mt, ntm;
    reg [15:0] fc;
    reg [15:0] xbuf  [0:R-1][0:KMAX-1];
    reg [15:0] wbuf  [0:C-1][0:KMAX-1];
    reg [63:0] wbeat [0:WB-1];        // prefetched INT8 weight tile (8 INT8/beat)

    // ---- weight prefetch over AXI ----
    reg          wr_start, wr_ok;
    wire         rd_bufwe, rd_done;
    wire [31:0]  rd_bufidx;
    wire [63:0]  rd_bufdata;
    wire [AW-1:0] wr_base   = (wbase + nt*C*Kr) >> 3;   // beat base (8-aligned tile)
    wire [31:0]  wr_nbeats  = (C*Kr) >> 3;              // C*K bytes / 8
    axi_reader #(.AW(AW), .DW(64)) u_wrd (
        .clk(clk), .rst_n(rst_n), .start(wr_start), .base(wr_base), .nbeats(wr_nbeats),
        .arvalid(arvalid), .arready(arready), .araddr(araddr), .arlen(arlen),
        .rvalid(rvalid), .rready(rready), .rdata(rdata), .rlast(rlast),
        .buf_we(rd_bufwe), .buf_idx(rd_bufidx), .buf_data(rd_bufdata), .busy(), .done(rd_done));

    // memory addresses (combinational; async read assumed) -- weights now via AXI
    assign x_addr = (mt*R + li)*Kr + lk;
    assign s_addr = nt*C + lj;
    assign b_addr = nt*C + wj;

    // INT8 -> FP16 dequant of the streamed weight (byte lj*K+lk of the prefetched tile)
    wire [31:0] boff   = lj*Kr + lk;                    // byte offset within tile
    wire [7:0]  w_byte = wbeat[boff[31:3]][boff[2:0]*8 +: 8];
    wire [15:0] wq_f16, w_deq;
    int8_to_fp16 u_dq  (.x(w_byte), .y(wq_f16));
    fp16_mul_f16 u_scl (.a(wq_f16), .b(s_data), .y(w_deq));

    // systolic array (clr/en are combinational state decodes so the clear lands
    // the cycle before feeding starts -- no off-by-one with k=0)
    reg  [16*R-1:0] a_left;
    reg  [16*C-1:0] w_top;
    wire            arr_clr = (state == CLRA);
    wire            arr_en  = (state == FEED);
    wire [16*R*C-1:0] acc_flat;
    systolic_array #(.R(R), .C(C)) u_arr (
        .clk(clk), .clr(arr_clr), .en(arr_en),
        .a_left(a_left), .w_top(w_top), .acc_flat(acc_flat));

	    // Skewed zero-padded feed from buffers.
	    // The packed array inputs are registered one cycle before FEED samples them.
	    // This avoids a large combinational read mux over xbuf/wbuf in always @(*).
	    task load_feed_regs;
	        input [15:0] feed_count;
	        integer ti;
	        integer tk;
	        integer feed_i;
	        reg [16*R-1:0] a_tmp;
	        reg [16*C-1:0] w_tmp;
	        begin
	            feed_i = feed_count;
	            a_tmp = {16*R{1'b0}};
	            w_tmp = {16*C{1'b0}};
	            for (ti = 0; ti < R; ti = ti + 1) begin
	                tk = feed_i - ti;
	                if (tk >= 0 && tk < Kr)
	                    a_tmp[16*ti +: 16] = xbuf[ti][tk];
	            end
	            for (ti = 0; ti < C; ti = ti + 1) begin
	                tk = feed_i - ti;
	                if (tk >= 0 && tk < Kr)
	                    w_tmp[16*ti +: 16] = wbuf[ti][tk];
	            end
	            a_left <= a_tmp;
	            w_top  <= w_tmp;
	        end
	    endtask

    // bias epilogue
    wire [15:0] acc_ij = acc_flat[16*(wi*C + wj) +: 16];
    wire [15:0] biased;
    fp16_add u_bias (.a(acc_ij), .b(b_data), .y(biased));

    wire [15:0] NC = Kr + R + C + 16'd2;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state<=IDLE; busy<=0; done<=0; y_we<=0;
            mt<=0; nt<=0; li<=0; lj<=0; lk<=0; wi<=0; wj<=0; fc<=0;
            Mr<=0; Nr<=0; Kr<=0; bias_r<=0; ntm<=0; ntn<=0; y_addr<=0; y_data<=0;
	            wr_start<=0; wr_ok<=0;
	            a_left<={16*R{1'b0}}; w_top<={16*C{1'b0}};
        end else begin
            done<=0; y_we<=0; wr_start<=0;
            if (rd_bufwe) wbeat[rd_bufidx] <= rd_bufdata;   // capture prefetched beats
            if (rd_done)  wr_ok <= 1;
            case (state)
                IDLE: if (start) begin
                    Mr<=M; Nr<=N; Kr<=K; bias_r<=has_bias;
                    ntm<=(M + R - 1)/R; ntn<=(N + C - 1)/C;
	                    mt<=0; nt<=0; li<=0; lk<=0; busy<=1; state<=WREQ;
	                    a_left<={16*R{1'b0}}; w_top<={16*C{1'b0}};
                end
                WREQ: begin wr_start<=1; wr_ok<=0; state<=LX; end   // issue tile weight burst
                LX: begin                                   // load R activation rows
                    xbuf[li][lk] <= ((mt*R + li) < Mr) ? x_data : 16'd0;
                    if (lk == Kr-1) begin
                        lk<=0;
                        if (li == R-1) begin li<=0; lj<=0; state<=LWAIT; end
                        else li<=li+1;
                    end else lk<=lk+1;
                end
                LWAIT: if (wr_ok) state<=LW;                 // ensure weight tile prefetched
                LW: begin                                   // dequant C weight cols -> wbuf
                    wbuf[lj][lk] <= ((nt*C + lj) < Nr) ? w_deq : 16'd0;
                    if (lk == Kr-1) begin
                        lk<=0;
                        if (lj == C-1) begin lj<=0; state<=CLRA; end
                        else lj<=lj+1;
                    end else lk<=lk+1;
                end
	                CLRA: begin
	                    fc<=0;
	                    a_left<={16*R{1'b0}};
	                    w_top<={16*C{1'b0}};
	                    state<=FPREP;
	                end
	                FPREP: begin
	                    load_feed_regs(16'd0);
	                    state<=FEED;
	                end
	                FEED: begin
	                    if (fc == NC-1) begin
	                        wi<=0; wj<=0; state<=WR;
	                        a_left<={16*R{1'b0}};
	                        w_top<={16*C{1'b0}};
	                    end else begin
	                        load_feed_regs(fc + 16'd1);
	                        fc<=fc+1;
	                    end
	                end
                WR: begin                                   // drain + bias + write
                    if ((mt*R + wi) < Mr && (nt*C + wj) < Nr) begin
                        y_we<=1;
                        y_addr<=(mt*R + wi)*Nr + (nt*C + wj);
                        y_data<=bias_r ? biased : acc_ij;
                    end
                    if (wj == C-1) begin
                        wj<=0;
                        if (wi == R-1) begin                // tile done -> next tile
                            wi<=0;
                            if (nt == ntn-1) begin
                                nt<=0;
                                if (mt == ntm-1) state<=DN;
                                else begin mt<=mt+1; li<=0; lk<=0; state<=WREQ; end
                            end else begin nt<=nt+1; li<=0; lk<=0; state<=WREQ; end
                        end else wi<=wi+1;
                    end else wj<=wj+1;
                end
                DN: begin busy<=0; done<=1; state<=IDLE; end
                default: state<=IDLE;
            endcase
        end
    end
endmodule
