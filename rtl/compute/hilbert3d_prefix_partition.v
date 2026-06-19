// 3D Hilbert prefix partition pipeline for point-cloud packets.
//
// The wrapper accepts quantized xyz points, generates a Hilbert key with the
// existing hilbert3d_pipe, then partitions packets by the PREFIX MSBs of the
// key. Output buffer addresses are bucket-contiguous in increasing prefix order.
// Intra-bucket order is stable input order; full low-bit sorting requires
// additional radix passes.
`timescale 1ns/1ps

module hilbert_part_sdp_ram #(
    parameter integer DATA_W = 64,
    parameter integer ADDR_W = 10
) (
    input  wire                  clk,
    input  wire                  we,
    input  wire [ADDR_W-1:0]     waddr,
    input  wire [DATA_W-1:0]     wdata,
    input  wire                  re,
    input  wire [ADDR_W-1:0]     raddr,
    output reg  [DATA_W-1:0]     rdata
);
    localparam integer DEPTH = (1 << ADDR_W);

    reg [DATA_W-1:0] mem [0:DEPTH-1];

    always @(posedge clk) begin
        if (we) begin
            mem[waddr] <= wdata;
        end
        if (re) begin
            rdata <= mem[raddr];
        end
    end
endmodule

module hilbert_prefix_partitioner #(
    parameter integer KEY_W     = 30,
    parameter integer PREFIX    = 9,
    parameter integer PAYLOAD_W = 16,
    parameter integer ADDR_W    = 10
) (
    input  wire                         clk,
    input  wire                         rst_n,
    input  wire                         start_i,
    input  wire [ADDR_W:0]              frame_n_i,
    input  wire                         in_valid_i,
    output wire                         in_ready_o,
    input  wire [KEY_W-1:0]             key_i,
    input  wire [PAYLOAD_W-1:0]         payload_i,
    output reg                          busy_o,
    output reg                          done_o,
    output reg                          error_o,
    input  wire                         out_re_i,
    input  wire [ADDR_W-1:0]            out_raddr_i,
    output wire [KEY_W+PAYLOAD_W-1:0]   out_packet_o,
    input  wire [PREFIX-1:0]            bucket_q_i,
    output wire [ADDR_W:0]              bucket_base_o,
    output wire [ADDR_W:0]              bucket_end_o,
    output wire [ADDR_W:0]              bucket_count_o
);
    localparam integer COUNT_W  = ADDR_W + 1;
    localparam integer PACKET_W = KEY_W + PAYLOAD_W;
    localparam integer NBKT     = (1 << PREFIX);

    localparam [2:0] S_IDLE    = 3'd0;
    localparam [2:0] S_CLEAR   = 3'd1;
    localparam [2:0] S_INGEST  = 3'd2;
    localparam [2:0] S_PREFIX  = 3'd3;
    localparam [2:0] S_SCATTER = 3'd4;
    localparam [2:0] S_DONE    = 3'd5;
    localparam [2:0] S_ERROR   = 3'd6;

    reg [2:0] state;
    reg [2:0] state_n;

    reg [COUNT_W-1:0] frame_n;
    reg [COUNT_W-1:0] cnt_ptr [0:NBKT-1];
    reg [COUNT_W-1:0] base    [0:NBKT-1];

    reg [PREFIX:0] clear_idx;
    reg [PREFIX:0] prefix_idx;
    reg [COUNT_W-1:0] prefix_sum;
    reg [COUNT_W-1:0] ingest_cnt;
    reg [COUNT_W-1:0] scatter_issue_cnt;
    reg [COUNT_W-1:0] scatter_write_cnt;
    reg scatter_vld_d;

    wire [PREFIX:0] nbkt_count;
    wire [COUNT_W-1:0] n_max_count;
    wire [PACKET_W-1:0] packet_i;
    wire [PREFIX-1:0] bucket_i;
    wire ingest_fire;

    assign nbkt_count  = {1'b1, {PREFIX{1'b0}}};
    assign n_max_count = {1'b1, {ADDR_W{1'b0}}};
    assign packet_i    = {key_i, payload_i};
    assign bucket_i    = key_i[KEY_W-1 -: PREFIX];
    assign in_ready_o  = (state == S_INGEST) && (ingest_cnt < frame_n);
    assign ingest_fire = in_valid_i && in_ready_o;

    wire a_we;
    wire [ADDR_W-1:0] a_waddr;
    wire [PACKET_W-1:0] a_wdata;
    wire a_re;
    wire [ADDR_W-1:0] a_raddr;
    wire [PACKET_W-1:0] a_rdata;

    assign a_we    = ingest_fire;
    assign a_waddr = ingest_cnt[ADDR_W-1:0];
    assign a_wdata = packet_i;
    assign a_re    = (state == S_SCATTER) && (scatter_issue_cnt < frame_n);
    assign a_raddr = scatter_issue_cnt[ADDR_W-1:0];

    hilbert_part_sdp_ram #(
        .DATA_W(PACKET_W),
        .ADDR_W(ADDR_W)
    ) u_buf_a (
        .clk(clk),
        .we(a_we),
        .waddr(a_waddr),
        .wdata(a_wdata),
        .re(a_re),
        .raddr(a_raddr),
        .rdata(a_rdata)
    );

    wire [PREFIX-1:0] scatter_bucket;
    wire [COUNT_W-1:0] scatter_wptr;
    wire b_we;
    wire [ADDR_W-1:0] b_waddr;
    wire [PACKET_W-1:0] b_wdata;

    assign scatter_bucket = a_rdata[PACKET_W-1 -: PREFIX];
    assign scatter_wptr   = cnt_ptr[scatter_bucket];
    assign b_we           = (state == S_SCATTER) && scatter_vld_d;
    assign b_waddr        = scatter_wptr[ADDR_W-1:0];
    assign b_wdata        = a_rdata;

    hilbert_part_sdp_ram #(
        .DATA_W(PACKET_W),
        .ADDR_W(ADDR_W)
    ) u_buf_b (
        .clk(clk),
        .we(b_we),
        .waddr(b_waddr),
        .wdata(b_wdata),
        .re(out_re_i),
        .raddr(out_raddr_i),
        .rdata(out_packet_o)
    );

    always @* begin
        state_n = state;
        case (state)
            S_IDLE: begin
                if (start_i) begin
                    if (frame_n_i > n_max_count) state_n = S_ERROR;
                    else state_n = S_CLEAR;
                end
            end
            S_CLEAR: begin
                if (clear_idx == nbkt_count) state_n = S_INGEST;
            end
            S_INGEST: begin
                if (ingest_cnt == frame_n) state_n = S_PREFIX;
            end
            S_PREFIX: begin
                if (prefix_idx == nbkt_count) state_n = S_SCATTER;
            end
            S_SCATTER: begin
                if (scatter_write_cnt == frame_n) state_n = S_DONE;
            end
            S_DONE: begin
                if (start_i) begin
                    if (frame_n_i > n_max_count) state_n = S_ERROR;
                    else state_n = S_CLEAR;
                end
            end
            S_ERROR: begin
                if (start_i && (frame_n_i <= n_max_count)) state_n = S_CLEAR;
            end
            default: state_n = S_IDLE;
        endcase
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state             <= S_IDLE;
            busy_o            <= 1'b0;
            done_o            <= 1'b0;
            error_o           <= 1'b0;
            frame_n           <= {COUNT_W{1'b0}};
            clear_idx         <= {(PREFIX+1){1'b0}};
            prefix_idx        <= {(PREFIX+1){1'b0}};
            prefix_sum        <= {COUNT_W{1'b0}};
            ingest_cnt        <= {COUNT_W{1'b0}};
            scatter_issue_cnt <= {COUNT_W{1'b0}};
            scatter_write_cnt <= {COUNT_W{1'b0}};
            scatter_vld_d     <= 1'b0;
        end else begin
            state   <= state_n;
            done_o  <= 1'b0;
            error_o <= 1'b0;

            case (state)
                S_IDLE: begin
                    busy_o        <= 1'b0;
                    scatter_vld_d <= 1'b0;
                    if (start_i) begin
                        frame_n           <= frame_n_i;
                        busy_o            <= 1'b1;
                        clear_idx         <= {(PREFIX+1){1'b0}};
                        prefix_idx        <= {(PREFIX+1){1'b0}};
                        prefix_sum        <= {COUNT_W{1'b0}};
                        ingest_cnt        <= {COUNT_W{1'b0}};
                        scatter_issue_cnt <= {COUNT_W{1'b0}};
                        scatter_write_cnt <= {COUNT_W{1'b0}};
                        if (frame_n_i > n_max_count) error_o <= 1'b1;
                    end
                end

                S_CLEAR: begin
                    busy_o        <= 1'b1;
                    scatter_vld_d <= 1'b0;
                    if (clear_idx < nbkt_count) begin
                        cnt_ptr[clear_idx[PREFIX-1:0]] <= {COUNT_W{1'b0}};
                        base[clear_idx[PREFIX-1:0]]    <= {COUNT_W{1'b0}};
                        clear_idx <= clear_idx + 1'b1;
                    end
                end

                S_INGEST: begin
                    busy_o        <= 1'b1;
                    scatter_vld_d <= 1'b0;
                    if (ingest_fire) begin
                        cnt_ptr[bucket_i] <= cnt_ptr[bucket_i] + 1'b1;
                        ingest_cnt        <= ingest_cnt + 1'b1;
                    end
                    if (ingest_cnt == frame_n) begin
                        prefix_idx        <= {(PREFIX+1){1'b0}};
                        prefix_sum        <= {COUNT_W{1'b0}};
                        scatter_issue_cnt <= {COUNT_W{1'b0}};
                        scatter_write_cnt <= {COUNT_W{1'b0}};
                    end
                end

                S_PREFIX: begin
                    busy_o        <= 1'b1;
                    scatter_vld_d <= 1'b0;
                    if (prefix_idx < nbkt_count) begin
                        base[prefix_idx[PREFIX-1:0]]    <= prefix_sum;
                        cnt_ptr[prefix_idx[PREFIX-1:0]] <= prefix_sum;
                        prefix_sum <= prefix_sum + cnt_ptr[prefix_idx[PREFIX-1:0]];
                        prefix_idx <= prefix_idx + 1'b1;
                    end
                    scatter_issue_cnt <= {COUNT_W{1'b0}};
                    scatter_write_cnt <= {COUNT_W{1'b0}};
                end

                S_SCATTER: begin
                    busy_o <= 1'b1;
                    if (scatter_issue_cnt < frame_n) begin
                        scatter_issue_cnt <= scatter_issue_cnt + 1'b1;
                        scatter_vld_d     <= 1'b1;
                    end else begin
                        scatter_vld_d <= 1'b0;
                    end
                    if (b_we) begin
                        cnt_ptr[scatter_bucket] <= cnt_ptr[scatter_bucket] + 1'b1;
                        scatter_write_cnt       <= scatter_write_cnt + 1'b1;
                    end
                end

                S_DONE: begin
                    busy_o        <= 1'b0;
                    done_o        <= 1'b1;
                    scatter_vld_d <= 1'b0;
                    if (start_i) begin
                        frame_n           <= frame_n_i;
                        busy_o            <= 1'b1;
                        clear_idx         <= {(PREFIX+1){1'b0}};
                        prefix_idx        <= {(PREFIX+1){1'b0}};
                        prefix_sum        <= {COUNT_W{1'b0}};
                        ingest_cnt        <= {COUNT_W{1'b0}};
                        scatter_issue_cnt <= {COUNT_W{1'b0}};
                        scatter_write_cnt <= {COUNT_W{1'b0}};
                        if (frame_n_i > n_max_count) error_o <= 1'b1;
                    end
                end

                S_ERROR: begin
                    busy_o        <= 1'b0;
                    error_o       <= 1'b1;
                    scatter_vld_d <= 1'b0;
                    if (start_i && (frame_n_i <= n_max_count)) begin
                        frame_n           <= frame_n_i;
                        clear_idx         <= {(PREFIX+1){1'b0}};
                        prefix_idx        <= {(PREFIX+1){1'b0}};
                        prefix_sum        <= {COUNT_W{1'b0}};
                        ingest_cnt        <= {COUNT_W{1'b0}};
                        scatter_issue_cnt <= {COUNT_W{1'b0}};
                        scatter_write_cnt <= {COUNT_W{1'b0}};
                        busy_o            <= 1'b1;
                        error_o           <= 1'b0;
                    end
                end

                default: begin
                    busy_o        <= 1'b0;
                    scatter_vld_d <= 1'b0;
                end
            endcase
        end
    end

    assign bucket_base_o  = base[bucket_q_i];
    assign bucket_end_o   = (bucket_q_i == {PREFIX{1'b1}}) ? frame_n : base[bucket_q_i + 1'b1];
    assign bucket_count_o = bucket_end_o - bucket_base_o;
endmodule

module hilbert3d_prefix_partition_top #(
    parameter integer BITS      = 10,
    parameter integer PREFIX    = 9,
    parameter integer PAYLOAD_W = 16,
    parameter integer ADDR_W    = 10
) (
    input  wire                         clk,
    input  wire                         rst_n,
    input  wire                         start_i,
    input  wire [ADDR_W:0]              frame_n_i,
    input  wire                         xyz_valid_i,
    output wire                         xyz_ready_o,
    input  wire [BITS-1:0]              x_i,
    input  wire [BITS-1:0]              y_i,
    input  wire [BITS-1:0]              z_i,
    input  wire [PAYLOAD_W-1:0]         payload_i,
    output wire                         busy_o,
    output wire                         done_o,
    output wire                         error_o,
    input  wire                         out_re_i,
    input  wire [ADDR_W-1:0]            out_raddr_i,
    output wire [3*BITS+PAYLOAD_W-1:0]  out_packet_o,
    input  wire [PREFIX-1:0]            bucket_q_i,
    output wire [ADDR_W:0]              bucket_base_o,
    output wire [ADDR_W:0]              bucket_end_o,
    output wire [ADDR_W:0]              bucket_count_o
);
    localparam integer KEY_W   = 3 * BITS;
    localparam integer COUNT_W = ADDR_W + 1;

    reg [COUNT_W-1:0] frame_n_reg;
    reg [COUNT_W-1:0] xyz_accept_cnt;

    wire part_in_ready;
    wire xyz_fire;
    wire h_valid;
    wire [KEY_W-1:0] h_key;
    wire [PAYLOAD_W-1:0] h_payload;

    assign xyz_ready_o = part_in_ready && (xyz_accept_cnt < frame_n_reg);
    assign xyz_fire    = xyz_valid_i && xyz_ready_o;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            frame_n_reg    <= {COUNT_W{1'b0}};
            xyz_accept_cnt <= {COUNT_W{1'b0}};
        end else begin
            if (start_i) begin
                frame_n_reg    <= frame_n_i;
                xyz_accept_cnt <= {COUNT_W{1'b0}};
            end else if (xyz_fire) begin
                xyz_accept_cnt <= xyz_accept_cnt + 1'b1;
            end
        end
    end

    hilbert3d_pipe #(
        .BITS(BITS),
        .META_WIDTH(PAYLOAD_W)
    ) u_hilbert3d_pipe (
        .clk(clk),
        .rst_n(rst_n),
        .ce(1'b1),
        .valid_i(xyz_fire),
        .x_i(x_i),
        .y_i(y_i),
        .z_i(z_i),
        .meta_i(payload_i),
        .valid_o(h_valid),
        .h_o(h_key),
        .meta_o(h_payload)
    );

    hilbert_prefix_partitioner #(
        .KEY_W(KEY_W),
        .PREFIX(PREFIX),
        .PAYLOAD_W(PAYLOAD_W),
        .ADDR_W(ADDR_W)
    ) u_partitioner (
        .clk(clk),
        .rst_n(rst_n),
        .start_i(start_i),
        .frame_n_i(frame_n_i),
        .in_valid_i(h_valid),
        .in_ready_o(part_in_ready),
        .key_i(h_key),
        .payload_i(h_payload),
        .busy_o(busy_o),
        .done_o(done_o),
        .error_o(error_o),
        .out_re_i(out_re_i),
        .out_raddr_i(out_raddr_i),
        .out_packet_o(out_packet_o),
        .bucket_q_i(bucket_q_i),
        .bucket_base_o(bucket_base_o),
        .bucket_end_o(bucket_end_o),
        .bucket_count_o(bucket_count_o)
    );
endmodule
