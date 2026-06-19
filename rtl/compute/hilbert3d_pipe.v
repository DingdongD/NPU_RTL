// 3D Hilbert pipeline encoder for quantized point-cloud coordinates.
//
// Inputs are BITS-bit x/y/z integer coordinates. The output is a 3*BITS-bit
// Hilbert distance/code. The implementation follows the common
// Axes-to-Transpose transform followed by Gray/correction/interleave.
//
// Latency: BITS+2 cycles when ce is held high.
// Throughput: one point per cycle when ce is held high.
`timescale 1ns/1ps

module hilbert3d_qstage #(
    parameter integer BITS       = 10,
    parameter integer QIDX       = 9,
    parameter integer META_WIDTH = 16
)(
    input  wire                  clk,
    input  wire                  rst_n,
    input  wire                  ce,
    input  wire                  valid_i,
    input  wire [BITS-1:0]       x_i,
    input  wire [BITS-1:0]       y_i,
    input  wire [BITS-1:0]       z_i,
    input  wire [META_WIDTH-1:0] meta_i,
    output reg                   valid_o,
    output reg  [BITS-1:0]       x_o,
    output reg  [BITS-1:0]       y_o,
    output reg  [BITS-1:0]       z_o,
    output reg  [META_WIDTH-1:0] meta_o
);
    localparam [BITS-1:0] ONE    = {{(BITS-1){1'b0}}, 1'b1};
    localparam [BITS-1:0] Q_MASK = (ONE << QIDX);
    localparam [BITS-1:0] P_MASK = Q_MASK - ONE;

    reg [BITS-1:0] a0;
    reg [BITS-1:0] a1;
    reg [BITS-1:0] a2;
    reg [BITS-1:0] t;

    always @* begin
        a0 = x_i;
        a1 = y_i;
        a2 = z_i;
        t  = {BITS{1'b0}};

        if (a0[QIDX]) begin
            a0 = a0 ^ P_MASK;
        end

        if (a1[QIDX]) begin
            a0 = a0 ^ P_MASK;
        end else begin
            t  = (a0 ^ a1) & P_MASK;
            a0 = a0 ^ t;
            a1 = a1 ^ t;
        end

        if (a2[QIDX]) begin
            a0 = a0 ^ P_MASK;
        end else begin
            t  = (a0 ^ a2) & P_MASK;
            a0 = a0 ^ t;
            a2 = a2 ^ t;
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_o <= 1'b0;
            x_o     <= {BITS{1'b0}};
            y_o     <= {BITS{1'b0}};
            z_o     <= {BITS{1'b0}};
            meta_o  <= {META_WIDTH{1'b0}};
        end else if (ce) begin
            valid_o <= valid_i;
            x_o     <= a0;
            y_o     <= a1;
            z_o     <= a2;
            meta_o  <= meta_i;
        end
    end
endmodule

module hilbert3d_finish #(
    parameter integer BITS       = 10,
    parameter integer META_WIDTH = 16
)(
    input  wire                  clk,
    input  wire                  rst_n,
    input  wire                  ce,
    input  wire                  valid_i,
    input  wire [BITS-1:0]       x_i,
    input  wire [BITS-1:0]       y_i,
    input  wire [BITS-1:0]       z_i,
    input  wire [META_WIDTH-1:0] meta_i,
    output reg                   valid_o,
    output reg  [3*BITS-1:0]     h_o,
    output reg  [META_WIDTH-1:0] meta_o
);
    integer i;
    integer j;

    reg [BITS-1:0] g0;
    reg [BITS-1:0] g1;
    reg [BITS-1:0] g2;
    reg [BITS-1:0] corr;
    reg [BITS-1:0] f0;
    reg [BITS-1:0] f1;
    reg [BITS-1:0] f2;
    reg [3*BITS-1:0] h_comb;
    reg valid_d;
    reg [3*BITS-1:0] h_d;
    reg [META_WIDTH-1:0] meta_d;

    always @* begin
        g0 = x_i;
        g1 = y_i ^ g0;
        g2 = z_i ^ g1;

        corr = {BITS{1'b0}};
        for (i = 0; i < BITS; i = i + 1) begin
            corr[i] = 1'b0;
            for (j = i + 1; j < BITS; j = j + 1) begin
                corr[i] = corr[i] ^ g2[j];
            end
        end

        f0 = g0 ^ corr;
        f1 = g1 ^ corr;
        f2 = g2 ^ corr;

        h_comb = {3*BITS{1'b0}};
        for (i = 0; i < BITS; i = i + 1) begin
            h_comb[3*i+2] = f0[i];
            h_comb[3*i+1] = f1[i];
            h_comb[3*i]   = f2[i];
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_o <= 1'b0;
            h_o     <= {3*BITS{1'b0}};
            meta_o  <= {META_WIDTH{1'b0}};
            valid_d <= 1'b0;
            h_d     <= {3*BITS{1'b0}};
            meta_d  <= {META_WIDTH{1'b0}};
        end else if (ce) begin
            valid_d <= valid_i;
            h_d     <= h_comb;
            meta_d  <= meta_i;
            valid_o <= valid_d;
            h_o     <= h_d;
            meta_o  <= meta_d;
        end
    end
endmodule

module hilbert3d_pipe #(
    parameter integer BITS       = 10,
    parameter integer META_WIDTH = 16
)(
    input  wire                  clk,
    input  wire                  rst_n,
    input  wire                  ce,
    input  wire                  valid_i,
    input  wire [BITS-1:0]       x_i,
    input  wire [BITS-1:0]       y_i,
    input  wire [BITS-1:0]       z_i,
    input  wire [META_WIDTH-1:0] meta_i,
    output wire                  valid_o,
    output wire [3*BITS-1:0]     h_o,
    output wire [META_WIDTH-1:0] meta_o
);
    wire [BITS-1:0]       x_s     [0:BITS-1];
    wire [BITS-1:0]       y_s     [0:BITS-1];
    wire [BITS-1:0]       z_s     [0:BITS-1];
    wire [META_WIDTH-1:0] meta_s  [0:BITS-1];
    wire                  valid_s [0:BITS-1];

    reg [BITS-1:0]       x_in_r;
    reg [BITS-1:0]       y_in_r;
    reg [BITS-1:0]       z_in_r;
    reg [META_WIDTH-1:0] meta_in_r;
    reg                  valid_in_r;

    assign x_s[0]     = x_in_r;
    assign y_s[0]     = y_in_r;
    assign z_s[0]     = z_in_r;
    assign meta_s[0]  = meta_in_r;
    assign valid_s[0] = valid_in_r;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            x_in_r     <= {BITS{1'b0}};
            y_in_r     <= {BITS{1'b0}};
            z_in_r     <= {BITS{1'b0}};
            meta_in_r  <= {META_WIDTH{1'b0}};
            valid_in_r <= 1'b0;
        end else if (ce) begin
            x_in_r     <= x_i;
            y_in_r     <= y_i;
            z_in_r     <= z_i;
            meta_in_r  <= meta_i;
            valid_in_r <= valid_i;
        end
    end

    genvar gi;
    generate
        for (gi = 0; gi < BITS-1; gi = gi + 1) begin : GEN_Q_STAGE
            localparam integer STAGE_QIDX = BITS - 1 - gi;

            hilbert3d_qstage #(
                .BITS(BITS),
                .QIDX(STAGE_QIDX),
                .META_WIDTH(META_WIDTH)
            ) u_qstage (
                .clk(clk),
                .rst_n(rst_n),
                .ce(ce),
                .valid_i(valid_s[gi]),
                .x_i(x_s[gi]),
                .y_i(y_s[gi]),
                .z_i(z_s[gi]),
                .meta_i(meta_s[gi]),
                .valid_o(valid_s[gi+1]),
                .x_o(x_s[gi+1]),
                .y_o(y_s[gi+1]),
                .z_o(z_s[gi+1]),
                .meta_o(meta_s[gi+1])
            );
        end
    endgenerate

    hilbert3d_finish #(
        .BITS(BITS),
        .META_WIDTH(META_WIDTH)
    ) u_finish (
        .clk(clk),
        .rst_n(rst_n),
        .ce(ce),
        .valid_i(valid_s[BITS-1]),
        .x_i(x_s[BITS-1]),
        .y_i(y_s[BITS-1]),
        .z_i(z_s[BITS-1]),
        .meta_i(meta_s[BITS-1]),
        .valid_o(valid_o),
        .h_o(h_o),
        .meta_o(meta_o)
    );
endmodule
