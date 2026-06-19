// Self-checking TB for systolic_matmul (FP16 systolic W8A16 engine). Weights are
// served over the AXI4 read interface from axi_wmem (weight DRAM) at wbase=0.
`timescale 1ns/1ps
`include "smm_params.vh"
module systolic_matmul_tb;
	    localparam M = `SMM_M, N = `SMM_N, K = `SMM_K;
	    localparam WWORDS = N*K;

    reg clk = 0, rst_n = 0, start = 0;
    always #5 clk = ~clk;

    reg [15:0] xmem [0:M*K-1];
    reg [15:0] smem [0:N-1];
    reg [15:0] bmem [0:N-1];
    reg [15:0] yref [0:M*N-1];
    reg [15:0] ymem [0:M*N-1];

    wire [31:0] x_addr, s_addr, b_addr, y_addr;
    wire [15:0] x_data, s_data, b_data, y_data;
    wire        y_we, busy, done;
    // matmul <-> weight DRAM (AXI read)
    wire        arvalid, arready, rvalid, rready, rlast;
    wire [31:0] araddr; wire [7:0] arlen; wire [63:0] rdata;

    assign x_data = xmem[x_addr];
    assign s_data = smem[s_addr];
    assign b_data = bmem[b_addr];

    systolic_matmul #(.AW(32), .R(4), .C(4), .KMAX(5120)) dut (
        .clk(clk), .rst_n(rst_n), .start(start),
	        .M(M[15:0]), .N({16'd0, N[15:0]}), .K(K[15:0]), .has_bias(`SMM_HAS_BIAS), .wbase(32'd0),
        .x_addr(x_addr), .x_data(x_data),
        .s_addr(s_addr), .s_data(s_data), .b_addr(b_addr), .b_data(b_data),
        .arvalid(arvalid), .arready(arready), .araddr(araddr), .arlen(arlen),
        .rvalid(rvalid), .rready(rready), .rdata(rdata), .rlast(rlast),
        .y_we(y_we), .y_addr(y_addr), .y_data(y_data), .busy(busy), .done(done));

    axi_wmem #(.AW(32), .WSZ(65536), .LAT(4)) u_w (
        .clk(clk), .rst_n(rst_n),
        .arvalid(arvalid), .arready(arready), .araddr(araddr), .arlen(arlen),
        .rvalid(rvalid), .rready(rready), .rdata(rdata), .rlast(rlast));

    always @(posedge clk) if (y_we) ymem[y_addr] <= y_data;

    integer i, errors;
    initial begin
        for (i = 0; i < 65536; i = i + 1) u_w.wmem[i] = 8'd0;   // padding cols read 0
        $readmemh("../test_vectors/smm_x.hex", xmem);
	        $readmemh("../test_vectors/smm_w.hex", u_w.wmem, 0, WWORDS-1); // weight DRAM backend
        $readmemh("../test_vectors/smm_s.hex", smem);
        $readmemh("../test_vectors/smm_b.hex", bmem);
        $readmemh("../test_vectors/smm_y.hex", yref);
        @(negedge clk); rst_n = 1;
        @(negedge clk); start = 1;
        @(negedge clk); start = 0;
        wait (done);
        @(posedge clk);
        errors = 0;
        for (i = 0; i < M*N; i = i + 1)
            if (ymem[i] !== yref[i]) begin
                errors = errors + 1;
                if (errors <= 20) $display("MISMATCH y[%0d] got=%h exp=%h", i, ymem[i], yref[i]);
            end
        $display("systolic_matmul: M=%0d N=%0d K=%0d, %0d outputs, %0d errors", M, N, K, M*N, errors);
        if (errors == 0) $display("RESULT: PASS"); else $display("RESULT: FAIL");
        $finish;
    end
    initial begin #20000000 $display("TIMEOUT"); $finish; end
endmodule
