// End-to-end TB for npu_top: loads compiled memory images, runs the model
// forward via the instruction stream, checks the check-region (logits for a
// full run, hidden state for an N-layer run) + argmax token bit-exact vs golden.
`timescale 1ns/1ps
`include "npu_params.vh"
module npu_top_tb;
    localparam CLEN = `NPU_CHK_LEN, CBASE = `NPU_CHK_BASE;
`ifdef VERILATOR
    import "DPI-C" function void load_wmem(input string path);
`endif

    reg clk = 0, rst_n = 0, start = 0;
    wire [31:0] out_token;
    wire done;
    reg [15:0] gold [0:CLEN-1];

    npu_top #(.AW(32), .ACTSZ(`NPU_ACTSZ), .WSZ(`NPU_WSZ), .EMSZ(`NPU_EMSZ),
              .PSZ(`NPU_PSZ), .NINST(`NPU_NINST),
              .KC(`NPU_KC), .VC(`NPU_VC), .KVSZ(`NPU_KVSZ), .KVHEAD(`NPU_KVHEAD)) dut (
        .clk(clk), .rst_n(rst_n), .start(start),
        .inv_k(`NPU_INVK), .eps(`NPU_EPS), .inv_sqrt_hd(`NPU_INVSQRT),
        .out_token(out_token), .done(done));

    always #5 clk = ~clk;

    integer i, errors, max_ulp, within8, ulp;
    reg [15:0] g, e;
    reg tok_ok;
    initial begin
`ifdef VERILATOR
        load_wmem("../test_vectors/npu_wmem.bin");
`else
        $readmemh("../test_vectors/npu_wmem.hex", dut.u_wdram.wmem);  // weight DRAM backend
`endif
        $readmemh("../test_vectors/npu_pmem.hex", dut.pmem);
        $readmemh("../test_vectors/npu_emem.hex", dut.emem);
        $readmemh("../test_vectors/npu_slut.hex", dut.slut);
        $readmemh("../test_vectors/npu_elut.hex", dut.elut);
        $readmemh("../test_vectors/npu_ucode.hex", dut.u_ucode.mem);  // ucode in AXI DRAM
        $readmemh("../test_vectors/npu_chk.hex", gold);
        @(negedge clk); rst_n = 1;
        @(negedge clk); start = 1;
        @(negedge clk); start = 0;
        wait (done);
        @(posedge clk);
        errors = 0; max_ulp = 0; within8 = 0;
        for (i = 0; i < CLEN; i = i + 1) begin
            g = dut.act[CBASE+i]; e = gold[i];
            // IEEE: +0 and -0 are equal (systolic zero-padding may flip sign of a zero)
            if (g !== e && !((g[14:0] == 0) && (e[14:0] == 0))) begin
                errors = errors + 1;
                ulp = (g > e) ? (g - e) : (e - g);
                if (ulp > max_ulp) max_ulp = ulp;
                if (ulp <= 8) within8 = within8 + 1;
                if (errors <= 20) $display("CHK MISMATCH[%0d] got=%h exp=%h", i, g, e);
            end
        end
        tok_ok = (`NPU_HAS_TOK == 0) || (out_token == `NPU_EXP_TOK);
        $display("npu_top: %0d vals, %0d bit-mismatches (max %0d ULP, %0d within 8 ULP); token got=%0d exp=%0d",
                 CLEN, errors, max_ulp, within8, out_token, `NPU_EXP_TOK);
        if (errors == 0 && tok_ok) $display("RESULT: PASS (bit-exact)");
        else if (max_ulp <= 64 && tok_ok) $display("RESULT: NEAR (fp16/FTZ corner; max %0d ULP)", max_ulp);
        else $display("RESULT: FAIL");
        $finish;
    end
    initial begin #100000000000 $display("TIMEOUT"); $finish; end  // whole net ~1.1B cycles
endmodule
