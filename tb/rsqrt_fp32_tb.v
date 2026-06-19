// Self-checking TB for rsqrt_fp32. Reads "x y" (fp32 in, fp32 out) and checks
// bit-exact vs the software model (accuracy vs true 1/sqrt is asserted in the
// generator).
`timescale 1ns/1ps
module rsqrt_fp32_tb;
    reg  [31:0] x, exp_y;
    wire [31:0] y;
    integer fd, r, n, errors;

    rsqrt_fp32 dut (.x(x), .y(y));

    initial begin
        errors = 0; n = 0;
        fd = $fopen("../test_vectors/rsqrt_fp32.hex", "r");
        if (fd == 0) begin $display("FATAL: open rsqrt_fp32.hex"); $finish; end
        r = $fscanf(fd, "%h %h", x, exp_y);
        while (r == 2) begin
            #1; n = n + 1;
            if (y !== exp_y) begin
                errors = errors + 1;
                if (errors <= 20) $display("MISMATCH x=%h got=%h exp=%h", x, y, exp_y);
            end
            r = $fscanf(fd, "%h %h", x, exp_y);
        end
        $fclose(fd);
        $display("rsqrt_fp32: %0d vectors, %0d errors", n, errors);
        if (errors == 0) $display("RESULT: PASS"); else $display("RESULT: FAIL");
        $finish;
    end
endmodule
