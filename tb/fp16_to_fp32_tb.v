// Self-checking TB for fp16_to_fp32. Reads "a y" (fp16 hex, fp32 hex).
`timescale 1ns/1ps
module fp16_to_fp32_tb;
    reg  [15:0] a;
    wire [31:0] y;
    reg  [31:0] exp_y;
    integer fd, r, n, errors;

    fp16_to_fp32 dut (.a(a), .y(y));

    initial begin
        errors = 0; n = 0;
        fd = $fopen("../test_vectors/fp16_to_fp32.hex", "r");
        if (fd == 0) begin $display("FATAL: open fp16_to_fp32.hex"); $finish; end
        r = $fscanf(fd, "%h %h", a, exp_y);
        while (r == 2) begin
            #1; n = n + 1;
            if (y !== exp_y) begin
                errors = errors + 1;
                if (errors <= 20) $display("MISMATCH a=%h got=%h exp=%h", a, y, exp_y);
            end
            r = $fscanf(fd, "%h %h", a, exp_y);
        end
        $fclose(fd);
        $display("fp16_to_fp32: %0d vectors, %0d errors", n, errors);
        if (errors == 0) $display("RESULT: PASS"); else $display("RESULT: FAIL");
        $finish;
    end
endmodule
