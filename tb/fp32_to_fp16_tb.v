// Self-checking TB for fp32_to_fp16. Reads "a y" (fp32 hex, fp16 hex).
`timescale 1ns/1ps
module fp32_to_fp16_tb;
    reg  [31:0] a;
    wire [15:0] y;
    reg  [15:0] exp_y;
    integer fd, r, n, errors;

    fp32_to_fp16 dut (.a(a), .y(y));

    initial begin
        errors = 0; n = 0;
        fd = $fopen("../test_vectors/fp32_to_fp16.hex", "r");
        if (fd == 0) begin $display("FATAL: open fp32_to_fp16.hex"); $finish; end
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
        $display("fp32_to_fp16: %0d vectors, %0d errors", n, errors);
        if (errors == 0) $display("RESULT: PASS"); else $display("RESULT: FAIL");
        $finish;
    end
endmodule
