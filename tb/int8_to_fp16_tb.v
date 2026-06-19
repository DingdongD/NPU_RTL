// Self-checking TB for int8_to_fp16. Reads "x y" (int8 hex, fp16 hex).
`timescale 1ns/1ps
module int8_to_fp16_tb;
    reg  [7:0]  x;
    wire [15:0] y;
    reg  [15:0] exp_y;
    integer fd, r, n, errors;

    int8_to_fp16 dut (.x(x), .y(y));

    initial begin
        errors = 0; n = 0;
        fd = $fopen("../test_vectors/int8_to_fp16.hex", "r");
        if (fd == 0) begin $display("FATAL: open int8_to_fp16.hex"); $finish; end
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
        $display("int8_to_fp16: %0d vectors, %0d errors", n, errors);
        if (errors == 0) $display("RESULT: PASS"); else $display("RESULT: FAIL");
        $finish;
    end
endmodule
