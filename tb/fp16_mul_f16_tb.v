// Self-checking TB for fp16_mul_f16. "a b y" fp16 triples, bit-exact vs numpy fp16 mul.
`timescale 1ns/1ps
module fp16_mul_f16_tb;
    reg  [15:0] a, b, exp_y;
    wire [15:0] y;
    integer fd, r, n, errors;
    fp16_mul_f16 dut (.a(a), .b(b), .y(y));
    initial begin
        errors = 0; n = 0;
        fd = $fopen("../test_vectors/fp16_mul_f16.hex", "r");
        if (fd == 0) begin $display("FATAL: open fp16_mul_f16.hex"); $finish; end
        r = $fscanf(fd, "%h %h %h", a, b, exp_y);
        while (r == 3) begin
            #1; n = n + 1;
            if (y !== exp_y) begin
                errors = errors + 1;
                if (errors <= 20) $display("MISMATCH a=%h b=%h got=%h exp=%h", a, b, y, exp_y);
            end
            r = $fscanf(fd, "%h %h %h", a, b, exp_y);
        end
        $fclose(fd);
        $display("fp16_mul_f16: %0d vectors, %0d errors", n, errors);
        if (errors == 0) $display("RESULT: PASS"); else $display("RESULT: FAIL");
        $finish;
    end
endmodule
