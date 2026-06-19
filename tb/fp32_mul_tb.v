// Self-checking TB for fp32_mul. Reads "a b y" hex triples (all fp32),
// asserts bit-exact equality vs numpy float32 multiply.
`timescale 1ns/1ps
module fp32_mul_tb;
    reg  [31:0] a, b, exp_y;
    wire [31:0] y;
    integer fd, r, n, errors;

    fp32_mul dut (.a(a), .b(b), .y(y));

    initial begin
        errors = 0; n = 0;
        fd = $fopen("../test_vectors/fp32_mul.hex", "r");
        if (fd == 0) begin $display("FATAL: open fp32_mul.hex"); $finish; end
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
        $display("fp32_mul: %0d vectors, %0d errors", n, errors);
        if (errors == 0) $display("RESULT: PASS"); else $display("RESULT: FAIL");
        $finish;
    end
endmodule
