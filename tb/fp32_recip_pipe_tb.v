`timescale 1ns/1ps
module fp32_recip_pipe_tb;
    reg clk, rst_n, in_valid;
    reg [31:0] x, exp_y;
    wire out_valid;
    wire [31:0] y;

    integer fd, r, n, errors, wait_cycles;

    fp32_recip_pipe dut (
        .clk(clk), .rst_n(rst_n), .in_valid(in_valid),
        .x(x), .out_valid(out_valid), .y(y)
    );

    initial clk = 1'b0;
    always #5 clk = ~clk;

    initial begin
        rst_n = 1'b0; in_valid = 1'b0; x = 32'd0;
        n = 0; errors = 0;
        repeat (4) @(posedge clk);
        rst_n = 1'b1;

        fd = $fopen("../test_vectors/fp32_recip.hex", "r");
        if (fd == 0) begin $display("FATAL: open fp32_recip.hex"); $finish; end

        r = $fscanf(fd, "%h %h", x, exp_y);
        while (r == 2) begin
            @(negedge clk);
            in_valid = 1'b1;
            @(posedge clk);
            @(negedge clk);
            in_valid = 1'b0;

            wait_cycles = 0;
            while (!out_valid && wait_cycles < 200) begin
                @(posedge clk);
                wait_cycles = wait_cycles + 1;
            end

            n = n + 1;
            if (!out_valid) begin
                errors = errors + 1;
                if (errors <= 20) $display("TIMEOUT x=%h", x);
            end else if (y !== exp_y) begin
                errors = errors + 1;
                if (errors <= 20) $display("MISMATCH[%0d] x=%h got=%h exp=%h", n, x, y, exp_y);
            end

            r = $fscanf(fd, "%h %h", x, exp_y);
        end
        $fclose(fd);

        $display("fp32_recip_pipe: %0d vectors, %0d errors", n, errors);
        if (errors == 0) $display("RESULT: PASS"); else $display("RESULT: FAIL");
        $finish;
    end
endmodule
