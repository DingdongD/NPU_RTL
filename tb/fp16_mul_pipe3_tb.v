`timescale 1ns/1ps
module fp16_mul_pipe3_tb;
    reg clk, rst_n, in_valid;
    reg [15:0] a, b;
    reg [15:0] file_a, file_b;
    reg [31:0] file_y;
    wire out_valid;
    wire [31:0] y;

    integer fd, r, n, checked, errors, cycles;
    reg [31:0] exp_q [0:99999];

    fp16_mul_pipe3 dut (
        .clk(clk), .rst_n(rst_n), .in_valid(in_valid),
        .a(a), .b(b), .out_valid(out_valid), .y(y)
    );

    initial clk = 1'b0;
    always #5 clk = ~clk;

    initial begin
        rst_n = 1'b0;
        in_valid = 1'b0;
        a = 16'd0;
        b = 16'd0;
        n = 0;
        checked = 0;
        errors = 0;
        cycles = 0;

        repeat (4) @(posedge clk);
        rst_n = 1'b1;

        fd = $fopen("../test_vectors/fp16_mul.hex", "r");
        if (fd == 0) begin
            $display("FATAL: cannot open ../test_vectors/fp16_mul.hex");
            $finish;
        end

        r = $fscanf(fd, "%h %h %h", file_a, file_b, file_y);
        while (r == 3) begin
            @(negedge clk);
            a = file_a;
            b = file_b;
            exp_q[n] = file_y;
            in_valid = 1'b1;
            n = n + 1;
            r = $fscanf(fd, "%h %h %h", file_a, file_b, file_y);
        end
        @(negedge clk);
        in_valid = 1'b0;
        $fclose(fd);

        while (checked < n && cycles < 1000) begin
            @(posedge clk);
            cycles = cycles + 1;
        end

        $display("fp16_mul_pipe3: %0d vectors, %0d errors", checked, errors);
        if (errors == 0 && checked == n) $display("RESULT: PASS");
        else                             $display("RESULT: FAIL");
        $finish;
    end

    always @(posedge clk) begin
        #1;
        if (rst_n && out_valid) begin
            if (y !== exp_q[checked]) begin
                errors = errors + 1;
                if (errors <= 20)
                    $display("MISMATCH[%0d] got=%h exp=%h", checked, y, exp_q[checked]);
            end
            checked = checked + 1;
        end
    end
endmodule
