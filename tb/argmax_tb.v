`timescale 1ns/1ps

module argmax_tb;
    localparam AW = 32;
    localparam MEM_DEPTH = 512;

    reg clk;
    reg rst_n;
    reg start;
    reg [31:0] N;
    wire [AW-1:0] in_addr;
    reg [15:0] in_data;
    wire [31:0] out_idx;
    wire busy;
    wire done;

    reg [15:0] mem [0:MEM_DEPTH-1];

    argmax #(.AW(AW)) dut (
        .clk(clk),
        .rst_n(rst_n),
        .start(start),
        .N(N),
        .in_addr(in_addr),
        .in_data(in_data),
        .out_idx(out_idx),
        .busy(busy),
        .done(done)
    );

    initial clk = 1'b0;
    always #5 clk = ~clk;

    always @(*) begin
        if (in_addr < MEM_DEPTH)
            in_data = mem[in_addr];
        else
            in_data = 16'h0000;
    end

    function is_nan16;
        input [15:0] x;
        begin
            is_nan16 = (x[14:10] == 5'h1f) && (x[9:0] != 10'h000);
        end
    endfunction

    function is_zero16;
        input [15:0] x;
        begin
            is_zero16 = (x[14:0] == 15'h0000);
        end
    endfunction

    function fp16_gt;
        input [15:0] a;
        input [15:0] b;
        begin
            if (is_nan16(a) || is_nan16(b))
                fp16_gt = 1'b0;
            else if (is_zero16(a) && is_zero16(b))
                fp16_gt = 1'b0;
            else if (a[15] != b[15])
                fp16_gt = b[15];
            else if (a[15])
                fp16_gt = (a[14:0] < b[14:0]);
            else
                fp16_gt = (a[14:0] > b[14:0]);
        end
    endfunction

    task golden_argmax;
        input integer len;
        output [31:0] idx;
        integer i;
        reg [15:0] maxv;
        reg max_valid;
        begin
            idx = 32'd0;
            maxv = 16'hfc00;
            max_valid = 1'b0;
            for (i = 0; i < len; i = i + 1) begin
                if (!is_nan16(mem[i]) && (!max_valid || fp16_gt(mem[i], maxv))) begin
                    maxv = mem[i];
                    idx = i[31:0];
                    max_valid = 1'b1;
                end
            end
        end
    endtask

    task run_case;
        input integer len;
        input [31:0] expected;
        integer timeout;
        begin
            @(negedge clk);
            N = len[31:0];
            start = 1'b1;
            @(negedge clk);
            start = 1'b0;
            timeout = 0;
            while (!done && timeout < 2000) begin
                @(posedge clk);
                timeout = timeout + 1;
            end
            if (!done)
                $fatal(1, "argmax timeout len=%0d", len);
            if (out_idx !== expected)
                $fatal(1, "argmax mismatch len=%0d got=%0d expected=%0d", len, out_idx, expected);
            @(posedge clk);
        end
    endtask

    integer i;
    integer t;
    integer len;
    reg [31:0] expected;

    initial begin
        rst_n = 1'b0;
        start = 1'b0;
        N = 32'd0;
        for (i = 0; i < MEM_DEPTH; i = i + 1)
            mem[i] = 16'h0000;

        repeat (4) @(posedge clk);
        rst_n = 1'b1;
        repeat (2) @(posedge clk);

        run_case(0, 32'd0);

        mem[0] = 16'hbc00; // -1
        mem[1] = 16'h8000; // -0
        mem[2] = 16'h0000; // +0, tie with -0: keep index 1
        mem[3] = 16'hba00; // -0.75
        golden_argmax(4, expected);
        run_case(4, expected);

        mem[0] = 16'h3c00; // 1
        mem[1] = 16'h3c00; // first tie wins
        mem[2] = 16'h3800;
        golden_argmax(3, expected);
        run_case(3, expected);

        mem[0] = 16'h7e00; // NaN ignored
        mem[1] = 16'hfc00; // -inf, first valid
        mem[2] = 16'hc000; // -2 > -inf
        mem[3] = 16'h7c00; // +inf
        mem[4] = 16'h7e01; // NaN ignored
        golden_argmax(5, expected);
        run_case(5, expected);

        mem[0] = 16'h7e00;
        mem[1] = 16'h7fff;
        golden_argmax(2, expected);
        run_case(2, expected);

        for (t = 0; t < 100; t = t + 1) begin
            len = 1 + ($random & 32'h7fffffff) % 257;
            for (i = 0; i < len; i = i + 1) begin
                case (($random & 32'h7fffffff) % 32)
                    0: mem[i] = 16'h7e00;
                    1: mem[i] = 16'h0000;
                    2: mem[i] = 16'h8000;
                    3: mem[i] = 16'h7c00;
                    4: mem[i] = 16'hfc00;
                    default: mem[i] = $random;
                endcase
            end
            golden_argmax(len, expected);
            run_case(len, expected);
        end

        $display("argmax_tb: PASS");
        $finish;
    end
endmodule
