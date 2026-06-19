// Self-checking golden TB for hilbert3d_pipe.
`timescale 1ns/1ps
`include "hilbert3d_params.vh"

module hilbert3d_pipe_tb;
    localparam BITS = `HILBERT3D_BITS;
    localparam N    = `HILBERT3D_N;

    reg clk = 1'b0;
    reg rst_n = 1'b0;
    reg ce = 1'b1;
    reg valid_i = 1'b0;
    reg [BITS-1:0] x_i = {BITS{1'b0}};
    reg [BITS-1:0] y_i = {BITS{1'b0}};
    reg [BITS-1:0] z_i = {BITS{1'b0}};
    reg [15:0] meta_i = 16'd0;

    wire valid_o;
    wire [3*BITS-1:0] h_o;
    wire [15:0] meta_o;

    reg [BITS-1:0] x_vec [0:N-1];
    reg [BITS-1:0] y_vec [0:N-1];
    reg [BITS-1:0] z_vec [0:N-1];
    reg [15:0] meta_vec [0:N-1];
    reg [3*BITS-1:0] h_ref [0:N-1];

    integer fd;
    integer r;
    integer i;
    integer sent;
    integer got;
    integer errors;
    integer cycles;
    integer issue_phase;

    hilbert3d_pipe #(
        .BITS(BITS),
        .META_WIDTH(16)
    ) dut (
        .clk(clk),
        .rst_n(rst_n),
        .ce(ce),
        .valid_i(valid_i),
        .x_i(x_i),
        .y_i(y_i),
        .z_i(z_i),
        .meta_i(meta_i),
        .valid_o(valid_o),
        .h_o(h_o),
        .meta_o(meta_o)
    );

    always #5 clk = ~clk;

    always @(posedge clk) begin
        if (rst_n) begin
            #1;
            cycles = cycles + 1;

            if (ce && (valid_o === 1'b1)) begin
                if (meta_o >= N) begin
                    errors = errors + 1;
                    if (errors <= 20)
                        $display("BAD_META meta=%0d", meta_o);
                end else begin
                    if (h_o !== h_ref[meta_o]) begin
                        errors = errors + 1;
                        if (errors <= 20) begin
                            $display("MISMATCH meta=%0d got=%h exp=%h",
                                     meta_o, h_o, h_ref[meta_o]);
                            $display("  finish_in x=%h y=%h z=%h valid_i=%b",
                                     dut.u_finish.x_i, dut.u_finish.y_i,
                                     dut.u_finish.z_i, dut.u_finish.valid_i);
                        end
                    end
                    got = got + 1;
                end
            end
        end
    end

    initial begin
        fd = $fopen("../test_vectors/hilbert3d.hex", "r");
        if (fd == 0) begin
            $display("FATAL: open hilbert3d.hex");
            $finish;
        end

        for (i = 0; i < N; i = i + 1) begin
            r = $fscanf(fd, "%h %h %h %h %h",
                        x_vec[i], y_vec[i], z_vec[i], meta_vec[i], h_ref[i]);
            if (r != 5) begin
                $display("FATAL: vector parse failed at %0d", i);
                $finish;
            end
        end
        $fclose(fd);

        sent = 0;
        got = 0;
        errors = 0;
        cycles = 0;
        issue_phase = 0;

        repeat (4) @(posedge clk);
        @(negedge clk);
        rst_n = 1'b1;
        valid_i = 1'b0;
        ce = 1'b1;
        repeat (BITS + 2) @(posedge clk);

        while (sent < N) begin
            @(negedge clk);
            ce = ((issue_phase % 17) == 9) ? 1'b0 : 1'b1;
            issue_phase = issue_phase + 1;
            if (ce) begin
                valid_i = 1'b1;
                x_i = x_vec[sent];
                y_i = y_vec[sent];
                z_i = z_vec[sent];
                meta_i = meta_vec[sent];
                sent = sent + 1;
            end else begin
                valid_i = 1'b0;
            end
        end

        @(negedge clk);
        ce = 1'b1;
        valid_i = 1'b0;
        x_i = {BITS{1'b0}};
        y_i = {BITS{1'b0}};
        z_i = {BITS{1'b0}};
        meta_i = 16'd0;

        while (got < N && cycles < (N + (N / 8) + 4*BITS + 200)) begin
            @(posedge clk);
        end

        if (got != N) begin
            errors = errors + 1;
            $display("COUNT_MISMATCH got=%0d exp=%0d", got, N);
        end

        $display("hilbert3d_pipe: bits=%0d n=%0d got=%0d errors=%0d",
                 BITS, N, got, errors);
        if (errors == 0) $display("RESULT: PASS"); else $display("RESULT: FAIL");
        $finish;
    end

    initial begin
        #200000000;
        $display("TIMEOUT");
        $finish;
    end
endmodule
