// Self-checking TB for hilbert3d_prefix_partition_top.
`timescale 1ns/1ps
`include "hilbert3d_part_params.vh"

module hilbert3d_prefix_partition_tb;
    localparam BITS   = `HILBERT3D_PART_BITS;
    localparam KEY_W  = `HILBERT3D_PART_KEY_W;
    localparam PREFIX = `HILBERT3D_PART_PREFIX;
    localparam N      = `HILBERT3D_PART_N;
    localparam ADDR_W = `HILBERT3D_PART_ADDR_W;
    localparam NBKT   = `HILBERT3D_PART_NBKT;
    localparam [ADDR_W:0] FRAME_N = N;

    reg clk = 1'b0;
    reg rst_n = 1'b0;
    reg start_i = 1'b0;
    reg xyz_valid_i = 1'b0;
    wire xyz_ready_o;
    reg [BITS-1:0] x_i = {BITS{1'b0}};
    reg [BITS-1:0] y_i = {BITS{1'b0}};
    reg [BITS-1:0] z_i = {BITS{1'b0}};
    reg [15:0] payload_i = 16'd0;

    wire busy_o;
    wire done_o;
    wire error_o;

    reg out_re_i = 1'b0;
    reg [ADDR_W-1:0] out_raddr_i = {ADDR_W{1'b0}};
    wire [KEY_W+16-1:0] out_packet_o;

    reg [PREFIX-1:0] bucket_q_i = {PREFIX{1'b0}};
    wire [ADDR_W:0] bucket_base_o;
    wire [ADDR_W:0] bucket_end_o;
    wire [ADDR_W:0] bucket_count_o;

    reg [BITS-1:0] x_vec [0:N-1];
    reg [BITS-1:0] y_vec [0:N-1];
    reg [BITS-1:0] z_vec [0:N-1];
    reg [15:0] payload_vec [0:N-1];
    reg [KEY_W-1:0] key_vec [0:N-1];
    reg [PREFIX-1:0] prefix_vec [0:N-1];

    reg [KEY_W-1:0] exp_key [0:N-1];
    reg [15:0] exp_payload [0:N-1];
    reg [PREFIX-1:0] exp_prefix [0:N-1];

    reg [ADDR_W:0] exp_base [0:NBKT-1];
    reg [ADDR_W:0] exp_end [0:NBKT-1];
    reg [ADDR_W:0] exp_count [0:NBKT-1];

    integer fd;
    integer r;
    integer i;
    integer b;
    integer sent;
    integer phase;
    integer errors;
    integer cycles;
    reg accepted;
    reg [KEY_W-1:0] got_key;
    reg [15:0] got_payload;
    reg [PREFIX-1:0] got_prefix;

    hilbert3d_prefix_partition_top #(
        .BITS(BITS),
        .PREFIX(PREFIX),
        .PAYLOAD_W(16),
        .ADDR_W(ADDR_W)
    ) dut (
        .clk(clk),
        .rst_n(rst_n),
        .start_i(start_i),
        .frame_n_i(FRAME_N),
        .xyz_valid_i(xyz_valid_i),
        .xyz_ready_o(xyz_ready_o),
        .x_i(x_i),
        .y_i(y_i),
        .z_i(z_i),
        .payload_i(payload_i),
        .busy_o(busy_o),
        .done_o(done_o),
        .error_o(error_o),
        .out_re_i(out_re_i),
        .out_raddr_i(out_raddr_i),
        .out_packet_o(out_packet_o),
        .bucket_q_i(bucket_q_i),
        .bucket_base_o(bucket_base_o),
        .bucket_end_o(bucket_end_o),
        .bucket_count_o(bucket_count_o)
    );

    always #5 clk = ~clk;

    always @(posedge clk) begin
        if (rst_n) cycles = cycles + 1;
    end

    initial begin
        fd = $fopen("../test_vectors/hilbert3d_part_input.hex", "r");
        if (fd == 0) begin
            $display("FATAL: open hilbert3d_part_input.hex");
            $finish;
        end
        for (i = 0; i < N; i = i + 1) begin
            r = $fscanf(fd, "%h %h %h %h %h %h",
                        x_vec[i], y_vec[i], z_vec[i],
                        payload_vec[i], key_vec[i], prefix_vec[i]);
            if (r != 6) begin
                $display("FATAL: input vector parse failed at %0d", i);
                $finish;
            end
        end
        $fclose(fd);

        fd = $fopen("../test_vectors/hilbert3d_part_packets.hex", "r");
        if (fd == 0) begin
            $display("FATAL: open hilbert3d_part_packets.hex");
            $finish;
        end
        for (i = 0; i < N; i = i + 1) begin
            r = $fscanf(fd, "%h %h %h", exp_key[i], exp_payload[i], exp_prefix[i]);
            if (r != 3) begin
                $display("FATAL: packet vector parse failed at %0d", i);
                $finish;
            end
        end
        $fclose(fd);

        fd = $fopen("../test_vectors/hilbert3d_part_buckets.hex", "r");
        if (fd == 0) begin
            $display("FATAL: open hilbert3d_part_buckets.hex");
            $finish;
        end
        for (b = 0; b < NBKT; b = b + 1) begin
            r = $fscanf(fd, "%h %h %h", exp_base[b], exp_end[b], exp_count[b]);
            if (r != 3) begin
                $display("FATAL: bucket vector parse failed at %0d", b);
                $finish;
            end
        end
        $fclose(fd);

        sent = 0;
        phase = 0;
        errors = 0;
        cycles = 0;

        repeat (5) @(posedge clk);
        @(negedge clk);
        rst_n = 1'b1;
        repeat (3) @(posedge clk);

        @(negedge clk);
        start_i = 1'b1;
        @(negedge clk);
        start_i = 1'b0;

        while (sent < N) begin
            @(negedge clk);
            if ((phase % 11) == 4) begin
                xyz_valid_i = 1'b0;
            end else begin
                xyz_valid_i = 1'b1;
                x_i = x_vec[sent];
                y_i = y_vec[sent];
                z_i = z_vec[sent];
                payload_i = payload_vec[sent];
            end
            phase = phase + 1;
            accepted = xyz_valid_i && xyz_ready_o;
            @(posedge clk);
            #1;
            if (accepted) begin
                sent = sent + 1;
            end
        end

        @(negedge clk);
        xyz_valid_i = 1'b0;
        x_i = {BITS{1'b0}};
        y_i = {BITS{1'b0}};
        z_i = {BITS{1'b0}};
        payload_i = 16'd0;

        while (!done_o && !error_o && cycles < (N*4 + NBKT*4 + BITS + 200)) begin
            @(posedge clk);
        end

        if (error_o) begin
            errors = errors + 1;
            $display("ERROR: DUT asserted error_o");
        end
        if (!done_o) begin
            errors = errors + 1;
            $display("ERROR: timeout waiting for done_o cycles=%0d", cycles);
        end

        for (b = 0; b < NBKT; b = b + 1) begin
            @(negedge clk);
            bucket_q_i = b[PREFIX-1:0];
            #1;
            if (bucket_base_o !== exp_base[b] ||
                bucket_end_o !== exp_end[b] ||
                bucket_count_o !== exp_count[b]) begin
                errors = errors + 1;
                if (errors <= 20) begin
                    $display("BUCKET_MISMATCH b=%0d base got=%0d exp=%0d end got=%0d exp=%0d count got=%0d exp=%0d",
                             b, bucket_base_o, exp_base[b],
                             bucket_end_o, exp_end[b],
                             bucket_count_o, exp_count[b]);
                end
            end
        end

        for (i = 0; i < N; i = i + 1) begin
            @(negedge clk);
            out_re_i = 1'b1;
            out_raddr_i = i[ADDR_W-1:0];
            @(posedge clk);
            #1;
            got_key = out_packet_o[KEY_W+16-1:16];
            got_payload = out_packet_o[15:0];
            got_prefix = got_key[KEY_W-1 -: PREFIX];
            if (got_key !== exp_key[i] ||
                got_payload !== exp_payload[i] ||
                got_prefix !== exp_prefix[i]) begin
                errors = errors + 1;
                if (errors <= 20) begin
                    $display("PACKET_MISMATCH addr=%0d key got=%h exp=%h payload got=%h exp=%h prefix got=%h exp=%h",
                             i, got_key, exp_key[i],
                             got_payload, exp_payload[i],
                             got_prefix, exp_prefix[i]);
                end
            end
        end

        @(negedge clk);
        out_re_i = 1'b0;

        $display("hilbert3d_prefix_partition: bits=%0d prefix=%0d n=%0d nbkt=%0d cycles=%0d errors=%0d",
                 BITS, PREFIX, N, NBKT, cycles, errors);
        if (errors == 0) $display("RESULT: PASS"); else $display("RESULT: FAIL");
        $finish;
    end

    initial begin
        #200000000;
        $display("TIMEOUT");
        $finish;
    end
endmodule
