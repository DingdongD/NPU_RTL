// Self-checking TB for embed row gather.
`timescale 1ns/1ps
module embed_tb;
    localparam H = 37;
    localparam TID = 5;
    localparam VOCAB = 8;
    localparam DEPTH = H * VOCAB;

    reg clk = 1'b0, rst_n = 1'b0, start = 1'b0;
    always #5 clk = ~clk;

    reg [15:0] emem [0:DEPTH-1];
    reg [15:0] ymem [0:H-1];

    wire [31:0] e_addr, y_addr;
    wire [15:0] e_data, y_data;
    wire y_we, busy, done;

    assign e_data = emem[e_addr];

    embed #(.AW(32)) dut (
        .clk(clk), .rst_n(rst_n), .start(start), .tid(TID[31:0]), .H(H[15:0]),
        .e_addr(e_addr), .e_data(e_data),
        .y_we(y_we), .y_addr(y_addr), .y_data(y_data),
        .busy(busy), .done(done)
    );

    always @(posedge clk) begin
        if (y_we)
            ymem[y_addr] <= y_data;
    end

    integer i, errors;
    initial begin
        for (i = 0; i < DEPTH; i = i + 1)
            emem[i] = (16'h2100 + i[15:0]) ^ {8'd0, i[7:0]};

        repeat (3) @(posedge clk);
        rst_n = 1'b1;
        @(negedge clk); start = 1'b1;
        @(negedge clk); start = 1'b0;

        wait (done);
        @(posedge clk);

        errors = 0;
        for (i = 0; i < H; i = i + 1) begin
            if (ymem[i] !== emem[TID * H + i]) begin
                errors = errors + 1;
                if (errors <= 20)
                    $display("MISMATCH y[%0d] got=%h exp=%h", i, ymem[i], emem[TID * H + i]);
            end
        end

        $display("embed: H=%0d TID=%0d, %0d errors", H, TID, errors);
        if (errors == 0) $display("RESULT: PASS"); else $display("RESULT: FAIL");
        $finish;
    end

    initial begin
        #2000000;
        $display("TIMEOUT");
        $finish;
    end
endmodule
