`timescale 1ns/1ps

// Merges main branch result Y* with outlier branch error compensation Y'
// Y = Y* + Y'
module merge_unit #(
    parameter FP16_W = 16,
    parameter LANES  = 8
)(
    input  wire                      clk,
    input  wire                      rst_n,

    // Main branch result
    input  wire                      main_valid,
    input  wire [LANES*FP16_W-1:0]   main_result_i,

    // Error compensation result
    input  wire                      err_valid,
    input  wire [LANES*FP16_W-1:0]   err_result_i,

    // Merged output
    output reg                       out_valid,
    output reg  [LANES*FP16_W-1:0]   result_o
);

    // Buffer whichever arrives first
    reg                      main_buf_valid;
    reg [LANES*FP16_W-1:0]  main_buf;
    reg                      err_buf_valid;
    reg [LANES*FP16_W-1:0]  err_buf;

    wire both_ready = (main_valid | main_buf_valid) & (err_valid | err_buf_valid);

    wire [LANES*FP16_W-1:0] main_val = main_buf_valid ? main_buf : main_result_i;
    wire [LANES*FP16_W-1:0] err_val  = err_buf_valid  ? err_buf  : err_result_i;

    // Per-lane FP16 add
    wire [FP16_W-1:0] merged [0:LANES-1];
    genvar g;
    generate
        for (g = 0; g < LANES; g = g + 1) begin : merge_add
            fp16_adder u_add (
                .clk(clk), .rst_n(rst_n), .en(1'b0),
                .a(main_val[g*FP16_W +: FP16_W]),
                .b(err_val[g*FP16_W +: FP16_W]),
                .sub(1'b0),
                .s_comb(merged[g]), .s(), .valid()
            );
        end
    endgenerate

    integer i;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_valid      <= 1'b0;
            result_o       <= {(LANES*FP16_W){1'b0}};
            main_buf_valid <= 1'b0;
            main_buf       <= {(LANES*FP16_W){1'b0}};
            err_buf_valid  <= 1'b0;
            err_buf        <= {(LANES*FP16_W){1'b0}};
        end else begin
            out_valid <= 1'b0;

            // Buffer incoming results
            if (main_valid && !both_ready) begin
                main_buf_valid <= 1'b1;
                main_buf       <= main_result_i;
            end
            if (err_valid && !both_ready) begin
                err_buf_valid <= 1'b1;
                err_buf       <= err_result_i;
            end

            // Merge when both available
            if (both_ready) begin
                out_valid <= 1'b1;
                for (i = 0; i < LANES; i = i + 1)
                    result_o[i*FP16_W +: FP16_W] <= merged[i];
                main_buf_valid <= 1'b0;
                err_buf_valid  <= 1'b0;
            end
        end
    end

endmodule
