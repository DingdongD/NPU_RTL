`timescale 1ns/1ps

// Convert unsigned integer to FP16 (combinational)
module int_to_fp16 #(
    parameter INT_W = 8
)(
    input  wire [INT_W-1:0] int_val,
    output wire [15:0]      fp16_val
);
    reg [3:0] msb_pos;  // position of leading 1 (0-based from bit 0)
    reg [4:0] exp_val;
    reg [9:0] frac;
    reg found;

    integer i;
    always @(*) begin
        msb_pos = 0;
        found = 0;
        for (i = INT_W-1; i >= 0; i = i - 1) begin
            if (int_val[i] && !found) begin
                msb_pos = i[3:0];
                found = 1;
            end
        end

        if (int_val == 0) begin
            exp_val = 0;
            frac = 0;
        end else begin
            exp_val = msb_pos + 5'd15; // bias
            // Drop the implicit leading 1 and align remaining bits to FP16 frac.
            if (msb_pos <= 4'd10)
                frac = (int_val << (4'd10 - msb_pos));
            else
                frac = (int_val >> (msb_pos - 4'd10));
        end
    end

    assign fp16_val = {1'b0, exp_val, frac};

endmodule
