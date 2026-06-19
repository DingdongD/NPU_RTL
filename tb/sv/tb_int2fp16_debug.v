`timescale 1ns/1ps
module tb_int2fp16_debug;
    reg [15:0] int_val;
    wire [15:0] fp16_val;

    int_to_fp16 #(.INT_W(16)) dut (.int_val(int_val), .fp16_val(fp16_val));

    initial begin
        int_val = 16'd0; #1;
        $display("int=%0d -> fp16=0x%04h (expect 0x0000)", int_val, fp16_val);

        int_val = 16'd1; #1;
        $display("int=%0d -> fp16=0x%04h (expect 0x3C00)", int_val, fp16_val);

        int_val = 16'd2; #1;
        $display("int=%0d -> fp16=0x%04h (expect 0x4000)", int_val, fp16_val);

        int_val = 16'd3; #1;
        $display("int=%0d -> fp16=0x%04h (expect 0x4200)", int_val, fp16_val);

        int_val = 16'd16; #1;
        $display("int=%0d -> fp16=0x%04h (expect 0x4C00)", int_val, fp16_val);

        int_val = 16'd100; #1;
        $display("int=%0d -> fp16=0x%04h (expect 0x5640)", int_val, fp16_val);

        $finish;
    end
endmodule
