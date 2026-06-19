// silu : SiLU activation y = x*sigmoid(x) as a full FP16->FP16 lookup table.
// The input is fp16, so all 65536 possible values are precomputed (correctly
// rounded) into a 128 KB ROM. On FPGA this maps to URAM/BRAM with init data.
// Streams a length-K vector, one element/cycle. Trivially exact: y[k]=LUT[x[k]].
`timescale 1ns/1ps
module silu #(
    parameter AW = 32
) (
    input  wire          clk,
    input  wire          rst_n,
    input  wire          start,
    input  wire [15:0]   K,
    output wire [AW-1:0] x_addr,
    input  wire [15:0]   x_data,
    output wire [AW-1:0] lut_addr,     // = x_data (the fp16 bit pattern)
    input  wire [15:0]   lut_data,
    output reg           y_we,
    output reg  [AW-1:0] y_addr,
    output reg  [15:0]   y_data,
    output reg           busy,
    output reg           done
);
    localparam S_IDLE=2'd0, S_RUN=2'd1, S_DONE=2'd2;
    reg [1:0]  state;
    reg [15:0] Kr, ki;

    assign x_addr   = ki;
    assign lut_addr = {{(AW-16){1'b0}}, x_data};

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state<=S_IDLE; busy<=0; done<=0; y_we<=0; ki<=0; Kr<=0;
            y_addr<={AW{1'b0}}; y_data<=0;
        end else begin
            done<=0; y_we<=0;
            case (state)
                S_IDLE: if (start) begin Kr<=K; ki<=0; busy<=1; state<=S_RUN; end
                S_RUN: begin
                    y_we<=1; y_addr<=ki; y_data<=lut_data;
                    if (ki==Kr-16'd1) state<=S_DONE; else ki<=ki+16'd1;
                end
                S_DONE: begin busy<=0; done<=1; state<=S_IDLE; end
                default: state<=S_IDLE;
            endcase
        end
    end
endmodule
