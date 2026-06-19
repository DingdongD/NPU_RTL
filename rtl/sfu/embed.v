// embed : gather an embedding row. y[0..H-1] = embed_mem[tid*H + 0..H-1].
// Streams H fp16 elements to the activation SRAM (one/cycle).
`timescale 1ns/1ps
module embed #(
    parameter AW = 32
) (
    input  wire          clk,
    input  wire          rst_n,
    input  wire          start,
    input  wire [31:0]   tid,            // token id
    input  wire [15:0]   H,              // hidden size
    output wire [AW-1:0] e_addr,         // embedding memory (row-major tid*H+d)
    input  wire [15:0]   e_data,
    output reg           y_we,
    output reg  [AW-1:0] y_addr,
    output reg  [15:0]   y_data,
    output reg           busy,
    output reg           done
);
    localparam S_IDLE=2'd0, S_RUN=2'd1, S_DONE=2'd2;
    reg [1:0]  state;
    reg [15:0] Hr, d;
    reg [31:0] tidr;
    assign e_addr = tidr*Hr + d;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state<=S_IDLE; busy<=0; done<=0; y_we<=0; d<=0; Hr<=0; tidr<=0;
            y_addr<={AW{1'b0}}; y_data<=0;
        end else begin
            done<=0; y_we<=0;
            case (state)
                S_IDLE: if (start) begin Hr<=H; tidr<=tid; d<=0; busy<=1; state<=S_RUN; end
                S_RUN: begin
                    y_we<=1; y_addr<=d; y_data<=e_data;
                    if (d==Hr-16'd1) state<=S_DONE; else d<=d+16'd1;
                end
                S_DONE: begin busy<=0; done<=1; state<=S_IDLE; end
                default: state<=S_IDLE;
            endcase
        end
    end
endmodule
