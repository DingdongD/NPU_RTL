// systolic_array : R x C output-stationary FP16 MAC array.
// Activations enter the left edge (one per row), weights the top edge (one per
// column); both ripple through with 1-cycle/hop registers. Feed the streams
// skewed and zero-padded (a_left[i]/w_top[j] valid at cycle k+i / k+j) and after
// K+R+C-2 cycles PE(i,j).acc = sum_k a[i,k]*w[j,k] (sequential fp16, k=0..K-1).
// acc_flat packs acc[i][j] at index i*C+j.
`timescale 1ns/1ps
module systolic_array #(
    parameter R = 4,
    parameter C = 4
) (
    input  wire                clk,
    input  wire                clr,
    input  wire                en,
    input  wire [16*R-1:0]     a_left,
    input  wire [16*C-1:0]     w_top,
    output wire [16*R*C-1:0]   acc_flat
);
    wire [15:0] a_h [0:R-1][0:C];     // a_h[i][j] feeds PE(i,j); [i][0]=edge
    wire [15:0] w_v [0:R][0:C-1];     // w_v[i][j] feeds PE(i,j); [0][j]=edge

    genvar i, j;
    generate
        for (i = 0; i < R; i = i + 1) begin : grow
            assign a_h[i][0] = a_left[16*i +: 16];
            for (j = 0; j < C; j = j + 1) begin : gcol
                if (i == 0) assign w_v[0][j] = w_top[16*j +: 16];
                wire [15:0] ao, wo, ac;
                pe u_pe (
                    .clk(clk), .clr(clr), .en(en),
                    .a_in(a_h[i][j]), .w_in(w_v[i][j]),
                    .a_out(ao), .w_out(wo), .acc(ac)
                );
                assign a_h[i][j+1]      = ao;
                assign w_v[i+1][j]      = wo;
                assign acc_flat[16*(i*C+j) +: 16] = ac;
            end
        end
    endgenerate
endmodule
