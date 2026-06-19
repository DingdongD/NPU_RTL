// rope : rotary position embedding (Qwen2 / NeoX rotate-half pairing).
// For head_dim = HD, pairs are (i, i+HD/2). With c=cos, s=sin at freq index i:
//   out[i]      = q[i]      * c - q[i+HD/2] * s        (idx in lower half)
//   out[i+HD/2] = q[i+HD/2] * c + q[i]      * s        (idx in upper half)
// cos/sin tables are host-precomputed (theta=1e6) and read by freq index.
// Applied identically to Q and K. FP work is sequenced through pipelined units.
`timescale 1ns/1ps
module rope #(
    parameter AW = 32
) (
    input  wire          clk,
    input  wire          rst_n,
    input  wire          start,
    input  wire [15:0]   HD,            // head_dim (even)
    // q reads: element idx and its rotate-half partner
    output wire [AW-1:0] qa_addr,
    input  wire [15:0]   qa_data,
    output wire [AW-1:0] qb_addr,
    input  wire [15:0]   qb_data,
    // cos/sin at freq index (idx mod HD/2)
    output wire [AW-1:0] cs_addr,
    input  wire [15:0]   cos_data,
    input  wire [15:0]   sin_data,
    output reg           y_we,
    output reg  [AW-1:0] y_addr,
    output reg  [15:0]   y_data,
    output reg           busy,
    output reg           done
);
    localparam S_IDLE=3'd0, S_MUL_I=3'd1, S_MUL_W=3'd2, S_ADD_I=3'd3,
               S_ADD_W=3'd4, S_DONE=3'd5;
    reg [2:0]  state;
    reg [15:0] HDr, half, idx;

    wire        lower   = (idx < half);
    wire [15:0] i_idx   = lower ? idx : (idx - half);
    wire [15:0] partner = lower ? (idx + half) : (idx - half);
    assign qa_addr = idx;
    assign qb_addr = partner;
    assign cs_addr = i_idx;

    reg        mul_valid;
    wire       main_valid, cross_valid;
    wire [31:0] main_p, cross_p;
    fp16_mul_pipe3 u_main (
        .clk(clk), .rst_n(rst_n), .in_valid(mul_valid),
        .a(qa_data), .b(cos_data), .out_valid(main_valid), .y(main_p)
    );
    fp16_mul_pipe3 u_cross (
        .clk(clk), .rst_n(rst_n), .in_valid(mul_valid),
        .a(qb_data), .b(sin_data), .out_valid(cross_valid), .y(cross_p)
    );

    reg        add_valid;
    reg [31:0] add_a, add_b;
    wire       add_out_valid;
    wire [31:0] out32;
    fp32_add_pipe4 u_add (
        .clk(clk), .rst_n(rst_n), .in_valid(add_valid),
        .a(add_a), .b(add_b), .out_valid(add_out_valid), .y(out32)
    );
    wire [15:0] out16;
    fp32_to_fp16 u_y (.a(out32), .y(out16));

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state<=S_IDLE; busy<=0; done<=0; y_we<=0;
            idx<=0; HDr<=0; half<=0; y_addr<={AW{1'b0}}; y_data<=0;
            mul_valid<=0; add_valid<=0; add_a<=0; add_b<=0;
        end else begin
            done<=0; y_we<=0; mul_valid<=0; add_valid<=0;
            case (state)
                S_IDLE: if (start) begin
                    HDr<=HD; half<=HD>>1; idx<=0; busy<=1; state<=S_MUL_I;
                end
                S_MUL_I: begin
                    mul_valid<=1'b1;
                    state<=S_MUL_W;
                end
                S_MUL_W: begin
                    if (main_valid && cross_valid) begin
                        add_a<=main_p;
                        add_b<=lower ? {~cross_p[31], cross_p[30:0]} : cross_p;
                        state<=S_ADD_I;
                    end
                end
                S_ADD_I: begin
                    add_valid<=1'b1;
                    state<=S_ADD_W;
                end
                S_ADD_W: begin
                    if (add_out_valid) begin
                        y_we<=1; y_addr<=idx; y_data<=out16;
                        if (idx==HDr-16'd1) state<=S_DONE;
                        else begin idx<=idx+16'd1; state<=S_MUL_I; end
                    end
                end
                S_DONE: begin busy<=0; done<=1; state<=S_IDLE; end
                default: state<=S_IDLE;
            endcase
        end
    end
endmodule
