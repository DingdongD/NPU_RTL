// matmul_engine : W8A16 matrix multiply  Y[M,N] = (X[M,K] . W^T) .* scale + bias
//
//   Y[m,n] = fp16( scale[n] * ( sum_k  X[m,k] * dequant(q[n,k]) ) + bias[n] )
//
// Weights are INT8 (per-output-channel symmetric quant), widened to fp16
// (exact) and multiplied by fp16 activations; accumulation is FP32 (sequential
// over k, so a software model can match bit-exactly). The per-channel scale is
// applied in FP32 in the epilogue to avoid overflowing fp16 for large K.
//
// Memory-mapped read ports (async read assumed here; the DRAM weight-streamer
// and sync SRAMs plug into these in integration). Output-stationary FSM, one
// MAC/cycle (throughput is tuned on FPGA by widening with parallel lanes; the
// reduction order would then be mirrored in the golden model).
`timescale 1ns/1ps
module matmul_engine #(
    parameter AW = 32                  // address width for all memory ports
) (
    input  wire           clk,
    input  wire           rst_n,
    input  wire           start,
    input  wire [15:0]    M,           // rows of X (seqlen; 1 for decode)
    input  wire [15:0]    N,           // output channels (weight rows)
    input  wire [15:0]    K,           // contraction dim
    input  wire           has_bias,
    // activation read (fp16), addr = m*K + k
    output wire [AW-1:0]  x_addr,
    input  wire [15:0]    x_data,
    // weight read (int8), addr = n*K + k
    output wire [AW-1:0]  w_addr,
    input  wire [7:0]     w_data,
    // per-channel scale (fp32), addr = n
    output wire [AW-1:0]  s_addr,
    input  wire [31:0]    s_data,
    // per-channel bias (fp32), addr = n
    output wire [AW-1:0]  b_addr,
    input  wire [31:0]    b_data,
    // output write (fp16), addr = m*N + n
    output reg            y_we,
    output reg  [AW-1:0]  y_addr,
    output reg  [15:0]    y_data,
    output reg            busy,
    output reg            done
);
    localparam S_IDLE = 2'd0, S_MAC = 2'd1, S_EPI = 2'd2, S_DONE = 2'd3;
    reg [1:0]  state;
    reg [15:0] Mr, Nr, Kr;
    reg        has_bias_r;
    reg [15:0] ni, mi, ki;
    reg [31:0] acc;

    assign x_addr = mi * Kr + ki;
    assign w_addr = ni * Kr + ki;
    assign s_addr = ni;
    assign b_addr = ni;

    // ---- MAC datapath (combinational) ----
    wire [15:0] wq_fp16;
    wire [31:0] prod, acc_next;
    int8_to_fp16 u_dq  (.x(w_data),  .y(wq_fp16));
    fp16_mul     u_mul (.a(x_data),  .b(wq_fp16), .y(prod));
    fp32_add     u_acc (.a(acc),     .b(prod),    .y(acc_next));

    // ---- epilogue (combinational): fp16( scale*acc + bias ) ----
    wire [31:0] scaled, biased;
    wire [15:0] y16;
    fp32_mul     u_scl  (.a(s_data), .b(acc),    .y(scaled));
    fp32_add     u_bias (.a(scaled), .b(b_data), .y(biased));
    wire [31:0]  epi = has_bias_r ? biased : scaled;
    fp32_to_fp16 u_y    (.a(epi),    .y(y16));

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE; busy <= 1'b0; done <= 1'b0; y_we <= 1'b0;
            ni <= 16'd0; mi <= 16'd0; ki <= 16'd0; acc <= 32'd0;
            Mr <= 16'd0; Nr <= 16'd0; Kr <= 16'd0; has_bias_r <= 1'b0;
            y_addr <= {AW{1'b0}}; y_data <= 16'd0;
        end else begin
            done <= 1'b0;
            y_we <= 1'b0;
            case (state)
                S_IDLE: if (start) begin
                    Mr <= M; Nr <= N; Kr <= K; has_bias_r <= has_bias;
                    ni <= 16'd0; mi <= 16'd0; ki <= 16'd0; acc <= 32'd0;
                    busy <= 1'b1; state <= S_MAC;
                end
                S_MAC: begin
                    acc <= acc_next;                    // accumulate term k
                    if (ki == Kr - 16'd1) begin
                        ki <= 16'd0; state <= S_EPI;
                    end else begin
                        ki <= ki + 16'd1;
                    end
                end
                S_EPI: begin
                    y_we   <= 1'b1;                      // write Y[mi,ni]
                    y_addr <= mi * Nr + ni;
                    y_data <= y16;
                    acc    <= 32'd0;
                    if (mi == Mr - 16'd1) begin
                        mi <= 16'd0;
                        if (ni == Nr - 16'd1) state <= S_DONE;
                        else begin ni <= ni + 16'd1; state <= S_MAC; end
                    end else begin
                        mi <= mi + 16'd1; state <= S_MAC;
                    end
                end
                S_DONE: begin busy <= 1'b0; done <= 1'b1; state <= S_IDLE; end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
