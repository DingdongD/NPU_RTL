// rope_stream : high-throughput rotary position embedding.
//
// Same math contract as rope.v, but keeps the two FP16 multiply pipelines and
// the FP32 add pipeline full. One element is issued per cycle under the current
// combinational table/local-memory model.
`timescale 1ns/1ps
module rope_stream #(
    parameter AW = 32
) (
    input  wire          clk,
    input  wire          rst_n,
    input  wire          start,
    input  wire [15:0]   HD,
    output wire [AW-1:0] qa_addr,
    input  wire [15:0]   qa_data,
    output wire [AW-1:0] qb_addr,
    input  wire [15:0]   qb_data,
    output wire [AW-1:0] cs_addr,
    input  wire [15:0]   cos_data,
    input  wire [15:0]   sin_data,
    output reg           y_we,
    output reg  [AW-1:0] y_addr,
    output reg  [15:0]   y_data,
    output reg           busy,
    output reg           done
);
    localparam S_IDLE  = 2'd0;
    localparam S_RUN   = 2'd1;
    localparam S_DRAIN = 2'd2;
    localparam S_DONE  = 2'd3;

    localparam MUL_TAG_TAP = 3;

    reg [1:0]  state;
    reg [15:0] HDr, half, idx, out_count;
    reg [15:0] qa_r, qb_r, cos_r, sin_r;
    reg        neg_tag [0:5];
    integer ti;

    wire [15:0] safe_idx = (idx < HDr) ? idx : (HDr - 16'd1);
    wire        lower   = (safe_idx < half);
    wire [15:0] i_idx   = lower ? safe_idx : (safe_idx - half);
    wire [15:0] partner = lower ? (safe_idx + half) : (safe_idx - half);

    assign qa_addr = {{(AW-16){1'b0}}, safe_idx};
    assign qb_addr = {{(AW-16){1'b0}}, partner};
    assign cs_addr = {{(AW-16){1'b0}}, i_idx};

    reg        mul_valid;
    wire       main_valid, cross_valid;
    wire [31:0] main_p, cross_p;
    fp16_mul_pipe3 u_main (
        .clk(clk), .rst_n(rst_n), .in_valid(mul_valid),
        .a(qa_r), .b(cos_r), .out_valid(main_valid), .y(main_p)
    );
    fp16_mul_pipe3 u_cross (
        .clk(clk), .rst_n(rst_n), .in_valid(mul_valid),
        .a(qb_r), .b(sin_r), .out_valid(cross_valid), .y(cross_p)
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

    wire accept_elem = (state == S_RUN) && (idx < HDr);
    wire in_output_phase = (state == S_RUN) || (state == S_DRAIN);
    wire mul_fire = in_output_phase && main_valid && cross_valid;
    wire output_fire = in_output_phase && add_out_valid && (out_count < HDr);
    wire last_output = output_fire && (out_count == HDr - 16'd1);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state<=S_IDLE; busy<=0; done<=0; y_we<=0; HDr<=0; half<=0; idx<=0; out_count<=0;
            qa_r<=0; qb_r<=0; cos_r<=0; sin_r<=0;
            mul_valid<=0; add_valid<=0; add_a<=0; add_b<=0; y_addr<={AW{1'b0}}; y_data<=0;
            for (ti = 0; ti < 6; ti = ti + 1)
                neg_tag[ti]<=1'b0;
        end else begin
            done<=0; y_we<=0; mul_valid<=0; add_valid<=0;

            for (ti = 5; ti > 0; ti = ti - 1)
                neg_tag[ti]<=neg_tag[ti-1];
            neg_tag[0]<=accept_elem ? lower : 1'b0;

            if (mul_fire) begin
                add_a<=main_p;
                add_b<=neg_tag[MUL_TAG_TAP] ? {~cross_p[31], cross_p[30:0]} : cross_p;
                add_valid<=1'b1;
            end

            if (output_fire) begin
                y_we<=1'b1;
                y_addr<={{(AW-16){1'b0}}, out_count};
                y_data<=out16;
                out_count<=out_count + 16'd1;
            end

            case (state)
                S_IDLE: if (start) begin
                    HDr<=HD; half<=HD>>1; idx<=0; out_count<=0; busy<=1; state<=S_RUN;
                end

                S_RUN: begin
                    if (accept_elem) begin
                        qa_r<=qa_data;
                        qb_r<=qb_data;
                        cos_r<=cos_data;
                        sin_r<=sin_data;
                        mul_valid<=1'b1;
                        if (idx == HDr - 16'd1)
                            state<=S_DRAIN;
                        idx<=idx+16'd1;
                    end
                end

                S_DRAIN: begin
                    if (last_output)
                        state<=S_DONE;
                end

                S_DONE: begin busy<=0; done<=1; state<=S_IDLE; end
                default: state<=S_IDLE;
            endcase
        end
    end
endmodule
