`timescale 1ns/1ps

module tb_fp16_minmax_cmp;

    reg  [15:0] a, b;
    reg         a_valid, b_valid;
    wire        sel_right_max, sel_right_min, equal;

    fp16_minmax_cmp dut (
        .a_i(a), .b_i(b),
        .a_valid_i(a_valid), .b_valid_i(b_valid),
        .select_right_for_max_o(sel_right_max),
        .select_right_for_min_o(sel_right_min),
        .equal_o(equal)
    );

    integer errors = 0;

    task test_case(
        input [15:0] ta, tb,
        input        ta_v, tb_v,
        input        exp_max_right, exp_min_right, exp_eq
    );
        begin
            a = ta; b = tb; a_valid = ta_v; b_valid = tb_v;
            #1;
            if (sel_right_max !== exp_max_right || sel_right_min !== exp_min_right || equal !== exp_eq) begin
                $display("ERROR: a=%h b=%h av=%b bv=%b | max_r=%b(%b) min_r=%b(%b) eq=%b(%b)",
                         ta, tb, ta_v, tb_v,
                         sel_right_max, exp_max_right,
                         sel_right_min, exp_min_right,
                         equal, exp_eq);
                errors = errors + 1;
            end
        end
    endtask

    // FP16 constants: +1.0=0x3C00, -1.0=0xBC00, +2.0=0x4000, +0=0x0000, -0=0x8000
    initial begin
        // Both valid: 1.0 vs 2.0 -> max=right(2.0), min=left(1.0)
        test_case(16'h3C00, 16'h4000, 1, 1, 1, 0, 0);

        // Both valid: 2.0 vs 1.0 -> max=left(2.0), min=right(1.0)
        test_case(16'h4000, 16'h3C00, 1, 1, 0, 1, 0);

        // Equal values: tie -> left wins for both max and min
        test_case(16'h3C00, 16'h3C00, 1, 1, 0, 0, 1);

        // +0 vs -0: equal
        test_case(16'h0000, 16'h8000, 1, 1, 0, 0, 1);

        // Positive vs negative: +1 > -1
        test_case(16'h3C00, 16'hBC00, 1, 1, 0, 1, 0);

        // a invalid: right wins max
        test_case(16'h4000, 16'h3C00, 0, 1, 1, 1, 0);

        // b invalid: left wins
        test_case(16'h3C00, 16'h4000, 1, 0, 0, 0, 0);

        // Both negative: -1 vs -2 -> -1 is larger
        test_case(16'hBC00, 16'hC000, 1, 1, 0, 1, 0);

        if (errors == 0)
            $display("PASS: All fp16_minmax_cmp tests passed.");
        else
            $display("FAIL: %0d errors.", errors);

        $finish;
    end

endmodule
