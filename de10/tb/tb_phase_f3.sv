`timescale 1ns / 1ps

// Bit-exact Phase F3 RTL verification testbench for cw_tcn_core:
//   1. Streams all 512 frames of rom/golden_stft_64b.hex into cw_tcn_core.
//   2. Verifies 100% per-frame argmax parity against rom/golden_argmax_u8.hex.
//   3. Verifies greedy CTC character stream decodes to "CQ CQ ".
//   4. Pulses 1-cycle soft_rst and re-runs 210 frames to prove causal arena
//      zero-masking reset matches cold boot bit-for-bit without an 8K wipe.
module tb_phase_f3;
    localparam int NUM_FRAMES      = 512;
    localparam int RESET_CHECK_LEN = 210;

    logic               clk;
    logic               rst_n;
    logic               soft_rst;
    logic [63:0]        stft_vec_lo;
    logic [63:0]        stft_vec_hi;
    logic               stft_valid;

    logic               busy;
    logic               frame_done;
    logic [5:0]         argmax_id;
    logic [7:0]         char_out;
    logic               char_valid;
    logic               head_logit_valid;
    logic [5:0]         head_logit_ch;
    logic signed [15:0] head_logit_val;

    /* verilator lint_off UNUSEDSIGNAL */
    wire unused_tb = &{
        1'b0,
        busy,
        head_logit_valid,
        head_logit_ch,
        head_logit_val
    };
    /* verilator lint_on UNUSEDSIGNAL */

    always #10 clk = ~clk;

    cw_tcn_core dut (
        .clk              (clk),
        .rst_n            (rst_n),
        .soft_rst         (soft_rst),
        .stft_vec_lo      (stft_vec_lo),
        .stft_vec_hi      (stft_vec_hi),
        .stft_valid       (stft_valid),
        .busy             (busy),
        .frame_done       (frame_done),
        .argmax_id        (argmax_id),
        .char_out         (char_out),
        .char_valid       (char_valid),
        .head_logit_valid (head_logit_valid),
        .head_logit_ch    (head_logit_ch),
        .head_logit_val   (head_logit_val)
    );

    logic [63:0] golden_stft   [0:(2 * NUM_FRAMES) - 1];
    logic [7:0]  golden_argmax [0:NUM_FRAMES - 1];

    byte decoded_buf [0:63];
    int  decoded_len;

    initial begin
        $readmemh("rom/golden_stft_64b.hex", golden_stft);
        $readmemh("rom/golden_argmax_u8.hex", golden_argmax);
    end

    task automatic run_frame_check(input int f_idx);
        int cyc;
        begin
            @(negedge clk);
            stft_vec_lo = golden_stft[2 * f_idx];
            stft_vec_hi = golden_stft[2 * f_idx + 1];
            stft_valid  = 1'b1;
            @(negedge clk);
            stft_valid  = 1'b0;

            cyc = 0;
            while (!frame_done) begin
                @(posedge clk);
                #1;
                cyc = cyc + 1;
                if (cyc > 60000) begin
                    $display("FAIL: timeout on frame %0d", f_idx);
                    $fatal(1);
                end
            end

            if ({2'd0, argmax_id} !== golden_argmax[f_idx]) begin
                $display(
                    "FAIL frame %0d: argmax_id=%0d expected=%0d",
                    f_idx, argmax_id, golden_argmax[f_idx]
                );
                $fatal(1);
            end

            if (char_valid) begin
                decoded_buf[decoded_len] = byte'(char_out);
                decoded_len = decoded_len + 1;
            end
        end
    endtask

    initial begin
        clk         = 1'b0;
        rst_n       = 1'b0;
        soft_rst    = 1'b0;
        stft_vec_lo = 64'd0;
        stft_vec_hi = 64'd0;
        stft_valid  = 1'b0;
        decoded_len = 0;

        repeat (6) @(negedge clk);
        rst_n = 1'b1;
        repeat (4) @(negedge clk);

        // Pass 1: Verify all 512 golden STFT frames bit-for-bit
        for (int f = 0; f < NUM_FRAMES; f = f + 1) begin
            run_frame_check(f);
        end

        if (decoded_len != 6
            || decoded_buf[0] != "C"
            || decoded_buf[1] != "Q"
            || decoded_buf[2] != " "
            || decoded_buf[3] != "C"
            || decoded_buf[4] != "Q"
            || decoded_buf[5] != " ") begin
            $display("FAIL decoded CTC stream (len=%0d)", decoded_len);
            $fatal(1);
        end

        // Pass 2: Pulse 1-cycle soft_rst and re-verify first 210 frames ("CQ")
        @(negedge clk);
        soft_rst = 1'b1;
        @(negedge clk);
        soft_rst = 1'b0;
        decoded_len = 0;

        for (int f = 0; f < RESET_CHECK_LEN; f = f + 1) begin
            run_frame_check(f);
        end

        if (decoded_len != 2
            || decoded_buf[0] != "C"
            || decoded_buf[1] != "Q") begin
            $display("FAIL post-reset CTC stream (len=%0d)", decoded_len);
            $fatal(1);
        end

        $display(
            "PASS: Phase F3 cw_tcn_core bit-exact across %0d + %0d frames (\"CQ CQ\")!",
            NUM_FRAMES, RESET_CHECK_LEN
        );
        $finish;
    end

endmodule
