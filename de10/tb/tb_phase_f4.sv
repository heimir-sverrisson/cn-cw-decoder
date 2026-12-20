`timescale 1ns / 1ps

// End-to-End Phase F4 RTL Verification Testbench:
//   1. Streams 32,832 signed 16-bit PCM samples (rom/golden_pcm16.hex) into
//      cw_stft_agc + cw_tcn_core (512 frames = 4.10 s of 8 kHz CW audio).
//   2. Verifies EVERY ONE of the 512 x 16 = 8,192 on-chip STFT+AGC INT8 bins
//      matches double-precision Python StreamingCwFrontend (rom/golden_stft_64b.hex)
//      within <= 1 INT8 LSB!
//   3. Verifies 100% per-frame TCN argmax parity against rom/golden_argmax_u8.hex
//      and greedy CTC output "CQ CQ ".
//   4. Also exercises top.sv Base64 "W <64-b64>\n" JTAG-UART command parsing
//      through the full chip hierarchy (cmd_parser -> cw_stft_agc -> cw_tcn_core
//      -> hex_marquee & "D <HH> <C>\n" JTAG TX) across 210 frames ("CQ").
module tb_phase_f4;
    localparam int NUM_FRAMES       = 512;
    localparam int NUM_PCM_SAMPLES  = 128 + (NUM_FRAMES - 1) * 64; // 32,832
    localparam int TOP_CHECK_FRAMES = 210;
    localparam int TOP_PCM_SAMPLES  = 128 + (TOP_CHECK_FRAMES - 1) * 64; // 13,504

    logic               clk;
    logic               rst_n;
    logic               soft_rst;

    // Direct DSP + TCN pipeline signals
    logic signed [15:0] pcm_in;
    logic               pcm_valid;
    logic               pcm_ready;
    logic               dsp_busy;
    logic [63:0]        dsp_stft_lo;
    logic [63:0]        dsp_stft_hi;
    logic [6:0]         dsp_stft_peak;
    logic               dsp_stft_valid;

    logic               tcn_busy;
    logic               tcn_frame_done;
    logic [5:0]         tcn_argmax_id;
    logic [7:0]         tcn_char_out;
    logic               tcn_char_valid;
    logic               tcn_logit_valid;
    logic [5:0]         tcn_logit_ch;
    logic signed [15:0] tcn_logit_val;

    // Full top.sv Base64 UART test signals
    logic [1:0]         top_key_n;
    logic [9:0]         top_sw;
    logic [9:0]         top_ledr;
    logic [7:0]         top_hex0, top_hex1, top_hex2;
    logic [7:0]         top_hex3, top_hex4, top_hex5;
    logic               top_vga_hs, top_vga_vs;
    logic [3:0]         top_vga_r, top_vga_g, top_vga_b;
    logic [7:0]         sim_rx_data;
    logic               sim_rx_valid;
    logic [7:0]         sim_tx_data;
    logic               sim_tx_valid;

    /* verilator lint_off UNUSEDSIGNAL */
    wire unused_tb = &{
        1'b0,
        dsp_busy,
        dsp_stft_peak,
        tcn_logit_valid,
        tcn_logit_ch,
        tcn_logit_val,
        top_ledr,
        top_hex0, top_hex1, top_hex2,
        top_hex3, top_hex4, top_hex5,
        top_vga_hs, top_vga_vs,
        top_vga_r, top_vga_g, top_vga_b
    };
    /* verilator lint_on UNUSEDSIGNAL */

    always #10 clk = ~clk;

    cw_stft_agc u_dsp (
        .clk             (clk),
        .rst_n           (rst_n),
        .soft_rst        (soft_rst),
        .pcm_in          (pcm_in),
        .pcm_valid       (pcm_valid),
        .pcm_ready       (pcm_ready),
        .tcn_busy        (tcn_busy),
        .busy            (dsp_busy),
        .stft_vec_lo     (dsp_stft_lo),
        .stft_vec_hi     (dsp_stft_hi),
        .stft_peak_level (dsp_stft_peak),
        .stft_valid      (dsp_stft_valid)
    );

    cw_tcn_core u_tcn (
        .clk              (clk),
        .rst_n            (rst_n),
        .soft_rst         (soft_rst),
        .stft_vec_lo      (dsp_stft_lo),
        .stft_vec_hi      (dsp_stft_hi),
        .stft_valid       (dsp_stft_valid),
        .busy             (tcn_busy),
        .frame_done       (tcn_frame_done),
        .argmax_id        (tcn_argmax_id),
        .char_out         (tcn_char_out),
        .char_valid       (tcn_char_valid),
        .head_logit_valid (tcn_logit_valid),
        .head_logit_ch    (tcn_logit_ch),
        .head_logit_val   (tcn_logit_val)
    );

    top u_top (
        .clk_50       (clk),
        .key_n        (top_key_n),
        .sw           (top_sw),
        .ledr         (top_ledr),
        .hex0         (top_hex0),
        .hex1         (top_hex1),
        .hex2         (top_hex2),
        .hex3         (top_hex3),
        .hex4         (top_hex4),
        .hex5         (top_hex5),
        .vga_hs       (top_vga_hs),
        .vga_vs       (top_vga_vs),
        .vga_r        (top_vga_r),
        .vga_g        (top_vga_g),
        .vga_b        (top_vga_b),
        .sim_rx_data  (sim_rx_data),
        .sim_rx_valid (sim_rx_valid),
        .sim_tx_data  (sim_tx_data),
        .sim_tx_valid (sim_tx_valid),
        .sim_adc_code   (12'd2048),
        /* verilator lint_off PINCONNECTEMPTY */
        .sim_adc_strobe ()
        /* verilator lint_on PINCONNECTEMPTY */
    );

    logic [15:0] golden_pcm16  [0:NUM_PCM_SAMPLES - 1];
    logic [63:0] golden_stft   [0:(2 * NUM_FRAMES) - 1];
    logic [7:0]  golden_argmax [0:NUM_FRAMES - 1];

    initial begin
        $readmemh("rom/golden_pcm16.hex", golden_pcm16);
        $readmemh("rom/golden_stft_64b.hex", golden_stft);
        $readmemh("rom/golden_argmax_u8.hex", golden_argmax);
    end

    function automatic logic [7:0] sextet_to_b64(input logic [5:0] v);
        if (v < 6'd26)
            sextet_to_b64 = 8'("A" + {2'd0, v});
        else if (v < 6'd52)
            sextet_to_b64 = 8'("a" + {2'd0, v} - 8'd26);
        else if (v < 6'd62)
            sextet_to_b64 = 8'("0" + {2'd0, v} - 8'd52);
        else if (v == 6'd62)
            sextet_to_b64 = "+";
        else
            sextet_to_b64 = "/";
    endfunction

    function automatic logic [7:0] nib_to_hex(input logic [3:0] n);
        if (n < 4'd10)
            nib_to_hex = 8'("0" + {4'd0, n});
        else
            nib_to_hex = 8'("A" + {4'd0, n} - 8'd10);
    endfunction

    int  stft_frame_idx;
    int  tcn_frame_idx;
    int  max_bin_err;
    bit  mon_en;
    byte direct_chars [0:63];
    int  direct_len;

    function automatic int check_stft_frame_err(
        input int          f_idx,
        input logic [63:0] got_lo_w,
        input logic [63:0] got_hi_w,
        input logic [63:0] exp_lo_w,
        input logic [63:0] exp_hi_w
    );
        int worst;
        int got_v, ref_v, err_v;
        begin
            worst = 0;
            for (int b = 0; b < 8; b = b + 1) begin
                got_v = int'({24'd0, got_lo_w[8*b +: 8]});
                ref_v = int'({24'd0, exp_lo_w[8*b +: 8]});
                err_v = (got_v >= ref_v) ? (got_v - ref_v) : (ref_v - got_v);
                if (err_v > worst) worst = err_v;
                if (err_v > 1) begin
                    $display(
                        "FAIL STFT frame %0d bin %0d: got=%0d ref=%0d err=%0d",
                        f_idx, b, got_v, ref_v, err_v
                    );
                end

                got_v = int'({24'd0, got_hi_w[8*b +: 8]});
                ref_v = int'({24'd0, exp_hi_w[8*b +: 8]});
                err_v = (got_v >= ref_v) ? (got_v - ref_v) : (ref_v - got_v);
                if (err_v > worst) worst = err_v;
                if (err_v > 1) begin
                    $display(
                        "FAIL STFT frame %0d bin %0d: got=%0d ref=%0d err=%0d",
                        f_idx, 8 + b, got_v, ref_v, err_v
                    );
                end
            end
            check_stft_frame_err = worst;
        end
    endfunction

    int cur_frame_err;
    always_comb begin
        if (mon_en && dsp_stft_valid) begin
            cur_frame_err = check_stft_frame_err(
                stft_frame_idx,
                dsp_stft_lo,
                dsp_stft_hi,
                golden_stft[2 * stft_frame_idx],
                golden_stft[2 * stft_frame_idx + 1]
            );
        end else begin
            cur_frame_err = 0;
        end
    end

    // Monitor every STFT vector emitted by cw_stft_agc vs golden_stft_64b.hex
    always @(posedge clk) begin
        if (mon_en && dsp_stft_valid) begin
            if (cur_frame_err > 1) begin
                $fatal(1);
            end
            if (cur_frame_err > max_bin_err) begin
                max_bin_err <= cur_frame_err;
            end
            stft_frame_idx <= stft_frame_idx + 1;
        end

        if (mon_en && tcn_frame_done) begin
            if ({2'd0, tcn_argmax_id} !== golden_argmax[tcn_frame_idx]) begin
                $display(
                    "FAIL PCM->TCN frame %0d: argmax=%0d expected=%0d",
                    tcn_frame_idx, tcn_argmax_id, golden_argmax[tcn_frame_idx]
                );
                $fatal(1);
            end
            if (tcn_char_valid) begin
                direct_chars[direct_len] <= byte'(tcn_char_out);
                direct_len               <= direct_len + 1;
            end
            tcn_frame_idx <= tcn_frame_idx + 1;
        end
    end

    // Capture full-chip top.sv JTAG-UART TX lines ("D 43 C\n", "OK DE10 CW\n")
    byte top_tx_line [0:127];
    int  top_tx_len;
    byte top_decoded [0:63];
    int  top_dec_len;
    bit  top_ping_seen;

    always @(posedge clk) begin
        if (sim_tx_valid) begin
            if (sim_tx_data == 8'h0A) begin
                if (top_tx_len >= 6
                    && top_tx_line[0] == "D"
                    && top_tx_line[1] == " ") begin
                    top_decoded[top_dec_len] <= top_tx_line[5];
                    top_dec_len              <= top_dec_len + 1;
                end else if (top_tx_len >= 7
                    && top_tx_line[0] == "O"
                    && top_tx_line[1] == "K"
                    && top_tx_line[3] == "D") begin
                    top_ping_seen <= 1'b1;
                end
                top_tx_len <= 0;
            end else if (top_tx_len < 126) begin
                top_tx_line[top_tx_len] <= byte'(sim_tx_data);
                top_tx_len              <= top_tx_len + 1;
            end
        end
    end

    task automatic top_send_byte(input logic [7:0] b);
        int guard;
        begin
            guard = 0;
            while (!u_top.rx_ready) begin
                @(negedge clk);
                guard = guard + 1;
                if (guard > 100000) begin
                    $display("FAIL: u_top.rx_ready timeout");
                    $fatal(1);
                end
            end
            @(negedge clk);
            sim_rx_data  = b;
            sim_rx_valid = 1'b1;
            @(negedge clk);
            sim_rx_valid = 1'b0;
        end
    endtask

    task automatic top_send_w24_block(input int base_idx);
        logic [15:0] s0, s1, s2;
        logic [47:0] u48;
        begin
            top_send_byte("W");
            top_send_byte(" ");
            for (int g = 0; g < 8; g = g + 1) begin
                s0  = golden_pcm16[base_idx + 3*g + 0];
                s1  = golden_pcm16[base_idx + 3*g + 1];
                s2  = golden_pcm16[base_idx + 3*g + 2];
                u48 = {s0[7:0], s0[15:8], s1[7:0], s1[15:8], s2[7:0], s2[15:8]};
                for (int c = 7; c >= 0; c = c - 1) begin
                    top_send_byte(sextet_to_b64(u48[6*c +: 6]));
                end
            end
            top_send_byte(8'h0A);
        end
    endtask

    task automatic top_send_a1_sample(input logic [15:0] s);
        begin
            top_send_byte("A");
            top_send_byte(" ");
            top_send_byte(nib_to_hex(s[15:12]));
            top_send_byte(nib_to_hex(s[11:8]));
            top_send_byte(nib_to_hex(s[7:4]));
            top_send_byte(nib_to_hex(s[3:0]));
            top_send_byte(8'h0A);
        end
    endtask

    initial begin
        int wait_c;
        int p_idx;

        clk            = 1'b0;
        rst_n          = 1'b0;
        soft_rst       = 1'b0;
        pcm_in         = 16'sd0;
        pcm_valid      = 1'b0;
        top_key_n      = 2'b10;
        top_sw         = 10'd0;
        sim_rx_data    = 8'd0;
        sim_rx_valid   = 1'b0;
        stft_frame_idx = 0;
        tcn_frame_idx  = 0;
        max_bin_err    = 0;
        mon_en         = 1'b0;
        direct_len     = 0;
        top_tx_len     = 0;
        top_dec_len    = 0;
        top_ping_seen  = 1'b0;

        repeat (8) @(negedge clk);
        rst_n     = 1'b1;
        top_key_n = 2'b11;
        mon_en    = 1'b1;
        repeat (6) @(negedge clk);

        // -------------------------------------------------------------------
        // Part 1: Stream all 32,832 golden PCM16 samples -> 512 frames
        // -------------------------------------------------------------------
        for (int s = 0; s < NUM_PCM_SAMPLES; s = s + 1) begin
            wait_c = 0;
            while (!pcm_ready) begin
                @(negedge clk);
                wait_c = wait_c + 1;
                if (wait_c > 100000) begin
                    $display("FAIL: pcm_ready timeout at sample %0d", s);
                    $fatal(1);
                end
            end
            pcm_in    = $signed(golden_pcm16[s]);
            pcm_valid = 1'b1;
            @(negedge clk);
            pcm_valid = 1'b0;
        end

        // Wait for final frame 511 to complete through DSP + TCN
        wait_c = 0;
        while (tcn_frame_idx < NUM_FRAMES) begin
            @(posedge clk);
            wait_c = wait_c + 1;
            if (wait_c > 100000) begin
                $display("FAIL: timeout waiting for final frame 511");
                $fatal(1);
            end
        end

        if (stft_frame_idx != NUM_FRAMES
            || direct_len != 6
            || direct_chars[0] != "C"
            || direct_chars[1] != "Q"
            || direct_chars[2] != " "
            || direct_chars[3] != "C"
            || direct_chars[4] != "Q"
            || direct_chars[5] != " ") begin
            $display("FAIL Part 1 PCM->TCN stream (len=%0d)", direct_len);
            $fatal(1);
        end

        // -------------------------------------------------------------------
        // Part 2: Full top.sv Base64 "W <64-b64>" + "A <4hex>" + "P" barrier
        // -------------------------------------------------------------------
        p_idx = 0;
        while (p_idx + 24 <= TOP_PCM_SAMPLES) begin
            top_send_w24_block(p_idx);
            p_idx = p_idx + 24;
        end
        while (p_idx < TOP_PCM_SAMPLES) begin
            top_send_a1_sample(golden_pcm16[p_idx]);
            p_idx = p_idx + 1;
        end

        // Send "P\n" sync barrier and verify "CQ" arrived prior to "OK DE10 CW"
        top_ping_seen = 1'b0;
        top_send_byte("P");
        top_send_byte(8'h0A);

        wait_c = 0;
        while (!top_ping_seen) begin
            @(posedge clk);
            wait_c = wait_c + 1;
            if (wait_c > 100000) begin
                $display("FAIL: timeout waiting for top.sv PING barrier");
                $fatal(1);
            end
        end

        if (top_dec_len != 2
            || top_decoded[0] != "C"
            || top_decoded[1] != "Q") begin
            $display(
                "FAIL Part 2 top.sv Base64 PCM stream (len=%0d)",
                top_dec_len
            );
            $fatal(1);
        end

        $display(
            "PASS: Phase F4 on-chip 8 kHz STFT+AGC+TCN verified across %0d PCM frames (max_stft_err=%0d LSB, 100%% argmax parity, Base64 top.sv \"CQ\")!",
            NUM_FRAMES, max_bin_err
        );
        $finish;
    end

endmodule
