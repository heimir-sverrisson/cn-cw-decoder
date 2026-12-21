`timescale 1ns / 1ps

// Phase F5 RTL Verification: MAX 10 ADC (Arduino A0) audio front-end.
//
//   Part 1 (max10_audio_adc unit, behavioral ADC, CMD_DIV = 25):
//     a. 700 Hz tone, 1000-code amplitude, +100-code bias error: 8 kHz output
//        amplitude == 16x code amplitude (12-bit FS -> 16-bit FS) within 1%,
//        exact frequency, and DC removed to < 8 LSB.
//     b. 7.3 kHz tone (FIR stopband, folds onto 700 Hz at 8 kHz) <= -60 dB.
//     c. 39.3 kHz tone (CIC null region, folds onto 700 Hz) <= -60 dB.
//     d. SW[4:2] gain = 3 scales by exactly 8x; overload sets clip_sticky.
//     e. Stalled consumer sets overrun_sticky; clear_flags clears it.
//   Part 2 (full top.sv, SW[0] = 1, ADC_CMD_DIV = 50):
//     rom/golden_pcm16.hex is linearly interpolated 25x to 200 kHz and
//     quantized to 12-bit ADC codes (PCM / 16 + 2048), streamed through the
//     ADC -> CIC -> FIR -> STFT/AGC -> TCN -> CTC chain, and must decode
//     "CQ CQ" with no PCM overruns.
module tb_phase_f5;
    localparam real PI       = 3.14159265358979323846;
    localparam real FS_RAW   = 200000.0;
    localparam real FS_PCM   = 8000.0;
    localparam int  NUM_PCM  = 32832;
    localparam int  UP       = 25;

    logic clk;
    logic clk_sdram;
    logic rst_n;
    always #10  clk       = ~clk;
    always #2.5 clk_sdram = ~clk_sdram;

    // ------------------------------------------------------------------
    // Part 1 DUT
    // ------------------------------------------------------------------
    logic               u_clear;
    logic [2:0]         u_gain;
    logic signed [15:0] u_pcm;
    logic               u_pcm_valid;
    logic               u_pcm_ready;
    logic               u_locked, u_alive, u_overrun, u_clip;
    logic [5:0]         u_level;
    logic [11:0]        u_code;
    logic               u_strobe;

    /* verilator lint_off UNUSEDSIGNAL */
    wire unused_u = &{1'b0, u_locked, u_alive, u_level};
    /* verilator lint_on UNUSEDSIGNAL */

    max10_audio_adc #(.CMD_DIV(25)) u_adc (
        .clk            (clk),
        .rst_n          (rst_n),
        .clk_50         (clk),
        .clear_flags    (u_clear),
        .gain_sel       (u_gain),
        .pcm_out        (u_pcm),
        .pcm_valid      (u_pcm_valid),
        .pcm_ready      (u_pcm_ready),
        .pll_locked     (u_locked),
        .adc_alive      (u_alive),
        .overrun_sticky (u_overrun),
        .clip_sticky    (u_clip),
        .level_bar      (u_level),
        .sim_adc_code   (u_code),
        .sim_adc_strobe (u_strobe)
    );

    // Analog stimulus: tone at sig_freq / sig_amp codes around 2048 + sig_dc
    real    sig_freq;
    real    sig_amp;
    real    sig_dc;
    longint raw_n;

    function automatic logic [11:0] to_code(input real v);
        int c;
        c = $rtoi(v + 2048.5);
        if (c < 0) c = 0;
        if (c > 4095) c = 4095;
        return 12'(c);
    endfunction

    always @(posedge clk) begin
        if (u_strobe) begin
            raw_n  <= raw_n + 1;
            u_code <= to_code(sig_dc + sig_amp *
                              $sin(2.0 * PI * sig_freq * real'(raw_n + 1) / FS_RAW));
        end
    end

    // Output capture: projection onto probe_freq and running mean
    real    probe_freq;
    real    acc_i, acc_q, acc_dc;
    int     out_n;
    int     max_abs;
    bit     meas_clr;

    always @(posedge clk) begin
        if (meas_clr) begin
            acc_i   <= 0.0;
            acc_q   <= 0.0;
            acc_dc  <= 0.0;
            out_n   <= 0;
            max_abs <= 0;
        end else if (u_pcm_valid && u_pcm_ready) begin
            acc_i  <= acc_i  + real'(u_pcm) * $cos(2.0 * PI * probe_freq * real'(out_n) / FS_PCM);
            acc_q  <= acc_q  + real'(u_pcm) * $sin(2.0 * PI * probe_freq * real'(out_n) / FS_PCM);
            acc_dc <= acc_dc + real'(u_pcm);
            out_n  <= out_n + 1;
            if ((u_pcm < 0 ? -int'(u_pcm) : int'(u_pcm)) > max_abs)
                max_abs <= (u_pcm < 0 ? -int'(u_pcm) : int'(u_pcm));
        end
    end

    int errors;

    // Run settle + measure; returns tone amplitude at probe_freq and mean
    task automatic measure(input int settle, input int n,
                           output real amp, output real mean);
        clear_meas();
        wait (out_n >= settle);
        clear_meas();
        wait (out_n >= n);
        @(negedge clk);
        amp  = 2.0 * $sqrt(acc_i * acc_i + acc_q * acc_q) / real'(out_n);
        mean = acc_dc / real'(out_n);
    endtask

    task automatic clear_meas();
        @(negedge clk);
        meas_clr = 1'b1;
        @(negedge clk);
        meas_clr = 1'b0;
    endtask

    task automatic check(input bit cond, input string msg);
        if (!cond) begin
            $display("FAIL: %s", msg);
            errors++;
        end else begin
            $display("  ok: %s", msg);
        end
    endtask

    // ------------------------------------------------------------------
    // Part 2 DUT: full chip in ADC mode
    // ------------------------------------------------------------------
    logic [1:0]  t_key_n;
    logic [9:0]  t_sw;
    logic [9:0]  t_ledr;
    logic [7:0]  t_hex0, t_hex1, t_hex2, t_hex3, t_hex4, t_hex5;
    logic        t_hs, t_vs;
    logic [3:0]  t_r, t_g, t_b;
    logic [7:0]  t_tx_data;
    logic        t_tx_valid;
    logic [11:0] t_code;
    logic        t_strobe;

    /* verilator lint_off UNUSEDSIGNAL */
    wire unused_t = &{1'b0, t_ledr, t_hex0, t_hex1, t_hex2, t_hex3, t_hex4,
                      t_hex5, t_hs, t_vs, t_r, t_g, t_b, t_tx_data, t_tx_valid};
    /* verilator lint_on UNUSEDSIGNAL */

    logic        t_dram_clk, t_cke, t_cs_n, t_ras_n, t_cas_n, t_we_n;
    logic [1:0]  t_ba;
    logic [12:0] t_addr;
    logic        t_udqm, t_ldqm;
    logic [15:0] t_ctrl_dq, t_chip_dq;
    logic        t_ctrl_oe, t_chip_oe;
    wire  [15:0] t_bus_dq = t_ctrl_oe ? t_ctrl_dq
                          : (t_chip_oe ? t_chip_dq : 16'hFFFF);

    top #(
        .ADC_CMD_DIV       (125),
        .SDRAM_INIT_CYCLES (64)
    ) u_top (
        .clk_50          (clk),
        .key_n           (t_key_n),
        .sw              (t_sw),
        .ledr            (t_ledr),
        .hex0            (t_hex0),
        .hex1            (t_hex1),
        .hex2            (t_hex2),
        .hex3            (t_hex3),
        .hex4            (t_hex4),
        .hex5            (t_hex5),
        .vga_hs          (t_hs),
        .vga_vs          (t_vs),
        .vga_r           (t_r),
        .vga_g           (t_g),
        .vga_b           (t_b),
        .dram_clk        (t_dram_clk),
        .dram_cke        (t_cke),
        .dram_cs_n       (t_cs_n),
        .dram_ras_n      (t_ras_n),
        .dram_cas_n      (t_cas_n),
        .dram_we_n       (t_we_n),
        .dram_ba         (t_ba),
        .dram_addr       (t_addr),
        .dram_udqm       (t_udqm),
        .dram_ldqm       (t_ldqm),
        .sim_rx_data     (8'd0),
        .sim_rx_valid    (1'b0),
        .sim_tx_data     (t_tx_data),
        .sim_tx_valid    (t_tx_valid),
        .sim_adc_code    (t_code),
        .sim_adc_strobe  (t_strobe),
        .sim_clk_sdram   (clk_sdram),
        .sim_dram_dq_in  (t_bus_dq),
        .sim_dram_dq_out (t_ctrl_dq),
        .sim_dram_dq_oe  (t_ctrl_oe)
    );

    sim_is42s16320d #(
        .ROWS_IMPL   (256),
        .PRELOAD_HEX ("rom/weights_sdram_16b.hex")
    ) u_top_sdram (
        .dram_clk      (t_dram_clk),
        .dram_cke      (t_cke),
        .dram_cs_n     (t_cs_n),
        .dram_ras_n    (t_ras_n),
        .dram_cas_n    (t_cas_n),
        .dram_we_n     (t_we_n),
        .dram_ba       (t_ba),
        .dram_addr     (t_addr),
        .dram_dqm      ({t_udqm, t_ldqm}),
        .dram_dq_in    (t_bus_dq),
        .dram_dq_out   (t_chip_dq),
        .dram_dq_oe    (t_chip_oe),
        /* verilator lint_off PINCONNECTEMPTY */
        .refresh_count (),
        .mrs_done      ()
        /* verilator lint_on PINCONNECTEMPTY */
    );

    logic [15:0] golden_pcm16 [0:NUM_PCM - 1];
    int          t_raw_n;
    bit          t_play;

    // 25x linear interpolation of the 8 kHz golden PCM -> 12-bit codes
    always @(posedge clk) begin
        if (t_strobe) begin
            int  k, j;
            real p0, p1, v;
            t_raw_n <= t_raw_n + 1;
            k  = (t_raw_n + 1) / UP;
            j  = (t_raw_n + 1) % UP;
            p0 = (t_play && k < NUM_PCM)     ? real'($signed(golden_pcm16[k]))     : 0.0;
            p1 = (t_play && k + 1 < NUM_PCM) ? real'($signed(golden_pcm16[k + 1])) : 0.0;
            v  = (p0 * real'(UP - j) + p1 * real'(j)) / real'(UP) / 16.0;
            t_code <= to_code(v);
        end
    end

    int fifo_max;
    always @(posedge clk) begin
        if (t_play && int'(u_top.u_audio_adc.fifo_cnt) > fifo_max)
            fifo_max <= int'(u_top.u_audio_adc.fifo_cnt);
    end

    string decoded;
    always @(posedge clk) begin
        if (u_top.tcn_char_valid) begin
            decoded <= {decoded, string'(u_top.tcn_char_out)};
        end
    end

    function automatic bit contains(input string hay, input string needle);
        for (int i = 0; i + needle.len() <= hay.len(); i++) begin
            if (hay.substr(i, i + needle.len() - 1) == needle) return 1'b1;
        end
        return 1'b0;
    endfunction

    // ------------------------------------------------------------------
    // Stimulus
    // ------------------------------------------------------------------
    real amp_ref, amp, mean;

    initial begin
        clk = 1'b0; clk_sdram = 1'b0; rst_n = 1'b0; errors = 0;
        u_clear = 1'b0; u_gain = 3'd0; u_pcm_ready = 1'b1; u_code = 12'd2048;
        raw_n = 0; meas_clr = 1'b0;
        sig_freq = 700.0; sig_amp = 1000.0; sig_dc = 100.0; probe_freq = 700.0;
        t_key_n = 2'b00; t_sw = 10'd0; t_code = 12'd2048; t_raw_n = 0; t_play = 1'b0;
        decoded = ""; fifo_max = 0;
        $readmemh("rom/golden_pcm16.hex", golden_pcm16);
        repeat (10) @(posedge clk);
        rst_n = 1'b1;

        $display("Part 1: max10_audio_adc decimator chain");
        // a. 700 Hz tone, DC settles over 8192 samples (tau = 1024)
        measure(8192, 4000, amp, mean);
        amp_ref = amp;
        $display("  700 Hz: amp=%0.1f (expect 16000) mean=%0.2f", amp, mean);
        check(amp > 15840.0 && amp < 16160.0, "700 Hz passband gain 16x +-1%");
        check(mean > -8.0 && mean < 8.0, "DC bias removed (< 8 LSB)");
        check(!u_clip && !u_overrun, "no clip / overrun at gain 0");

        // b. 7.3 kHz alias
        sig_freq = 7300.0;
        measure(256, 4000, amp, mean);
        $display("  7.3 kHz -> 700 Hz alias: %0.1f dB", 20.0 * $log10(amp / amp_ref + 1e-12));
        check(amp / amp_ref < 0.001, "7.3 kHz alias rejection >= 60 dB");

        // c. 39.3 kHz alias
        sig_freq = 39300.0;
        measure(256, 4000, amp, mean);
        $display("  39.3 kHz -> 700 Hz alias: %0.1f dB", 20.0 * $log10(amp / amp_ref + 1e-12));
        check(amp / amp_ref < 0.001, "39.3 kHz alias rejection >= 60 dB");

        // d. gain = 3 (x8)
        sig_freq = 700.0; sig_amp = 200.0; u_gain = 3'd3;
        measure(256, 4000, amp, mean);
        $display("  gain x8, 200 codes: amp=%0.1f (expect 25600)", amp);
        check(amp > 25344.0 && amp < 25856.0, "SW[4:2]=3 gain is 8x +-1%");
        check(!u_clip, "no clip at 25600 peak");
        sig_amp = 1000.0;
        measure(64, 256, amp, mean);
        check(u_clip && max_abs >= 32767, "overload saturates and sets clip_sticky");

        // e. overrun
        u_pcm_ready = 1'b0;
        repeat (25 * 25 * 520) @(posedge clk);  // > 512-sample FIFO
        check(u_overrun, "stalled consumer sets overrun_sticky");
        u_pcm_ready = 1'b1;
        @(negedge clk); u_clear = 1'b1; @(negedge clk); u_clear = 1'b0;
        check(!u_overrun && !u_clip, "clear_flags clears sticky flags");

        $display("Part 2: top.sv SW[0]=1 A0 audio -> decoded text");
        t_sw = 10'b0000000001;
        t_key_n = 2'b11;
        while (!u_top.sdram_init_done) @(posedge clk);
        repeat (100) @(posedge clk);
        t_play = 1'b1;
        // whole clip + 0.3 s of trailing silence at 200 kHz raw rate
        wait (t_raw_n >= (NUM_PCM + 2400) * UP);
        repeat (200000) @(posedge clk);
        $display("  decoded: \"%s\" (peak PCM FIFO fill %0d / 512)", decoded, fifo_max);
        check(contains(decoded, "CQ CQ"), "A0 audio decodes \"CQ CQ\"");
        check(!u_top.adc_overrun, "no PCM overruns through STFT/TCN");

        if (errors == 0)
            $display("PASS: Phase F5 MAX 10 ADC A0 audio front-end verified (alias rejection, gain, DC removal, end-to-end \"%s\")", decoded);
        else
            $display("FAIL: Phase F5 (%0d errors)", errors);
        $finish;
    end

    initial begin
        #(4.0e9);
        $display("FAIL: global timeout");
        $finish;
    end

endmodule
