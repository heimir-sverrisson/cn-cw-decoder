// DE10-Lite Top-Level CW Decoder (Phase F5: JTAG-UART + MAX 10 ADC Arduino A0
// audio input + On-Chip 8 kHz Causal STFT/Log-EMA AGC + 8-Lane INT8 Dilated
// TCN + Greedy CTC + Marquee/S-Meter + VGA console).
//
// Switches / keys:
//   SW[0]    0 = host USB PCM/STFT stream, 1 = live Arduino A0 analog audio
//            (any change resets the STFT/AGC and TCN state)
//   SW[1]    VGA amber theme
//   SW[4:2]  A0 digital gain, x2^SW[4:2] (0 = 12-bit ADC full scale maps to
//            16-bit PCM full scale)
//   SW[9:8]  LED view: 00 tone bar, 01 ADC status, 10 pipeline, 11 link
//   KEY[0]   reset / clear screen
module top #(
    // ADC command period in clk_sys cycles: 25 MHz / 125 = 200 kHz raw rate
    parameter int ADC_CMD_DIV = 125
) (
    input  logic       clk_50,
    input  logic [1:0] key_n,
    input  logic [9:0] sw,
    output logic [9:0] ledr,
    output logic [7:0] hex0,
    output logic [7:0] hex1,
    output logic [7:0] hex2,
    output logic [7:0] hex3,
    output logic [7:0] hex4,
    output logic [7:0] hex5,
    output logic       vga_hs,
    output logic       vga_vs,
    output logic [3:0] vga_r,
    output logic [3:0] vga_g,
    output logic [3:0] vga_b

`ifdef SIMULATION
    ,
    input  logic [7:0] sim_rx_data,
    input  logic       sim_rx_valid,
    output logic [7:0] sim_tx_data,
    output logic       sim_tx_valid,
    input  logic [11:0] sim_adc_code,
    output logic       sim_adc_strobe
`endif
);
    // Use 25.0 MHz global system clock (40.0 ns period) on MAX 10 silicon for
    // wide positive setup timing slack across all PVT corners (~5.5x real-time
    // CW decoding throughput). Keep 1:1 clk_50 in RTL testbenches.
`ifdef SIMULATION
    wire clk_sys = clk_50;
`else
    logic clk_25_reg;
    always_ff @(posedge clk_50) begin
        clk_25_reg <= ~clk_25_reg;
    end
    wire clk_sys = clk_25_reg;
`endif

    // Synchronize active-low KEY[0] reset/clear pushbutton into clk_sys
    logic [1:0] key0_sync;
    always_ff @(posedge clk_sys) begin
        key0_sync <= {key0_sync[0], key_n[0]};
    end
    wire rst_n = key0_sync[1];

    logic [7:0] rx_data;
    logic       rx_valid;
    logic       rx_ready;
    logic [7:0] tx_data;
    logic       tx_valid;
    logic       tx_ready;
    logic [2:0] link_state;
    logic [4:0] parser_flags;

    jtag_uart_link u_link (
        .clk          (clk_sys),
        .rst_n        (rst_n),
        .rx_data      (rx_data),
        .rx_valid     (rx_valid),
        .rx_ready     (rx_ready),
        .tx_data      (tx_data),
        .tx_valid     (tx_valid),
        .tx_ready     (tx_ready),
        .dbg_state    (link_state)
`ifdef SIMULATION
        ,
        .sim_rx_data  (sim_rx_data),
        .sim_rx_valid (sim_rx_valid),
        .sim_tx_data  (sim_tx_data),
        .sim_tx_valid (sim_tx_valid)
`endif
    );

    logic               soft_rst;
    logic [7:0]         marquee_char;
    logic               marquee_valid;

    // Host STFT bypass bus ("F" / "S" commands)
    logic [63:0]        host_stft_lo;
    logic [63:0]        host_stft_hi;
    logic               host_stft_valid;
    logic [6:0]         host_stft_peak;

    // Host 8 kHz 16-bit PCM stream ("A" / "W" commands)
    logic signed [15:0] pcm_sample;
    logic               pcm_valid;
    logic               pcm_ready;

    // Arduino A0 8 kHz 16-bit PCM stream (MAX 10 ADC + CIC/FIR decimator)
    logic signed [15:0] adc_pcm;
    logic               adc_pcm_valid;
    logic               adc_pcm_ready;
    logic               adc_pll_locked;
    logic               adc_alive;
    logic               adc_overrun;
    logic               adc_clip;
    logic [5:0]         adc_level;

    // SW[0] audio source select, synchronized; a change pulses a DSP/TCN reset
    logic [2:0]         src_sync;
    wire                adc_mode   = src_sync[1];
    wire                src_change = src_sync[2] ^ src_sync[1];
    wire                dsp_rst    = soft_rst || src_change;

    // Selected PCM stream -> On-Chip STFT+AGC. The unselected source is
    // drained (ready = 1) so host pushes never hang and the ADC never flags
    // overruns while it is not in use.
    wire signed [15:0]  dsp_pcm       = adc_mode ? adc_pcm : pcm_sample;
    wire                dsp_pcm_valid = adc_mode ? adc_pcm_valid : pcm_valid;
    logic               dsp_pcm_ready;
    assign pcm_ready     = adc_mode ? 1'b1 : dsp_pcm_ready;
    assign adc_pcm_ready = adc_mode ? dsp_pcm_ready : 1'b1;

    always_ff @(posedge clk_sys or negedge rst_n) begin
        if (!rst_n) begin
            src_sync <= 3'b000;
        end else begin
            src_sync <= {src_sync[1:0], sw[0]};
        end
    end

    logic               dsp_busy;
    logic [63:0]        dsp_stft_lo;
    logic [63:0]        dsp_stft_hi;
    logic [6:0]         dsp_stft_peak;
    logic               dsp_stft_valid;

    // Multiplexed STFT vector feeding cw_tcn_core
    wire  [63:0]        tcn_stft_lo    = dsp_stft_valid ? dsp_stft_lo : host_stft_lo;
    wire  [63:0]        tcn_stft_hi    = dsp_stft_valid ? dsp_stft_hi : host_stft_hi;
    wire                tcn_stft_valid = dsp_stft_valid || host_stft_valid;

    logic               tcn_busy;
    logic               tcn_frame_done;
    logic [5:0]         tcn_argmax_id;
    logic [7:0]         tcn_char_out;
    logic               tcn_char_valid;
    logic               tcn_logit_valid;
    logic [5:0]         tcn_logit_ch;
    logic signed [15:0] tcn_logit_val;

    /* verilator lint_off UNUSEDSIGNAL */
    wire unused_inputs = &{
        1'b0,
        key_n[1],
        sw[7:5],
        tcn_argmax_id,
        tcn_logit_valid,
        tcn_logit_ch,
        tcn_logit_val
    };
    /* verilator lint_on UNUSEDSIGNAL */

    cmd_parser u_parser (
        .clk             (clk_sys),
        .rst_n           (rst_n),
        .rx_data         (rx_data),
        .rx_valid        (rx_valid),
        .rx_ready        (rx_ready),
        .tx_data         (tx_data),
        .tx_valid        (tx_valid),
        .tx_ready        (tx_ready),
        .dsp_busy        (dsp_busy),
        .tcn_busy        (tcn_busy),
        .tcn_frame_done  (tcn_frame_done),
        .dec_char_in     (tcn_char_out),
        .dec_char_valid  (tcn_char_valid),
        .soft_rst        (soft_rst),
        .marquee_char    (marquee_char),
        .marquee_valid   (marquee_valid),
        .stft_vec_lo     (host_stft_lo),
        .stft_vec_hi     (host_stft_hi),
        .stft_valid      (host_stft_valid),
        .stft_peak_level (host_stft_peak),
        .pcm_sample      (pcm_sample),
        .pcm_valid       (pcm_valid),
        .pcm_ready       (pcm_ready),
        .dbg_flags       (parser_flags)
    );

    max10_audio_adc #(
        .CMD_DIV     (ADC_CMD_DIV),
        .ADC_CHANNEL (5'd1)          // DE10-Lite Arduino A0 = ADC1 channel 1
    ) u_audio_adc (
        .clk            (clk_sys),
        .rst_n          (rst_n),
        .clk_50         (clk_50),
        .clear_flags    (dsp_rst),
        .gain_sel       (sw[4:2]),
        .pcm_out        (adc_pcm),
        .pcm_valid      (adc_pcm_valid),
        .pcm_ready      (adc_pcm_ready),
        .pll_locked     (adc_pll_locked),
        .adc_alive      (adc_alive),
        .overrun_sticky (adc_overrun),
        .clip_sticky    (adc_clip),
        .level_bar      (adc_level)
`ifdef SIMULATION
        ,
        .sim_adc_code   (sim_adc_code),
        .sim_adc_strobe (sim_adc_strobe)
`endif
    );

    cw_stft_agc u_stft_agc (
        .clk             (clk_sys),
        .rst_n           (rst_n),
        .soft_rst        (dsp_rst),
        .pcm_in          (dsp_pcm),
        .pcm_valid       (dsp_pcm_valid),
        .pcm_ready       (dsp_pcm_ready),
        .tcn_busy        (tcn_busy),
        .busy            (dsp_busy),
        .stft_vec_lo     (dsp_stft_lo),
        .stft_vec_hi     (dsp_stft_hi),
        .stft_peak_level (dsp_stft_peak),
        .stft_valid      (dsp_stft_valid)
    );

    cw_tcn_core u_tcn_core (
        .clk              (clk_sys),
        .rst_n            (rst_n),
        .soft_rst         (dsp_rst),
        .stft_vec_lo      (tcn_stft_lo),
        .stft_vec_hi      (tcn_stft_hi),
        .stft_valid       (tcn_stft_valid),
        .busy             (tcn_busy),
        .frame_done       (tcn_frame_done),
        .argmax_id        (tcn_argmax_id),
        .char_out         (tcn_char_out),
        .char_valid       (tcn_char_valid),
        .head_logit_valid (tcn_logit_valid),
        .head_logit_ch    (tcn_logit_ch),
        .head_logit_val   (tcn_logit_val)
    );

    hex_marquee u_marquee (
        .clk         (clk_sys),
        .rst_n       (rst_n),
        .clear_pulse (soft_rst),
        .char_in     (marquee_char),
        .char_valid  (marquee_valid),
        .hex0        (hex0),
        .hex1        (hex1),
        .hex2        (hex2),
        .hex3        (hex3),
        .hex4        (hex4),
        .hex5        (hex5)
    );

    // Track most recent STFT peak level from either on-chip DSP or host STFT
    logic [6:0]  active_peak_level;
    logic [23:0] hb_cnt;

    vga_cw_console u_vga (
        .clk         (clk_sys),
        .rst_n       (rst_n),
        .clear_pulse (soft_rst),
        .amber_theme (sw[1]),
        .adc_sel     (sw[0]),
        .stft_vec_lo (tcn_stft_lo),
        .stft_vec_hi (tcn_stft_hi),
        .stft_valid  (tcn_stft_valid),
        .peak_level  (active_peak_level),
        .char_in     (marquee_char),
        .char_valid  (marquee_valid),
        .vga_hs      (vga_hs),
        .vga_vs      (vga_vs),
        .vga_r       (vga_r),
        .vga_g       (vga_g),
        .vga_b       (vga_b)
    );

    always_ff @(posedge clk_sys or negedge rst_n) begin
        if (!rst_n) begin
            active_peak_level <= 7'd0;
            hb_cnt            <= 24'd0;
        end else begin
            hb_cnt <= hb_cnt + 24'd1;
            if (dsp_rst) begin
                active_peak_level <= 7'd0;
            end else if (dsp_stft_valid) begin
                active_peak_level <= dsp_stft_peak;
            end else if (host_stft_valid) begin
                active_peak_level <= host_stft_peak;
            end
        end
    end

    always_comb begin
        if (sw[9] && sw[8]) begin
            // SW[9]+SW[8] UP: parser/link internals
            // 9=pending_f_ack 8=sending_resp 7=has_pending_dec
            // 6=pushing_a 5=pushing_w 4=tx_ready 3=heartbeat
            // 2..0=jtag_uart_link state
            ledr = {parser_flags, tx_ready, hb_cnt[23], link_state};
        end else if (sw[8]) begin
            // SW[8] UP alone: A0 audio input status
            // 9=ADC PLL locked 8=ADC sample heartbeat 7=PCM overrun (sticky)
            // 6=gain clip (sticky) 5..0=A0 peak level, -36..-6 dBFS in 6 dB
            // steps (independent of the SW[4:2] gain)
            ledr = {
                adc_pll_locked,
                adc_alive,
                adc_overrun,
                adc_clip,
                adc_level
            };
        end else if (sw[9]) begin
            // Diagnostic view when SW[9] is UP: live pipeline busy/ready flags
            ledr = {
                rx_ready,
                dsp_busy,
                tcn_busy,
                pcm_valid,
                pcm_ready,
                hb_cnt[23:19]
            };
        end else begin
            ledr[0] = (active_peak_level >= 7'd16) ? 1'b1 : hb_cnt[23];
            ledr[1] = (active_peak_level >= 7'd26);
            ledr[2] = (active_peak_level >= 7'd38);
            ledr[3] = (active_peak_level >= 7'd50);
            ledr[4] = (active_peak_level >= 7'd62);
            ledr[5] = (active_peak_level >= 7'd74);
            ledr[6] = (active_peak_level >= 7'd86);
            ledr[7] = (active_peak_level >= 7'd98);
            ledr[8] = (active_peak_level >= 7'd110);
            ledr[9] = (active_peak_level >= 7'd120);
        end
    end

endmodule
