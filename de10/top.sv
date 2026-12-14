// DE10-Lite Top-Level CW Decoder (Phase F3: JTAG-UART + 8-Lane INT8 TCN + CTC).
module top (
    input  logic       clk_50,
    input  logic [1:0] key_n,
    input  logic [9:0] sw,
    output logic [9:0] ledr,
    output logic [7:0] hex0,
    output logic [7:0] hex1,
    output logic [7:0] hex2,
    output logic [7:0] hex3,
    output logic [7:0] hex4,
    output logic [7:0] hex5

`ifdef SIMULATION
    ,
    input  logic [7:0] sim_rx_data,
    input  logic       sim_rx_valid,
    output logic [7:0] sim_tx_data,
    output logic       sim_tx_valid
`endif
);
    // Synchronize active-low KEY[0] reset/clear pushbutton
    logic [1:0] key0_sync;
    always_ff @(posedge clk_50) begin
        key0_sync <= {key0_sync[0], key_n[0]};
    end
    wire rst_n = key0_sync[1];

    logic [7:0] rx_data;
    logic       rx_valid;
    logic       rx_ready;
    logic [7:0] tx_data;
    logic       tx_valid;
    logic       tx_ready;

    jtag_uart_link u_link (
        .clk          (clk_50),
        .rst_n        (rst_n),
        .rx_data      (rx_data),
        .rx_valid     (rx_valid),
        .rx_ready     (rx_ready),
        .tx_data      (tx_data),
        .tx_valid     (tx_valid),
        .tx_ready     (tx_ready)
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
    logic [63:0]        stft_vec_lo;
    logic [63:0]        stft_vec_hi;
    logic               stft_valid;
    logic [6:0]         stft_peak_level;

    logic               tcn_busy;
    logic               tcn_frame_done;
    logic [5:0]         tcn_argmax_id;
    logic [7:0]         tcn_char_out;
    logic               tcn_char_valid;
    logic               tcn_logit_valid;
    logic [5:0]         tcn_logit_ch;
    logic signed [15:0] tcn_logit_val;

    /* verilator lint_off UNUSEDSIGNAL */
    logic [15:0] pcm_sample;
    logic        pcm_valid;
    wire         unused_inputs = &{
        1'b0,
        key_n[1],
        sw,
        pcm_sample,
        pcm_valid,
        tcn_busy,
        tcn_argmax_id,
        tcn_logit_valid,
        tcn_logit_ch,
        tcn_logit_val
    };
    /* verilator lint_on UNUSEDSIGNAL */

    cmd_parser u_parser (
        .clk             (clk_50),
        .rst_n           (rst_n),
        .rx_data         (rx_data),
        .rx_valid        (rx_valid),
        .rx_ready        (rx_ready),
        .tx_data         (tx_data),
        .tx_valid        (tx_valid),
        .tx_ready        (tx_ready),
        .tcn_frame_done  (tcn_frame_done),
        .dec_char_in     (tcn_char_out),
        .dec_char_valid  (tcn_char_valid),
        .soft_rst        (soft_rst),
        .marquee_char    (marquee_char),
        .marquee_valid   (marquee_valid),
        .stft_vec_lo     (stft_vec_lo),
        .stft_vec_hi     (stft_vec_hi),
        .stft_valid      (stft_valid),
        .stft_peak_level (stft_peak_level),
        .pcm_sample      (pcm_sample),
        .pcm_valid       (pcm_valid)
    );

    cw_tcn_core u_tcn_core (
        .clk              (clk_50),
        .rst_n            (rst_n),
        .soft_rst         (soft_rst),
        .stft_vec_lo      (stft_vec_lo),
        .stft_vec_hi      (stft_vec_hi),
        .stft_valid       (stft_valid),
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
        .clk         (clk_50),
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

    // 10-LED CW S-Meter bargraph driven by 0..127 STFT peak level
    // (with subtle heartbeat on LEDR[0] when idle at level 0).
    logic [24:0] hb_cnt;
    always_ff @(posedge clk_50 or negedge rst_n) begin
        if (!rst_n)
            hb_cnt <= 25'd0;
        else
            hb_cnt <= hb_cnt + 25'd1;
    end

    always_comb begin
        ledr[0] = (stft_peak_level >= 7'd16)  ? 1'b1 : hb_cnt[24];
        ledr[1] = (stft_peak_level >= 7'd26);
        ledr[2] = (stft_peak_level >= 7'd38);
        ledr[3] = (stft_peak_level >= 7'd50);
        ledr[4] = (stft_peak_level >= 7'd62);
        ledr[5] = (stft_peak_level >= 7'd74);
        ledr[6] = (stft_peak_level >= 7'd86);
        ledr[7] = (stft_peak_level >= 7'd98);
        ledr[8] = (stft_peak_level >= 7'd110);
        ledr[9] = (stft_peak_level >= 7'd120);
    end

endmodule
