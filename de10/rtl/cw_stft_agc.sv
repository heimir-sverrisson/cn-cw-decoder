// Complete Phase F4 On-Chip Causal 8 kHz CW STFT + Log-EMA AGC Front-End.
// Accepts signed 16-bit 8,000 Hz PCM samples and emits normalized 16-bin
// INT8 [0..127] STFT vectors every 64 samples (125.0 fps) directly into
// cw_tcn_core.
module cw_stft_agc (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               soft_rst,

    // Signed 16-bit 8 kHz mono PCM input stream (with backpressure)
    input  logic signed [15:0] pcm_in,
    input  logic               pcm_valid,
    output logic               pcm_ready,
    input  logic               tcn_busy,

    // Normalized 16-bin INT8 [0..127] feature vector & S-meter peak
    output logic               busy,
    output logic [63:0]        stft_vec_lo,
    output logic [63:0]        stft_vec_hi,
    output logic [6:0]         stft_peak_level,
    output logic               stft_valid
);
    logic        rfft_busy;
    logic        agc_busy;
    logic [51:0] pwr_val;
    logic [3:0]  pwr_bin_idx;
    logic        pwr_last_bin;
    logic        pwr_valid;

    assign busy = rfft_busy || agc_busy;

    rfft256_hann u_rfft (
        .clk             (clk),
        .rst_n           (rst_n),
        .soft_rst        (soft_rst),
        .pcm_in          (pcm_in),
        .pcm_valid       (pcm_valid),
        .pcm_ready       (pcm_ready),
        .downstream_busy (agc_busy || tcn_busy),
        .busy            (rfft_busy),
        .pwr_val         (pwr_val),
        .pwr_bin_idx     (pwr_bin_idx),
        .pwr_last_bin    (pwr_last_bin),
        .pwr_valid       (pwr_valid)
    );

    log_ema_agc u_agc (
        .clk             (clk),
        .rst_n           (rst_n),
        .soft_rst        (soft_rst),
        .pwr_val         (pwr_val),
        .pwr_bin_idx     (pwr_bin_idx),
        .pwr_last_bin    (pwr_last_bin),
        .pwr_valid       (pwr_valid),
        .busy            (agc_busy),
        .stft_vec_lo     (stft_vec_lo),
        .stft_vec_hi     (stft_vec_hi),
        .stft_peak_level (stft_peak_level),
        .stft_valid      (stft_valid)
    );

endmodule
