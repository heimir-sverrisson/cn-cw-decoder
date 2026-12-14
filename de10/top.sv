// DE10-Lite Top-Level Shell (Phase F2: JTAG-UART, 7-Seg Marquee, LED S-Meter).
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
    logic [7:0] tx_data;
    logic       tx_valid;
    logic       tx_ready;

    jtag_uart_link u_link (
        .clk          (clk_50),
        .rst_n        (rst_n),
        .rx_data      (rx_data),
        .rx_valid     (rx_valid),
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

    logic        soft_rst;
    logic [7:0]  marquee_char;
    logic        marquee_valid;
    /* verilator lint_off UNUSEDSIGNAL */
    logic [63:0] stft_vec_lo;
    logic [63:0] stft_vec_hi;
    logic        stft_valid;
    logic [15:0] pcm_sample;
    logic        pcm_valid;
    wire         unused_inputs = &{1'b0, key_n[1], sw};
    /* verilator lint_on UNUSEDSIGNAL */
    logic [6:0]  stft_peak_level;

    cmd_parser u_parser (
        .clk             (clk_50),
        .rst_n           (rst_n),
        .rx_data         (rx_data),
        .rx_valid        (rx_valid),
        .tx_data         (tx_data),
        .tx_valid        (tx_valid),
        .tx_ready        (tx_ready),
        .dec_char_in     (8'd0),
        .dec_char_valid  (1'b0),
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
