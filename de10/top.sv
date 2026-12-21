// DE10-Lite Top-Level CW Decoder (C=128, 8-Block 34-Layer INT8 TCN + 64 MB
// External SDRAM + MAX 10 ADC Arduino A0 Audio Input + On-Chip 8 kHz Causal
// STFT/Log-EMA AGC + Greedy CTC + 7-Seg Marquee + VGA Console).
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
    parameter int ADC_CMD_DIV       = 125,
    parameter int SDRAM_INIT_CYCLES = 20000,
    parameter bit SIM_SKIP_UFM      = 1'b1,
    parameter     SIM_UFM_HEX       = "rom/weights_ufm_32b.hex",
    parameter int SIM_UFM_WORDS     = 80244
) (
    input  logic        clk_50,
    input  logic [1:0]  key_n,
    input  logic [9:0]  sw,
    output logic [9:0]  ledr,
    output logic [7:0]  hex0,
    output logic [7:0]  hex1,
    output logic [7:0]  hex2,
    output logic [7:0]  hex3,
    output logic [7:0]  hex4,
    output logic [7:0]  hex5,
    output logic        vga_hs,
    output logic        vga_vs,
    output logic [3:0]  vga_r,
    output logic [3:0]  vga_g,
    output logic [3:0]  vga_b,

    // Onboard 64 MB SDRAM (IS42S16320D, 32M x 16-bit)
    output logic        dram_clk,
    output logic        dram_cke,
    output logic        dram_cs_n,
    output logic        dram_ras_n,
    output logic        dram_cas_n,
    output logic        dram_we_n,
    output logic [1:0]  dram_ba,
    output logic [12:0] dram_addr,
    output logic        dram_udqm,
    output logic        dram_ldqm

`ifndef SIMULATION
    ,
    inout  wire  [15:0] dram_dq
`else
    ,
    input  logic [7:0]  sim_rx_data,
    input  logic        sim_rx_valid,
    output logic [7:0]  sim_tx_data,
    output logic        sim_tx_valid,
    input  logic [11:0] sim_adc_code,
    output logic        sim_adc_strobe,
    input  logic        sim_clk_sdram,
    input  logic [15:0] sim_dram_dq_in,
    output logic [15:0] sim_dram_dq_out,
    output logic        sim_dram_dq_oe
`endif
);
    // Use 25.0 MHz global system clock (40.0 ns period) on MAX 10 silicon.
    // Keep 1:1 clk_50 in RTL testbenches (paired with 4x sim_clk_sdram).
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

    // -----------------------------------------------------------------------
    // 100 MHz SDRAM Clocking & Reset Synchronization
    // -----------------------------------------------------------------------
    logic        clk_sdram;
    logic        rst_sdram_n;
    logic [1:0]  dram_dqm_int;
    logic [15:0] sdram_dq_in;
    logic [15:0] sdram_dq_out;
    logic        sdram_dq_oe;

    assign {dram_udqm, dram_ldqm} = dram_dqm_int;

`ifdef SIMULATION
    assign clk_sdram       = sim_clk_sdram;
    assign dram_clk        = ~sim_clk_sdram;
    assign sdram_dq_in     = sim_dram_dq_in;
    assign sim_dram_dq_out = sdram_dq_out;
    assign sim_dram_dq_oe  = sdram_dq_oe;

    logic [1:0] sd_rst_sync;
    always_ff @(posedge clk_sdram or negedge rst_n) begin
        if (!rst_n) begin
            sd_rst_sync <= 2'b00;
        end else begin
            sd_rst_sync <= {sd_rst_sync[0], 1'b1};
        end
    end
    assign rst_sdram_n = sd_rst_sync[1];
`else
    logic [4:0] sdram_pll_clk;
    logic       sdram_pll_locked;

    // Unified PLL_1 (500 MHz VCO from 50 MHz PIN_P11):
    //   C0 (clk[0]) =  10.0 MHz (  0 ps) -> dedicated hard route to ADC1
    //   C1 (clk[1]) = 100.0 MHz (  0 ps) -> internal clk_sdram (compensated)
    //   C2 (clk[2]) = 100.0 MHz (-3000 ps) -> external dram_clk (PIN_L14)
    altpll #(
        .bandwidth_type          ("AUTO"),
        .clk0_divide_by          (5),
        .clk0_duty_cycle         (50),
        .clk0_multiply_by        (1),
        .clk0_phase_shift        ("0"),
        .clk1_divide_by          (1),
        .clk1_duty_cycle         (50),
        .clk1_multiply_by        (2),
        .clk1_phase_shift        ("0"),
        .clk2_divide_by          (1),
        .clk2_duty_cycle         (50),
        .clk2_multiply_by        (2),
        .clk2_phase_shift        ("-3000"),
        .compensate_clock        ("CLK1"),
        .inclk0_input_frequency  (20000),
        .intended_device_family  ("MAX 10"),
        .lpm_hint                ("CBX_MODULE_PREFIX=sdram_pll"),
        .lpm_type                ("altpll"),
        .operation_mode          ("NORMAL"),
        .pll_type                ("AUTO"),
        .port_areset             ("PORT_UNUSED"),
        .port_inclk0             ("PORT_USED"),
        .port_locked             ("PORT_USED"),
        .port_clk0               ("PORT_USED"),
        .port_clk1               ("PORT_USED"),
        .port_clk2               ("PORT_USED"),
        .port_clk3               ("PORT_UNUSED"),
        .port_clk4               ("PORT_UNUSED"),
        .width_clock             (5)
    ) u_sdram_pll (
        .inclk  ({1'b0, clk_50}),
        .clk    (sdram_pll_clk),
        .locked (sdram_pll_locked)
    );

    wire adc_pll_clk_10 = sdram_pll_clk[0];
    assign clk_sdram    = sdram_pll_clk[1];
    assign dram_clk     = sdram_pll_clk[2];

    wire        sd_arst_n = rst_n && sdram_pll_locked;
    logic [1:0] sd_rst_sync;
    always_ff @(posedge clk_sdram or negedge sd_arst_n) begin
        if (!sd_arst_n) begin
            sd_rst_sync <= 2'b00;
        end else begin
            sd_rst_sync <= {sd_rst_sync[0], 1'b1};
        end
    end
    assign rst_sdram_n = sd_rst_sync[1];

    assign dram_dq     = sdram_dq_oe ? sdram_dq_out : 16'hzzzz;
    assign sdram_dq_in = dram_dq;
`endif

    // -----------------------------------------------------------------------
    // JTAG-UART Link
    // -----------------------------------------------------------------------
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

    // SDRAM Controller <-> TCN Core & UFM/JTAG Model Loader Buses
    logic               sdram_init_done;
    logic               ldr_valid;
    logic               ldr_ready;
    logic               ldr_we;
    logic [15:0]        ldr_addr;
    logic [63:0]        ldr_wdata;
    logic [63:0]        ldr_rdata_unused;
    logic               ldr_done;
    logic               w_cache_flush;

    logic               host_load_start;
    logic [31:0]        host_word_data;
    logic               host_word_valid;
    logic               host_word_ready;
    logic               loader_busy;
    logic               model_ready;
    logic [31:0]        model_hash;

    logic               tbl_bias_we;
    logic               tbl_mult_we;
    logic [12:0]        tbl_bm_waddr;
    logic [31:0]        tbl_bias_wdata;
    logic [15:0]        tbl_mult_wdata;
    logic               tbl_desc_we;
    logic [5:0]         tbl_desc_waddr;
    logic [127:0]       tbl_desc_wdata;

    logic               tcn_w_rd_req;
    logic [15:0]        tcn_w_rd_addr;
    logic [63:0]        tcn_w_rd_data;
    logic               tcn_w_rd_valid;
    logic               tcn_arena_valid;
    logic               tcn_arena_ready;
    logic               tcn_arena_we;
    logic [14:0]        tcn_arena_addr;
    logic [63:0]        tcn_arena_wdata;
    logic               tcn_arena_zmask;
    logic [63:0]        tcn_arena_rdata;
    logic               tcn_arena_done;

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
        tcn_logit_val,
        ldr_rdata_unused
    };
    /* verilator lint_on UNUSEDSIGNAL */

`ifdef SIMULATION
    localparam int HW_SDRAM_READ_LAT = 5;
`else
    // On MAX 10 silicon, altpll clk1 (-3.0 ns) + PIN_L14 pad delay (~3.3 ns)
    // latches READ on the +10.3 ns edge; CAS=3 + tAC (5.4 ns) + input buffer
    // lands D0 cleanly ahead of clk_sdram Edge 5 (50 ns) -> consumed on Edge 6.
    localparam int HW_SDRAM_READ_LAT = 6;
`endif

    sdram_ctrl_64b #(
        .INIT_WAIT_CYCLES (SDRAM_INIT_CYCLES),
        .REFRESH_INTERVAL (750),
        .CAS_LATENCY      (3),
        .READ_CAPTURE_LAT (HW_SDRAM_READ_LAT),
        .MAX_WEIGHT_WORDS (35712)
    ) u_sdram_ctrl (
        .clk_sys         (clk_sys),
        .rst_sys_n       (rst_n),
        .init_done       (sdram_init_done),
        .ldr_valid       (ldr_valid),
        .ldr_ready       (ldr_ready),
        .ldr_we          (ldr_we),
        .ldr_addr        (ldr_addr),
        .ldr_wdata       (ldr_wdata),
        .ldr_rdata       (ldr_rdata_unused),
        .ldr_done        (ldr_done),
        .w_cache_flush   (w_cache_flush),
        .w_rd_req        (tcn_w_rd_req),
        .w_rd_addr       (tcn_w_rd_addr),
        .w_rd_data       (tcn_w_rd_data),
        .w_rd_valid      (tcn_w_rd_valid),
        .arena_valid     (tcn_arena_valid),
        .arena_ready     (tcn_arena_ready),
        .arena_we        (tcn_arena_we),
        .arena_addr      (tcn_arena_addr),
        .arena_wdata     (tcn_arena_wdata),
        .arena_zero_mask (tcn_arena_zmask),
        .arena_rdata     (tcn_arena_rdata),
        .arena_done      (tcn_arena_done),
        .clk_sdram       (clk_sdram),
        .rst_sdram_n     (rst_sdram_n),
        .dram_cke        (dram_cke),
        .dram_cs_n       (dram_cs_n),
        .dram_ras_n      (dram_ras_n),
        .dram_cas_n      (dram_cas_n),
        .dram_we_n       (dram_we_n),
        .dram_ba         (dram_ba),
        .dram_addr       (dram_addr),
        .dram_dqm        (dram_dqm_int),
        .dram_dq_in      (sdram_dq_in),
        .dram_dq_out     (sdram_dq_out),
        .dram_dq_oe      (sdram_dq_oe)
    );

    ufm_weight_loader #(
        .SIM_SKIP_UFM  (SIM_SKIP_UFM),
        .SIM_UFM_HEX   (SIM_UFM_HEX),
        .SIM_UFM_WORDS (SIM_UFM_WORDS)
    ) u_weight_loader (
        .clk             (clk_sys),
        .rst_n           (rst_n),
        .sdram_init_done (sdram_init_done),
        .host_load_start (host_load_start),
        .host_word_data  (host_word_data),
        .host_word_valid (host_word_valid),
        .host_word_ready (host_word_ready),
        .ldr_valid       (ldr_valid),
        .ldr_ready       (ldr_ready),
        .ldr_we          (ldr_we),
        .ldr_addr        (ldr_addr),
        .ldr_wdata       (ldr_wdata),
        .ldr_done        (ldr_done),
        .w_cache_flush   (w_cache_flush),
        .tbl_bias_we     (tbl_bias_we),
        .tbl_mult_we     (tbl_mult_we),
        .tbl_bm_waddr    (tbl_bm_waddr),
        .tbl_bias_wdata  (tbl_bias_wdata),
        .tbl_mult_wdata  (tbl_mult_wdata),
        .tbl_desc_we     (tbl_desc_we),
        .tbl_desc_waddr  (tbl_desc_waddr),
        .tbl_desc_wdata  (tbl_desc_wdata),
        .busy            (loader_busy),
        .model_ready     (model_ready),
        .model_hash      (model_hash)
    );

    cmd_parser u_parser (
        .clk             (clk_sys),
        .rst_n           (rst_n),
        .rx_data         (rx_data),
        .rx_valid        (rx_valid),
        .rx_ready        (rx_ready),
        .tx_data         (tx_data),
        .tx_valid        (tx_valid),
        .tx_ready        (tx_ready),
        .sdram_init_done (sdram_init_done),
        .loader_busy     (loader_busy),
        .model_ready     (model_ready),
        .model_hash      (model_hash),
        .dsp_busy        (dsp_busy),
        .tcn_busy        (tcn_busy),
        .tcn_frame_done  (tcn_frame_done),
        .dec_char_in     (tcn_char_out),
        .dec_char_valid  (tcn_char_valid),
        .host_load_start (host_load_start),
        .host_word_data  (host_word_data),
        .host_word_valid (host_word_valid),
        .host_word_ready (host_word_ready),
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
        .ADC_CHANNEL (5'd1)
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
`else
        ,
        .adc_pll_clk    (adc_pll_clk_10),
        .adc_pll_locked (sdram_pll_locked)
`endif
    );

    cw_stft_agc u_stft_agc (
        .clk             (clk_sys),
        .rst_n           (rst_n),
        .soft_rst        (dsp_rst || !model_ready),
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
        .mem_ready        (sdram_init_done && model_ready),
        .stft_vec_lo      (tcn_stft_lo),
        .stft_vec_hi      (tcn_stft_hi),
        .stft_valid       (tcn_stft_valid),
        .tbl_bias_we      (tbl_bias_we),
        .tbl_mult_we      (tbl_mult_we),
        .tbl_bm_waddr     (tbl_bm_waddr),
        .tbl_bias_wdata   (tbl_bias_wdata),
        .tbl_mult_wdata   (tbl_mult_wdata),
        .tbl_desc_we      (tbl_desc_we),
        .tbl_desc_waddr   (tbl_desc_waddr),
        .tbl_desc_wdata   (tbl_desc_wdata),
        .w_rd_req         (tcn_w_rd_req),
        .w_rd_addr        (tcn_w_rd_addr),
        .w_rd_data        (tcn_w_rd_data),
        .w_rd_valid       (tcn_w_rd_valid),
        .arena_valid      (tcn_arena_valid),
        .arena_ready      (tcn_arena_ready),
        .arena_we         (tcn_arena_we),
        .arena_addr       (tcn_arena_addr),
        .arena_wdata      (tcn_arena_wdata),
        .arena_zero_mask  (tcn_arena_zmask),
        .arena_rdata      (tcn_arena_rdata),
        .arena_done       (tcn_arena_done),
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
            ledr = {parser_flags, tx_ready, hb_cnt[23], link_state};
        end else if (sw[8]) begin
            ledr = {
                adc_pll_locked,
                adc_alive,
                adc_overrun,
                adc_clip,
                adc_level
            };
        end else if (sw[9]) begin
            ledr = {
                rx_ready,
                dsp_busy,
                tcn_busy,
                pcm_valid,
                pcm_ready,
                sdram_init_done,
                model_ready,
                hb_cnt[23:21]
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
