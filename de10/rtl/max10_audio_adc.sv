// Phase F5: MAX 10 On-Die ADC Audio Front-End (Arduino A0 -> 8 kHz PCM16).
//
//   clk_50 --altpll /5--> 10 MHz ADC clock (Modular ADC requires a PLL C0 clock)
//   CMD_DIV timer --> 1 command per raw sample on ADC1 channel ADC_CHANNEL
//   12-bit unsigned code - 2048
//     -> 4th-order CIC, R = 5 (200 kHz -> 40 kHz, gain 625, 24-bit wrap)
//     -> 64-tap Kaiser FIR, decimate 5 (40 kHz -> 8 kHz, ~70 dB stopband)
//     -> leaky-integrator DC removal (~1.2 Hz corner)
//     -> x(16/625) normalization (+12-bit full scale == +16-bit full scale)
//     -> << gain_sel (0..7) with saturation -> signed 16-bit 8 kHz PCM
//
// With clk = 25 MHz, CMD_DIV = 125 gives exactly 200,000 raw samples/s and
// therefore exactly 8,000 PCM samples/s. The output is a valid/ready stream
// behind a 512-sample (64 ms, one M9K) FIFO that absorbs the STFT/TCN
// frame-processing bursts; the ADC cannot be stalled, so a sample arriving
// while the FIFO is full is dropped and flagged in overrun_sticky.
//
// Under `SIMULATION the PLL + Modular ADC IP are replaced by a fixed-latency
// behavioral converter that samples sim_adc_code at every accepted command
// (sim_adc_strobe) so testbenches can synthesize arbitrary analog waveforms.
module max10_audio_adc #(
    parameter int         CMD_DIV     = 125,
    parameter logic [4:0] ADC_CHANNEL = 5'd1
) (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               clk_50,
    input  logic               clear_flags,
    input  logic [2:0]         gain_sel,

    output logic signed [15:0] pcm_out,
    output logic               pcm_valid,
    input  logic               pcm_ready,

    output logic               pll_locked,
    output logic               adc_alive,
    output logic               overrun_sticky,
    output logic               clip_sticky,
    output logic [5:0]         level_bar

`ifdef SIMULATION
    ,
    input  logic [11:0]        sim_adc_code,
    output logic               sim_adc_strobe
`endif
);
    // CMD_DIV must be >= 20: the FIR MAC (~67 cycles) has to finish before
    // the next CIC output (5 * CMD_DIV cycles later) overwrites the oldest
    // delay-line slot it still reads.
    localparam int               TW   = $clog2(CMD_DIV);
    localparam logic [TW-1:0]    TMAX = TW'(CMD_DIV - 1);

    // ------------------------------------------------------------------
    // 1. Raw sample command timer + ADC (IP or behavioral model)
    // ------------------------------------------------------------------
    logic [TW-1:0]              cmd_timer;
    logic                       cmd_pend;
    logic                       cmd_ready;
    logic                       raw_valid;
    logic [11:0]                raw_code;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cmd_timer <= '0;
            cmd_pend  <= 1'b0;
        end else begin
            if (cmd_timer == TMAX) begin
                cmd_timer <= '0;
                cmd_pend  <= 1'b1;
            end else begin
                cmd_timer <= cmd_timer + 1'b1;
                if (cmd_pend && cmd_ready) begin
                    cmd_pend <= 1'b0;
                end
            end
        end
    end

`ifdef SIMULATION
    localparam int SIM_LAT = 8;
    logic [11:0] sim_code_q [0:SIM_LAT-1];
    logic [SIM_LAT-1:0] sim_v_q;

    assign cmd_ready      = 1'b1;
    assign sim_adc_strobe = cmd_pend;
    assign pll_locked     = 1'b1;
    assign raw_valid      = sim_v_q[SIM_LAT-1];
    assign raw_code       = sim_code_q[SIM_LAT-1];
    wire   _unused_sim    = &{1'b0, clk_50, ADC_CHANNEL};

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sim_v_q <= '0;
            for (int i = 0; i < SIM_LAT; i++) sim_code_q[i] <= 12'd0;
        end else begin
            sim_v_q       <= {sim_v_q[SIM_LAT-2:0], cmd_pend};
            sim_code_q[0] <= sim_adc_code;
            for (int i = 1; i < SIM_LAT; i++) sim_code_q[i] <= sim_code_q[i-1];
        end
    end
`else
    logic [4:0] pll_clk;
    logic       pll_locked_raw;
    logic       resp_valid;
    logic [4:0] resp_channel;
    logic [11:0] resp_data;
    logic       resp_sop_unused;
    logic       resp_eop_unused;

    altpll #(
        .bandwidth_type          ("AUTO"),
        .clk0_divide_by          (5),
        .clk0_duty_cycle         (50),
        .clk0_multiply_by        (1),
        .clk0_phase_shift        ("0"),
        .compensate_clock        ("CLK0"),
        .inclk0_input_frequency  (20000),
        .intended_device_family  ("MAX 10"),
        .lpm_hint                ("CBX_MODULE_PREFIX=adc_pll"),
        .lpm_type                ("altpll"),
        .operation_mode          ("NORMAL"),
        .pll_type                ("AUTO"),
        .port_areset             ("PORT_UNUSED"),
        .port_inclk0             ("PORT_USED"),
        .port_locked             ("PORT_USED"),
        .port_clk0               ("PORT_USED"),
        .port_clk1               ("PORT_UNUSED"),
        .port_clk2               ("PORT_UNUSED"),
        .port_clk3               ("PORT_UNUSED"),
        .port_clk4               ("PORT_UNUSED"),
        .width_clock             (5)
    ) u_adc_pll (
        .inclk  ({1'b0, clk_50}),
        .clk    (pll_clk),
        .locked (pll_locked_raw)
    );

    adc_a0 u_adc (
        .adc_pll_clock_clk      (pll_clk[0]),
        .adc_pll_locked_export  (pll_locked_raw),
        .clock_clk              (clk),
        .reset_sink_reset_n     (rst_n),
        .command_valid          (cmd_pend),
        .command_channel        (ADC_CHANNEL),
        .command_startofpacket  (1'b1),
        .command_endofpacket    (1'b1),
        .command_ready          (cmd_ready),
        .response_valid         (resp_valid),
        .response_channel       (resp_channel),
        .response_data          (resp_data),
        .response_startofpacket (resp_sop_unused),
        .response_endofpacket   (resp_eop_unused)
    );

    logic [1:0] lock_sync;
    always_ff @(posedge clk) begin
        lock_sync <= {lock_sync[0], pll_locked_raw};
    end
    assign pll_locked = lock_sync[1];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            raw_valid <= 1'b0;
            raw_code  <= 12'd0;
        end else begin
            raw_valid <= resp_valid && (resp_channel == ADC_CHANNEL);
            raw_code  <= resp_data;
        end
    end
    wire _unused_ip = &{1'b0, resp_sop_unused, resp_eop_unused, pll_clk[4:1]};
`endif

    // ADC heartbeat: toggles every 2^14 raw samples (~12 Hz at 200 kHz)
    logic [13:0] alive_cnt;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            alive_cnt <= '0;
            adc_alive <= 1'b0;
        end else if (raw_valid) begin
            alive_cnt <= alive_cnt + 1'b1;
            if (&alive_cnt) adc_alive <= ~adc_alive;
        end
    end

    // ------------------------------------------------------------------
    // 2. 4th-order CIC decimator, R = 5 (200 kHz -> 40 kHz)
    // ------------------------------------------------------------------
    wire signed [23:0] x_in = 24'($signed({1'b0, raw_code}) - 13'sd2048);

    logic signed [23:0] integ [0:3];
    logic signed [23:0] comb_d [0:3];
    logic [2:0]         cic_phase;
    logic signed [23:0] cic_out;
    logic               cic_valid;

    logic signed [23:0] comb_c [0:4];
    always_comb begin
        comb_c[0] = integ[3];
        for (int i = 0; i < 4; i++) comb_c[i+1] = comb_c[i] - comb_d[i];
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int i = 0; i < 4; i++) begin
                integ[i]  <= 24'sd0;
                comb_d[i] <= 24'sd0;
            end
            cic_phase <= 3'd0;
            cic_out   <= 24'sd0;
            cic_valid <= 1'b0;
        end else begin
            cic_valid <= 1'b0;
            if (raw_valid) begin
                integ[0] <= integ[0] + x_in;
                for (int i = 1; i < 4; i++) integ[i] <= integ[i] + integ[i-1];
                if (cic_phase == 3'd4) begin
                    cic_phase <= 3'd0;
                    for (int i = 0; i < 4; i++) comb_d[i] <= comb_c[i];
                    cic_out   <= comb_c[4];
                    cic_valid <= 1'b1;
                end else begin
                    cic_phase <= cic_phase + 3'd1;
                end
            end
        end
    end

    // ------------------------------------------------------------------
    // 3. 64-tap FIR, decimate by 5 (40 kHz -> 8 kHz), M9K delay line
    // ------------------------------------------------------------------
    logic signed [23:0] fbuf [0:63];
    logic [5:0]         fbuf_wp;
    logic [2:0]         fir_phase;
    logic               mac_run;
    logic [5:0]         mac_k;
    logic [5:0]         mac_base;
    logic [5:0]         rd_addr;
    logic signed [23:0] rd_data;
    logic               v1, v2;
    logic               l1, l2;
    logic signed [17:0] coef;
    logic signed [41:0] prod;
    logic signed [47:0] acc;
    logic signed [30:0] fir_y;
    logic               fir_valid;

    adc_fir_rom u_fir_rom (
        .clk  (clk),
        .addr (mac_k),
        .coef (coef)
    );

    assign rd_addr = mac_base - 6'd1 - mac_k;

    always_ff @(posedge clk) begin
        if (cic_valid) begin
            fbuf[fbuf_wp] <= cic_out;
        end
        rd_data <= fbuf[rd_addr];
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            fbuf_wp   <= 6'd0;
            fir_phase <= 3'd0;
            mac_run   <= 1'b0;
            mac_k     <= 6'd0;
            mac_base  <= 6'd0;
            v1 <= 1'b0; v2 <= 1'b0;
            l1 <= 1'b0; l2 <= 1'b0;
            prod      <= 42'sd0;
            acc       <= 48'sd0;
            fir_y     <= 31'sd0;
            fir_valid <= 1'b0;
        end else begin
            fir_valid <= 1'b0;

            if (cic_valid) begin
                fbuf_wp <= fbuf_wp + 6'd1;
                if (fir_phase == 3'd4) begin
                    fir_phase <= 3'd0;
                    mac_run   <= 1'b1;
                    mac_k     <= 6'd0;
                    mac_base  <= fbuf_wp + 6'd1;
                end else begin
                    fir_phase <= fir_phase + 3'd1;
                end
            end else if (mac_run) begin
                mac_k <= mac_k + 6'd1;
                if (mac_k == 6'd63) mac_run <= 1'b0;
            end

            // v1: rd_data / coef registered; v2: prod registered; then
            // accumulate (prod and v2 are written on the same edge)
            v1   <= mac_run && !cic_valid;
            l1   <= mac_run && !cic_valid && (mac_k == 6'd63);
            v2   <= v1;
            l2   <= l1;
            prod <= rd_data * coef;
            if (v2) begin
                if (l2) begin
                    fir_y     <= 31'((acc + 48'(prod)) >>> 17);
                    fir_valid <= 1'b1;
                    acc       <= 48'sd0;
                end else begin
                    acc <= acc + 48'(prod);
                end
            end
        end
    end

    // ------------------------------------------------------------------
    // 4. DC removal, normalization, gain, saturation
    // ------------------------------------------------------------------
    logic signed [15:0] fifo_mem [0:511];
    logic [8:0]         fifo_wp;
    logic [8:0]         fifo_rp;
    logic [9:0]         fifo_cnt;
    logic               fifo_full;

    logic signed [40:0] dc_acc;
    logic signed [31:0] hp;
    logic               hp_valid;
    logic signed [47:0] norm;
    logic               norm_valid;
    logic signed [47:0] shifted;
    logic signed [15:0] pcm_next;
    logic               clip_now;
    logic [15:0]        abs_norm;

    wire signed [30:0] dc_est = 31'(dc_acc >>> 10);

    always_comb begin
        shifted = norm >>> (5'd16 - {2'b00, gain_sel});
        if (shifted > 48'sd32767) begin
            pcm_next = 16'sd32767;
            clip_now = 1'b1;
        end else if (shifted < -48'sd32768) begin
            pcm_next = -16'sd32768;
            clip_now = 1'b1;
        end else begin
            pcm_next = 16'(shifted);
            clip_now = 1'b0;
        end
    end

    // Peak meter on the gain-independent (12-bit FS == 16-bit FS) level
    wire signed [47:0] lvl  = norm >>> 16;
    wire        [47:0] lvl_abs = lvl[47] ? 48'(-lvl) : 48'(lvl);
    assign abs_norm = (lvl_abs > 48'd65535) ? 16'hFFFF : lvl_abs[15:0];

    logic [15:0] peak_cur;
    logic [9:0]  peak_cnt;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dc_acc         <= 41'sd0;
            hp             <= 32'sd0;
            hp_valid       <= 1'b0;
            norm           <= 48'sd0;
            norm_valid     <= 1'b0;
            overrun_sticky <= 1'b0;
            clip_sticky    <= 1'b0;
            peak_cur       <= 16'd0;
            peak_cnt       <= 10'd0;
            level_bar      <= 6'd0;
        end else begin
            hp_valid   <= 1'b0;
            norm_valid <= 1'b0;

            if (fir_valid) begin
                hp       <= 32'(fir_y) - 32'(dc_est);
                dc_acc   <= dc_acc + 41'(fir_y) - 41'(dc_est);
                hp_valid <= 1'b1;
            end

            // x(16/625) ~= x * 1678 / 2^16
            if (hp_valid) begin
                norm       <= 48'(hp) * 48'sd1678;
                norm_valid <= 1'b1;
            end

            if (norm_valid) begin
                if (fifo_full) overrun_sticky <= 1'b1;
                if (clip_now) clip_sticky <= 1'b1;

                // 1024-sample (128 ms) peak-hold level meter
                peak_cnt <= peak_cnt + 10'd1;
                if (&peak_cnt) begin
                    level_bar <= {
                        peak_cur >= 16'd16384,
                        peak_cur >= 16'd8192,
                        peak_cur >= 16'd4096,
                        peak_cur >= 16'd2048,
                        peak_cur >= 16'd1024,
                        peak_cur >= 16'd512
                    };
                    peak_cur <= abs_norm;
                end else if (abs_norm > peak_cur) begin
                    peak_cur <= abs_norm;
                end
            end

            if (clear_flags) begin
                overrun_sticky <= 1'b0;
                clip_sticky    <= 1'b0;
            end
        end
    end

    // ------------------------------------------------------------------
    // 5. 512 x 16-bit output FIFO (M9K) with registered show-ahead output
    // ------------------------------------------------------------------
    assign fifo_full = (fifo_cnt == 10'd512);

    wire fifo_push = norm_valid && !fifo_full;
    wire fifo_pop  = (fifo_cnt != 10'd0) && (!pcm_valid || pcm_ready);

    always_ff @(posedge clk) begin
        if (fifo_push) begin
            fifo_mem[fifo_wp] <= pcm_next;
        end
        if (fifo_pop) begin
            pcm_out <= fifo_mem[fifo_rp];
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            fifo_wp   <= 9'd0;
            fifo_rp   <= 9'd0;
            fifo_cnt  <= 10'd0;
            pcm_valid <= 1'b0;
        end else begin
            if (fifo_push) fifo_wp <= fifo_wp + 9'd1;
            if (fifo_pop)  fifo_rp <= fifo_rp + 9'd1;
            case ({fifo_push, fifo_pop})
                2'b10:   fifo_cnt <= fifo_cnt + 10'd1;
                2'b01:   fifo_cnt <= fifo_cnt - 10'd1;
                default: fifo_cnt <= fifo_cnt;
            endcase
            if (fifo_pop) begin
                pcm_valid <= 1'b1;
            end else if (pcm_ready) begin
                pcm_valid <= 1'b0;
            end
        end
    end

endmodule
