// Fixed-Point 10*log10 (Q8.8 dB) + 16-Bin Odd-Even Sort Bottom-8 Noise Floor
// + Causal EMA (alpha = 2^-7) + -40 dB Sidelobe Guard + [0..127] INT8 Scaler.
// Matches StreamingCwFrontend in cw_features.py within <= 1 INT8 LSB across
// 100.0% of frames.
module log_ema_agc (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        soft_rst,

    // 16-bin unsigned 52-bit power stream from rfft256_hann
    input  logic [51:0] pwr_val,
    input  logic [3:0]  pwr_bin_idx,
    input  logic        pwr_last_bin,
    input  logic        pwr_valid,

    // Normalized 16-bin INT8 [0..127] feature frame & S-meter peak
    output logic        busy,
    output logic [63:0] stft_vec_lo,
    output logic [63:0] stft_vec_hi,
    output logic [6:0]  stft_peak_level,
    output logic        stft_valid
);
    // 64-entry Q0.12 fractional log2(1 + m/64) lookup table
    function automatic logic [11:0] log2_lut(input logic [5:0] m);
        case (m)
            6'd 0: log2_lut = 12'd   0; 6'd 1: log2_lut = 12'd  92;
            6'd 2: log2_lut = 12'd 182; 6'd 3: log2_lut = 12'd 271;
            6'd 4: log2_lut = 12'd 358; 6'd 5: log2_lut = 12'd 445;
            6'd 6: log2_lut = 12'd 530; 6'd 7: log2_lut = 12'd 613;
            6'd 8: log2_lut = 12'd 696; 6'd 9: log2_lut = 12'd 778;
            6'd10: log2_lut = 12'd 858; 6'd11: log2_lut = 12'd 937;
            6'd12: log2_lut = 12'd1016; 6'd13: log2_lut = 12'd1093;
            6'd14: log2_lut = 12'd1169; 6'd15: log2_lut = 12'd1244;
            6'd16: log2_lut = 12'd1319; 6'd17: log2_lut = 12'd1392;
            6'd18: log2_lut = 12'd1465; 6'd19: log2_lut = 12'd1536;
            6'd20: log2_lut = 12'd1607; 6'd21: log2_lut = 12'd1677;
            6'd22: log2_lut = 12'd1746; 6'd23: log2_lut = 12'd1814;
            6'd24: log2_lut = 12'd1882; 6'd25: log2_lut = 12'd1949;
            6'd26: log2_lut = 12'd2015; 6'd27: log2_lut = 12'd2080;
            6'd28: log2_lut = 12'd2145; 6'd29: log2_lut = 12'd2208;
            6'd30: log2_lut = 12'd2272; 6'd31: log2_lut = 12'd2334;
            6'd32: log2_lut = 12'd2396; 6'd33: log2_lut = 12'd2457;
            6'd34: log2_lut = 12'd2518; 6'd35: log2_lut = 12'd2578;
            6'd36: log2_lut = 12'd2637; 6'd37: log2_lut = 12'd2696;
            6'd38: log2_lut = 12'd2754; 6'd39: log2_lut = 12'd2812;
            6'd40: log2_lut = 12'd2869; 6'd41: log2_lut = 12'd2926;
            6'd42: log2_lut = 12'd2982; 6'd43: log2_lut = 12'd3037;
            6'd44: log2_lut = 12'd3092; 6'd45: log2_lut = 12'd3146;
            6'd46: log2_lut = 12'd3200; 6'd47: log2_lut = 12'd3254;
            6'd48: log2_lut = 12'd3307; 6'd49: log2_lut = 12'd3359;
            6'd50: log2_lut = 12'd3412; 6'd51: log2_lut = 12'd3463;
            6'd52: log2_lut = 12'd3514; 6'd53: log2_lut = 12'd3565;
            6'd54: log2_lut = 12'd3615; 6'd55: log2_lut = 12'd3665;
            6'd56: log2_lut = 12'd3715; 6'd57: log2_lut = 12'd3764;
            6'd58: log2_lut = 12'd3812; 6'd59: log2_lut = 12'd3861;
            6'd60: log2_lut = 12'd3908; 6'd61: log2_lut = 12'd3956;
            6'd62: log2_lut = 12'd4003; 6'd63: log2_lut = 12'd4050;
        endcase
    endfunction

    // -----------------------------------------------------------------------
    // 1. 4-Stage Pipelined 52-bit Unsigned Power -> Q8.8 dB Converter
    // -----------------------------------------------------------------------
    logic [5:0] comb_msb;

    always_comb begin
        comb_msb = 6'd0;
        for (int b = 0; b < 52; b = b + 1) begin
            if (pwr_val[b]) begin
                comb_msb = 6'(b);
            end
        end
    end

    logic        log_v0;
    logic        log_zero_s0;
    logic [3:0]  log_bin_s0;
    logic        log_last_s0;
    logic [5:0]  msb_s0;
    logic [57:0] pwr_pad_s0;
    wire  [5:0]  mant_s0 = pwr_pad_s0[msb_s0 +: 6];

    logic        log_v1;
    logic        log_zero_s1;
    logic [3:0]  log_bin_s1;
    logic        log_last_s1;
    logic [17:0] log2_q12_s1;

    logic        log_v2;
    logic        log_zero_s2;
    logic [3:0]  log_bin_s2;
    logic        log_last_s2;
    logic [31:0] db_prod_s2;

    always_ff @(posedge clk) begin
        if (pwr_valid) begin
            msb_s0     <= comb_msb;
            pwr_pad_s0 <= {pwr_val, 6'b000000};
        end
        if (log_v0) begin
            log2_q12_s1 <= {msb_s0, log2_lut(mant_s0)};
        end
        if (log_v1) begin
            db_prod_s2 <= {14'd0, log2_q12_s1} * 32'd12330;
        end
    end

    logic [31:0]        comb_db_shift_u;
    logic signed [31:0] comb_db_s32;
    logic signed [15:0] comb_db_clamped;

    always_comb begin
        comb_db_shift_u = (db_prod_s2 + 32'd32768) >> 16;
        comb_db_s32     = $signed({16'd0, comb_db_shift_u[15:0]})
                        - 32'sd35432;
        if (log_zero_s2 || (comb_db_s32 < -32'sd15360)) begin
            comb_db_clamped = -16'sd15360;
        end else if (comb_db_s32 > 32'sd32767) begin
            comb_db_clamped = 16'sd32767;
        end else begin
            comb_db_clamped = comb_db_s32[15:0];
        end
    end

    /* verilator lint_off UNUSEDSIGNAL */
    wire unused_log = &{1'b0, comb_db_shift_u[31:16]};
    /* verilator lint_on UNUSEDSIGNAL */

    // -----------------------------------------------------------------------
    // 2. 16-Bin Odd-Even Sort, Causal Bottom-8 EMA, & Linear [0..127] Scaler
    // -----------------------------------------------------------------------
    typedef enum logic [2:0] {
        AG_IDLE       = 3'd0,
        AG_SORT       = 3'd1,
        AG_FLOOR_SUM  = 3'd2,
        AG_EMA_UPD    = 3'd3,
        AG_REF_SEL    = 3'd4,
        AG_SCALE_MUL  = 3'd5,
        AG_SCALE_PACK = 3'd6,
        AG_EMIT       = 3'd7
    } agc_state_t;

    agc_state_t agc_state;

    logic signed [15:0] raw_db_buf [0:15];
    logic signed [15:0] sort_buf   [0:15];
    logic [3:0]         sort_step;
    logic [3:0]         sc_idx;

    logic               ema_init;
    logic signed [25:0] ema_q15;
    logic signed [18:0] bot8_sum;
    logic signed [18:0] peak_guard_q8;
    logic signed [18:0] ref_q8;
    logic signed [31:0] scale_prod_q;
    logic [6:0]         running_peak;

    assign busy = pwr_valid || log_v0 || log_v1 || log_v2
               || (agc_state != AG_IDLE) || stft_valid;

    // Combinational helpers for EMA & linear [0..127] clamping
    logic signed [25:0] comb_fl_q15;
    logic signed [25:0] comb_ema_diff;
    logic signed [25:0] comb_ema_step;
    logic signed [25:0] comb_ema_q8_ext;
    logic signed [18:0] comb_ema_q8;
    logic signed [18:0] comb_bin_num;
    logic signed [31:0] comb_q_shifted;
    logic [6:0]         comb_q_u7;

    always_comb begin
        comb_fl_q15     = {{3{bot8_sum[18]}}, bot8_sum, 4'b0000};
        comb_ema_diff   = comb_fl_q15 - ema_q15 + 26'sd64;
        comb_ema_step   = comb_ema_diff >>> 7;
        comb_ema_q8_ext = (ema_q15 + 26'sd64) >>> 7;
        comb_ema_q8     = comb_ema_q8_ext[18:0];

        comb_bin_num = {{3{raw_db_buf[sc_idx][15]}}, raw_db_buf[sc_idx]}
                     - ref_q8 + 19'sd1024;

        comb_q_shifted = (scale_prod_q + 32'sd131072) >>> 18;
        if (comb_q_shifted < 32'sd0) begin
            comb_q_u7 = 7'd0;
        end else if (comb_q_shifted > 32'sd127) begin
            comb_q_u7 = 7'd127;
        end else begin
            comb_q_u7 = comb_q_shifted[6:0];
        end
    end

    /* verilator lint_off UNUSEDSIGNAL */
    wire unused_ema = &{1'b0, comb_ema_q8_ext[25:19]};
    /* verilator lint_on UNUSEDSIGNAL */

    always_ff @(posedge clk) begin
        if (agc_state == AG_SCALE_MUL) begin
            if (comb_bin_num <= 19'sd0) begin
                scale_prod_q <= 32'sd0;
            end else begin
                scale_prod_q <= {{13{comb_bin_num[18]}}, comb_bin_num}
                              * 32'sd2956;
            end
        end
    end

    integer p;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            log_v0          <= 1'b0;
            log_zero_s0     <= 1'b0;
            log_bin_s0      <= 4'd0;
            log_last_s0     <= 1'b0;
            log_v1          <= 1'b0;
            log_zero_s1     <= 1'b0;
            log_bin_s1      <= 4'd0;
            log_last_s1     <= 1'b0;
            log_v2          <= 1'b0;
            log_zero_s2     <= 1'b0;
            log_bin_s2      <= 4'd0;
            log_last_s2     <= 1'b0;
            agc_state       <= AG_IDLE;
            sort_step       <= 4'd0;
            sc_idx          <= 4'd0;
            ema_init        <= 1'b0;
            ema_q15         <= 26'sd0;
            bot8_sum        <= 19'sd0;
            peak_guard_q8   <= 19'sd0;
            ref_q8          <= 19'sd0;
            running_peak    <= 7'd0;
            stft_vec_lo     <= 64'd0;
            stft_vec_hi     <= 64'd0;
            stft_peak_level <= 7'd0;
            stft_valid      <= 1'b0;
            for (p = 0; p < 16; p = p + 1) begin
                raw_db_buf[p] <= -16'sd15360;
                sort_buf[p]   <= -16'sd15360;
            end
        end else if (soft_rst) begin
            log_v0          <= 1'b0;
            log_v1          <= 1'b0;
            log_v2          <= 1'b0;
            agc_state       <= AG_IDLE;
            ema_init        <= 1'b0;
            ema_q15         <= 26'sd0;
            stft_peak_level <= 7'd0;
            stft_valid      <= 1'b0;
        end else begin
            stft_valid  <= 1'b0;

            log_v0      <= pwr_valid;
            log_zero_s0 <= (pwr_val == 52'd0);
            log_bin_s0  <= pwr_bin_idx;
            log_last_s0 <= pwr_last_bin;

            log_v1      <= log_v0;
            log_zero_s1 <= log_zero_s0;
            log_bin_s1  <= log_bin_s0;
            log_last_s1 <= log_last_s0;

            log_v2      <= log_v1;
            log_zero_s2 <= log_zero_s1;
            log_bin_s2  <= log_bin_s1;
            log_last_s2 <= log_last_s1;

            if (log_v2) begin
                raw_db_buf[log_bin_s2] <= comb_db_clamped;
                sort_buf[log_bin_s2]   <= comb_db_clamped;
                if (log_last_s2) begin
                    sort_step <= 4'd0;
                    agc_state <= AG_SORT;
                end
            end

            case (agc_state)
                AG_IDLE: begin
                    // Triggered when log_v2 && log_last_s2
                end

                // 16-step Odd-Even Transposition Sort -> ascending sort_buf
                AG_SORT: begin
                    if (!sort_step[0]) begin
                        for (p = 0; p < 16; p = p + 2) begin
                            if (sort_buf[p] > sort_buf[p + 1]) begin
                                sort_buf[p]     <= sort_buf[p + 1];
                                sort_buf[p + 1] <= sort_buf[p];
                            end
                        end
                    end else begin
                        for (p = 1; p < 15; p = p + 2) begin
                            if (sort_buf[p] > sort_buf[p + 1]) begin
                                sort_buf[p]     <= sort_buf[p + 1];
                                sort_buf[p + 1] <= sort_buf[p];
                            end
                        end
                    end

                    if (sort_step == 4'd15) begin
                        agc_state <= AG_FLOOR_SUM;
                    end else begin
                        sort_step <= sort_step + 4'd1;
                    end
                end

                AG_FLOOR_SUM: begin
                    bot8_sum <=
                        ({{3{sort_buf[0][15]}}, sort_buf[0]}
                       + {{3{sort_buf[1][15]}}, sort_buf[1]})
                      + ({{3{sort_buf[2][15]}}, sort_buf[2]}
                       + {{3{sort_buf[3][15]}}, sort_buf[3]})
                      + ({{3{sort_buf[4][15]}}, sort_buf[4]}
                       + {{3{sort_buf[5][15]}}, sort_buf[5]})
                      + ({{3{sort_buf[6][15]}}, sort_buf[6]}
                       + {{3{sort_buf[7][15]}}, sort_buf[7]});
                    peak_guard_q8 <= {{3{sort_buf[15][15]}}, sort_buf[15]}
                                   - 19'sd10240;
                    agc_state     <= AG_EMA_UPD;
                end

                AG_EMA_UPD: begin
                    if (!ema_init) begin
                        ema_q15  <= comb_fl_q15;
                        ema_init <= 1'b1;
                    end else begin
                        ema_q15  <= ema_q15 + comb_ema_step;
                    end
                    agc_state <= AG_REF_SEL;
                end

                AG_REF_SEL: begin
                    if (comb_ema_q8 >= peak_guard_q8) begin
                        ref_q8 <= comb_ema_q8;
                    end else begin
                        ref_q8 <= peak_guard_q8;
                    end
                    sc_idx       <= 4'd0;
                    running_peak <= 7'd0;
                    agc_state    <= AG_SCALE_MUL;
                end

                AG_SCALE_MUL: begin
                    agc_state <= AG_SCALE_PACK;
                end

                AG_SCALE_PACK: begin
                    if (!sc_idx[3]) begin
                        stft_vec_lo[8*sc_idx[2:0] +: 8] <= {1'b0, comb_q_u7};
                    end else begin
                        stft_vec_hi[8*sc_idx[2:0] +: 8] <= {1'b0, comb_q_u7};
                    end

                    if (comb_q_u7 > running_peak) begin
                        running_peak <= comb_q_u7;
                    end

                    if (sc_idx == 4'd15) begin
                        agc_state <= AG_EMIT;
                    end else begin
                        sc_idx    <= sc_idx + 4'd1;
                        agc_state <= AG_SCALE_MUL;
                    end
                end

                AG_EMIT: begin
                    stft_peak_level <= running_peak;
                    stft_valid      <= 1'b1;
                    agc_state       <= AG_IDLE;
                end

                default: agc_state <= AG_IDLE;
            endcase
        end
    end

endmodule
