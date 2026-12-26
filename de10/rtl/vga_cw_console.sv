// 640x480 @ 60 Hz VGA Real-Time CW Spectrum & Scrolling QSO Terminal Console.
// Runs directly in the 25.0 MHz system/pixel clock domain (zero CDC required).
// Total M9K footprint: 4 M9K blocks (2 M9K text_ram + 2 M9K 8x16 font ROM).
//
// Screen Layout (80 cols x 30 rows of 8x16 cells = 640 x 480):
//   Row  0       (y =   0.. 15): Top Instrument Title & Live Input/Signal Bar
//   Rows 1..6    (y =  16..111): 16-Bin CW Passband Spectrum (438-906 Hz)
//                                with Peak-Hold Caps & 700 Hz Tuning Reticle
//   Row  7       (y = 112..127): Frequency Scale Ruler (438 Hz .. 906 Hz)
//   Rows 8..28   (y = 128..463): 21x80 Hardware-Scrolled Decoded QSO Terminal
//   Row  29      (y = 464..479): Bottom Controls & Decoded Character Counter
module vga_cw_console (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        clear_pulse,
    input  logic        amber_theme,
    input  logic        adc_sel,

    // Live 16-bin INT8 [0..127] STFT vector (bins 14..29 = 437.50..906.25 Hz)
    input  logic [63:0] stft_vec_lo,
    input  logic [63:0] stft_vec_hi,
    input  logic        stft_valid,
    input  logic [6:0]  peak_level,

    // Decoded CW / marquee ASCII character stream
    input  logic [7:0]  char_in,
    input  logic        char_valid,

    // Registered 640x480 @ 60 Hz VGA output pins (12-bit 4:4:4 RGB)
    output logic        vga_hs,
    output logic        vga_vs,
    output logic [3:0]  vga_r,
    output logic [3:0]  vga_g,
    output logic [3:0]  vga_b
);
    localparam int TERM_ROWS = 21;
    localparam int TERM_COLS = 80;
    localparam int TERM_SIZE = TERM_ROWS * TERM_COLS; // 1,680 cells (< 2,048)

    // -----------------------------------------------------------------------
    // 1. 64-Byte Input Character FIFO (absorbs 1-char/cycle "M <text>" bursts
    //    even while clearing a wrapped line or initial RAM clear)
    // -----------------------------------------------------------------------
    logic [7:0] rx_fifo [0:63];
    logic [5:0] fifo_wr_ptr;
    logic [5:0] fifo_rd_ptr;
    logic [6:0] fifo_cnt;
    logic       fifo_pop;

    wire fifo_full  = (fifo_cnt == 7'd64);
    wire fifo_empty = (fifo_cnt == 7'd0);
    wire fifo_push  = char_valid && !fifo_full && !clear_pulse;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            fifo_wr_ptr <= 6'd0;
            fifo_rd_ptr <= 6'd0;
            fifo_cnt    <= 7'd0;
        end else if (clear_pulse) begin
            fifo_wr_ptr <= 6'd0;
            fifo_rd_ptr <= 6'd0;
            fifo_cnt    <= 7'd0;
        end else begin
            if (fifo_push) begin
                rx_fifo[fifo_wr_ptr] <= char_in;
                fifo_wr_ptr          <= fifo_wr_ptr + 6'd1;
            end
            if (fifo_pop && !fifo_empty) begin
                fifo_rd_ptr <= fifo_rd_ptr + 6'd1;
            end
            case ({fifo_push, fifo_pop && !fifo_empty})
                2'b10:   fifo_cnt <= fifo_cnt + 7'd1;
                2'b01:   fifo_cnt <= fifo_cnt - 7'd1;
                default: fifo_cnt <= fifo_cnt;
            endcase
        end
    end

    // -----------------------------------------------------------------------
    // 2. 21x80 Circular Terminal Text RAM (2048 x 8-bit = 2 M9K blocks)
    //    & Hardware Scroll / Line-Clear Controller + 4-Digit BCD Char Counter
    // -----------------------------------------------------------------------
    (* ramstyle = "M9K" *) logic [7:0] text_ram [0:2047];

    typedef enum logic [1:0] {
        WR_CLEAR_ALL  = 2'd0,
        WR_IDLE       = 2'd1,
        WR_CLEAR_LINE = 2'd2
    } wr_state_t;

    wr_state_t   wr_state;
    logic [10:0] clr_addr;
    logic [6:0]  clr_col;
    logic [4:0]  top_row;
    logic [4:0]  cur_row;
    logic [6:0]  cur_col;
    logic        just_wrapped;
    logic [15:0] chars_bcd;

    logic        ram_we;
    logic [10:0] ram_waddr;
    logic [7:0]  ram_wdata;
    logic [10:0] ram_raddr_s0;
    logic [7:0]  ram_rdata_s1;

    // Pure synchronous M9K read/write port (no reset on ram_rdata_s1)
    always_ff @(posedge clk) begin
        if (ram_we) begin
            text_ram[ram_waddr] <= ram_wdata;
        end
        ram_rdata_s1 <= text_ram[ram_raddr_s0];
    end

    function automatic logic [4:0] add_mod21(
        input logic [4:0] a,
        input logic [4:0] b
    );
        logic [5:0] sum;
        begin
            sum = {1'b0, a} + {1'b0, b};
            if (sum >= 6'd21)
                add_mod21 = 5'(sum - 6'd21);
            else
                add_mod21 = sum[4:0];
        end
    endfunction

    function automatic logic [10:0] row_col_addr(
        input logic [4:0] r,
        input logic [6:0] c
    );
        // r * 80 + c = (r << 6) + (r << 4) + c
        row_col_addr = ({6'd0, r} << 6) + ({6'd0, r} << 4) + {4'd0, c};
    endfunction

    function automatic logic [15:0] bcd4_inc(input logic [15:0] cur);
        logic [15:0] nxt;
        begin
            nxt = cur;
            if (cur[3:0] != 4'd9) begin
                nxt[3:0] = cur[3:0] + 4'd1;
            end else begin
                nxt[3:0] = 4'd0;
                if (cur[7:4] != 4'd9) begin
                    nxt[7:4] = cur[7:4] + 4'd1;
                end else begin
                    nxt[7:4] = 4'd0;
                    if (cur[11:8] != 4'd9) begin
                        nxt[11:8] = cur[11:8] + 4'd1;
                    end else begin
                        nxt[11:8] = 4'd0;
                        if (cur[15:12] != 4'd9)
                            nxt[15:12] = cur[15:12] + 4'd1;
                        else
                            nxt[15:12] = 4'd0;
                    end
                end
            end
            bcd4_inc = nxt;
        end
    endfunction

    wire [4:0] cur_phys_row = add_mod21(top_row, cur_row);
    wire [7:0] head_ch      = rx_fifo[fifo_rd_ptr];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wr_state     <= WR_CLEAR_ALL;
            clr_addr     <= 11'd0;
            clr_col      <= 7'd0;
            top_row      <= 5'd0;
            cur_row      <= 5'd0;
            cur_col      <= 7'd0;
            just_wrapped <= 1'b0;
            chars_bcd    <= 16'h0000;
            ram_we       <= 1'b0;
            ram_waddr    <= 11'd0;
            ram_wdata    <= 8'h20;
            fifo_pop     <= 1'b0;
        end else if (clear_pulse) begin
            wr_state     <= WR_CLEAR_ALL;
            clr_addr     <= 11'd0;
            clr_col      <= 7'd0;
            top_row      <= 5'd0;
            cur_row      <= 5'd0;
            cur_col      <= 7'd0;
            just_wrapped <= 1'b0;
            chars_bcd    <= 16'h0000;
            ram_we       <= 1'b0;
            fifo_pop     <= 1'b0;
        end else begin
            ram_we   <= 1'b0;
            fifo_pop <= 1'b0;

            case (wr_state)
                WR_CLEAR_ALL: begin
                    ram_we    <= 1'b1;
                    ram_waddr <= clr_addr;
                    ram_wdata <= 8'h20;
                    if (clr_addr == 11'(TERM_SIZE - 1)) begin
                        clr_addr <= 11'd0;
                        wr_state <= WR_IDLE;
                    end else begin
                        clr_addr <= clr_addr + 11'd1;
                    end
                end

                WR_CLEAR_LINE: begin
                    ram_we    <= 1'b1;
                    ram_waddr <= row_col_addr(cur_phys_row, clr_col);
                    ram_wdata <= 8'h20;
                    if (clr_col == 7'd79) begin
                        clr_col  <= 7'd0;
                        wr_state <= WR_IDLE;
                    end else begin
                        clr_col <= clr_col + 7'd1;
                    end
                end

                WR_IDLE: begin
                    if (!fifo_empty && !fifo_pop) begin
                        fifo_pop <= 1'b1;
                        if (head_ch == 8'h0A || head_ch == 8'h0D) begin
                            cur_col      <= 7'd0;
                            just_wrapped <= 1'b0;
                            if (cur_row == 5'd20) begin
                                top_row  <= add_mod21(top_row, 5'd1);
                                clr_col  <= 7'd0;
                                wr_state <= WR_CLEAR_LINE;
                            end else begin
                                cur_row <= cur_row + 5'd1;
                            end
                        end else if (head_ch >= 8'h20 && head_ch <= 8'h7E) begin
                            if (just_wrapped && head_ch == 8'h20) begin
                                // Drop redundant space right after 80-col wrap
                                just_wrapped <= 1'b0;
                            end else begin
                                ram_we    <= 1'b1;
                                ram_waddr <= row_col_addr(
                                    cur_phys_row, cur_col
                                );
                                ram_wdata <= head_ch;
                                chars_bcd <= bcd4_inc(chars_bcd);

                                if (cur_col == 7'd79) begin
                                    cur_col      <= 7'd0;
                                    just_wrapped <= 1'b1;
                                    if (cur_row == 5'd20) begin
                                        top_row  <= add_mod21(top_row, 5'd1);
                                        clr_col  <= 7'd0;
                                        wr_state <= WR_CLEAR_LINE;
                                    end else begin
                                        cur_row <= cur_row + 5'd1;
                                    end
                                end else begin
                                    cur_col      <= cur_col + 7'd1;
                                    just_wrapped <= 1'b0;
                                end
                            end
                        end
                    end
                end

                default: wr_state <= WR_IDLE;
            endcase
        end
    end

    // -----------------------------------------------------------------------
    // 3. Live 16-Bin Spectrum & Decaying Peak-Hold Registers
    // -----------------------------------------------------------------------
    logic [6:0] spec_bins [0:15];
    logic [6:0] spec_peak [0:15];
    logic [5:0] frame_cnt;
    logic       vsync_tick;

    integer b;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (b = 0; b < 16; b = b + 1) begin
                spec_bins[b] <= 7'd0;
                spec_peak[b] <= 7'd0;
            end
        end else if (clear_pulse) begin
            for (b = 0; b < 16; b = b + 1) begin
                spec_bins[b] <= 7'd0;
                spec_peak[b] <= 7'd0;
            end
        end else if (stft_valid) begin
            for (b = 0; b < 8; b = b + 1) begin
                spec_bins[b]     <= stft_vec_lo[8*b +: 7];
                spec_bins[8 + b] <= stft_vec_hi[8*b +: 7];
                if (stft_vec_lo[8*b +: 7] >= spec_peak[b]) begin
                    spec_peak[b] <= stft_vec_lo[8*b +: 7];
                end
                if (stft_vec_hi[8*b +: 7] >= spec_peak[8 + b]) begin
                    spec_peak[8 + b] <= stft_vec_hi[8*b +: 7];
                end
            end
        end else if (vsync_tick && frame_cnt[0]) begin
            // Smooth ~60 LSB/sec peak-hold decay on every second VGA frame
            for (b = 0; b < 16; b = b + 1) begin
                if (spec_peak[b] > spec_bins[b]) begin
                    spec_peak[b] <= spec_peak[b] - 7'd1;
                end
            end
        end
    end

    // -----------------------------------------------------------------------
    // 4. 640x480 @ 60 Hz Timing Generator (800 x 525 @ 25.000 MHz = 59.52 Hz)
    // -----------------------------------------------------------------------
    logic [9:0] h_cnt;
    logic [9:0] v_cnt;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            h_cnt      <= 10'd0;
            v_cnt      <= 10'd0;
            frame_cnt  <= 6'd0;
            vsync_tick <= 1'b0;
        end else begin
            vsync_tick <= 1'b0;
            if (h_cnt == 10'd799) begin
                h_cnt <= 10'd0;
                if (v_cnt == 10'd524) begin
                    v_cnt      <= 10'd0;
                    frame_cnt  <= frame_cnt + 6'd1;
                    vsync_tick <= 1'b1;
                end else begin
                    v_cnt <= v_cnt + 10'd1;
                end
            end else begin
                h_cnt <= h_cnt + 10'd1;
            end
        end
    end

    // -----------------------------------------------------------------------
    // 5. Static & Live Telemetry Chrome Character Lookup (Rows 0..7, Row 29)
    // -----------------------------------------------------------------------
    function automatic logic [7:0] chrome_char(
        input logic [4:0]  r,
        input logic [6:0]  c,
        input logic        is_adc,
        input logic        sig_act,
        input logic [15:0] bcd_cnt
    );
        localparam logic [80*8-1:0] STR_R0 =
            " DE10-LITE NEURAL CW DECODER | 8KHZ STFT + INT8 TCN | IN:USB | RX:IDLE          ";
        localparam logic [80*8-1:0] STR_R7 =
            "  FREQ: 438     500     563     625     <700HZ>     781     844     906HZ PASS  ";
        localparam logic [80*8-1:0] STR_R29 =
            " KEY0:CLEAR | SW1:THEME | CHARS: 0000 | 290K INT8 TCN (16.34S RF) | 640X480@60  ";
        logic [7:0] ch;
        logic [9:0] bit_pos;
        begin
            ch      = 8'h20;
            bit_pos = {3'd0, 7'd79 - c} << 3;
            if (r == 5'd0) begin
                if (c == 7'd57)      ch = is_adc ? "A" : "U";
                else if (c == 7'd58) ch = is_adc ? "D" : "S";
                else if (c == 7'd59) ch = is_adc ? "C" : "B";
                else if (c == 7'd66) ch = sig_act ? "S" : "I";
                else if (c == 7'd67) ch = sig_act ? "I" : "D";
                else if (c == 7'd68) ch = sig_act ? "G" : "L";
                else if (c == 7'd69) ch = sig_act ? "!" : "E";
                else if (c < 7'd80)  ch = STR_R0[bit_pos +: 8];
            end else if (r == 5'd1) begin
                case (c)
                    7'd2: ch = "0";
                    7'd3: ch = "d";
                    7'd4: ch = "B";
                    default: ch = 8'h20;
                endcase
            end else if (r == 5'd3) begin
                case (c)
                    7'd1: ch = "-";
                    7'd2: ch = "2";
                    7'd3: ch = "0";
                    7'd4: ch = "d";
                    7'd5: ch = "B";
                    default: ch = 8'h20;
                endcase
            end else if (r == 5'd5) begin
                case (c)
                    7'd1: ch = "-";
                    7'd2: ch = "4";
                    7'd3: ch = "0";
                    7'd4: ch = "d";
                    7'd5: ch = "B";
                    default: ch = 8'h20;
                endcase
            end else if (r == 5'd7) begin
                if (c < 7'd80) ch = STR_R7[bit_pos +: 8];
            end else if (r == 5'd29) begin
                if (c == 7'd33)      ch = 8'("0" + {4'd0, bcd_cnt[15:12]});
                else if (c == 7'd34) ch = 8'("0" + {4'd0, bcd_cnt[11:8]});
                else if (c == 7'd35) ch = 8'("0" + {4'd0, bcd_cnt[7:4]});
                else if (c == 7'd36) ch = 8'("0" + {4'd0, bcd_cnt[3:0]});
                else if (c < 7'd80)  ch = STR_R29[bit_pos +: 8];
            end
            chrome_char = ch;
        end
    endfunction

    // -----------------------------------------------------------------------
    // 6. 3-Stage Synchronous Pixel Pipeline (Text RAM -> Font ROM -> RGB Reg)
    // -----------------------------------------------------------------------
    wire [6:0] col_s0      = (h_cnt < 10'd640) ? h_cnt[9:3] : 7'd0;
    wire [4:0] row_s0      = (v_cnt < 10'd480) ? v_cnt[8:4] : 5'd0;
    wire       is_term_s0  = (row_s0 >= 5'd8) && (row_s0 <= 5'd28);
    wire [4:0] term_row_s0 = is_term_s0 ? (row_s0 - 5'd8) : 5'd0;
    wire [4:0] phys_row_s0 = add_mod21(top_row, term_row_s0);

    assign ram_raddr_s0 = row_col_addr(phys_row_s0, col_s0);

    // Stage 1 pipeline registers (aligned with ram_rdata_s1)
    logic [9:0] h_cnt_s1;
    logic [9:0] v_cnt_s1;
    logic       active_s1;
    logic       hs_n_s1;
    logic       vs_n_s1;
    logic       is_term_s1;
    logic       is_cursor_s1;
    logic [7:0] chrome_ch_s1;

    wire sig_active = (peak_level >= 7'd16);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            h_cnt_s1     <= 10'd0;
            v_cnt_s1     <= 10'd0;
            active_s1    <= 1'b0;
            hs_n_s1      <= 1'b1;
            vs_n_s1      <= 1'b1;
            is_term_s1   <= 1'b0;
            is_cursor_s1 <= 1'b0;
            chrome_ch_s1 <= 8'h20;
        end else begin
            h_cnt_s1     <= h_cnt;
            v_cnt_s1     <= v_cnt;
            active_s1    <= (h_cnt < 10'd640) && (v_cnt < 10'd480);
            hs_n_s1      <= !((h_cnt >= 10'd656) && (h_cnt < 10'd752));
            vs_n_s1      <= !((v_cnt >= 10'd490) && (v_cnt < 10'd492));
            is_term_s1   <= is_term_s0;
            is_cursor_s1 <= is_term_s0
                         && (term_row_s0 == cur_row)
                         && (col_s0 == cur_col);
            chrome_ch_s1 <= chrome_char(
                row_s0, col_s0, adc_sel, sig_active, chars_bcd
            );
        end
    end

    wire [7:0] char_s1 = is_term_s1 ? ram_rdata_s1 : chrome_ch_s1;
    logic [7:0] glyph_bits_s2;

    vga_font_8x16 u_font (
        .clk        (clk),
        .char_code  (char_s1[6:0]),
        .row_idx    (v_cnt_s1[3:0]),
        .glyph_bits (glyph_bits_s2)
    );

    // Stage 2 pipeline registers (aligned with glyph_bits_s2)
    logic [9:0] h_cnt_s2;
    logic [9:0] v_cnt_s2;
    logic       active_s2;
    logic       hs_n_s2;
    logic       vs_n_s2;
    logic       is_cursor_s2;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            h_cnt_s2     <= 10'd0;
            v_cnt_s2     <= 10'd0;
            active_s2    <= 1'b0;
            hs_n_s2      <= 1'b1;
            vs_n_s2      <= 1'b1;
            is_cursor_s2 <= 1'b0;
        end else begin
            h_cnt_s2     <= h_cnt_s1;
            v_cnt_s2     <= v_cnt_s1;
            active_s2    <= active_s1;
            hs_n_s2      <= hs_n_s1;
            vs_n_s2      <= vs_n_s1;
            is_cursor_s2 <= is_cursor_s1;
        end
    end

    // Stage 2 pixel compositor -> Stage 3 registered VGA DAC outputs
    wire [2:0] font_bit_idx = 3'd7 - h_cnt_s2[2:0];
    wire       font_on      = glyph_bits_s2[font_bit_idx];
    wire       cursor_on    = is_cursor_s2
                           && !frame_cnt[4]
                           && (v_cnt_s2[3:0] >= 4'd13)
                           && (v_cnt_s2[3:0] <= 4'd14);

    // Spectrum region coordinates: x in [64..575] (16 bins x 32 px), y in [24..103]
    wire [9:0] spec_dx      = h_cnt_s2 - 10'd64;
    wire [3:0] spec_bin_idx = spec_dx[8:5];
    wire [4:0] spec_sub_x   = spec_dx[4:0];
    wire [6:0] cur_bin_val  = spec_bins[spec_bin_idx];
    wire [6:0] cur_pk_val   = spec_peak[spec_bin_idx];

    // Map [0..127] -> [0..79] pixels via (val * 5) >> 3
    wire [9:0] cur_bin_x5   = ({3'd0, cur_bin_val} << 2) + {3'd0, cur_bin_val};
    wire [9:0] cur_pk_x5    = ({3'd0, cur_pk_val} << 2)  + {3'd0, cur_pk_val};
    wire [6:0] bar_height   = cur_bin_x5[9:3];
    wire [6:0] peak_height  = cur_pk_x5[9:3];
    wire [9:0] dist_bot_10  = 10'd103 - v_cnt_s2;
    wire [6:0] dist_bot     = dist_bot_10[6:0];

    /* verilator lint_off UNUSEDSIGNAL */
    wire unused_vga = &{
        1'b0,
        char_s1[7],
        spec_dx[9],
        cur_bin_x5[2:0],
        cur_pk_x5[2:0],
        dist_bot_10[9:7],
        stft_vec_lo[7],  stft_vec_lo[15], stft_vec_lo[23], stft_vec_lo[31],
        stft_vec_lo[39], stft_vec_lo[47], stft_vec_lo[55], stft_vec_lo[63],
        stft_vec_hi[7],  stft_vec_hi[15], stft_vec_hi[23], stft_vec_hi[31],
        stft_vec_hi[39], stft_vec_hi[47], stft_vec_hi[55], stft_vec_hi[63]
    };
    /* verilator lint_on UNUSEDSIGNAL */

    logic [11:0] rgb_next;

    always_comb begin
        rgb_next = 12'h000;
        if (active_s2) begin
            if (v_cnt_s2 < 10'd16) begin
                // Row 0: Top Instrument Title Bar
                if (v_cnt_s2 == 10'd15) begin
                    rgb_next = 12'h37A;
                end else if (font_on) begin
                    if (h_cnt_s2 >= 10'd528 && sig_active)
                        rgb_next = 12'h4F7;
                    else
                        rgb_next = 12'hEFF;
                end else begin
                    rgb_next = 12'h125;
                end
            end else if (v_cnt_s2 < 10'd112) begin
                // Rows 1..6: 16-Bin CW Passband Spectrum Scope
                if ((h_cnt_s2 == 10'd62 || h_cnt_s2 == 10'd577)
                    && (v_cnt_s2 >= 10'd20 && v_cnt_s2 <= 10'd107)) begin
                    rgb_next = 12'h369;
                end else if ((v_cnt_s2 == 10'd20 || v_cnt_s2 == 10'd107)
                    && (h_cnt_s2 >= 10'd62 && h_cnt_s2 <= 10'd577)) begin
                    rgb_next = 12'h369;
                end else if (h_cnt_s2 >= 10'd64 && h_cnt_s2 < 10'd576
                    && v_cnt_s2 >= 10'd24 && v_cnt_s2 <= 10'd103) begin
                    // Inside 512x80 active spectrum plot
                    if (spec_sub_x >= 5'd3 && spec_sub_x <= 5'd28
                        && peak_height > 7'd0
                        && (dist_bot == peak_height
                            || (dist_bot + 7'd1 == peak_height))) begin
                        rgb_next = 12'hFFF;
                    end else if (spec_sub_x >= 5'd3 && spec_sub_x <= 5'd28
                        && dist_bot < bar_height
                        && (v_cnt_s2[1:0] != 2'b00)) begin
                        if (dist_bot >= 7'd64)
                            rgb_next = 12'hF43;
                        else if (dist_bot >= 7'd46)
                            rgb_next = 12'hFC2;
                        else
                            rgb_next = 12'h2E6;
                    end else if ((spec_bin_idx == 4'd8 || spec_bin_idx == 4'd9)
                        && (v_cnt_s2 == 10'd24 || v_cnt_s2 == 10'd103)) begin
                        // 700 Hz CW sweet-spot reticle ticks
                        rgb_next = 12'h4DF;
                    end else if (v_cnt_s2 == 10'd43
                        || v_cnt_s2 == 10'd63
                        || v_cnt_s2 == 10'd83) begin
                        rgb_next = 12'h135;
                    end else if (spec_sub_x == 5'd0 && spec_bin_idx != 4'd0) begin
                        rgb_next = 12'h013;
                    end else if (spec_bin_idx == 4'd8 || spec_bin_idx == 4'd9) begin
                        rgb_next = 12'h013;
                    end else begin
                        rgb_next = 12'h012;
                    end
                end else begin
                    // Spectrum outer margins (with 0dB / -20dB / -40dB labels)
                    rgb_next = font_on ? 12'h79B : 12'h001;
                end
            end else if (v_cnt_s2 < 10'd128) begin
                // Row 7: Frequency Scale Bar (438 Hz .. <700HZ> .. 906 Hz)
                if (v_cnt_s2 == 10'd127) begin
                    rgb_next = 12'h257;
                end else if (font_on) begin
                    if (h_cnt_s2 >= 10'd320 && h_cnt_s2 < 10'd384)
                        rgb_next = 12'h4EF;
                    else
                        rgb_next = 12'h9BD;
                end else begin
                    rgb_next = 12'h012;
                end
            end else if (v_cnt_s2 < 10'd464) begin
                // Rows 8..28: 21x80 Decoded CW QSO Terminal
                if (cursor_on) begin
                    rgb_next = amber_theme ? 12'hFD4 : 12'h5FF;
                end else if (font_on) begin
                    rgb_next = amber_theme ? 12'hFB3 : 12'h4F7;
                end else begin
                    rgb_next = 12'h001;
                end
            end else begin
                // Row 29: Bottom Telemetry & Status Bar
                if (v_cnt_s2 == 10'd464) begin
                    rgb_next = 12'h257;
                end else if (font_on) begin
                    rgb_next = 12'hBCE;
                end else begin
                    rgb_next = 12'h124;
                end
            end
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            vga_hs <= 1'b1;
            vga_vs <= 1'b1;
            vga_r  <= 4'h0;
            vga_g  <= 4'h0;
            vga_b  <= 4'h0;
        end else begin
            vga_hs <= hs_n_s2;
            vga_vs <= vs_n_s2;
            vga_r  <= rgb_next[11:8];
            vga_g  <= rgb_next[7:4];
            vga_b  <= rgb_next[3:0];
        end
    end

endmodule
