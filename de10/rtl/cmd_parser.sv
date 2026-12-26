// Ctrl-D-safe ASCII command parser for JTAG-UART bring-up, STFT streaming,
// and high-throughput Base64 16-bit PCM audio streaming into cw_stft_agc.
// Commands:
//   "P\n"                  -> replies "OK DE10 CW\n" (acts as sync barrier)
//   "R\n"                  -> pulses soft_rst, replies "OK RST\n"
//   "M <text>\n"           -> pushes <text> to marquee, replies "> <text>\n"
//   "F <32 hex chars>\n"   -> feeds 16x int8 STFT frame, replies "F_OK ..."
//   "S <32 hex chars>\n"   -> silent STFT frame (no F_OK ack; emits "D ..."
//                             only when a CW character is decoded)
//   "A <4 hex chars>\n"    -> feeds 1x signed 16-bit PCM sample
//   "W <8*N Base64>\n"     -> feeds 3*N (up to 24) signed 16-bit little-endian
//                             PCM samples per line with zero ack overhead
//   "Q\n"                  -> replies "STAT <M><S> <8hex>\n" (model/SDRAM/hash)
//   "B\n"                  -> begins host model upload, replies "OK B\n"
//   "U <8 hex chars>\n"    -> feeds 1x 32-bit model image word (zero ack)
//   "L <16*N Base64>\n"    -> feeds 3*N (up to 12) 32-bit little-endian model
//                             image words per line with zero ack overhead
module cmd_parser (
    input  logic               clk,
    input  logic               rst_n,

    // Incoming JTAG-UART RX byte stream (with pipeline barrier backpressure)
    input  logic [7:0]         rx_data,
    input  logic               rx_valid,
    output logic               rx_ready,

    // Outgoing JTAG-UART TX byte stream
    output logic [7:0]         tx_data,
    output logic               tx_valid,
    input  logic               tx_ready,

    // Downstream status & decoded character stream from cw_stft_agc / cw_tcn_core
    input  logic               sdram_init_done,
    input  logic               loader_busy,
    input  logic               model_ready,
    input  logic [31:0]        model_hash,
    input  logic               dsp_busy,
    input  logic               tcn_busy,
    input  logic               tcn_frame_done,
    input  logic [7:0]         dec_char_in,
    input  logic               dec_char_valid,

    // Host JTAG-UART neural model upload stream to ufm_weight_loader
    output logic               host_load_start,
    output logic [31:0]        host_word_data,
    output logic               host_word_valid,
    input  logic               host_word_ready,

    // Control & host STFT streaming outputs
    output logic               soft_rst,
    output logic [7:0]         marquee_char,
    output logic               marquee_valid,
    output logic [63:0]        stft_vec_lo,
    output logic [63:0]        stft_vec_hi,
    output logic               stft_valid,
    output logic [6:0]         stft_peak_level,

    // Signed 16-bit 8 kHz PCM output stream to cw_stft_agc
    output logic signed [15:0] pcm_sample,
    output logic               pcm_valid,
    input  logic               pcm_ready,

    // Debug: {pending_f_ack, sending_resp, has_pending_dec, pushing_a,
    //         pushing_w} for the SW[8] LED view
    output logic [4:0]         dbg_flags
);
    logic [7:0] line_buf [0:79];
    logic [6:0] line_len;

    // Reply message buffer (up to 64 bytes per response)
    logic [7:0] resp_buf [0:63];
    logic [6:0] resp_len;
    logic [6:0] resp_idx;
    logic       sending_resp;

    // Pending "F <32hex>" acknowledgment waiting for cw_tcn_core completion
    logic       pending_f_ack;
    logic [6:0] pending_f_peak;

    // 8-char queue for autonomous/silent STFT, PCM, and 4-char <PROSIGN> bursts
    logic [7:0] dec_fifo [0:7];
    logic [2:0] dec_wr_ptr;
    logic [2:0] dec_rd_ptr;
    logic [3:0] dec_cnt;
    wire        has_pending_dec = (dec_cnt != 4'd0);
    wire        dec_push        = dec_char_valid
                               && !(tcn_frame_done && pending_f_ack)
                               && (dec_cnt != 4'd8);
    wire        dec_pop         = !sending_resp
                               && has_pending_dec
                               && !tcn_frame_done;

    // Marquee pushing state for "M <text>" command
    logic       pushing_m;
    logic [6:0] m_idx;
    logic [6:0] m_end;

    // PCM pushing state for "A <4hex>" and "W <8*N Base64>" commands, plus
    // shared Base64 / hex model loader state for "U <8hex>" and "L <16*N B64>"
    logic               pushing_a;
    logic signed [15:0] a_pcm_reg;
    logic               pushing_w;
    logic               pushing_u;
    logic [31:0]        u_w32_reg;
    logic               pushing_l;
    logic [1:0]         l_phase;
    logic [15:0]        l_rem16_q;
    logic               w_load_grp;
    logic [47:0]        w_u48_q;
    logic [6:0]         w_grp_off;
    logic [6:0]         w_end_off;
    logic [1:0]         w_sub3;

    // Hold JTAG-UART RX drain while loader/PCM/DSP/TCN/TX are active so
    // pipelined commands and trailing "P\n"/"Q\n" barriers execute in order.
    assign rx_ready = sdram_init_done
                   && !loader_busy
                   && !pending_f_ack
                   && !sending_resp
                   && !has_pending_dec
                   && !pushing_a
                   && !pushing_w
                   && !pushing_u
                   && !pushing_l
                   && !dsp_busy
                   && !(tcn_busy && model_ready);

    assign dbg_flags = {
        pending_f_ack,
        sending_resp,
        has_pending_dec,
        pushing_a || pushing_u,
        pushing_w || pushing_l
    };

    function automatic logic [3:0] hex_nibble(input logic [7:0] ch);
        if (ch >= "0" && ch <= "9")
            hex_nibble = 4'(ch - "0");
        else if (ch >= "A" && ch <= "F")
            hex_nibble = 4'(ch - "A" + 8'd10);
        else if (ch >= "a" && ch <= "f")
            hex_nibble = 4'(ch - "a" + 8'd10);
        else
            hex_nibble = 4'd0;
    endfunction

    function automatic logic [7:0] nibble_to_hex(input logic [3:0] nib);
        if (nib < 4'd10)
            nibble_to_hex = 8'("0" + {4'd0, nib});
        else
            nibble_to_hex = 8'("A" + {4'd0, nib} - 8'd10);
    endfunction

    function automatic logic [5:0] b64_sextet(input logic [7:0] ch);
        if (ch >= "A" && ch <= "Z")
            b64_sextet = 6'(ch - "A");
        else if (ch >= "a" && ch <= "z")
            b64_sextet = 6'(ch - "a" + 8'd26);
        else if (ch >= "0" && ch <= "9")
            b64_sextet = 6'(ch - "0" + 8'd52);
        else if (ch == "+")
            b64_sextet = 6'd62;
        else if (ch == "/")
            b64_sextet = 6'd63;
        else
            b64_sextet = 6'd0;
    endfunction

    integer i;
    logic [7:0]         comb_stft_bytes [0:15];
    logic [6:0]         max_l0 [0:15];
    logic [6:0]         max_l1 [0:7];
    logic [6:0]         max_l2 [0:3];
    logic [6:0]         max_l3 [0:1];
    logic [63:0]        comb_stft_lo;
    logic [63:0]        comb_stft_hi;
    logic [6:0]         comb_max_bin;
    logic signed [15:0] comb_a_pcm;

    // Decode active 8-char Base64 block -> registered 48-bit -> 3x PCM16 / U32
    logic [47:0]        comb_b64_u48;
    logic signed [15:0] comb_w_pcm;
    logic [31:0]        comb_u_w32;
    logic [31:0]        comb_l_w32;

    always_comb begin
        for (int k = 0; k < 16; k = k + 1) begin
            comb_stft_bytes[k] = {
                hex_nibble(line_buf[2 + 2*k]),
                hex_nibble(line_buf[3 + 2*k])
            };
            max_l0[k] = comb_stft_bytes[k][7]
                ? 7'd0
                : comb_stft_bytes[k][6:0];
        end
        for (int k = 0; k < 8; k = k + 1) begin
            max_l1[k] = (max_l0[2*k] >= max_l0[2*k + 1])
                ? max_l0[2*k]
                : max_l0[2*k + 1];
        end
        for (int k = 0; k < 4; k = k + 1) begin
            max_l2[k] = (max_l1[2*k] >= max_l1[2*k + 1])
                ? max_l1[2*k]
                : max_l1[2*k + 1];
        end
        for (int k = 0; k < 2; k = k + 1) begin
            max_l3[k] = (max_l2[2*k] >= max_l2[2*k + 1])
                ? max_l2[2*k]
                : max_l2[2*k + 1];
        end
        comb_max_bin = (max_l3[0] >= max_l3[1]) ? max_l3[0] : max_l3[1];

        comb_stft_lo = {
            comb_stft_bytes[7],  comb_stft_bytes[6],
            comb_stft_bytes[5],  comb_stft_bytes[4],
            comb_stft_bytes[3],  comb_stft_bytes[2],
            comb_stft_bytes[1],  comb_stft_bytes[0]
        };
        comb_stft_hi = {
            comb_stft_bytes[15], comb_stft_bytes[14],
            comb_stft_bytes[13], comb_stft_bytes[12],
            comb_stft_bytes[11], comb_stft_bytes[10],
            comb_stft_bytes[9],  comb_stft_bytes[8]
        };
        comb_a_pcm = $signed({
            hex_nibble(line_buf[2]),
            hex_nibble(line_buf[3]),
            hex_nibble(line_buf[4]),
            hex_nibble(line_buf[5])
        });

        comb_u_w32 = {
            hex_nibble(line_buf[2]),
            hex_nibble(line_buf[3]),
            hex_nibble(line_buf[4]),
            hex_nibble(line_buf[5]),
            hex_nibble(line_buf[6]),
            hex_nibble(line_buf[7]),
            hex_nibble(line_buf[8]),
            hex_nibble(line_buf[9])
        };

        if (w_grp_off <= 7'd72) begin
            comb_b64_u48 = {
                b64_sextet(line_buf[w_grp_off + 7'd0]),
                b64_sextet(line_buf[w_grp_off + 7'd1]),
                b64_sextet(line_buf[w_grp_off + 7'd2]),
                b64_sextet(line_buf[w_grp_off + 7'd3]),
                b64_sextet(line_buf[w_grp_off + 7'd4]),
                b64_sextet(line_buf[w_grp_off + 7'd5]),
                b64_sextet(line_buf[w_grp_off + 7'd6]),
                b64_sextet(line_buf[w_grp_off + 7'd7])
            };
        end else begin
            comb_b64_u48 = 48'd0;
        end

        case (w_sub3)
            2'd0:    comb_w_pcm = $signed({w_u48_q[39:32], w_u48_q[47:40]});
            2'd1:    comb_w_pcm = $signed({w_u48_q[23:16], w_u48_q[31:24]});
            default: comb_w_pcm = $signed({w_u48_q[7:0],   w_u48_q[15:8]});
        endcase

        case (l_phase)
            2'd0: comb_l_w32 = {
                w_u48_q[23:16], w_u48_q[31:24], w_u48_q[39:32], w_u48_q[47:40]
            };
            2'd1: comb_l_w32 = {
                w_u48_q[39:32], w_u48_q[47:40], l_rem16_q
            };
            default: comb_l_w32 = {
                w_u48_q[7:0], w_u48_q[15:8], w_u48_q[23:16], w_u48_q[31:24]
            };
        endcase

        pcm_valid       = pushing_a || (pushing_w && !w_load_grp);
        pcm_sample      = pushing_a ? a_pcm_reg : comb_w_pcm;
        host_word_valid = pushing_u || (pushing_l && !w_load_grp);
        host_word_data  = pushing_u ? u_w32_reg : comb_l_w32;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            line_len         <= 7'd0;
            resp_len         <= 7'd0;
            resp_idx         <= 7'd0;
            sending_resp     <= 1'b0;
            pending_f_ack    <= 1'b0;
            pending_f_peak   <= 7'd0;
            tx_data          <= 8'd0;
            tx_valid         <= 1'b0;
            soft_rst         <= 1'b0;
            marquee_char     <= 8'd0;
            marquee_valid    <= 1'b0;
            stft_vec_lo      <= 64'd0;
            stft_vec_hi      <= 64'd0;
            stft_valid       <= 1'b0;
            stft_peak_level  <= 7'd0;
            pushing_m        <= 1'b0;
            m_idx            <= 7'd0;
            m_end            <= 7'd0;
            pushing_a        <= 1'b0;
            a_pcm_reg        <= 16'sd0;
            pushing_w        <= 1'b0;
            pushing_u        <= 1'b0;
            u_w32_reg        <= 32'd0;
            pushing_l        <= 1'b0;
            l_phase          <= 2'd0;
            l_rem16_q        <= 16'd0;
            host_load_start  <= 1'b0;
            w_load_grp       <= 1'b0;
            w_u48_q          <= 48'd0;
            w_grp_off        <= 7'd2;
            w_end_off        <= 7'd2;
            w_sub3           <= 2'd0;
            dec_wr_ptr       <= 3'd0;
            dec_rd_ptr       <= 3'd0;
            dec_cnt          <= 4'd0;
            for (i = 0; i < 8; i = i + 1) begin
                dec_fifo[i] <= 8'd0;
            end
        end else begin
            tx_valid        <= 1'b0;
            soft_rst        <= 1'b0;
            marquee_valid   <= 1'b0;
            stft_valid      <= 1'b0;
            host_load_start <= 1'b0;

            // Advance registered PCM valid/ready stream into cw_stft_agc
            if (pushing_a && pcm_ready) begin
                pushing_a <= 1'b0;
            end else if (pushing_w) begin
                if (w_load_grp) begin
                    w_u48_q    <= comb_b64_u48;
                    w_load_grp <= 1'b0;
                end else if (pcm_ready) begin
                    if (w_sub3 == 2'd2) begin
                        if (w_grp_off + 7'd16 <= w_end_off) begin
                            w_grp_off  <= w_grp_off + 7'd8;
                            w_sub3     <= 2'd0;
                            w_load_grp <= 1'b1;
                        end else begin
                            pushing_w <= 1'b0;
                        end
                    end else begin
                        w_sub3 <= w_sub3 + 2'd1;
                    end
                end
            end else if (pushing_u && host_word_ready) begin
                pushing_u <= 1'b0;
            end else if (pushing_l) begin
                if (w_load_grp) begin
                    w_u48_q    <= comb_b64_u48;
                    w_load_grp <= 1'b0;
                end else if (host_word_ready) begin
                    if (l_phase == 2'd0) begin
                        l_rem16_q  <= {w_u48_q[7:0], w_u48_q[15:8]};
                        w_grp_off  <= w_grp_off + 7'd8;
                        l_phase    <= 2'd1;
                        w_load_grp <= 1'b1;
                    end else if (l_phase == 2'd1) begin
                        l_phase <= 2'd2;
                    end else begin
                        if (w_grp_off + 7'd24 <= w_end_off) begin
                            w_grp_off  <= w_grp_off + 7'd8;
                            l_phase    <= 2'd0;
                            w_load_grp <= 1'b1;
                        end else begin
                            pushing_l <= 1'b0;
                        end
                    end
                end
            end

            // Scroll newly decoded CW characters onto 7-seg marquee
            if (dec_char_valid) begin
                marquee_char  <= dec_char_in;
                marquee_valid <= 1'b1;
            end else if (pushing_m) begin
                if (m_idx < m_end) begin
                    marquee_char  <= line_buf[m_idx];
                    marquee_valid <= 1'b1;
                    m_idx         <= m_idx + 7'd1;
                end else begin
                    pushing_m <= 1'b0;
                end
            end

            // Complete pending "F <32hex>" ack when cw_tcn_core finishes frame
            if (tcn_frame_done && pending_f_ack) begin
                pending_f_ack <= 1'b0;
                resp_buf[0]   <= "F";
                resp_buf[1]   <= "_";
                resp_buf[2]   <= "O";
                resp_buf[3]   <= "K";
                resp_buf[4]   <= " ";
                resp_buf[5]   <= nibble_to_hex(
                    {1'b0, pending_f_peak[6:4]}
                );
                resp_buf[6]   <= nibble_to_hex(pending_f_peak[3:0]);
                if (dec_char_valid) begin
                    resp_buf[7]  <= " ";
                    resp_buf[8]  <= nibble_to_hex(dec_char_in[7:4]);
                    resp_buf[9]  <= nibble_to_hex(dec_char_in[3:0]);
                    resp_buf[10] <= " ";
                    resp_buf[11] <= dec_char_in;
                    resp_buf[12] <= 8'h0A;
                    resp_len     <= 7'd13;
                end else begin
                    resp_buf[7]  <= 8'h0A;
                    resp_len     <= 7'd8;
                end
                resp_idx     <= 7'd0;
                sending_resp <= 1'b1;
            end

            // Buffer silent/PCM decoded chars & trailing <PROSIGN> burst bytes
            if (dec_push) begin
                dec_fifo[dec_wr_ptr] <= dec_char_in;
                dec_wr_ptr           <= dec_wr_ptr + 3'd1;
            end
            if (dec_pop) begin
                dec_rd_ptr <= dec_rd_ptr + 3'd1;
            end
            case ({dec_push, dec_pop})
                2'b10:   dec_cnt <= dec_cnt + 4'd1;
                2'b01:   dec_cnt <= dec_cnt - 4'd1;
                default: dec_cnt <= dec_cnt;
            endcase

            // Drain response buffer or queued "D <HH> <C>\n" line to TX
            if (sending_resp) begin
                if (tx_ready) begin
                    tx_data  <= resp_buf[resp_idx[5:0]];
                    tx_valid <= 1'b1;
                    if (resp_idx + 7'd1 >= resp_len) begin
                        sending_resp <= 1'b0;
                    end else begin
                        resp_idx <= resp_idx + 7'd1;
                    end
                end
            end else if (dec_pop) begin
                resp_buf[0]  <= "D";
                resp_buf[1]  <= " ";
                resp_buf[2]  <= nibble_to_hex(dec_fifo[dec_rd_ptr][7:4]);
                resp_buf[3]  <= nibble_to_hex(dec_fifo[dec_rd_ptr][3:0]);
                resp_buf[4]  <= " ";
                resp_buf[5]  <= dec_fifo[dec_rd_ptr];
                resp_buf[6]  <= 8'h0A;
                resp_len     <= 7'd7;
                resp_idx     <= 7'd0;
                sending_resp <= 1'b1;
            end

            // Accumulate RX characters until CR or LF
            if (rx_valid) begin
                if (rx_data == 8'h0A || rx_data == 8'h0D) begin
                    if (line_len > 7'd0) begin
                        case (line_buf[0])
                            "P", "p": begin
                                resp_buf[0]  <= "O";
                                resp_buf[1]  <= "K";
                                resp_buf[2]  <= " ";
                                resp_buf[3]  <= "D";
                                resp_buf[4]  <= "E";
                                resp_buf[5]  <= "1";
                                resp_buf[6]  <= "0";
                                resp_buf[7]  <= " ";
                                resp_buf[8]  <= "C";
                                resp_buf[9]  <= "W";
                                resp_buf[10] <= 8'h0A;
                                resp_len     <= 7'd11;
                                resp_idx     <= 7'd0;
                                sending_resp <= 1'b1;
                            end

                            "R", "r": begin
                                soft_rst        <= 1'b1;
                                pending_f_ack   <= 1'b0;
                                dec_wr_ptr      <= 3'd0;
                                dec_rd_ptr      <= 3'd0;
                                dec_cnt         <= 4'd0;
                                pushing_a       <= 1'b0;
                                pushing_w       <= 1'b0;
                                stft_peak_level <= 7'd0;
                                resp_buf[0]     <= "O";
                                resp_buf[1]     <= "K";
                                resp_buf[2]     <= " ";
                                resp_buf[3]     <= "R";
                                resp_buf[4]     <= "S";
                                resp_buf[5]     <= "T";
                                resp_buf[6]     <= 8'h0A;
                                resp_len        <= 7'd7;
                                resp_idx        <= 7'd0;
                                sending_resp    <= 1'b1;
                            end

                            "M", "m": begin
                                resp_buf[0] <= ">";
                                resp_buf[1] <= " ";
                                if (line_len > 7'd2) begin
                                    for (i = 0; i < 60; i = i + 1) begin
                                        if (i + 2 < int'(line_len)) begin
                                            resp_buf[i + 2] <= line_buf[i + 2];
                                        end
                                    end
                                    if (line_len <= 7'd62) begin
                                        resp_buf[line_len[5:0]] <= 8'h0A;
                                        resp_len                <= line_len + 7'd1;
                                    end else begin
                                        resp_buf[6'd62] <= 8'h0A;
                                        resp_len        <= 7'd63;
                                    end
                                    m_idx     <= 7'd2;
                                    m_end     <= line_len;
                                    pushing_m <= 1'b1;
                                end else begin
                                    resp_buf[2] <= 8'h0A;
                                    resp_len    <= 7'd3;
                                end
                                resp_idx     <= 7'd0;
                                sending_resp <= 1'b1;
                            end

                            "F", "f": begin
                                if (!model_ready) begin
                                    resp_buf[0]  <= "E";
                                    resp_buf[1]  <= "R";
                                    resp_buf[2]  <= "R";
                                    resp_buf[3]  <= 8'h0A;
                                    resp_len     <= 7'd4;
                                    resp_idx     <= 7'd0;
                                    sending_resp <= 1'b1;
                                end else if (line_len >= 7'd34) begin
                                    stft_vec_lo     <= comb_stft_lo;
                                    stft_vec_hi     <= comb_stft_hi;
                                    stft_valid      <= 1'b1;
                                    stft_peak_level <= comb_max_bin;
                                    pending_f_ack   <= 1'b1;
                                    pending_f_peak  <= comb_max_bin;
                                end
                            end

                            "S", "s": begin
                                // Quiet STFT frame (no F_OK reply)
                                if (model_ready && (line_len >= 7'd34)) begin
                                    stft_vec_lo     <= comb_stft_lo;
                                    stft_vec_hi     <= comb_stft_hi;
                                    stft_valid      <= 1'b1;
                                    stft_peak_level <= comb_max_bin;
                                end
                            end

                            "A", "a": begin
                                if (model_ready && (line_len >= 7'd6)) begin
                                    a_pcm_reg <= comb_a_pcm;
                                    pushing_a <= 1'b1;
                                end
                            end

                            "W", "w": begin
                                // "W <8*N Base64>" -> >= 10 bytes ("W " + 8)
                                if (model_ready && (line_len >= 7'd10)) begin
                                    w_grp_off  <= 7'd2;
                                    w_end_off  <= line_len;
                                    w_sub3     <= 2'd0;
                                    w_load_grp <= 1'b1;
                                    pushing_w  <= 1'b1;
                                end
                            end

                            "Q", "q": begin
                                resp_buf[0]  <= "S";
                                resp_buf[1]  <= "T";
                                resp_buf[2]  <= "A";
                                resp_buf[3]  <= "T";
                                resp_buf[4]  <= " ";
                                resp_buf[5]  <= model_ready ? "1" : "0";
                                resp_buf[6]  <= sdram_init_done ? "1" : "0";
                                resp_buf[7]  <= " ";
                                resp_buf[8]  <= nibble_to_hex(
                                    model_hash[31:28]
                                );
                                resp_buf[9]  <= nibble_to_hex(
                                    model_hash[27:24]
                                );
                                resp_buf[10] <= nibble_to_hex(
                                    model_hash[23:20]
                                );
                                resp_buf[11] <= nibble_to_hex(
                                    model_hash[19:16]
                                );
                                resp_buf[12] <= nibble_to_hex(
                                    model_hash[15:12]
                                );
                                resp_buf[13] <= nibble_to_hex(
                                    model_hash[11:8]
                                );
                                resp_buf[14] <= nibble_to_hex(
                                    model_hash[7:4]
                                );
                                resp_buf[15] <= nibble_to_hex(
                                    model_hash[3:0]
                                );
                                resp_buf[16] <= 8'h0A;
                                resp_len     <= 7'd17;
                                resp_idx     <= 7'd0;
                                sending_resp <= 1'b1;
                            end

                            "B", "b": begin
                                soft_rst        <= 1'b1;
                                host_load_start <= 1'b1;
                                resp_buf[0]     <= "O";
                                resp_buf[1]     <= "K";
                                resp_buf[2]     <= " ";
                                resp_buf[3]     <= "B";
                                resp_buf[4]     <= 8'h0A;
                                resp_len        <= 7'd5;
                                resp_idx        <= 7'd0;
                                sending_resp    <= 1'b1;
                            end

                            "U", "u": begin
                                if (line_len >= 7'd10) begin
                                    u_w32_reg <= comb_u_w32;
                                    pushing_u <= 1'b1;
                                end
                            end

                            "L", "l": begin
                                // "L <16*N Base64>" -> >= 18 bytes ("L " + 16)
                                if (line_len >= 7'd18) begin
                                    w_grp_off  <= 7'd2;
                                    w_end_off  <= line_len;
                                    l_phase    <= 2'd0;
                                    w_load_grp <= 1'b1;
                                    pushing_l  <= 1'b1;
                                end
                            end

                            default: begin
                                resp_buf[0]  <= "E";
                                resp_buf[1]  <= "R";
                                resp_buf[2]  <= "R";
                                resp_buf[3]  <= 8'h0A;
                                resp_len     <= 7'd4;
                                resp_idx     <= 7'd0;
                                sending_resp <= 1'b1;
                            end
                        endcase
                        line_len <= 7'd0;
                    end
                end else if (line_len < 7'd78) begin
                    line_buf[line_len] <= rx_data;
                    line_len           <= line_len + 7'd1;
                end
            end
        end
    end

endmodule
