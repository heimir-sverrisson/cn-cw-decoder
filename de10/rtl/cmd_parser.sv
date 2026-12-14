// Ctrl-D-safe ASCII command parser for JTAG-UART bring-up and CW TCN streaming.
// Commands:
//   "P\n"                -> replies "OK DE10 CW\n"
//   "R\n"                -> pulses soft_rst, replies "OK RST\n"
//   "M <text>\n"         -> pushes <text> to marquee, replies "> <text>\n"
//   "F <32 hex chars>\n" -> feeds 16x int8 STFT frame into cw_tcn_core and,
//                           upon tcn_frame_done, replies either:
//                             "F_OK <PK>\n"          (no new CTC character)
//                             "F_OK <PK> <HH> <C>\n" (decoded character <C>)
//   "A <4 hex chars>\n"  -> emits 1x int16 PCM sample
module cmd_parser (
    input  logic        clk,
    input  logic        rst_n,

    // Incoming JTAG-UART RX byte stream (with backpressure while TCN busy)
    input  logic [7:0]  rx_data,
    input  logic        rx_valid,
    output logic        rx_ready,

    // Outgoing JTAG-UART TX byte stream
    output logic [7:0]  tx_data,
    output logic        tx_valid,
    input  logic        tx_ready,

    // Downstream character & frame completion stream from cw_tcn_core
    input  logic        tcn_frame_done,
    input  logic [7:0]  dec_char_in,
    input  logic        dec_char_valid,

    // Control & streaming outputs
    output logic        soft_rst,
    output logic [7:0]  marquee_char,
    output logic        marquee_valid,
    output logic [63:0] stft_vec_lo,
    output logic [63:0] stft_vec_hi,
    output logic        stft_valid,
    output logic [6:0]  stft_peak_level,
    output logic [15:0] pcm_sample,
    output logic        pcm_valid
);
    logic [7:0] line_buf [0:63];
    logic [5:0] line_len;

    // Reply message ROM buffer (up to 64 bytes per response)
    logic [7:0] resp_buf [0:63];
    logic [6:0] resp_len;
    logic [6:0] resp_idx;
    logic       sending_resp;

    // Pending "F <32hex>" acknowledgment waiting for cw_tcn_core completion
    logic       pending_f_ack;
    logic [6:0] pending_f_peak;

    // Fallback single-char queue for autonomous PCM/ADC mode (Phases F4/F5)
    logic [7:0] pending_dec_char;
    logic       has_pending_dec;

    // Pause draining JTAG-UART RX FIFO while TCN is processing a frame or TX
    // response buffer is still draining so pipelined host bursts never collide.
    assign rx_ready = !pending_f_ack && !sending_resp;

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

    // Marquee pushing state for "M <text>" command
    logic       pushing_m;
    logic [5:0] m_idx;
    logic [5:0] m_end;

    integer i;
    logic [7:0]  comb_stft_bytes [0:15];
    logic [63:0] comb_stft_lo;
    logic [63:0] comb_stft_hi;
    logic [6:0]  comb_max_bin;
    logic [15:0] comb_pcm;

    always_comb begin
        comb_max_bin = 7'd0;
        for (int k = 0; k < 16; k = k + 1) begin
            comb_stft_bytes[k] = {
                hex_nibble(line_buf[2 + 2*k]),
                hex_nibble(line_buf[3 + 2*k])
            };
            if (!comb_stft_bytes[k][7]
                && comb_stft_bytes[k][6:0] > comb_max_bin) begin
                comb_max_bin = comb_stft_bytes[k][6:0];
            end
        end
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
        comb_pcm = {
            hex_nibble(line_buf[2]),
            hex_nibble(line_buf[3]),
            hex_nibble(line_buf[4]),
            hex_nibble(line_buf[5])
        };
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            line_len         <= 6'd0;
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
            pcm_sample       <= 16'd0;
            pcm_valid        <= 1'b0;
            pushing_m        <= 1'b0;
            m_idx            <= 6'd0;
            m_end            <= 6'd0;
            pending_dec_char <= 8'd0;
            has_pending_dec  <= 1'b0;
        end else begin
            tx_valid      <= 1'b0;
            soft_rst      <= 1'b0;
            marquee_valid <= 1'b0;
            stft_valid    <= 1'b0;
            pcm_valid     <= 1'b0;

            // Scroll newly decoded CW characters onto 7-seg marquee
            if (dec_char_valid) begin
                marquee_char  <= dec_char_in;
                marquee_valid <= 1'b1;
            end else if (pushing_m) begin
                if (m_idx < m_end) begin
                    marquee_char  <= line_buf[m_idx];
                    marquee_valid <= 1'b1;
                    m_idx         <= m_idx + 6'd1;
                end else begin
                    pushing_m <= 1'b0;
                end
            end

            // Complete pending "F <32hex>" request when cw_tcn_core finishes
            if (tcn_frame_done) begin
                if (pending_f_ack) begin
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
                end else if (dec_char_valid) begin
                    pending_dec_char <= dec_char_in;
                    has_pending_dec  <= 1'b1;
                end
            end

            // Drain response buffer or autonomous "D <HH> <C>\n" line to TX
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
            end else if (has_pending_dec && !tcn_frame_done) begin
                resp_buf[0]     <= "D";
                resp_buf[1]     <= " ";
                resp_buf[2]     <= nibble_to_hex(pending_dec_char[7:4]);
                resp_buf[3]     <= nibble_to_hex(pending_dec_char[3:0]);
                resp_buf[4]     <= " ";
                resp_buf[5]     <= pending_dec_char;
                resp_buf[6]     <= 8'h0A;
                resp_len        <= 7'd7;
                resp_idx        <= 7'd0;
                sending_resp    <= 1'b1;
                has_pending_dec <= 1'b0;
            end

            // Accumulate RX characters until CR or LF
            if (rx_valid) begin
                if (rx_data == 8'h0A || rx_data == 8'h0D) begin
                    if (line_len > 6'd0) begin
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
                                has_pending_dec <= 1'b0;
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
                                if (line_len > 6'd2) begin
                                    for (i = 0; i < 60; i = i + 1) begin
                                        if (i + 2 < int'(line_len)) begin
                                            resp_buf[i + 2] <= line_buf[i + 2];
                                        end
                                    end
                                    resp_buf[line_len] <= 8'h0A;
                                    resp_len           <= {1'b0, line_len} + 7'd1;
                                    m_idx              <= 6'd2;
                                    m_end              <= line_len;
                                    pushing_m          <= 1'b1;
                                end else begin
                                    resp_buf[2] <= 8'h0A;
                                    resp_len    <= 7'd3;
                                end
                                resp_idx     <= 7'd0;
                                sending_resp <= 1'b1;
                            end

                            "F", "f": begin
                                // "F <32 hex>" -> offset 2..33
                                if (line_len >= 6'd34) begin
                                    stft_vec_lo     <= comb_stft_lo;
                                    stft_vec_hi     <= comb_stft_hi;
                                    stft_valid      <= 1'b1;
                                    stft_peak_level <= comb_max_bin;
                                    pending_f_ack   <= 1'b1;
                                    pending_f_peak  <= comb_max_bin;
                                end
                            end

                            "A", "a": begin
                                if (line_len >= 6'd6) begin
                                    pcm_sample <= comb_pcm;
                                    pcm_valid  <= 1'b1;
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
                        line_len <= 6'd0;
                    end
                end else if (line_len < 6'd62) begin
                    line_buf[line_len] <= rx_data;
                    line_len           <= line_len + 6'd1;
                end
            end
        end
    end

endmodule
