// 60-Class INT16 Streaming Argmax + 1-Register Greedy CTC Collapse & ASCII LUT.
// Matches CwTokenizer / StreamingCtcDecoder in cw_tokenizer.py:
//   0      -> <blank> (no emission)
//   1      -> ' '     (0x20, deduplicated across consecutive word gaps)
//   2..27  -> 'A'..'Z'
//   28..37 -> '0'..'9'
//   38..55 -> CW punctuation (. , ? ' ! / ( ) & : ; = + - _ " $ @)
//   56..59 -> Single-symbol prosigns ("<BK>", "<SK>", "<AS>", "<KN>")
module ctc_greedy_decoder (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               soft_rst,

    // Stream of 60 INT16 logits emitted during Head layer
    input  logic               logit_valid,
    input  logic [5:0]         logit_ch,
    input  logic signed [15:0] logit_val,

    // Pulsed once per STFT frame after all head logits are evaluated
    input  logic               frame_commit,

    // Per-frame argmax diagnostic output & collapsed ASCII character stream
    output logic [5:0]         argmax_id,
    output logic               argmax_valid,
    output logic               burst_active,
    output logic [7:0]         char_out,
    output logic               char_valid
);
    function automatic logic [7:0] token_to_ascii(input logic [5:0] tid);
        if (tid == 6'd1) begin
            token_to_ascii = 8'h20; // ' '
        end else if (tid >= 6'd2 && tid <= 6'd27) begin
            token_to_ascii = 8'h41 + {2'd0, tid} - 8'd2;  // 'A'..'Z'
        end else if (tid >= 6'd28 && tid <= 6'd37) begin
            token_to_ascii = 8'h30 + {2'd0, tid} - 8'd28; // '0'..'9'
        end else begin
            case (tid)
                6'd38:   token_to_ascii = 8'h2E; // '.'
                6'd39:   token_to_ascii = 8'h2C; // ','
                6'd40:   token_to_ascii = 8'h3F; // '?'
                6'd41:   token_to_ascii = 8'h27; // '''
                6'd42:   token_to_ascii = 8'h21; // '!'
                6'd43:   token_to_ascii = 8'h2F; // '/'
                6'd44:   token_to_ascii = 8'h28; // '('
                6'd45:   token_to_ascii = 8'h29; // ')'
                6'd46:   token_to_ascii = 8'h26; // '&'
                6'd47:   token_to_ascii = 8'h3A; // ':'
                6'd48:   token_to_ascii = 8'h3B; // ';'
                6'd49:   token_to_ascii = 8'h3D; // '=' (BT)
                6'd50:   token_to_ascii = 8'h2B; // '+' (AR)
                6'd51:   token_to_ascii = 8'h2D; // '-'
                6'd52:   token_to_ascii = 8'h5F; // '_'
                6'd53:   token_to_ascii = 8'h22; // '"'
                6'd54:   token_to_ascii = 8'h24; // '$'
                6'd55:   token_to_ascii = 8'h40; // '@'
                default: token_to_ascii = 8'h20;
            endcase
        end
    endfunction

    logic signed [15:0] best_val;
    logic [5:0]         best_id;
    logic [5:0]         prev_id;
    logic               last_was_space;
    logic [1:0]         burst_cnt;
    logic [7:0]         burst_q0;
    logic [7:0]         burst_q1;
    logic [7:0]         burst_q2;

    assign burst_active = (burst_cnt != 2'd0);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            best_val       <= $signed(16'h8000);
            best_id        <= 6'd0;
            prev_id        <= 6'h3F;
            last_was_space <= 1'b1;
            burst_cnt      <= 2'd0;
            burst_q0       <= 8'd0;
            burst_q1       <= 8'd0;
            burst_q2       <= 8'd0;
            argmax_id      <= 6'd0;
            argmax_valid   <= 1'b0;
            char_out       <= 8'd0;
            char_valid     <= 1'b0;
        end else if (soft_rst) begin
            best_val       <= $signed(16'h8000);
            best_id        <= 6'd0;
            prev_id        <= 6'h3F;
            last_was_space <= 1'b1;
            burst_cnt      <= 2'd0;
            burst_q0       <= 8'd0;
            burst_q1       <= 8'd0;
            burst_q2       <= 8'd0;
            argmax_id      <= 6'd0;
            argmax_valid   <= 1'b0;
            char_out       <= 8'd0;
            char_valid     <= 1'b0;
        end else begin
            argmax_valid <= 1'b0;
            char_valid   <= 1'b0;

            if (burst_cnt != 2'd0) begin
                char_out   <= burst_q0;
                char_valid <= 1'b1;
                burst_q0   <= burst_q1;
                burst_q1   <= burst_q2;
                burst_q2   <= 8'd0;
                burst_cnt  <= burst_cnt - 2'd1;
            end

            if (logit_valid) begin
                // Strict '>' matches numpy.argmax first-index tie breaking
                if (logit_ch == 6'd0 || logit_val > best_val) begin
                    best_val <= logit_val;
                    best_id  <= logit_ch;
                end
            end

            if (frame_commit) begin
                argmax_id    <= best_id;
                argmax_valid <= 1'b1;
                prev_id      <= best_id;

                if (best_id != prev_id && best_id != 6'd0) begin
                    if (best_id == 6'd1) begin
                        if (!last_was_space) begin
                            char_out       <= 8'h20;
                            char_valid     <= 1'b1;
                            last_was_space <= 1'b1;
                        end
                    end else if (best_id >= 6'd56 && best_id <= 6'd59) begin
                        char_out       <= "<";
                        char_valid     <= 1'b1;
                        last_was_space <= 1'b0;
                        burst_cnt      <= 2'd3;
                        burst_q2       <= ">";
                        case (best_id)
                            6'd56: begin
                                burst_q0 <= "B";
                                burst_q1 <= "K";
                            end
                            6'd57: begin
                                burst_q0 <= "S";
                                burst_q1 <= "K";
                            end
                            6'd58: begin
                                burst_q0 <= "A";
                                burst_q1 <= "S";
                            end
                            default: begin
                                burst_q0 <= "K";
                                burst_q1 <= "N";
                            end
                        endcase
                    end else begin
                        char_out       <= token_to_ascii(best_id);
                        char_valid     <= 1'b1;
                        last_was_space <= 1'b0;
                    end
                end
            end
        end
    end

endmodule
