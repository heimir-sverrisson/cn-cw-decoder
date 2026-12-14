// Table-driven 8-Lane INT8 Causal Dilated TCN + Greedy CTC Hardware Core.
// Fully pipelined M9K-address, M9K-output, and 18x18 DSP-input registers for
// clean 50 MHz timing closure across all MAX 10 temperature corners.
module cw_tcn_core #(
    parameter BANK0_HEX = "rom/weights_bank0_64b.hex",
    parameter BANK1_HEX = "rom/weights_bank1_64b.hex",
    parameter BIAS_HEX  = "rom/bias_i32.hex",
    parameter MULT_HEX  = "rom/mult_i16.hex",
    parameter DESC_HEX  = "rom/layer_desc.hex"
) (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               soft_rst,

    // 16-bin quantized INT8 STFT input vector (packed as 2x 64-bit words)
    input  logic [63:0]        stft_vec_lo,
    input  logic [63:0]        stft_vec_hi,
    input  logic               stft_valid,

    // Status & decoded output stream
    output logic               busy,
    output logic               frame_done,
    output logic [5:0]         argmax_id,
    output logic [7:0]         char_out,
    output logic               char_valid,

    // Optional per-channel head INT16 logit tap for bit-exact verification
    output logic               head_logit_valid,
    output logic [5:0]         head_logit_ch,
    output logic signed [15:0] head_logit_val
);
    typedef enum logic [4:0] {
        S_IDLE          = 5'd0,
        S_DESC_WAIT     = 5'd1,
        S_DESC_LATCH    = 5'd2,
        S_DW_BIAS_WAIT  = 5'd3,
        S_DW_BIAS_LATCH = 5'd4,
        S_DW_TAP_PREP   = 5'd5,
        S_DW_MAC_WAIT   = 5'd6,
        S_DW_MAC_PIPE   = 5'd7,
        S_DW_MAC_ACC    = 5'd8,
        S_DW_REQ_LOAD   = 5'd9,
        S_DW_REQ_MUL    = 5'd10,
        S_DW_REQ_SHIFT  = 5'd11,
        S_DW_REQ_CLAMP  = 5'd12,
        S_DN_BIAS_WAIT  = 5'd13,
        S_DN_BIAS_LATCH = 5'd14,
        S_DN_TAP_PREP   = 5'd15,
        S_DN_MAC_WAIT   = 5'd16,
        S_DN_MAC_PIPE   = 5'd17,
        S_DN_MAC_ACC    = 5'd18,
        S_DN_REQ_LOAD   = 5'd19,
        S_DN_REQ_MUL    = 5'd20,
        S_DN_REQ_SHIFT  = 5'd21,
        S_DN_REQ_CLAMP  = 5'd22,
        S_LAYER_WB      = 5'd23
    } state_t;

    state_t state;

    // 3 architectural 64-byte activation buffers (+1 spare slot for 2-bit idx)
    logic [63:0] vbuf        [0:3][0:7];
    logic [63:0] scratch_dst [0:7];

    // Per-layer circular FIFO write pointers (0..1023) & post-reset frame count
    logic [9:0]  wr_ptrs [0:31];
    logic [10:0] frames_seen;

    // Sequencer indices and active 128-bit micro-instruction register
    logic [4:0]   layer_idx;
    logic [127:0] desc_reg;
    logic [15:0]  w_ptr;
    logic [9:0]   cur_wp;
    logic [3:0]   sl_idx;
    logic [3:0]   ln_idx;
    logic [3:0]   wk_idx;
    logic [7:0]   co_idx;
    logic [3:0]   wb_sl;
    logic         frame_commit_pulse;

    // Depthwise 8-channel accumulators & cached dyadic multipliers
    logic signed [31:0] acc_lanes [0:7];
    logic signed [15:0] dw_mults  [0:7];

    // Dense single-channel accumulator & cached dyadic multiplier
    logic signed [31:0] dn_acc;
    logic signed [15:0] dn_mult;

    // Registered causal tap slot/flags & registered M9K output pipeline words
    logic [9:0]  tap_slot_q;
    logic        tap_zero_q;
    logic        tap_is_cur_q;
    logic        use_cur_q;
    logic [63:0] cur_word_q;
    logic [63:0] mac_w_q;
    logic [63:0] mac_x_q;

    // Registered inputs feeding the 32x16 DSP requantizer
    logic signed [31:0] req_acc_q;
    logic signed [15:0] req_mult_q;
    logic signed [7:0]  req_res_q;

    // Unpack active 128-bit LayerDescriptor fields
    wire        d_is_depthwise = desc_reg[126];
    wire        d_has_fifo     = desc_reg[125];
    wire        d_has_res      = desc_reg[124];
    wire        d_relu         = desc_reg[123];
    wire        d_is_head      = desc_reg[122];
    wire [1:0]  d_src_buf      = desc_reg[121:120];
    wire [1:0]  d_dst_buf      = desc_reg[119:118];
    wire [1:0]  d_res_buf      = desc_reg[117:116];
    wire [3:0]  d_in_slices    = desc_reg[115:112];
    wire [7:0]  d_out_ch       = desc_reg[111:104];
    wire [3:0]  d_kernel_size  = desc_reg[103:100];
    wire [7:0]  d_dilation     = desc_reg[99:92];
    wire [5:0]  d_shift        = desc_reg[91:86];
    wire [5:0]  d_res_shift    = desc_reg[85:80];
    wire [15:0] d_res_mult     = desc_reg[79:64];
    wire [11:0] d_bias_base    = desc_reg[47:36];
    wire [11:0] d_fifo_base    = desc_reg[35:24];
    wire [11:0] d_fifo_depth   = desc_reg[23:12];

    // -----------------------------------------------------------------------
    // Unified ROM Submodule
    // -----------------------------------------------------------------------
    logic [13:0]  rom_w_addr;
    logic [63:0]  rom_w_rdata;
    logic [10:0]  rom_bm_addr;
    logic [31:0]  rom_bias_rdata;
    logic [15:0]  rom_mult_rdata;
    logic [127:0] rom_desc_rdata;

    assign rom_w_addr = w_ptr[13:0];
    assign rom_bm_addr = d_is_depthwise
        ? (d_bias_base[10:0] + {4'd0, sl_idx, ln_idx[2:0]})
        : (d_bias_base[10:0] + {3'd0, co_idx});

    tcn_roms #(
        .BANK0_HEX (BANK0_HEX),
        .BANK1_HEX (BANK1_HEX),
        .BIAS_HEX  (BIAS_HEX),
        .MULT_HEX  (MULT_HEX),
        .DESC_HEX  (DESC_HEX)
    ) u_roms (
        .clk        (clk),
        .w_addr     (rom_w_addr),
        .w_rdata    (rom_w_rdata),
        .bm_addr    (rom_bm_addr),
        .bias_rdata (rom_bias_rdata),
        .mult_rdata (rom_mult_rdata),
        .desc_addr  (layer_idx),
        .desc_rdata (rom_desc_rdata)
    );

    // -----------------------------------------------------------------------
    // Circular Delay-Line Arena Submodule & Registered Tap Addressing
    // -----------------------------------------------------------------------
    logic [11:0] comb_tap_rev;
    logic [11:0] comb_tap_lag;
    logic [11:0] comb_wp_ext;
    logic [11:0] comb_fifo_off;
    logic [9:0]  comb_tap_slot;
    logic        comb_tap_zero;
    logic        comb_tap_is_cur;

    logic [12:0] arena_rd_addr;
    logic [63:0] arena_rdata;
    logic        arena_wr_en;
    logic [9:0]  arena_wr_slot;
    logic [12:0] arena_wr_addr;
    logic [63:0] arena_wr_data;

    always_comb begin
        comb_tap_rev = {8'd0, d_kernel_size} - 12'd1 - {8'd0, wk_idx};
        comb_tap_lag = {8'd0, comb_tap_rev[3:0]} * {4'd0, d_dilation};
        comb_wp_ext  = {2'd0, cur_wp};
        if (comb_wp_ext >= comb_tap_lag) begin
            comb_fifo_off = comb_wp_ext - comb_tap_lag;
        end else begin
            comb_fifo_off = comb_wp_ext + d_fifo_depth - comb_tap_lag;
        end
        comb_tap_slot   = d_fifo_base[9:0] + comb_fifo_off[9:0];
        comb_tap_zero   = (comb_tap_lag > {1'b0, frames_seen});
        comb_tap_is_cur = (comb_tap_lag == 12'd0) || !d_has_fifo;

        // Driven purely from flip-flops into the 64-M9K arena!
        arena_rd_addr = {tap_slot_q, sl_idx[2:0]};

        arena_wr_en   = (state == S_LAYER_WB) && d_has_fifo;
        arena_wr_slot = d_fifo_base[9:0] + cur_wp;
        arena_wr_addr = {arena_wr_slot, wb_sl[2:0]};
        arena_wr_data = vbuf[d_src_buf][wb_sl[2:0]];
    end

    tcn_fifo_arena u_arena (
        .clk          (clk),
        .wr_en        (arena_wr_en),
        .wr_addr      (arena_wr_addr),
        .wr_data      (arena_wr_data),
        .rd_addr      (arena_rd_addr),
        .rd_zero_mask (tap_zero_q),
        .rd_data      (arena_rdata)
    );

    // -----------------------------------------------------------------------
    // 8-Lane INT8 MAC + Pipelined Requantizer Submodule
    // -----------------------------------------------------------------------
    logic [127:0]       lane_prods_packed;
    logic signed [31:0] lane_prods_s32 [0:7];
    logic signed [31:0] dot8_sum;
    logic               req_mul_en;
    logic               req_shift_en;
    logic [7:0]         quant_i8_out;
    logic signed [15:0] head_i16_out;

    always_comb begin
        for (int g = 0; g < 8; g = g + 1) begin
            lane_prods_s32[g] = $signed({
                {16{lane_prods_packed[16*g + 15]}},
                lane_prods_packed[16*g +: 16]
            });
        end
        req_mul_en   = (state == S_DW_REQ_MUL) || (state == S_DN_REQ_MUL);
        req_shift_en = (state == S_DW_REQ_SHIFT) || (state == S_DN_REQ_SHIFT);
    end

    tcn_mac8_engine u_mac8 (
        .clk               (clk),
        .w_word            (mac_w_q),
        .x_word            (mac_x_q),
        .lane_prods_packed (lane_prods_packed),
        .dot8_sum          (dot8_sum),
        .mul_en            (req_mul_en),
        .acc_in            (req_acc_q),
        .mult_in           (req_mult_q),
        .res_sample_in     (req_res_q),
        .res_mult_in       (d_res_mult),
        .shift_en          (req_shift_en),
        .shift_in          (d_shift),
        .res_shift_in      (d_res_shift),
        .has_res_in        (!d_is_depthwise && d_has_res),
        .relu_in           (d_relu),
        .quant_i8_out      (quant_i8_out),
        .head_i16_out      (head_i16_out)
    );

    // -----------------------------------------------------------------------
    // 56-Class Streaming Argmax + Greedy CTC Collapse Submodule
    // -----------------------------------------------------------------------
    ctc_greedy_decoder u_ctc (
        .clk          (clk),
        .rst_n        (rst_n),
        .soft_rst     (soft_rst),
        .logit_valid  (head_logit_valid),
        .logit_ch     (head_logit_ch),
        .logit_val    (head_logit_val),
        .frame_commit (frame_commit_pulse),
        .argmax_id    (argmax_id),
        .argmax_valid (frame_done),
        .char_out     (char_out),
        .char_valid   (char_valid)
    );

    assign busy = (state != S_IDLE) || frame_commit_pulse || frame_done;

    /* verilator lint_off UNUSEDSIGNAL */
    wire unused_bits = &{
        1'b0,
        desc_reg[127],
        desc_reg[63:48],
        desc_reg[11:0],
        d_bias_base[11],
        d_fifo_base[11:10],
        w_ptr[15:14],
        comb_tap_rev[11:4],
        comb_fifo_off[11:10],
        ln_idx[3],
        wb_sl[3],
        co_idx[7:6]
    };
    /* verilator lint_on UNUSEDSIGNAL */

    // Pure data pipeline registers without async reset
    always_ff @(posedge clk) begin
        mac_w_q <= rom_w_rdata;
        mac_x_q <= use_cur_q ? cur_word_q : arena_rdata;
        if (state == S_DW_REQ_LOAD) begin
            req_acc_q  <= acc_lanes[ln_idx[2:0]];
            req_mult_q <= dw_mults[ln_idx[2:0]];
            req_res_q  <= 8'sd0;
        end else if (state == S_DN_REQ_LOAD) begin
            req_acc_q  <= dn_acc;
            req_mult_q <= dn_mult;
            req_res_q  <= $signed(
                vbuf[d_res_buf][co_idx[5:3]][8*co_idx[2:0] +: 8]
            );
        end
    end

    // -----------------------------------------------------------------------
    // Micro-Sequencer Control FSM
    // -----------------------------------------------------------------------
    integer k;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state              <= S_IDLE;
            frames_seen        <= 11'd0;
            layer_idx          <= 5'd0;
            desc_reg           <= 128'd0;
            w_ptr              <= 16'd0;
            cur_wp             <= 10'd0;
            sl_idx             <= 4'd0;
            ln_idx             <= 4'd0;
            wk_idx             <= 4'd0;
            co_idx             <= 8'd0;
            wb_sl              <= 4'd0;
            frame_commit_pulse <= 1'b0;
            dn_acc             <= 32'sd0;
            dn_mult            <= 16'sd0;
            tap_slot_q         <= 10'd0;
            tap_zero_q         <= 1'b0;
            tap_is_cur_q       <= 1'b0;
            use_cur_q          <= 1'b0;
            cur_word_q         <= 64'd0;
            head_logit_valid   <= 1'b0;
            head_logit_ch      <= 6'd0;
            head_logit_val     <= 16'sd0;
            for (k = 0; k < 32; k = k + 1) begin
                wr_ptrs[k] <= 10'd0;
            end
            for (k = 0; k < 8; k = k + 1) begin
                acc_lanes[k]   <= 32'sd0;
                dw_mults[k]    <= 16'sd0;
                scratch_dst[k] <= 64'd0;
                vbuf[0][k]     <= 64'd0;
                vbuf[1][k]     <= 64'd0;
                vbuf[2][k]     <= 64'd0;
                vbuf[3][k]     <= 64'd0;
            end
        end else if (soft_rst) begin
            state              <= S_IDLE;
            frames_seen        <= 11'd0;
            layer_idx          <= 5'd0;
            frame_commit_pulse <= 1'b0;
            head_logit_valid   <= 1'b0;
            for (k = 0; k < 32; k = k + 1) begin
                wr_ptrs[k] <= 10'd0;
            end
            for (k = 0; k < 8; k = k + 1) begin
                scratch_dst[k] <= 64'd0;
                vbuf[0][k]     <= 64'd0;
                vbuf[1][k]     <= 64'd0;
                vbuf[2][k]     <= 64'd0;
                vbuf[3][k]     <= 64'd0;
            end
        end else begin
            head_logit_valid   <= 1'b0;
            frame_commit_pulse <= 1'b0;

            case (state)
                S_IDLE: begin
                    if (stft_valid) begin
                        vbuf[0][0] <= stft_vec_lo;
                        vbuf[0][1] <= stft_vec_hi;
                        for (k = 2; k < 8; k = k + 1) begin
                            vbuf[0][k] <= 64'd0;
                        end
                        layer_idx <= 5'd0;
                        state     <= S_DESC_WAIT;
                    end
                end

                S_DESC_WAIT: begin
                    state <= S_DESC_LATCH;
                end

                S_DESC_LATCH: begin
                    if (!rom_desc_rdata[127]) begin
                        if (frames_seen < 11'd1024) begin
                            frames_seen <= frames_seen + 11'd1;
                        end
                        frame_commit_pulse <= 1'b1;
                        state              <= S_IDLE;
                    end else begin
                        desc_reg <= rom_desc_rdata;
                        w_ptr    <= rom_desc_rdata[63:48];
                        cur_wp   <= wr_ptrs[layer_idx];
                        for (k = 0; k < 8; k = k + 1) begin
                            scratch_dst[k] <= 64'd0;
                        end
                        if (rom_desc_rdata[126]) begin
                            sl_idx <= 4'd0;
                            ln_idx <= 4'd0;
                            state  <= S_DW_BIAS_WAIT;
                        end else begin
                            co_idx <= 8'd0;
                            state  <= S_DN_BIAS_WAIT;
                        end
                    end
                end

                // -----------------------------------------------------------
                // Depthwise Convolution Execution
                // -----------------------------------------------------------
                S_DW_BIAS_WAIT: begin
                    state <= S_DW_BIAS_LATCH;
                end

                S_DW_BIAS_LATCH: begin
                    acc_lanes[ln_idx[2:0]] <= $signed(rom_bias_rdata);
                    dw_mults[ln_idx[2:0]]  <= $signed(rom_mult_rdata);
                    if (ln_idx == 4'd7) begin
                        wk_idx <= 4'd0;
                        state  <= S_DW_TAP_PREP;
                    end else begin
                        ln_idx <= ln_idx + 4'd1;
                        state  <= S_DW_BIAS_WAIT;
                    end
                end

                S_DW_TAP_PREP: begin
                    tap_slot_q   <= comb_tap_slot;
                    tap_zero_q   <= comb_tap_zero;
                    tap_is_cur_q <= comb_tap_is_cur;
                    state        <= S_DW_MAC_WAIT;
                end

                S_DW_MAC_WAIT: begin
                    use_cur_q  <= tap_is_cur_q;
                    cur_word_q <= vbuf[d_src_buf][sl_idx[2:0]];
                    w_ptr      <= w_ptr + 16'd1;
                    state      <= S_DW_MAC_PIPE;
                end

                S_DW_MAC_PIPE: begin
                    state <= S_DW_MAC_ACC;
                end

                S_DW_MAC_ACC: begin
                    for (k = 0; k < 8; k = k + 1) begin
                        acc_lanes[k] <= acc_lanes[k] + lane_prods_s32[k];
                    end
                    if (wk_idx + 4'd1 >= d_kernel_size) begin
                        ln_idx <= 4'd0;
                        state  <= S_DW_REQ_LOAD;
                    end else begin
                        wk_idx <= wk_idx + 4'd1;
                        state  <= S_DW_TAP_PREP;
                    end
                end

                S_DW_REQ_LOAD: begin
                    state <= S_DW_REQ_MUL;
                end

                S_DW_REQ_MUL: begin
                    state <= S_DW_REQ_SHIFT;
                end

                S_DW_REQ_SHIFT: begin
                    state <= S_DW_REQ_CLAMP;
                end

                S_DW_REQ_CLAMP: begin
                    scratch_dst[sl_idx[2:0]][8*ln_idx[2:0] +: 8] <=
                        quant_i8_out;
                    if (ln_idx == 4'd7) begin
                        if (sl_idx + 4'd1 >= d_in_slices) begin
                            wb_sl <= 4'd0;
                            state <= S_LAYER_WB;
                        end else begin
                            sl_idx <= sl_idx + 4'd1;
                            ln_idx <= 4'd0;
                            state  <= S_DW_BIAS_WAIT;
                        end
                    end else begin
                        ln_idx <= ln_idx + 4'd1;
                        state  <= S_DW_REQ_LOAD;
                    end
                end

                // -----------------------------------------------------------
                // Dense / Pointwise / Head Convolution Execution
                // -----------------------------------------------------------
                S_DN_BIAS_WAIT: begin
                    state <= S_DN_BIAS_LATCH;
                end

                S_DN_BIAS_LATCH: begin
                    dn_acc  <= $signed(rom_bias_rdata);
                    dn_mult <= $signed(rom_mult_rdata);
                    wk_idx  <= 4'd0;
                    sl_idx  <= 4'd0;
                    state   <= S_DN_TAP_PREP;
                end

                S_DN_TAP_PREP: begin
                    tap_slot_q   <= comb_tap_slot;
                    tap_zero_q   <= comb_tap_zero;
                    tap_is_cur_q <= comb_tap_is_cur;
                    state        <= S_DN_MAC_WAIT;
                end

                S_DN_MAC_WAIT: begin
                    use_cur_q  <= tap_is_cur_q;
                    cur_word_q <= vbuf[d_src_buf][sl_idx[2:0]];
                    w_ptr      <= w_ptr + 16'd1;
                    state      <= S_DN_MAC_PIPE;
                end

                S_DN_MAC_PIPE: begin
                    state <= S_DN_MAC_ACC;
                end

                S_DN_MAC_ACC: begin
                    dn_acc <= dn_acc + dot8_sum;
                    if (sl_idx + 4'd1 < d_in_slices) begin
                        sl_idx <= sl_idx + 4'd1;
                        state  <= S_DN_MAC_WAIT;
                    end else begin
                        sl_idx <= 4'd0;
                        if (wk_idx + 4'd1 < d_kernel_size) begin
                            wk_idx <= wk_idx + 4'd1;
                            state  <= S_DN_TAP_PREP;
                        end else begin
                            state <= S_DN_REQ_LOAD;
                        end
                    end
                end

                S_DN_REQ_LOAD: begin
                    state <= S_DN_REQ_MUL;
                end

                S_DN_REQ_MUL: begin
                    state <= S_DN_REQ_SHIFT;
                end

                S_DN_REQ_SHIFT: begin
                    state <= S_DN_REQ_CLAMP;
                end

                S_DN_REQ_CLAMP: begin
                    if (d_is_head) begin
                        head_logit_valid <= 1'b1;
                        head_logit_ch    <= co_idx[5:0];
                        head_logit_val   <= head_i16_out;
                    end else begin
                        scratch_dst[co_idx[5:3]][8*co_idx[2:0] +: 8] <=
                            quant_i8_out;
                    end

                    if (co_idx + 8'd1 < d_out_ch) begin
                        co_idx <= co_idx + 8'd1;
                        state  <= S_DN_BIAS_WAIT;
                    end else begin
                        wb_sl <= 4'd0;
                        state <= S_LAYER_WB;
                    end
                end

                // -----------------------------------------------------------
                // Layer Writeback: Push cur_in to FIFO & Commit scratch_dst
                // -----------------------------------------------------------
                S_LAYER_WB: begin
                    if (!d_is_head) begin
                        vbuf[d_dst_buf][wb_sl[2:0]] <=
                            scratch_dst[wb_sl[2:0]];
                    end

                    if (wb_sl == 4'd7) begin
                        if (d_has_fifo) begin
                            if (({2'd0, cur_wp} + 12'd1) >= d_fifo_depth) begin
                                wr_ptrs[layer_idx] <= 10'd0;
                            end else begin
                                wr_ptrs[layer_idx] <= cur_wp + 10'd1;
                            end
                        end

                        if (layer_idx == 5'd31) begin
                            if (frames_seen < 11'd1024) begin
                                frames_seen <= frames_seen + 11'd1;
                            end
                            frame_commit_pulse <= 1'b1;
                            state              <= S_IDLE;
                        end else begin
                            layer_idx <= layer_idx + 5'd1;
                            state     <= S_DESC_WAIT;
                        end
                    end else begin
                        wb_sl <= wb_sl + 4'd1;
                    end
                end

                default: begin
                    state <= S_IDLE;
                end
            endcase
        end
    end

endmodule
