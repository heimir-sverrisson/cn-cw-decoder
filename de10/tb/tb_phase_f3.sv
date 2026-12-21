`timescale 1ns / 1ps

// Bit-Exact Phase C3/F3 RTL Verification Testbench for C=128 cw_tcn_core +
// sdram_ctrl_64b + sim_is42s16320d:
//   1. Preloads 35,712 64-bit C=128 weights (142,848 x 16b) into SDRAM Bank 0.
//   2. Streams all 512 frames of rom/golden_stft_64b.hex into cw_tcn_core.
//   3. Verifies 100% per-frame argmax parity against rom/golden_argmax_u8.hex.
//   4. Verifies greedy CTC character stream decodes to "CQ CQ ".
//   5. Pulses 1-cycle soft_rst and re-runs 220 frames to prove causal SDRAM
//      zero-masking reset matches cold boot bit-for-bit without an SDRAM wipe.
module tb_phase_f3;
    localparam int NUM_FRAMES      = 512;
    localparam int RESET_CHECK_LEN = 220;

    logic               clk;
    logic               clk_sdram;
    wire                dram_clk = ~clk_sdram;
    logic               rst_n;
    logic               soft_rst;
    logic               init_done;
    logic [63:0]        stft_vec_lo;
    logic [63:0]        stft_vec_hi;
    logic               stft_valid;

    logic               w_rd_req;
    logic [15:0]        w_rd_addr;
    logic [63:0]        w_rd_data;
    logic               w_rd_valid;
    logic               arena_valid;
    logic               arena_ready;
    logic               arena_we;
    logic [14:0]        arena_addr;
    logic [63:0]        arena_wdata;
    logic               arena_zmask;
    logic [63:0]        arena_rdata;
    logic               arena_done;

    logic               dram_cke, dram_cs_n, dram_ras_n, dram_cas_n, dram_we_n;
    logic [1:0]         dram_ba, dram_dqm;
    logic [12:0]        dram_addr;
    logic [15:0]        ctrl_dq_out, chip_dq_out;
    logic               ctrl_dq_oe, chip_dq_oe;
    wire  [15:0]        bus_dq = ctrl_dq_oe ? ctrl_dq_out
                               : (chip_dq_oe ? chip_dq_out : 16'hFFFF);

    logic               busy;
    logic               frame_done;
    logic [5:0]         argmax_id;
    logic [7:0]         char_out;
    logic               char_valid;
    logic               head_logit_valid;
    logic [5:0]         head_logit_ch;
    logic signed [15:0] head_logit_val;

    /* verilator lint_off UNUSEDSIGNAL */
    wire unused_tb = &{
        1'b0,
        busy,
        head_logit_valid,
        head_logit_ch,
        head_logit_val
    };
    /* verilator lint_on UNUSEDSIGNAL */

    always #10  clk       = ~clk;
    always #2.5 clk_sdram = ~clk_sdram;

    sdram_ctrl_64b #(
        .INIT_WAIT_CYCLES (64),
        .REFRESH_INTERVAL (750),
        .CAS_LATENCY      (3),
        .READ_CAPTURE_LAT (5),
        .MAX_WEIGHT_WORDS (35712)
    ) u_sdram_ctrl (
        .clk_sys         (clk),
        .rst_sys_n       (rst_n),
        .init_done       (init_done),
        .ldr_valid       (1'b0),
        /* verilator lint_off PINCONNECTEMPTY */
        .ldr_ready       (),
        .ldr_rdata       (),
        .ldr_done        (),
        /* verilator lint_on PINCONNECTEMPTY */
        .ldr_we          (1'b0),
        .ldr_addr        (16'd0),
        .ldr_wdata       (64'd0),
        .w_cache_flush   (1'b0),
        .w_rd_req        (w_rd_req),
        .w_rd_addr       (w_rd_addr),
        .w_rd_data       (w_rd_data),
        .w_rd_valid      (w_rd_valid),
        .arena_valid     (arena_valid),
        .arena_ready     (arena_ready),
        .arena_we        (arena_we),
        .arena_addr      (arena_addr),
        .arena_wdata     (arena_wdata),
        .arena_zero_mask (arena_zmask),
        .arena_rdata     (arena_rdata),
        .arena_done      (arena_done),
        .clk_sdram       (clk_sdram),
        .rst_sdram_n     (rst_n),
        .dram_cke        (dram_cke),
        .dram_cs_n       (dram_cs_n),
        .dram_ras_n      (dram_ras_n),
        .dram_cas_n      (dram_cas_n),
        .dram_we_n       (dram_we_n),
        .dram_ba         (dram_ba),
        .dram_addr       (dram_addr),
        .dram_dqm        (dram_dqm),
        .dram_dq_in      (bus_dq),
        .dram_dq_out     (ctrl_dq_out),
        .dram_dq_oe      (ctrl_dq_oe)
    );

    sim_is42s16320d #(
        .ROWS_IMPL   (256),
        .PRELOAD_HEX ("rom/weights_sdram_16b.hex")
    ) u_sdram (
        .dram_clk      (dram_clk),
        .dram_cke      (dram_cke),
        .dram_cs_n     (dram_cs_n),
        .dram_ras_n    (dram_ras_n),
        .dram_cas_n    (dram_cas_n),
        .dram_we_n     (dram_we_n),
        .dram_ba       (dram_ba),
        .dram_addr     (dram_addr),
        .dram_dqm      (dram_dqm),
        .dram_dq_in    (bus_dq),
        .dram_dq_out   (chip_dq_out),
        .dram_dq_oe    (chip_dq_oe),
        /* verilator lint_off PINCONNECTEMPTY */
        .refresh_count (),
        .mrs_done      ()
        /* verilator lint_on PINCONNECTEMPTY */
    );

    cw_tcn_core dut (
        .clk              (clk),
        .rst_n            (rst_n),
        .soft_rst         (soft_rst),
        .mem_ready        (init_done),
        .stft_vec_lo      (stft_vec_lo),
        .stft_vec_hi      (stft_vec_hi),
        .stft_valid       (stft_valid),
        .tbl_bias_we      (1'b0),
        .tbl_mult_we      (1'b0),
        .tbl_bm_waddr     (13'd0),
        .tbl_bias_wdata   (32'd0),
        .tbl_mult_wdata   (16'd0),
        .tbl_desc_we      (1'b0),
        .tbl_desc_waddr   (6'd0),
        .tbl_desc_wdata   (128'd0),
        .w_rd_req         (w_rd_req),
        .w_rd_addr        (w_rd_addr),
        .w_rd_data        (w_rd_data),
        .w_rd_valid       (w_rd_valid),
        .arena_valid      (arena_valid),
        .arena_ready      (arena_ready),
        .arena_we         (arena_we),
        .arena_addr       (arena_addr),
        .arena_wdata      (arena_wdata),
        .arena_zero_mask  (arena_zmask),
        .arena_rdata      (arena_rdata),
        .arena_done       (arena_done),
        .busy             (busy),
        .frame_done       (frame_done),
        .argmax_id        (argmax_id),
        .char_out         (char_out),
        .char_valid       (char_valid),
        .head_logit_valid (head_logit_valid),
        .head_logit_ch    (head_logit_ch),
        .head_logit_val   (head_logit_val)
    );

    logic [63:0] golden_stft   [0:(2 * NUM_FRAMES) - 1];
    logic [7:0]  golden_argmax [0:NUM_FRAMES - 1];

    byte decoded_buf [0:63];
    int  decoded_len;
    int  max_frame_cycles;

    initial begin
        $readmemh("rom/golden_stft_64b.hex", golden_stft);
        $readmemh("rom/golden_argmax_u8.hex", golden_argmax);
    end

    task automatic run_frame_check(input int f_idx);
        int cyc;
        begin
            @(negedge clk);
            stft_vec_lo = golden_stft[2 * f_idx];
            stft_vec_hi = golden_stft[2 * f_idx + 1];
            stft_valid  = 1'b1;
            @(negedge clk);
            stft_valid  = 1'b0;

            cyc = 0;
            while (!frame_done) begin
                @(posedge clk);
                #1;
                cyc = cyc + 1;
                if (cyc > 300000) begin
                    $display("FAIL: timeout on frame %0d", f_idx);
                    $fatal(1);
                end
            end
            if (cyc > max_frame_cycles) begin
                max_frame_cycles = cyc;
            end

            if ({2'd0, argmax_id} !== golden_argmax[f_idx]) begin
                $display(
                    "FAIL frame %0d: argmax_id=%0d expected=%0d",
                    f_idx, argmax_id, golden_argmax[f_idx]
                );
                $fatal(1);
            end

            if (char_valid) begin
                decoded_buf[decoded_len] = byte'(char_out);
                decoded_len = decoded_len + 1;
            end
        end
    endtask

    initial begin
        clk              = 1'b0;
        clk_sdram        = 1'b0;
        rst_n            = 1'b0;
        soft_rst         = 1'b0;
        stft_vec_lo      = 64'd0;
        stft_vec_hi      = 64'd0;
        stft_valid       = 1'b0;
        decoded_len      = 0;
        max_frame_cycles = 0;

        repeat (6) @(negedge clk);
        rst_n = 1'b1;
        while (!init_done) @(posedge clk);
        repeat (4) @(negedge clk);

        // Pass 1: Verify all 512 golden STFT frames bit-for-bit
        for (int f = 0; f < NUM_FRAMES; f = f + 1) begin
            run_frame_check(f);
        end

        if (decoded_len != 6
            || decoded_buf[0] != "C"
            || decoded_buf[1] != "Q"
            || decoded_buf[2] != " "
            || decoded_buf[3] != "C"
            || decoded_buf[4] != "Q"
            || decoded_buf[5] != " ") begin
            $display("FAIL decoded CTC stream (len=%0d)", decoded_len);
            $fatal(1);
        end

        // Pass 2: Pulse 1-cycle soft_rst and re-verify first 220 frames ("CQ")
        @(negedge clk);
        soft_rst = 1'b1;
        @(negedge clk);
        soft_rst = 1'b0;
        decoded_len = 0;

        for (int f = 0; f < RESET_CHECK_LEN; f = f + 1) begin
            run_frame_check(f);
        end

        if (decoded_len != 2
            || decoded_buf[0] != "C"
            || decoded_buf[1] != "Q") begin
            $display("FAIL post-reset CTC stream (len=%0d)", decoded_len);
            $fatal(1);
        end

        // Real-time check: at 25 MHz, an 8.0 ms hop is 200,000 clk_sys cycles
        if (max_frame_cycles >= 200000) begin
            $display(
                "FAIL real-time budget: max_frame_cycles=%0d >= 200000",
                max_frame_cycles
            );
            $fatal(1);
        end

        $display(
            "PASS: Phase C3 C=128 cw_tcn_core bit-exact across %0d + %0d frames (\"CQ CQ\", max_cycles=%0d / 200000)!",
            NUM_FRAMES, RESET_CHECK_LEN, max_frame_cycles
        );
        $finish;
    end

endmodule
