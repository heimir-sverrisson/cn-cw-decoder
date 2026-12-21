`timescale 1ns / 1ps

// Phase C4 RTL Verification Testbench for ufm_weight_loader + cmd_parser +
// sdram_ctrl_64b + tcn_roms inside top.sv:
//   1. Power-on UFM Flash Boot (SIM_SKIP_UFM = 0): verifies automatic copy of
//      a self-describing "CW12" model image from simulated MAX 10 UFM into
//      external SDRAM Bank 0 (weights) and on-chip M9K tcn_roms (bias, mult,
//      descriptors), plus rotate-left-1 XOR digest verification ("STAT 11").
//   2. Blank-UFM Abort & JTAG-UART Host Upload: verifies blank UFM (0xFFFFFFFF)
//      cleanly reports "STAT 01", corrupted magic "B" + "L" burst drains
//      without deadlock, and mixed Base64 ("L <64-b64>") + Hex ("U <8hex>")
//      JTAG-UART streaming populates SDRAM Bank 0 + M9K tcn_roms bit-for-bit.
module tb_ufm_loader;
    localparam logic [31:0] UFM_MAGIC     = 32'h4357_3132;
    localparam logic [31:0] UFM_HASH_INIT = 32'h811C_9DC5;

    // Compact test image dimensions:
    //   Part 1 (UFM boot):  N_w64 = 32, N_bm = 16 -> 4 + 64 + 16 + 16 + 256 = 356 words
    //   Part 2 (JTAG load): N_w64 = 34, N_bm = 16 -> 4 + 68 + 16 + 16 + 256 = 360 words
    localparam int P1_NW64  = 32;
    localparam int P1_NBM   = 16;
    localparam int P1_WORDS = 4 + (2 * P1_NW64) + (2 * P1_NBM) + 256;

    localparam int P2_NW64  = 34;
    localparam int P2_NBM   = 16;
    localparam int P2_WORDS = 4 + (2 * P2_NW64) + (2 * P2_NBM) + 256;

    logic clk;
    logic clk_sdram;
    always #10  clk       = ~clk;
    always #2.5 clk_sdram = ~clk_sdram;

    // -----------------------------------------------------------------------
    // DUT 1: Power-On UFM Boot Instance
    // -----------------------------------------------------------------------
    logic [1:0]  u1_key_n;
    logic [9:0]  u1_sw;
    logic [9:0]  u1_ledr;
    logic [7:0]  u1_hex0, u1_hex1, u1_hex2, u1_hex3, u1_hex4, u1_hex5;
    logic        u1_vga_hs, u1_vga_vs;
    logic [3:0]  u1_vga_r, u1_vga_g, u1_vga_b;
    logic [7:0]  u1_rx_data;
    logic        u1_rx_valid;
    logic [7:0]  u1_tx_data;
    logic        u1_tx_valid;

    logic        u1_dram_clk, u1_cke, u1_cs_n, u1_ras_n, u1_cas_n, u1_we_n;
    logic [1:0]  u1_ba;
    logic [12:0] u1_addr;
    logic        u1_udqm, u1_ldqm;
    logic [15:0] u1_ctrl_dq, u1_chip_dq;
    logic        u1_ctrl_oe, u1_chip_oe;
    wire  [15:0] u1_bus_dq = u1_ctrl_oe ? u1_ctrl_dq
                           : (u1_chip_oe ? u1_chip_dq : 16'hFFFF);

    top #(
        .SDRAM_INIT_CYCLES (64),
        .SIM_SKIP_UFM      (1'b0),
        .SIM_UFM_HEX       (""),
        .SIM_UFM_WORDS     (P1_WORDS)
    ) dut_ufm (
        .clk_50          (clk),
        .key_n           (u1_key_n),
        .sw              (u1_sw),
        .ledr            (u1_ledr),
        .hex0            (u1_hex0),
        .hex1            (u1_hex1),
        .hex2            (u1_hex2),
        .hex3            (u1_hex3),
        .hex4            (u1_hex4),
        .hex5            (u1_hex5),
        .vga_hs          (u1_vga_hs),
        .vga_vs          (u1_vga_vs),
        .vga_r           (u1_vga_r),
        .vga_g           (u1_vga_g),
        .vga_b           (u1_vga_b),
        .dram_clk        (u1_dram_clk),
        .dram_cke        (u1_cke),
        .dram_cs_n       (u1_cs_n),
        .dram_ras_n      (u1_ras_n),
        .dram_cas_n      (u1_cas_n),
        .dram_we_n       (u1_we_n),
        .dram_ba         (u1_ba),
        .dram_addr       (u1_addr),
        .dram_udqm       (u1_udqm),
        .dram_ldqm       (u1_ldqm),
        .sim_rx_data     (u1_rx_data),
        .sim_rx_valid    (u1_rx_valid),
        .sim_tx_data     (u1_tx_data),
        .sim_tx_valid    (u1_tx_valid),
        .sim_adc_code    (12'd2048),
        /* verilator lint_off PINCONNECTEMPTY */
        .sim_adc_strobe  (),
        /* verilator lint_on PINCONNECTEMPTY */
        .sim_clk_sdram   (clk_sdram),
        .sim_dram_dq_in  (u1_bus_dq),
        .sim_dram_dq_out (u1_ctrl_dq),
        .sim_dram_dq_oe  (u1_ctrl_oe)
    );

    sim_is42s16320d #(
        .ROWS_IMPL   (32),
        .PRELOAD_HEX ("")
    ) u1_sdram (
        .dram_clk      (u1_dram_clk),
        .dram_cke      (u1_cke),
        .dram_cs_n     (u1_cs_n),
        .dram_ras_n    (u1_ras_n),
        .dram_cas_n    (u1_cas_n),
        .dram_we_n     (u1_we_n),
        .dram_ba       (u1_ba),
        .dram_addr     (u1_addr),
        .dram_dqm      ({u1_udqm, u1_ldqm}),
        .dram_dq_in    (u1_bus_dq),
        .dram_dq_out   (u1_chip_dq),
        .dram_dq_oe    (u1_chip_oe),
        /* verilator lint_off PINCONNECTEMPTY */
        .refresh_count (),
        .mrs_done      ()
        /* verilator lint_on PINCONNECTEMPTY */
    );

    // -----------------------------------------------------------------------
    // DUT 2: Blank-UFM + JTAG-UART Upload Instance
    // -----------------------------------------------------------------------
    logic [1:0]  u2_key_n;
    logic [9:0]  u2_sw;
    logic [9:0]  u2_ledr;
    logic [7:0]  u2_hex0, u2_hex1, u2_hex2, u2_hex3, u2_hex4, u2_hex5;
    logic        u2_vga_hs, u2_vga_vs;
    logic [3:0]  u2_vga_r, u2_vga_g, u2_vga_b;
    logic [7:0]  u2_rx_data;
    logic        u2_rx_valid;
    logic [7:0]  u2_tx_data;
    logic        u2_tx_valid;

    logic        u2_dram_clk, u2_cke, u2_cs_n, u2_ras_n, u2_cas_n, u2_we_n;
    logic [1:0]  u2_ba;
    logic [12:0] u2_addr;
    logic        u2_udqm, u2_ldqm;
    logic [15:0] u2_ctrl_dq, u2_chip_dq;
    logic        u2_ctrl_oe, u2_chip_oe;
    wire  [15:0] u2_bus_dq = u2_ctrl_oe ? u2_ctrl_dq
                           : (u2_chip_oe ? u2_chip_dq : 16'hFFFF);

    top #(
        .SDRAM_INIT_CYCLES (64),
        .SIM_SKIP_UFM      (1'b0),
        .SIM_UFM_HEX       (""),
        .SIM_UFM_WORDS     (16)
    ) dut_jtag (
        .clk_50          (clk),
        .key_n           (u2_key_n),
        .sw              (u2_sw),
        .ledr            (u2_ledr),
        .hex0            (u2_hex0),
        .hex1            (u2_hex1),
        .hex2            (u2_hex2),
        .hex3            (u2_hex3),
        .hex4            (u2_hex4),
        .hex5            (u2_hex5),
        .vga_hs          (u2_vga_hs),
        .vga_vs          (u2_vga_vs),
        .vga_r           (u2_vga_r),
        .vga_g           (u2_vga_g),
        .vga_b           (u2_vga_b),
        .dram_clk        (u2_dram_clk),
        .dram_cke        (u2_cke),
        .dram_cs_n       (u2_cs_n),
        .dram_ras_n      (u2_ras_n),
        .dram_cas_n      (u2_cas_n),
        .dram_we_n       (u2_we_n),
        .dram_ba         (u2_ba),
        .dram_addr       (u2_addr),
        .dram_udqm       (u2_udqm),
        .dram_ldqm       (u2_ldqm),
        .sim_rx_data     (u2_rx_data),
        .sim_rx_valid    (u2_rx_valid),
        .sim_tx_data     (u2_tx_data),
        .sim_tx_valid    (u2_tx_valid),
        .sim_adc_code    (12'd2048),
        /* verilator lint_off PINCONNECTEMPTY */
        .sim_adc_strobe  (),
        /* verilator lint_on PINCONNECTEMPTY */
        .sim_clk_sdram   (clk_sdram),
        .sim_dram_dq_in  (u2_bus_dq),
        .sim_dram_dq_out (u2_ctrl_dq),
        .sim_dram_dq_oe  (u2_ctrl_oe)
    );

    sim_is42s16320d #(
        .ROWS_IMPL   (32),
        .PRELOAD_HEX ("")
    ) u2_sdram (
        .dram_clk      (u2_dram_clk),
        .dram_cke      (u2_cke),
        .dram_cs_n     (u2_cs_n),
        .dram_ras_n    (u2_ras_n),
        .dram_cas_n    (u2_cas_n),
        .dram_we_n     (u2_we_n),
        .dram_ba       (u2_ba),
        .dram_addr     (u2_addr),
        .dram_dqm      ({u2_udqm, u2_ldqm}),
        .dram_dq_in    (u2_bus_dq),
        .dram_dq_out   (u2_chip_dq),
        .dram_dq_oe    (u2_chip_oe),
        /* verilator lint_off PINCONNECTEMPTY */
        .refresh_count (),
        .mrs_done      ()
        /* verilator lint_on PINCONNECTEMPTY */
    );

    /* verilator lint_off UNUSEDSIGNAL */
    wire unused_tb = &{
        1'b0,
        u1_ledr, u1_hex0, u1_hex1, u1_hex2, u1_hex3, u1_hex4, u1_hex5,
        u1_vga_hs, u1_vga_vs, u1_vga_r, u1_vga_g, u1_vga_b,
        u2_ledr, u2_hex0, u2_hex1, u2_hex2, u2_hex3, u2_hex4, u2_hex5,
        u2_vga_hs, u2_vga_vs, u2_vga_r, u2_vga_g, u2_vga_b
    };
    /* verilator lint_on UNUSEDSIGNAL */

    string u1_line_q [$];
    string u1_cur_line;
    string u2_line_q [$];
    string u2_cur_line;

    /* verilator lint_off BLKSEQ */
    always @(posedge clk) begin
        if (u1_tx_valid) begin
            if (u1_tx_data == 8'h0A) begin
                u1_line_q.push_back(u1_cur_line);
                u1_cur_line = "";
            end else if (u1_tx_data >= 8'h20) begin
                u1_cur_line = {u1_cur_line, string'(byte'(u1_tx_data))};
            end
        end
        if (u2_tx_valid) begin
            if (u2_tx_data == 8'h0A) begin
                u2_line_q.push_back(u2_cur_line);
                u2_cur_line = "";
            end else if (u2_tx_data >= 8'h20) begin
                u2_cur_line = {u2_cur_line, string'(byte'(u2_tx_data))};
            end
        end
    end
    /* verilator lint_on BLKSEQ */

    function automatic logic [7:0] b64_enc_char(input logic [5:0] v);
        if (v < 6'd26)      return 8'("A" + {2'd0, v});
        else if (v < 6'd52) return 8'("a" + {2'd0, v} - 8'd26);
        else if (v < 6'd62) return 8'("0" + {2'd0, v} - 8'd52);
        else if (v == 6'd62) return "+";
        else                 return "/";
    endfunction

    function automatic logic [7:0] hex_char(input logic [3:0] nib);
        if (nib < 4'd10) return 8'("0" + {4'd0, nib});
        else             return 8'("A" + {4'd0, nib} - 8'd10);
    endfunction

    function automatic string fmt_hex32(input logic [31:0] w);
        string s;
        s = "";
        for (int n = 7; n >= 0; n = n - 1) begin
            s = {s, string'(byte'(hex_char(w[4*n +: 4])))};
        end
        return s;
    endfunction

    // Encode 12 little-endian 32-bit words (48 bytes) into "L <64 Base64>"
    function automatic string encode_l12_cmd(input logic [31:0] w12 [0:11]);
        logic [7:0] raw [0:47];
        logic [23:0] trip;
        string out;
        for (int k = 0; k < 12; k = k + 1) begin
            raw[4*k + 0] = w12[k][7:0];
            raw[4*k + 1] = w12[k][15:8];
            raw[4*k + 2] = w12[k][23:16];
            raw[4*k + 3] = w12[k][31:24];
        end
        out = "L ";
        for (int g = 0; g < 16; g = g + 1) begin
            trip = {raw[3*g + 0], raw[3*g + 1], raw[3*g + 2]};
            out = {
                out,
                string'(byte'(b64_enc_char(trip[23:18]))),
                string'(byte'(b64_enc_char(trip[17:12]))),
                string'(byte'(b64_enc_char(trip[11:6]))),
                string'(byte'(b64_enc_char(trip[5:0])))
            };
        end
        return out;
    endfunction

    task automatic send_u1_byte(input logic [7:0] b);
        int guard;
        begin
            guard = 0;
            @(negedge clk);
            while (!dut_ufm.rx_ready) begin
                @(negedge clk);
                guard = guard + 1;
                if (guard > 200000) begin
                    $display("TIMEOUT waiting for dut_ufm.rx_ready");
                    $fatal(1);
                end
            end
            u1_rx_data  = b;
            u1_rx_valid = 1'b1;
            @(negedge clk);
            u1_rx_valid = 1'b0;
        end
    endtask

    task automatic send_u1_line(input string line);
        begin
            for (int c = 0; c < line.len(); c = c + 1) begin
                send_u1_byte(8'(line[c]));
            end
            send_u1_byte(8'h0A);
        end
    endtask

    task automatic wait_u1_reply(output string reply);
        int guard;
        begin
            guard = 0;
            while (u1_line_q.size() == 0) begin
                @(posedge clk);
                guard = guard + 1;
                if (guard > 200000) begin
                    $display("TIMEOUT waiting for dut_ufm TX reply");
                    $fatal(1);
                end
            end
            reply = u1_line_q.pop_front();
        end
    endtask

    task automatic send_u2_byte(input logic [7:0] b);
        int guard;
        begin
            guard = 0;
            @(negedge clk);
            while (!dut_jtag.rx_ready) begin
                @(negedge clk);
                guard = guard + 1;
                if (guard > 200000) begin
                    $display("TIMEOUT waiting for dut_jtag.rx_ready");
                    $fatal(1);
                end
            end
            u2_rx_data  = b;
            u2_rx_valid = 1'b1;
            @(negedge clk);
            u2_rx_valid = 1'b0;
        end
    endtask

    task automatic send_u2_line(input string line);
        begin
            for (int c = 0; c < line.len(); c = c + 1) begin
                send_u2_byte(8'(line[c]));
            end
            send_u2_byte(8'h0A);
        end
    endtask

    task automatic wait_u2_reply(output string reply);
        int guard;
        begin
            guard = 0;
            while (u2_line_q.size() == 0) begin
                @(posedge clk);
                guard = guard + 1;
                if (guard > 200000) begin
                    $display("TIMEOUT waiting for dut_jtag TX reply");
                    $fatal(1);
                end
            end
            reply = u2_line_q.pop_front();
        end
    endtask

    logic [31:0] p1_img [0:P1_WORDS-1];
    logic [31:0] p2_img [0:P2_WORDS-1];
    logic [31:0] p1_hash;
    logic [31:0] p2_hash;
    logic [31:0] bad_blk [0:11];
    logic [31:0] l_blk   [0:11];
    string       rep;
    string       exp_stat;
    int          errors;

    initial begin
        clk         = 1'b0;
        clk_sdram   = 1'b0;
        u1_key_n    = 2'b00;
        u1_sw       = 10'd0;
        u1_rx_data  = 8'd0;
        u1_rx_valid = 1'b0;
        u1_cur_line = "";
        u2_key_n    = 2'b00;
        u2_sw       = 10'd0;
        u2_rx_data  = 8'd0;
        u2_rx_valid = 1'b0;
        u2_cur_line = "";
        errors      = 0;

        // Build deterministic Part 1 (UFM) and Part 2 (JTAG) model images
        p1_img[0] = UFM_MAGIC;
        p1_img[1] = P1_NW64;
        p1_img[2] = P1_NBM;
        p1_hash   = UFM_HASH_INIT;
        for (int idx = 4; idx < P1_WORDS; idx = idx + 1) begin
            p1_img[idx] = 32'hA500_0000 ^ (32'(idx) * 32'h0103_0507);
            p1_hash     = {p1_hash[30:0], p1_hash[31]} ^ p1_img[idx];
        end
        p1_img[3] = p1_hash;
        for (int idx = 0; idx < P1_WORDS; idx = idx + 1) begin
            dut_ufm.u_weight_loader.gen_sim_ufm.sim_ufm_mem[idx] = p1_img[idx];
        end

        p2_img[0] = UFM_MAGIC;
        p2_img[1] = P2_NW64;
        p2_img[2] = P2_NBM;
        p2_hash   = UFM_HASH_INIT;
        for (int idx = 4; idx < P2_WORDS; idx = idx + 1) begin
            p2_img[idx] = 32'h5C00_1234 ^ (32'(idx) * 32'h0204_0811);
            p2_hash     = {p2_hash[30:0], p2_hash[31]} ^ p2_img[idx];
        end
        p2_img[3] = p2_hash;

        // Release active-low KEY[0] reset on both full-chip instances
        repeat (6) @(posedge clk);
        u1_key_n = 2'b11;
        u2_key_n = 2'b11;
        repeat (4) @(posedge clk);

        // -------------------------------------------------------------------
        // Part 1: Verify Power-On UFM Boot into SDRAM Bank 0 + M9K tcn_roms
        // -------------------------------------------------------------------
        send_u1_line("Q");
        wait_u1_reply(rep);
        exp_stat = {"STAT 11 ", fmt_hex32(p1_hash)};
        if (rep != exp_stat) begin
            $display("FAIL Part 1 Q: got '%s', expected '%s'", rep, exp_stat);
            errors = errors + 1;
        end

        for (int w = 0; w < P1_NW64; w = w + 1) begin
            logic [63:0] got_w64;
            logic [63:0] exp_w64;
            got_w64 = {
                u1_sdram.mem[4*w + 3],
                u1_sdram.mem[4*w + 2],
                u1_sdram.mem[4*w + 1],
                u1_sdram.mem[4*w + 0]
            };
            exp_w64 = {p1_img[4 + 2*w + 1], p1_img[4 + 2*w + 0]};
            if (got_w64 !== exp_w64) begin
                $display(
                    "FAIL Part 1 SDRAM[%0d]: got %016x != exp %016x",
                    w, got_w64, exp_w64
                );
                errors = errors + 1;
            end
        end

        for (int b = 0; b < P1_NBM; b = b + 1) begin
            int b_base;
            int m_base;
            b_base = 4 + 2 * P1_NW64;
            m_base = b_base + P1_NBM;
            if (dut_ufm.u_tcn_core.u_roms.bias_rom[b] !== p1_img[b_base + b]) begin
                $display("FAIL Part 1 bias_rom[%0d]", b);
                errors = errors + 1;
            end
            if (dut_ufm.u_tcn_core.u_roms.mult_rom[b]
                !== p1_img[m_base + b][15:0]) begin
                $display("FAIL Part 1 mult_rom[%0d]", b);
                errors = errors + 1;
            end
        end

        for (int d = 0; d < 64; d = d + 1) begin
            int d_base;
            logic [127:0] exp_d;
            d_base = 4 + 2 * P1_NW64 + 2 * P1_NBM + 4 * d;
            exp_d  = {
                p1_img[d_base + 3],
                p1_img[d_base + 2],
                p1_img[d_base + 1],
                p1_img[d_base + 0]
            };
            if (dut_ufm.u_tcn_core.u_roms.desc_rom[d] !== exp_d) begin
                $display("FAIL Part 1 desc_rom[%0d]", d);
                errors = errors + 1;
            end
        end

        // -------------------------------------------------------------------
        // Part 2: Blank-UFM Abort, Bad-Magic Drain, and JTAG-UART L/U Load
        // -------------------------------------------------------------------
        send_u2_line("Q");
        wait_u2_reply(rep);
        if (rep.substr(0, 6) != "STAT 01") begin
            $display("FAIL Part 2 initial blank-UFM Q: got '%s'", rep);
            errors = errors + 1;
        end

        // Verify bad magic inside a 12-word Base64 "L" burst drains cleanly
        for (int k = 0; k < 12; k = k + 1) begin
            bad_blk[k] = 32'hDEAD_BEEF;
        end
        send_u2_line("B");
        wait_u2_reply(rep);
        if (rep != "OK B") begin
            $display("FAIL Part 2 B ack: got '%s'", rep);
            errors = errors + 1;
        end
        send_u2_line(encode_l12_cmd(bad_blk));
        send_u2_line("Q");
        wait_u2_reply(rep);
        if (rep.substr(0, 6) != "STAT 01") begin
            $display("FAIL Part 2 bad-magic Q: got '%s'", rep);
            errors = errors + 1;
        end

        // Stream full P2_WORDS (360) image: 29x "L <64-b64>" (348 words) +
        // 12x "U <8hex>" (12 words), then verify "STAT 11 <p2_hash>".
        send_u2_line("B");
        wait_u2_reply(rep);
        for (int blk = 0; blk < 29; blk = blk + 1) begin
            for (int k = 0; k < 12; k = k + 1) begin
                l_blk[k] = p2_img[12 * blk + k];
            end
            send_u2_line(encode_l12_cmd(l_blk));
        end
        for (int idx = 348; idx < P2_WORDS; idx = idx + 1) begin
            send_u2_line({"U ", fmt_hex32(p2_img[idx])});
        end
        send_u2_line("Q");
        wait_u2_reply(rep);
        exp_stat = {"STAT 11 ", fmt_hex32(p2_hash)};
        if (rep != exp_stat) begin
            $display("FAIL Part 2 final Q: got '%s', expected '%s'", rep, exp_stat);
            errors = errors + 1;
        end

        for (int w = 0; w < P2_NW64; w = w + 1) begin
            logic [63:0] got_w64;
            logic [63:0] exp_w64;
            got_w64 = {
                u2_sdram.mem[4*w + 3],
                u2_sdram.mem[4*w + 2],
                u2_sdram.mem[4*w + 1],
                u2_sdram.mem[4*w + 0]
            };
            exp_w64 = {p2_img[4 + 2*w + 1], p2_img[4 + 2*w + 0]};
            if (got_w64 !== exp_w64) begin
                $display(
                    "FAIL Part 2 SDRAM[%0d]: got %016x != exp %016x",
                    w, got_w64, exp_w64
                );
                errors = errors + 1;
            end
        end

        for (int b = 0; b < P2_NBM; b = b + 1) begin
            int b_base;
            int m_base;
            b_base = 4 + 2 * P2_NW64;
            m_base = b_base + P2_NBM;
            if (dut_jtag.u_tcn_core.u_roms.bias_rom[b] !== p2_img[b_base + b]) begin
                $display("FAIL Part 2 bias_rom[%0d]", b);
                errors = errors + 1;
            end
            if (dut_jtag.u_tcn_core.u_roms.mult_rom[b]
                !== p2_img[m_base + b][15:0]) begin
                $display("FAIL Part 2 mult_rom[%0d]", b);
                errors = errors + 1;
            end
        end

        for (int d = 0; d < 64; d = d + 1) begin
            int d_base;
            logic [127:0] exp_d;
            d_base = 4 + 2 * P2_NW64 + 2 * P2_NBM + 4 * d;
            exp_d  = {
                p2_img[d_base + 3],
                p2_img[d_base + 2],
                p2_img[d_base + 1],
                p2_img[d_base + 0]
            };
            if (dut_jtag.u_tcn_core.u_roms.desc_rom[d] !== exp_d) begin
                $display("FAIL Part 2 desc_rom[%0d]", d);
                errors = errors + 1;
            end
        end

        if (errors == 0) begin
            $display(
                {"PASS tb_ufm_loader: UFM flash boot (%0d words, hash %s) & ",
                 "JTAG-UART L/U upload (%0d words, hash %s) bit-exact!"},
                P1_WORDS, fmt_hex32(p1_hash), P2_WORDS, fmt_hex32(p2_hash)
            );
            $finish;
        end else begin
            $display("FAIL tb_ufm_loader: %0d errors", errors);
            $fatal(1);
        end
    end

endmodule
