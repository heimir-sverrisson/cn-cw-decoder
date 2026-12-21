`timescale 1ns / 1ps

module tb_phase_f2;
    logic       clk_50 = 1'b0;
    logic [1:0] key_n  = 2'b11;
    logic [9:0] sw     = 10'd0;
    logic [9:0] ledr;
    logic [7:0] hex0, hex1, hex2, hex3, hex4, hex5;
    logic       vga_hs, vga_vs;
    logic [3:0] vga_r, vga_g, vga_b;

    logic [7:0] sim_rx_data   = 8'd0;
    logic       sim_rx_valid  = 1'b0;
    logic [7:0] sim_tx_data;
    logic       sim_tx_valid;
    logic       sim_clk_sdram = 1'b0;

    logic        dram_clk, dram_cke, dram_cs_n, dram_ras_n, dram_cas_n, dram_we_n;
    logic [1:0]  dram_ba;
    logic [12:0] dram_addr;
    logic        dram_udqm, dram_ldqm;
    logic [15:0] ctrl_dq_out, chip_dq_out;
    logic        ctrl_dq_oe, chip_dq_oe;
    wire  [15:0] bus_dq = ctrl_dq_oe ? ctrl_dq_out
                        : (chip_dq_oe ? chip_dq_out : 16'hFFFF);

    always #10  clk_50        = ~clk_50;
    always #2.5 sim_clk_sdram = ~sim_clk_sdram;

    top #(
        .SDRAM_INIT_CYCLES (64)
    ) dut (
        .clk_50          (clk_50),
        .key_n           (key_n),
        .sw              (sw),
        .ledr            (ledr),
        .hex0            (hex0),
        .hex1            (hex1),
        .hex2            (hex2),
        .hex3            (hex3),
        .hex4            (hex4),
        .hex5            (hex5),
        .vga_hs          (vga_hs),
        .vga_vs          (vga_vs),
        .vga_r           (vga_r),
        .vga_g           (vga_g),
        .vga_b           (vga_b),
        .dram_clk        (dram_clk),
        .dram_cke        (dram_cke),
        .dram_cs_n       (dram_cs_n),
        .dram_ras_n      (dram_ras_n),
        .dram_cas_n      (dram_cas_n),
        .dram_we_n       (dram_we_n),
        .dram_ba         (dram_ba),
        .dram_addr       (dram_addr),
        .dram_udqm       (dram_udqm),
        .dram_ldqm       (dram_ldqm),
        .sim_rx_data     (sim_rx_data),
        .sim_rx_valid    (sim_rx_valid),
        .sim_tx_data     (sim_tx_data),
        .sim_tx_valid    (sim_tx_valid),
        .sim_adc_code    (12'd2048),
        /* verilator lint_off PINCONNECTEMPTY */
        .sim_adc_strobe  (),
        /* verilator lint_on PINCONNECTEMPTY */
        .sim_clk_sdram   (sim_clk_sdram),
        .sim_dram_dq_in  (bus_dq),
        .sim_dram_dq_out (ctrl_dq_out),
        .sim_dram_dq_oe  (ctrl_dq_oe)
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
        .dram_dqm      ({dram_udqm, dram_ldqm}),
        .dram_dq_in    (bus_dq),
        .dram_dq_out   (chip_dq_out),
        .dram_dq_oe    (chip_dq_oe),
        /* verilator lint_off PINCONNECTEMPTY */
        .refresh_count (),
        .mrs_done      ()
        /* verilator lint_on PINCONNECTEMPTY */
    );

    byte tx_log [0:255];
    int  tx_count = 0;

    always @(posedge clk_50) begin
        if (sim_tx_valid) begin
            tx_log[tx_count] <= sim_tx_data;
            tx_count <= tx_count + 1;
        end
    end

    task automatic send_line(input string s);
        int idx;
        int wait_cyc;
        begin
            for (idx = 0; idx < s.len(); idx = idx + 1) begin
                @(posedge clk_50);
                sim_rx_data  <= s[idx];
                sim_rx_valid <= 1'b1;
                @(posedge clk_50);
                sim_rx_valid <= 1'b0;
            end
            @(posedge clk_50);
            sim_rx_data  <= 8'h0A;
            sim_rx_valid <= 1'b1;
            @(posedge clk_50);
            sim_rx_valid <= 1'b0;

            // Wait until newline-terminated response arrives (up to 250k cyc)
            wait_cyc = 0;
            while (wait_cyc < 250000) begin
                @(posedge clk_50);
                wait_cyc = wait_cyc + 1;
                if (sim_tx_valid && sim_tx_data == 8'h0A) begin
                    wait_cyc = 250000;
                end
            end
            repeat (4) @(posedge clk_50);
        end
    endtask

    task automatic expect_tx_string(input string expected);
        int idx;
        begin
            if (tx_count != expected.len()) begin
                $display("FAIL: tx_count=%0d != expected len %0d (%s)",
                         tx_count, expected.len(), expected);
                $fatal(1);
            end
            for (idx = 0; idx < expected.len(); idx = idx + 1) begin
                if (tx_log[idx] !== expected[idx]) begin
                    $display("FAIL at byte %0d: got 0x%02x expected 0x%02x",
                             idx, tx_log[idx], expected[idx]);
                    $fatal(1);
                end
            end
            tx_count = 0;
        end
    endtask

    initial begin
        // Assert reset via KEY[0] active-low
        key_n[0] = 1'b0;
        repeat (6) @(posedge clk_50);
        key_n[0] = 1'b1;
        while (!dut.sdram_init_done) @(posedge clk_50);
        repeat (6) @(posedge clk_50);

        // Initial banner on HEX5..HEX0 should be "DE10  ":
        // 'D' active-high = 0_1011110 -> active-low = 8'hA1
        // 'E' active-high = 0_1111001 -> active-low = 8'h86
        if (hex5 !== 8'hA1 || hex4 !== 8'h86 || hex0 !== 8'hFF) begin
            $display("FAIL initial banner: hex5=%02x hex4=%02x hex0=%02x",
                     hex5, hex4, hex0);
            $fatal(1);
        end

        // 1. Test PING ("P\n" -> "OK DE10 CW\n")
        send_line("P");
        expect_tx_string("OK DE10 CW\n");

        // 2. Test MARQUEE ("M CQ DE W1ANT K\n" -> "> CQ DE W1ANT K\n")
        send_line("M CQ DE W1ANT K");
        expect_tx_string("> CQ DE W1ANT K\n");
        // Last 6 characters are "1ANT K" -> hex0 is 'K' (~8'b0_1110101 = 8'h8A)
        // hex1 is ' ' (8'hFF), hex5 is '1' (~8'b0_0000110 = 8'hF9)
        if (hex5 !== 8'hF9 || hex1 !== 8'hFF || hex0 !== 8'h8A) begin
            $display("FAIL marquee shift: hex5=%02x hex1=%02x hex0=%02x",
                     hex5, hex1, hex0);
            $fatal(1);
        end

        // 3. Test 16-bin STFT frame push with peak 0x7F -> all 10 LEDs lit!
        send_line("F 050810207f4010050404030302020101");
        expect_tx_string("F_OK 7F\n");
        if (ledr !== 10'h3FF) begin
            $display("FAIL S-meter LEDs: got 0x%03x expected 0x3FF", ledr);
            $fatal(1);
        end

        // 4. Test RESET ("R\n" -> clears marquee and S-meter peak)
        send_line("R");
        expect_tx_string("OK RST\n");
        if (hex5 !== 8'hFF || hex0 !== 8'hFF || ledr[9:1] !== 9'd0) begin
            $display("FAIL reset state: hex5=%02x ledr=%03x", hex5, ledr);
            $fatal(1);
        end

        $display("PASS: Phase F2 JTAG-UART shell, marquee, and S-meter verified!");
        $finish;
    end
endmodule
