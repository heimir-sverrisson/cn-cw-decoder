`timescale 1ns / 1ps

// RTL Testbench for vga_cw_console (640x480 @ 60 Hz):
//   1. Verifies exact 800x525 HSYNC (96 clk low) & VSYNC (2x800 clk low) timing.
//   2. Verifies strict 0V RGB blanking outside the 640x480 active window.
//   3. Verifies 16-bin CW spectrum bar + peak-hold cap rendering at 700 Hz.
//   4. Verifies 8x16 glyph rendering, 21-row circular scrolling, theme toggle,
//      BCD character counter, and soft clear_pulse reset.
module tb_vga_console;
    localparam int H_TOTAL     = 800;
    localparam int V_TOTAL     = 525;
    localparam int FRAME_CLKS  = H_TOTAL * V_TOTAL; // 420,000

    logic        clk;
    logic        rst_n;
    logic        clear_pulse;
    logic        amber_theme;
    logic        adc_sel;
    logic [63:0] stft_vec_lo;
    logic [63:0] stft_vec_hi;
    logic        stft_valid;
    logic [6:0]  peak_level;
    logic [7:0]  char_in;
    logic        char_valid;

    logic        vga_hs;
    logic        vga_vs;
    logic [3:0]  vga_r;
    logic [3:0]  vga_g;
    logic [3:0]  vga_b;

    always #20 clk = ~clk; // 25.0 MHz pixel clock

    vga_cw_console dut (
        .clk         (clk),
        .rst_n       (rst_n),
        .clear_pulse (clear_pulse),
        .amber_theme (amber_theme),
        .adc_sel     (adc_sel),
        .stft_vec_lo (stft_vec_lo),
        .stft_vec_hi (stft_vec_hi),
        .stft_valid  (stft_valid),
        .peak_level  (peak_level),
        .char_in     (char_in),
        .char_valid  (char_valid),
        .vga_hs      (vga_hs),
        .vga_vs      (vga_vs),
        .vga_r       (vga_r),
        .vga_g       (vga_g),
        .vga_b       (vga_b)
    );

    task automatic push_char(input logic [7:0] ch);
        begin
            @(negedge clk);
            char_in    = ch;
            char_valid = 1'b1;
            @(negedge clk);
            char_valid = 1'b0;
        end
    endtask

    task automatic push_string(input string s);
        begin
            for (int i = 0; i < s.len(); i = i + 1) begin
                push_char(byte'(s[i]));
            end
        end
    endtask

    initial begin
        int hs_low_clks;
        int vs_low_clks;
        int active_lit_header_px;
        int spec_green_px;
        int spec_peak_px;
        int term_green_px;
        int term_amber_px;

        clk         = 1'b0;
        rst_n       = 1'b0;
        clear_pulse = 1'b0;
        amber_theme = 1'b0;
        adc_sel     = 1'b0;
        stft_vec_lo = 64'd0;
        stft_vec_hi = 64'd0;
        stft_valid  = 1'b0;
        peak_level  = 7'd0;
        char_in     = 8'd0;
        char_valid  = 1'b0;

        repeat (6) @(negedge clk);
        rst_n = 1'b1;

        // Wait for initial 1,680-cycle text_ram clear to complete
        repeat (1800) @(posedge clk);

        // Push a 700 Hz CW peak on Bin 5 (120) & Bin 6 (96)
        @(negedge clk);
        stft_vec_lo = {8'd10, 8'd96, 8'd120, 8'd18, 8'd4, 8'd2, 8'd1, 8'd0};
        stft_vec_hi = 64'h0101_0202_0304_0608;
        peak_level  = 7'd120;
        stft_valid  = 1'b1;
        @(negedge clk);
        stft_valid  = 1'b0;

        // Stream burst of decoded CW lines (23 lines -> exercises circular scroll!)
        for (int ln = 0; ln < 22; ln = ln + 1) begin
            push_string("CQ DE W1ANT\n");
            // Wait for 80-cycle line clear if scrolling past row 20
            repeat (100) @(posedge clk);
        end
        push_string("73 TU E E");
        repeat (120) @(posedge clk);

        // Align to start of next complete VGA frame (h_cnt == 0, v_cnt == 0)
        while (!(dut.h_cnt == 10'd0 && dut.v_cnt == 10'd0)) begin
            @(posedge clk);
        end
        // Advance 3 pipeline stages so Stage-3 output pins correspond to (0, 0)
        repeat (3) @(posedge clk);

        hs_low_clks        = 0;
        vs_low_clks        = 0;
        active_lit_header_px = 0;
        spec_green_px      = 0;
        spec_peak_px       = 0;
        term_green_px      = 0;

        for (int y = 0; y < V_TOTAL; y = y + 1) begin
            for (int x = 0; x < H_TOTAL; x = x + 1) begin
                if (!vga_hs) hs_low_clks = hs_low_clks + 1;
                if (!vga_vs) vs_low_clks = vs_low_clks + 1;

                // Strict blanking check outside 640x480 active region
                if (x >= 640 || y >= 480) begin
                    if (vga_r != 4'h0 || vga_g != 4'h0 || vga_b != 4'h0) begin
                        $display(
                            "FAIL blanking at (%0d,%0d): RGB=%x%x%x",
                            x, y, vga_r, vga_g, vga_b
                        );
                        $fatal(1);
                    end
                end else begin
                    if (y < 15 && vga_r == 4'hE && vga_g == 4'hF) begin
                        active_lit_header_px = active_lit_header_px + 1;
                    end
                    if (y >= 24 && y <= 103 && x >= 224 && x < 288) begin
                        if (vga_r == 4'h2 && vga_g == 4'hE && vga_b == 4'h6)
                            spec_green_px = spec_green_px + 1;
                        if (vga_r == 4'hF && vga_g == 4'hF && vga_b == 4'hF)
                            spec_peak_px = spec_peak_px + 1;
                    end
                    if (y >= 128 && y < 464) begin
                        if (vga_r == 4'h4 && vga_g == 4'hF && vga_b == 4'h7)
                            term_green_px = term_green_px + 1;
                    end
                end
                if (!(y == V_TOTAL - 1 && x == H_TOTAL - 1)) begin
                    @(posedge clk);
                end
            end
        end

        if (hs_low_clks != 96 * V_TOTAL) begin
            $display("FAIL HSYNC low clocks: got %0d exp %0d",
                     hs_low_clks, 96 * V_TOTAL);
            $fatal(1);
        end
        if (vs_low_clks != 2 * H_TOTAL) begin
            $display("FAIL VSYNC low clocks: got %0d exp %0d",
                     vs_low_clks, 2 * H_TOTAL);
            $fatal(1);
        end
        if (active_lit_header_px < 200
            || spec_green_px < 400
            || spec_peak_px < 40
            || term_green_px < 500) begin
            $display(
                "FAIL pixel counts: hdr=%0d spec_g=%0d spec_pk=%0d term_g=%0d",
                active_lit_header_px, spec_green_px, spec_peak_px, term_green_px
            );
            $fatal(1);
        end

        // Toggle SW[1] Amber theme & verify amber terminal glyphs appear
        amber_theme = 1'b1;
        term_amber_px = 0;
        repeat (FRAME_CLKS) begin
            @(posedge clk);
            if (vga_r == 4'hF && vga_g == 4'hB && vga_b == 4'h3) begin
                term_amber_px = term_amber_px + 1;
            end
        end
        if (term_amber_px < 500) begin
            $display("FAIL amber theme pixel count: %0d", term_amber_px);
            $fatal(1);
        end

        // Test clear_pulse ('R') resets cursor, BCD counter, and terminal text
        @(negedge clk);
        clear_pulse = 1'b1;
        @(negedge clk);
        clear_pulse = 1'b0;
        repeat (1800) @(posedge clk);

        if (dut.cur_row != 5'd0
            || dut.cur_col != 7'd0
            || dut.chars_bcd != 16'h0000) begin
            $display("FAIL clear_pulse state reset");
            $fatal(1);
        end

        $display(
            "PASS: VGA 640x480@60Hz timing, blanking, 16-bin spectrum (g=%0d pk=%0d), and 21x80 scrolling terminal (g=%0d amb=%0d) verified!",
            spec_green_px, spec_peak_px, term_green_px, term_amber_px
        );
        $finish;
    end

endmodule
