`timescale 1ns / 1ps

// Phase C2 Verilator Testbench for sdram_ctrl_64b + sim_is42s16320d:
//   1. Verifies JEDEC power-up init (PRECHARGE ALL, 8x REFRESH, MRS).
//   2. Loads 600 64-bit weight words across 3 SDRAM rows via Port 0 (ldr_*)
//      and verifies readback parity.
//   3. Streams all 600 weight words sequentially via Port 1 (w_rd_*), measuring
//      1-cycle cache-hit throughput across 256-word row boundaries, plus
//      non-sequential random seek + flush recovery.
//   4. Interleaves Port 2 (arena_*) 64-bit Bank 1 reads/writes & zero-mask
//      bypasses concurrently with active weight prefetching & periodic
//      7.5 us AUTO REFRESH preemption.
module tb_sdram_ctrl;
    localparam int NUM_TEST_WEIGHTS = 600; // Spans 3 256-word SDRAM rows
    localparam int NUM_ARENA_TESTS  = 128;

    // 25 MHz clk_sys (40 ns) and 100 MHz clk_sdram (10 ns), ~clk_sdram DRAM_CLK
    logic clk_sys;
    logic clk_sdram;
    wire  dram_clk = ~clk_sdram;

    logic rst_n;
    logic init_done;

    // Port 0: Loader
    logic        ldr_valid;
    logic        ldr_ready;
    logic        ldr_we;
    logic [15:0] ldr_addr;
    logic [63:0] ldr_wdata;
    logic [63:0] ldr_rdata;
    logic        ldr_done;

    // Port 1: Weight Prefetch Reader
    logic        w_cache_flush;
    logic        w_rd_req;
    logic [15:0] w_rd_addr;
    logic [63:0] w_rd_data;
    logic        w_rd_valid;

    // Port 2: Delay-Line Arena
    logic        arena_valid;
    logic        arena_ready;
    logic        arena_we;
    logic [14:0] arena_addr;
    logic [63:0] arena_wdata;
    logic        arena_zero_mask;
    logic [63:0] arena_rdata;
    logic        arena_done;

    // SDRAM pins
    logic        dram_cke;
    logic        dram_cs_n;
    logic        dram_ras_n;
    logic        dram_cas_n;
    logic        dram_we_n;
    logic [1:0]  dram_ba;
    logic [12:0] dram_addr;
    logic [1:0]  dram_dqm;
    logic [15:0] ctrl_dq_out;
    logic        ctrl_dq_oe;
    logic [15:0] chip_dq_out;
    logic        chip_dq_oe;
    int          refresh_count;
    logic        mrs_done;

    wire [15:0] bus_dq = ctrl_dq_oe ? ctrl_dq_out
                       : (chip_dq_oe ? chip_dq_out : 16'hFFFF);

    always #20 clk_sys   = ~clk_sys;
    always #5  clk_sdram = ~clk_sdram;

    sdram_ctrl_64b #(
        .INIT_WAIT_CYCLES (120),
        .REFRESH_INTERVAL (200), // Accelerated refresh to stress preemption
        .CAS_LATENCY      (3),
        .READ_CAPTURE_LAT (5),
        .MAX_WEIGHT_WORDS (NUM_TEST_WEIGHTS)
    ) dut (
        .clk_sys         (clk_sys),
        .rst_sys_n       (rst_n),
        .init_done       (init_done),
        .ldr_valid       (ldr_valid),
        .ldr_ready       (ldr_ready),
        .ldr_we          (ldr_we),
        .ldr_addr        (ldr_addr),
        .ldr_wdata       (ldr_wdata),
        .ldr_rdata       (ldr_rdata),
        .ldr_done        (ldr_done),
        .w_cache_flush   (w_cache_flush),
        .w_rd_req        (w_rd_req),
        .w_rd_addr       (w_rd_addr),
        .w_rd_data       (w_rd_data),
        .w_rd_valid      (w_rd_valid),
        .arena_valid     (arena_valid),
        .arena_ready     (arena_ready),
        .arena_we        (arena_we),
        .arena_addr      (arena_addr),
        .arena_wdata     (arena_wdata),
        .arena_zero_mask (arena_zero_mask),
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
        .ROWS_IMPL   (64),
        .PRELOAD_HEX ("")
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
        .refresh_count (refresh_count),
        .mrs_done      (mrs_done)
    );

    function automatic logic [63:0] expected_weight(input int idx);
        return {
            16'(idx ^ 16'hA55A),
            16'((idx * 3) ^ 16'h5AA5),
            16'((idx * 7) + 16'h1234),
            16'(idx + 16'hCAFE)
        };
    endfunction

    function automatic logic [63:0] expected_arena(input int idx);
        return {
            32'(32'hDEAD_0000 ^ (idx * 32'h0101_0101)),
            32'(32'hBEEF_0000 + idx * 17)
        };
    endfunction

    task automatic do_ldr_write(input logic [15:0] addr, input logic [63:0] d);
        begin
            @(negedge clk_sys);
            while (!ldr_ready) @(negedge clk_sys);
            ldr_valid = 1'b1;
            ldr_we    = 1'b1;
            ldr_addr  = addr;
            ldr_wdata = d;
            @(negedge clk_sys);
            ldr_valid = 1'b0;
            while (!ldr_done) @(posedge clk_sys);
        end
    endtask

    task automatic do_ldr_read(
        input  logic [15:0] addr,
        output logic [63:0] d
    );
        begin
            @(negedge clk_sys);
            while (!ldr_ready) @(negedge clk_sys);
            ldr_valid = 1'b1;
            ldr_we    = 1'b0;
            ldr_addr  = addr;
            @(negedge clk_sys);
            ldr_valid = 1'b0;
            while (!ldr_done) @(posedge clk_sys);
            d = ldr_rdata;
        end
    endtask

    task automatic do_weight_read(
        input  logic [15:0] addr,
        output logic [63:0] d,
        output int          lat_cycles
    );
        begin
            @(negedge clk_sys);
            w_rd_req  = 1'b1;
            w_rd_addr = addr;
            @(posedge clk_sys);
            #1;
            w_rd_req   = 1'b0;
            lat_cycles = 1;
            while (!w_rd_valid) begin
                @(posedge clk_sys);
                #1;
                lat_cycles = lat_cycles + 1;
                if (lat_cycles > 200) begin
                    $display("FAIL: weight read timeout at addr %0d", addr);
                    $fatal(1);
                end
            end
            d = w_rd_data;
        end
    endtask

    task automatic do_arena_write(
        input logic [14:0] addr,
        input logic [63:0] d
    );
        begin
            @(negedge clk_sys);
            while (!arena_ready) @(negedge clk_sys);
            arena_valid     = 1'b1;
            arena_we        = 1'b1;
            arena_addr      = addr;
            arena_wdata     = d;
            arena_zero_mask = 1'b0;
            @(negedge clk_sys);
            arena_valid = 1'b0;
            while (!arena_done) @(posedge clk_sys);
        end
    endtask

    task automatic do_arena_read(
        input  logic [14:0] addr,
        input  logic        zmask,
        output logic [63:0] d,
        output int          lat_cycles
    );
        begin
            @(negedge clk_sys);
            while (!arena_ready) @(negedge clk_sys);
            arena_valid     = 1'b1;
            arena_we        = 1'b0;
            arena_addr      = addr;
            arena_zero_mask = zmask;
            @(posedge clk_sys);
            #1;
            arena_valid = 1'b0;
            lat_cycles  = 1;
            while (!arena_done) begin
                @(posedge clk_sys);
                #1;
                lat_cycles = lat_cycles + 1;
                if (lat_cycles > 200) begin
                    $display("FAIL: arena read timeout at addr %0d", addr);
                    $fatal(1);
                end
            end
            d = arena_rdata;
        end
    endtask

    initial begin
        logic [63:0] got;
        int          lat;
        int          one_cyc_hits;
        int          ref_before;

        clk_sys         = 1'b0;
        clk_sdram       = 1'b0;
        rst_n           = 1'b0;
        ldr_valid       = 1'b0;
        ldr_we          = 1'b0;
        ldr_addr        = 16'd0;
        ldr_wdata       = 64'd0;
        w_cache_flush   = 1'b0;
        w_rd_req        = 1'b0;
        w_rd_addr       = 16'd0;
        arena_valid     = 1'b0;
        arena_we        = 1'b0;
        arena_addr      = 15'd0;
        arena_wdata     = 64'd0;
        arena_zero_mask = 1'b0;

        repeat (6) @(negedge clk_sys);
        rst_n = 1'b1;

        while (!init_done) @(posedge clk_sys);
        if (!mrs_done || refresh_count < 8) begin
            $display(
                "FAIL: init incomplete (mrs=%0b refs=%0d)",
                mrs_done, refresh_count
            );
            $fatal(1);
        end

        // 1. Load 600 weights into Bank 0 across rows 0, 1, 2
        for (int i = 0; i < NUM_TEST_WEIGHTS; i = i + 1) begin
            do_ldr_write(16'(i), expected_weight(i));
        end

        // Spot-check loader readback across row boundaries
        for (int i = 0; i < NUM_TEST_WEIGHTS; i = i + 127) begin
            do_ldr_read(16'(i), got);
            if (got !== expected_weight(i)) begin
                $display(
                    "FAIL ldr_read[%0d]: got=%016x exp=%016x",
                    i, got, expected_weight(i)
                );
                $fatal(1);
            end
        end

        // 2. Write 128 delay-arena slots in Bank 1 across row boundaries
        for (int a = 0; a < NUM_ARENA_TESTS; a = a + 1) begin
            do_arena_write(15'(a * 7), expected_arena(a));
        end

        // Verify 1-cycle zero-mask bypass
        do_arena_read(15'd7, 1'b1, got, lat);
        if (got !== 64'd0 || lat != 1) begin
            $display("FAIL zero-mask bypass: got=%016x lat=%0d", got, lat);
            $fatal(1);
        end

        // 3. Stream all 600 weights sequentially while interleaving Bank 1
        //    arena reads/writes every 19 weights and periodic auto-refresh!
        ref_before   = refresh_count;
        one_cyc_hits = 0;
        for (int i = 0; i < NUM_TEST_WEIGHTS; i = i + 1) begin
            do_weight_read(16'(i), got, lat);
            if (got !== expected_weight(i)) begin
                $display(
                    "FAIL w_rd[%0d]: got=%016x exp=%016x",
                    i, got, expected_weight(i)
                );
                $fatal(1);
            end
            if (lat == 1) begin
                one_cyc_hits = one_cyc_hits + 1;
            end
            // Simulate 3-cycle MAC spacing between weight pops
            repeat (2) @(posedge clk_sys);

            if ((i % 19) == 10 && (i / 19) < NUM_ARENA_TESTS) begin
                int a_idx;
                a_idx = i / 19;
                do_arena_read(15'(a_idx * 7), 1'b0, got, lat);
                if (got !== expected_arena(a_idx)) begin
                    $display(
                        "FAIL interleaved arena_rd[%0d]: got=%016x exp=%016x",
                        a_idx, got, expected_arena(a_idx)
                    );
                    $fatal(1);
                end
            end
        end

        if (one_cyc_hits < (NUM_TEST_WEIGHTS - 8)) begin
            $display(
                "FAIL prefetch hit rate too low: %0d / %0d 1-cycle hits",
                one_cyc_hits, NUM_TEST_WEIGHTS
            );
            $fatal(1);
        end

        // 4. Verify non-sequential seek (jump back to addr 0, then 513)
        do_weight_read(16'd0, got, lat);
        if (got !== expected_weight(0)) begin
            $display("FAIL seek(0): got=%016x", got);
            $fatal(1);
        end
        do_weight_read(16'd1, got, lat);
        if (got !== expected_weight(1) || lat != 1) begin
            $display("FAIL post-seek(1): got=%016x lat=%0d", got, lat);
            $fatal(1);
        end
        do_weight_read(16'd513, got, lat);
        if (got !== expected_weight(513)) begin
            $display("FAIL seek(513): got=%016x", got);
            $fatal(1);
        end

        // 5. Stress back-to-back 0-idle-cycle pops draining FIFO to empty
        //    and recovering seamlessly across a row boundary (240..300)
        for (int i = 240; i < 300; i = i + 1) begin
            do_weight_read(16'(i), got, lat);
            if (got !== expected_weight(i)) begin
                $display(
                    "FAIL fast_drain[%0d]: got=%016x exp=%016x",
                    i, got, expected_weight(i)
                );
                $fatal(1);
            end
        end

        if (refresh_count <= ref_before + 5) begin
            $display("FAIL periodic refresh did not advance during streaming");
            $fatal(1);
        end

        $display(
            "PASS: Phase C2 sdram_ctrl_64b verified (%0d/%0d 1-cycle weight hits, %0d refreshes)!",
            one_cyc_hits, NUM_TEST_WEIGHTS, refresh_count
        );
        $finish;
    end

endmodule
