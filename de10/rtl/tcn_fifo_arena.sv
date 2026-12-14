// Unified 1024 x 64-byte (8192 x 64-bit = 64 M9K blocks) circular causal
// delay-line arena for all dilated depthwise and stem TCN convolutions.
// Uses pure single-clock Simple Dual-Port RAM inference plus 1-cycle delayed
// zero-masking so causal pre-reset taps (lag > frames_seen) read as exact 0
// without requiring an 8192-cycle RAM wipe on soft/hard reset.
module tcn_fifo_arena (
    input  logic        clk,

    // Write port: 10-bit frame slot (0..1023) concatenated with 3-bit slice
    input  logic        wr_en,
    input  logic [12:0] wr_addr,
    input  logic [63:0] wr_data,

    // Read port: 1-cycle synchronous read latency
    input  logic [12:0] rd_addr,
    input  logic        rd_zero_mask,
    output logic [63:0] rd_data
);
    (* ramstyle = "M9K" *) logic [63:0] arena_ram [0:8191];

    integer idx;
    initial begin
        for (idx = 0; idx < 8192; idx = idx + 1) begin
            arena_ram[idx] = 64'd0;
        end
    end

    logic [63:0] raw_rdata;
    logic        zero_mask_q;

    always_ff @(posedge clk) begin
        if (wr_en) begin
            arena_ram[wr_addr] <= wr_data;
        end
        raw_rdata   <= arena_ram[rd_addr];
        zero_mask_q <= rd_zero_mask;
    end

    assign rd_data = zero_mask_q ? 64'd0 : raw_rdata;

endmodule
