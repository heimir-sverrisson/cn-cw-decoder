// On-Chip M9K BRAM ROM tables for the DE10-Lite C=128 INT8 Causal CW TCN.
// Infers:
//   - 8192 x 32-bit Bias ROM             (32 M9K blocks, 4,280 active entries)
//   - 8192 x 16-bit Dyadic Multiplier ROM (16 M9K blocks, 4,280 active entries)
//   -   64 x 128-bit Layer Descriptor ROM ( 4 M9K blocks,    35 active entries)
// Convolution weights (279 KiB) and causal delay-line state (256 KiB) reside
// in external SDRAM via sdram_ctrl_64b.sv.
module tcn_roms #(
    parameter BIAS_HEX = "rom/bias_i32.hex",
    parameter MULT_HEX = "rom/mult_i16.hex",
    parameter DESC_HEX = "rom/layer_desc.hex"
) (
    input  logic         clk,

    // Shared 13-bit channel parameter address (0..8191)
    input  logic [12:0]  bm_addr,
    output logic [31:0]  bias_rdata,
    output logic [15:0]  mult_rdata,

    // 6-bit micro-instruction address (0..63 -> 128-bit LayerDescriptor)
    input  logic [5:0]   desc_addr,
    output logic [127:0] desc_rdata
);
    (* ramstyle = "M9K" *) logic [31:0] bias_rom [0:8191];
    (* ramstyle = "M9K" *) logic [15:0] mult_rom [0:8191];
    logic [127:0] desc_rom [0:63];

    initial begin
        $readmemh(BIAS_HEX, bias_rom);
        $readmemh(MULT_HEX, mult_rom);
        $readmemh(DESC_HEX, desc_rom);
    end

    always_ff @(posedge clk) begin
        bias_rdata <= bias_rom[bm_addr];
        mult_rdata <= mult_rom[bm_addr];
        desc_rdata <= desc_rom[desc_addr];
    end

endmodule
