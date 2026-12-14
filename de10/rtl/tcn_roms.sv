// Unified M9K BRAM ROM tables for the DE10-Lite INT8 Causal CW TCN.
// Infers:
//   - 8192 x 64-bit Weight Bank 0 (64 M9K blocks)
//   -  512 x 64-bit Weight Bank 1 ( 4 M9K blocks)
//   - 2048 x 32-bit Bias ROM      ( 8 M9K blocks)
//   - 2048 x 16-bit Mult ROM      ( 4 M9K blocks)
//   -   32 x 128-bit Layer Descriptor Microcode ROM
// All ports provide 1-cycle synchronous registered reads without reset
// on the output registers so Quartus Prime infers pure altsyncram M9Ks.
module tcn_roms #(
    parameter BANK0_HEX = "rom/weights_bank0_64b.hex",
    parameter BANK1_HEX = "rom/weights_bank1_64b.hex",
    parameter BIAS_HEX  = "rom/bias_i32.hex",
    parameter MULT_HEX  = "rom/mult_i16.hex",
    parameter DESC_HEX  = "rom/layer_desc.hex"
) (
    input  logic         clk,

    // Unified 14-bit weight word address (0..8703 -> 64-bit = 8x int8)
    input  logic [13:0]  w_addr,
    output logic [63:0]  w_rdata,

    // Shared 11-bit channel parameter address (0..2047)
    input  logic [10:0]  bm_addr,
    output logic [31:0]  bias_rdata,
    output logic [15:0]  mult_rdata,

    // 5-bit micro-instruction address (0..31 -> 128-bit LayerDescriptor)
    input  logic [4:0]   desc_addr,
    output logic [127:0] desc_rdata
);
    (* ramstyle = "M9K" *) logic [63:0]  bank0_rom [0:8191];
    (* ramstyle = "M9K" *) logic [63:0]  bank1_rom [0:511];
    (* ramstyle = "M9K" *) logic [31:0]  bias_rom  [0:2047];
    (* ramstyle = "M9K" *) logic [15:0]  mult_rom  [0:2047];
    logic [127:0] desc_rom [0:31];

    initial begin
        $readmemh(BANK0_HEX, bank0_rom);
        $readmemh(BANK1_HEX, bank1_rom);
        $readmemh(BIAS_HEX,  bias_rom);
        $readmemh(MULT_HEX,  mult_rom);
        $readmemh(DESC_HEX,  desc_rom);
    end

    logic [63:0] bank0_q;
    logic [63:0] bank1_q;
    logic        sel_bank1_q;

    always_ff @(posedge clk) begin
        bank0_q     <= bank0_rom[w_addr[12:0]];
        bank1_q     <= bank1_rom[w_addr[8:0]];
        sel_bank1_q <= w_addr[13];
    end

    assign w_rdata = sel_bank1_q ? bank1_q : bank0_q;

    always_ff @(posedge clk) begin
        bias_rdata <= bias_rom[bm_addr];
        mult_rdata <= mult_rom[bm_addr];
        desc_rdata <= desc_rom[desc_addr];
    end

endmodule
