// On-Chip Simple Dual-Port M9K SRAM tables for the DE10-Lite C=128 INT8 TCN:
//   - 8192 x 32-bit Bias RAM              (32 M9K blocks, 4,280 active entries)
//   - 8192 x 16-bit Dyadic Multiplier RAM (16 M9K blocks, 4,280 active entries)
//   -   64 x 128-bit Layer Descriptor RAM ( 4 M9K blocks,    35 active entries)
//
// Populated at power-on from MAX 10 internal UFM flash (ufm_weight_loader.sv)
// or hot-reloaded over JTAG-UART ("B" + "L"/"U"), requiring zero Quartus ERAM
// initialization so all 448 KiB of MAX 10 UFM remains available in "SINGLE IMAGE"
// flash mode. Under `SIMULATION, $readmemh also preloads default tables at t=0.
module tcn_roms #(
    parameter BIAS_HEX = "rom/bias_i32.hex",
    parameter MULT_HEX = "rom/mult_i16.hex",
    parameter DESC_HEX = "rom/layer_desc.hex"
) (
    input  logic         clk,

    // Write ports driven by ufm_weight_loader (boot UFM or JTAG-UART load)
    input  logic         tbl_bias_we,
    input  logic         tbl_mult_we,
    input  logic [12:0]  tbl_bm_waddr,
    input  logic [31:0]  tbl_bias_wdata,
    input  logic [15:0]  tbl_mult_wdata,
    input  logic         tbl_desc_we,
    input  logic [5:0]   tbl_desc_waddr,
    input  logic [127:0] tbl_desc_wdata,

    // Shared 13-bit channel parameter read address (0..8191)
    input  logic [12:0]  bm_addr,
    output logic [31:0]  bias_rdata,
    output logic [15:0]  mult_rdata,

    // 6-bit micro-instruction read address (0..63 -> 128-bit LayerDescriptor)
    input  logic [5:0]   desc_addr,
    output logic [127:0] desc_rdata
);
    (* ramstyle = "M9K" *) logic [31:0]  bias_rom [0:8191];
    (* ramstyle = "M9K" *) logic [15:0]  mult_rom [0:8191];
    (* ramstyle = "M9K" *) logic [127:0] desc_rom [0:63];

`ifdef SIMULATION
    initial begin
        $readmemh(BIAS_HEX, bias_rom);
        $readmemh(MULT_HEX, mult_rom);
        $readmemh(DESC_HEX, desc_rom);
    end
`endif

    always_ff @(posedge clk) begin
        if (tbl_bias_we) begin
            bias_rom[tbl_bm_waddr] <= tbl_bias_wdata;
        end
        if (tbl_mult_we) begin
            mult_rom[tbl_bm_waddr] <= tbl_mult_wdata;
        end
        if (tbl_desc_we) begin
            desc_rom[tbl_desc_waddr] <= tbl_desc_wdata;
        end
        bias_rdata <= bias_rom[bm_addr];
        mult_rdata <= mult_rom[bm_addr];
        desc_rdata <= desc_rom[desc_addr];
    end

endmodule
