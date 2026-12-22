create_clock -name clk_50 -period 20.000 [get_ports {clk_50}]
create_generated_clock -name clk_25 -source [get_ports {clk_50}] -divide_by 2 [get_registers {clk_25_reg}]

# Derive unified PLL_1 clocks (500 MHz VCO from 50 MHz PIN_P11):
#   - u_sdram_pll|auto_generated|pll1|clk[0] =  10 MHz Modular ADC clock (C0)
#   - u_sdram_pll|auto_generated|pll1|clk[1] = 100 MHz internal clk_sdram (C1, 0 ps)
#   - u_sdram_pll|auto_generated|pll1|clk[2] = 100 MHz external dram_clk  (C2, -2500 ps)
derive_pll_clocks
create_generated_clock -name dram_clk_pin \
    -source [get_pins {u_sdram_pll|auto_generated|pll1|clk[2]}] \
    [get_ports {dram_clk}]
derive_clock_uncertainty

# Treat clk_50/clk_25, 10 MHz ADC PLL clock, and 100 MHz SDRAM PLL clocks as
# mutually asynchronous (all crossings use explicit 2-FF Gray/toggle CDC).
set_clock_groups -asynchronous \
    -group [get_clocks {clk_50 clk_25}] \
    -group [get_clocks {u_sdram_pll|auto_generated|pll1|clk[0]}] \
    -group [get_clocks {u_sdram_pll|auto_generated|pll1|clk[1] u_sdram_pll|auto_generated|pll1|clk[2] dram_clk_pin}]

# Board-level asynchronous/display I/O false paths (pushbuttons, switches,
# status LEDs, 7-seg displays, and 25 MHz VGA resistor-DAC pins).
set_false_path -from [get_ports {key_n[*] sw[*]}] -to *
set_false_path -from * -to [get_ports {ledr[*] hex0[*] hex1[*] hex2[*] hex3[*] hex4[*] hex5[*] vga_hs vga_vs vga_r[*] vga_g[*] vga_b[*]}]

# Onboard ISSI IS42S16320D-7TL (143 MHz CL=3) external SDRAM I/O timing:
#   tIS = 1.5 ns, tIH = 0.8 ns, tAC(CL=3) = 5.4 ns max (+0.2 ns PCB = 5.6 ns).
#   Datasheet tOH = 2.7 ns min is specified into a 50 pF lumped test load; on
#   the unloaded ~6 pF point-to-point DE10-Lite PCB traces, actual fast-corner
#   output hold is ~1.0 ns, so constrain -min 1.000 to prevent early Beat D1
#   capture on clk[1] Edge 4.
set sdram_ctrl_outs [get_ports {dram_addr[*] dram_ba[*] dram_cke dram_cs_n dram_ras_n dram_cas_n dram_we_n dram_udqm dram_ldqm dram_dq[*]}]
set_output_delay -clock dram_clk_pin -max  1.500 $sdram_ctrl_outs
set_output_delay -clock dram_clk_pin -min -0.800 $sdram_ctrl_outs

set_input_delay -clock dram_clk_pin -max 5.600 [get_ports {dram_dq[*]}]
set_input_delay -clock dram_clk_pin -min 1.000 [get_ports {dram_dq[*]}]

# JEDEC CL=3 launches D0 on dram_clk T2 (+27.5 ns + PIN_L14 pad ~1.2-2.7 ns) +
# tAC (<=5.6 ns), captured by dq_in_reg on clk[1] Edge 4 (+40.0 ns, multicycle
# -setup -end 2 -> HW_SDRAM_READ_LAT = 5 in top.sv).
set_multicycle_path -from [get_clocks {dram_clk_pin}] \
    -to [get_clocks {u_sdram_pll|auto_generated|pll1|clk[1]}] \
    -setup -end 2
