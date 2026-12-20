project_new top -overwrite

set_global_assignment -name FAMILY "MAX 10"
set_global_assignment -name DEVICE 10M50DAF484C7G
set_global_assignment -name TOP_LEVEL_ENTITY top
set_global_assignment -name PROJECT_OUTPUT_DIRECTORY output_files
set_global_assignment -name MIN_CORE_JUNCTION_TEMP 0
set_global_assignment -name MAX_CORE_JUNCTION_TEMP 85
set_global_assignment -name NUM_PARALLEL_PROCESSORS 8
set_global_assignment -name VERILOG_CONSTANT_LOOP_LIMIT 16384
set_global_assignment -name SAFE_STATE_MACHINE ON
set_global_assignment -name INTERNAL_FLASH_UPDATE_MODE "SINGLE IMAGE WITH ERAM"
set_instance_assignment -name GLOBAL_SIGNAL "GLOBAL CLOCK" -to clk_25_reg

set_global_assignment -name QIP_FILE ip/jtag_uart/synthesis/jtag_uart.qip
set_global_assignment -name QIP_FILE ip/adc_a0/synthesis/adc_a0.qip
set_global_assignment -name SYSTEMVERILOG_FILE rtl/jtag_uart_link.sv
set_global_assignment -name SYSTEMVERILOG_FILE rtl/hex_marquee.sv
set_global_assignment -name SYSTEMVERILOG_FILE rtl/vga_font_8x16.sv
set_global_assignment -name SYSTEMVERILOG_FILE rtl/vga_cw_console.sv
set_global_assignment -name SYSTEMVERILOG_FILE rtl/cmd_parser.sv
set_global_assignment -name SYSTEMVERILOG_FILE rtl/adc_fir_rom.sv
set_global_assignment -name SYSTEMVERILOG_FILE rtl/max10_audio_adc.sv
set_global_assignment -name SYSTEMVERILOG_FILE rtl/rfft256_hann.sv
set_global_assignment -name SYSTEMVERILOG_FILE rtl/log_ema_agc.sv
set_global_assignment -name SYSTEMVERILOG_FILE rtl/cw_stft_agc.sv
set_global_assignment -name SYSTEMVERILOG_FILE rtl/tcn_roms.sv
set_global_assignment -name SYSTEMVERILOG_FILE rtl/tcn_fifo_arena.sv
set_global_assignment -name SYSTEMVERILOG_FILE rtl/tcn_mac8_engine.sv
set_global_assignment -name SYSTEMVERILOG_FILE rtl/ctc_greedy_decoder.sv
set_global_assignment -name SYSTEMVERILOG_FILE rtl/cw_tcn_core.sv
set_global_assignment -name SYSTEMVERILOG_FILE top.sv
set_global_assignment -name SDC_FILE top.sdc

# 50 MHz Master Clock
set_location_assignment PIN_P11 -to clk_50
set_instance_assignment -name IO_STANDARD "3.3-V LVTTL" -to clk_50

# Pushbuttons KEY[1:0] (Active-Low Schmitt Trigger)
set_location_assignment PIN_B8 -to key_n[0]
set_location_assignment PIN_A7 -to key_n[1]
set_instance_assignment -name IO_STANDARD "3.3 V SCHMITT TRIGGER" -to key_n[0]
set_instance_assignment -name IO_STANDARD "3.3 V SCHMITT TRIGGER" -to key_n[1]

# Slide Switches SW[9:0]
set_location_assignment PIN_C10 -to sw[0]
set_location_assignment PIN_C11 -to sw[1]
set_location_assignment PIN_D12 -to sw[2]
set_location_assignment PIN_C12 -to sw[3]
set_location_assignment PIN_A12 -to sw[4]
set_location_assignment PIN_B12 -to sw[5]
set_location_assignment PIN_A13 -to sw[6]
set_location_assignment PIN_A14 -to sw[7]
set_location_assignment PIN_B14 -to sw[8]
set_location_assignment PIN_F15 -to sw[9]
for {set i 0} {$i < 10} {incr i} {
    set_instance_assignment -name IO_STANDARD "3.3-V LVTTL" -to sw[$i]
}

# Red LEDs LEDR[9:0] (Active-High)
set_location_assignment PIN_A8  -to ledr[0]
set_location_assignment PIN_A9  -to ledr[1]
set_location_assignment PIN_A10 -to ledr[2]
set_location_assignment PIN_B10 -to ledr[3]
set_location_assignment PIN_D13 -to ledr[4]
set_location_assignment PIN_C13 -to ledr[5]
set_location_assignment PIN_E14 -to ledr[6]
set_location_assignment PIN_D14 -to ledr[7]
set_location_assignment PIN_A11 -to ledr[8]
set_location_assignment PIN_B11 -to ledr[9]
for {set i 0} {$i < 10} {incr i} {
    set_instance_assignment -name IO_STANDARD "3.3-V LVTTL" -to ledr[$i]
}

# 7-Segment Displays HEX0..HEX5 (Active-Low)
set hex0_pins {PIN_C14 PIN_E15 PIN_C15 PIN_C16 PIN_E16 PIN_D17 PIN_C17 PIN_D15}
set hex1_pins {PIN_C18 PIN_D18 PIN_E18 PIN_B16 PIN_A17 PIN_A18 PIN_B17 PIN_A16}
set hex2_pins {PIN_B20 PIN_A20 PIN_B19 PIN_A21 PIN_B21 PIN_C22 PIN_B22 PIN_A19}
set hex3_pins {PIN_F21 PIN_E22 PIN_E21 PIN_C19 PIN_C20 PIN_D19 PIN_E17 PIN_D22}
set hex4_pins {PIN_F18 PIN_E20 PIN_E19 PIN_J18 PIN_H19 PIN_F19 PIN_F20 PIN_F17}
set hex5_pins {PIN_J20 PIN_K20 PIN_L18 PIN_N18 PIN_M20 PIN_N19 PIN_N20 PIN_L19}

for {set b 0} {$b < 8} {incr b} {
    set_location_assignment [lindex $hex0_pins $b] -to hex0[$b]
    set_location_assignment [lindex $hex1_pins $b] -to hex1[$b]
    set_location_assignment [lindex $hex2_pins $b] -to hex2[$b]
    set_location_assignment [lindex $hex3_pins $b] -to hex3[$b]
    set_location_assignment [lindex $hex4_pins $b] -to hex4[$b]
    set_location_assignment [lindex $hex5_pins $b] -to hex5[$b]
    set_instance_assignment -name IO_STANDARD "3.3-V LVTTL" -to hex0[$b]
    set_instance_assignment -name IO_STANDARD "3.3-V LVTTL" -to hex1[$b]
    set_instance_assignment -name IO_STANDARD "3.3-V LVTTL" -to hex2[$b]
    set_instance_assignment -name IO_STANDARD "3.3-V LVTTL" -to hex3[$b]
    set_instance_assignment -name IO_STANDARD "3.3-V LVTTL" -to hex4[$b]
    set_instance_assignment -name IO_STANDARD "3.3-V LVTTL" -to hex5[$b]
}

# VGA 640x480 @ 60 Hz 4:4:4 DAC Output
set_location_assignment PIN_N3  -to vga_hs
set_location_assignment PIN_N1  -to vga_vs
set_instance_assignment -name IO_STANDARD "3.3-V LVTTL" -to vga_hs
set_instance_assignment -name IO_STANDARD "3.3-V LVTTL" -to vga_vs

set vga_r_pins {PIN_AA1 PIN_V1 PIN_Y2 PIN_Y1}
set vga_g_pins {PIN_W1  PIN_T2 PIN_R2 PIN_R1}
set vga_b_pins {PIN_P1  PIN_T1 PIN_P4 PIN_N2}

for {set c 0} {$c < 4} {incr c} {
    set_location_assignment [lindex $vga_r_pins $c] -to vga_r[$c]
    set_location_assignment [lindex $vga_g_pins $c] -to vga_g[$c]
    set_location_assignment [lindex $vga_b_pins $c] -to vga_b[$c]
    set_instance_assignment -name IO_STANDARD "3.3-V LVTTL" -to vga_r[$c]
    set_instance_assignment -name IO_STANDARD "3.3-V LVTTL" -to vga_g[$c]
    set_instance_assignment -name IO_STANDARD "3.3-V LVTTL" -to vga_b[$c]
}

project_close
