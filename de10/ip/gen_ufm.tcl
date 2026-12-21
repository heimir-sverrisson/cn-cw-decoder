# Phase C4: MAX 10 On-Chip Flash (UFM Sectors 1..3 = 448 KiB) Model ROM.
#
# In "Single Uncompressed Image" mode (INTERNAL_FLASH_UPDATE_MODE = "SINGLE IMAGE"
# in project.tcl), 10M50DAF484C7G exposes 114,688 x 32-bit words (448.0 KiB) of
# contiguous read-only Avalon-MM User Flash Memory (0x00000 .. 0x1BFFF) baked
# directly into output_files/top.pof.
#
# We store a 4-word "CW12" header + 71,424 x 32-bit C=128 INT8 weights +
# 4,280 x 32-bit biases + 2,140 x 32-bit packed INT16 multipliers +
# 140 x 32-bit layer descriptors = 77,988 x 32-bit words (304.64 KiB, 68% of UFM).
package require qsys

create_system {ufm_rom}
set_project_property DEVICE_FAMILY {MAX 10}
set_project_property DEVICE {10M50DAF484C7G}

add_instance onchip_flash_0 altera_onchip_flash
set_instance_parameter_value onchip_flash_0 {CONFIGURATION_MODE} {Single Uncompressed Image}
set_instance_parameter_value onchip_flash_0 {CLOCK_FREQUENCY} {25.0}
set_instance_parameter_value onchip_flash_0 {DATA_INTERFACE} {Parallel}
set_instance_parameter_value onchip_flash_0 {READ_BURST_MODE} {Incrementing}
set_instance_parameter_value onchip_flash_0 {READ_BURST_COUNT} {8}
set_instance_parameter_value onchip_flash_0 {SECTOR_ACCESS_MODE} {{Read only} {Read only} {Read only} {Hidden} {Hidden}}
set_instance_parameter_value onchip_flash_0 {initFlashContent} {1}
set_instance_parameter_value onchip_flash_0 {useNonDefaultInitFile} {1}
set_instance_parameter_value onchip_flash_0 {initializationFileName} {rom/weights_ufm_32b.mif}

send_message INFO "UFM MAX_UFM_VALID_ADDR = [get_instance_parameter_value onchip_flash_0 MAX_UFM_VALID_ADDR]"
send_message INFO "UFM AVMM_DATA_ADDR_WIDTH = [get_instance_parameter_value onchip_flash_0 AVMM_DATA_ADDR_WIDTH]"

add_interface clk clock sink
set_interface_property clk EXPORT_OF onchip_flash_0.clk
add_interface nreset reset sink
set_interface_property nreset EXPORT_OF onchip_flash_0.nreset
add_interface data avalon slave
set_interface_property data EXPORT_OF onchip_flash_0.data

save_system {ip/ufm_rom.qsys}
