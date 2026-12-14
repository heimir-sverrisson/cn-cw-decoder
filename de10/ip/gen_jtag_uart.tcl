package require qsys

create_system {jtag_uart}
set_project_property DEVICE_FAMILY {MAX 10}
set_project_property DEVICE {10M50DAF484C7G}

add_instance jtag_uart_0 altera_avalon_jtag_uart
set_instance_parameter_value jtag_uart_0 {allowMultipleConnections} {0}
set_instance_parameter_value jtag_uart_0 {readBufferDepth} {8192}
set_instance_parameter_value jtag_uart_0 {readIRQThreshold} {8}
set_instance_parameter_value jtag_uart_0 {simInputCharacterStream} {}
set_instance_parameter_value jtag_uart_0 {simInteractiveOptions} {NO_INTERACTIVE_WINDOWS}
set_instance_parameter_value jtag_uart_0 {useRegistersForReadBuffer} {0}
set_instance_parameter_value jtag_uart_0 {useRegistersForWriteBuffer} {0}
set_instance_parameter_value jtag_uart_0 {useRelativePathForSimFile} {0}
set_instance_parameter_value jtag_uart_0 {writeBufferDepth} {1024}
set_instance_parameter_value jtag_uart_0 {writeIRQThreshold} {8}

add_interface clk clock sink
set_interface_property clk EXPORT_OF jtag_uart_0.clk
add_interface reset reset sink
set_interface_property reset EXPORT_OF jtag_uart_0.reset
add_interface av avalon slave
set_interface_property av EXPORT_OF jtag_uart_0.avalon_jtag_slave
add_interface irq interrupt sender
set_interface_property irq EXPORT_OF jtag_uart_0.irq

save_system {ip/jtag_uart.qsys}
