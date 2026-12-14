create_clock -name clk_50 -period 20.000 [get_ports {clk_50}]
create_generated_clock -name clk_25 -source [get_ports {clk_50}] -divide_by 2 [get_registers {clk_25_reg}]
derive_clock_uncertainty
