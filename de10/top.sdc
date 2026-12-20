create_clock -name clk_50 -period 20.000 [get_ports {clk_50}]
create_generated_clock -name clk_25 -source [get_ports {clk_50}] -divide_by 2 [get_registers {clk_25_reg}]
derive_clock_uncertainty

# Phase F5: 10 MHz Modular ADC clock from altpll (clk_50 / 5). The ADC control
# core synchronizes its own crossing into clk_25; treat the domains as async.
derive_pll_clocks
set_clock_groups -asynchronous \
    -group [get_clocks {clk_50 clk_25}] \
    -group [get_clocks {*u_adc_pll*clk[0]}]
