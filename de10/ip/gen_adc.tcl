# Phase F5: MAX 10 Modular ADC ("ADC control core only") for Arduino A0.
#
# DE10-Lite routes Arduino A0..A5 through an on-board 1/2 divider + op-amp
# buffer into ADC1 dual-function inputs ADC1IN1..ADC1IN6 (Modular ADC channels
# 1..6), giving a 0..5 V header input range on the internal 2.5 V reference.
# Channel 1 (= A0) is the only one enabled; max10_audio_adc.sv issues one
# Avalon-ST command per sample at an exact 200 kHz rate and decimates to 8 kHz.
#
# Generate (no GUI):
#   qsys-script --script=ip/gen_adc.tcl
#   qsys-generate ip/adc_a0.qsys --synthesis=VERILOG --output-directory=ip/adc_a0
package require qsys

create_system {adc_a0}
set_project_property DEVICE_FAMILY {MAX 10}
set_project_property DEVICE {10M50DAF484C7G}

add_instance modular_adc_0 altera_modular_adc
set_instance_parameter_value modular_adc_0 {CORE_VAR} {3}
set_instance_parameter_value modular_adc_0 {sample_rate} {0}
set_instance_parameter_value modular_adc_0 {clkdiv} {2}
set_instance_parameter_value modular_adc_0 {refsel} {1}
set_instance_parameter_value modular_adc_0 {use_tsd} {0}
set_instance_parameter_value modular_adc_0 {use_ch0} {0}
set_instance_parameter_value modular_adc_0 {use_ch1} {1}
set_instance_parameter_value modular_adc_0 {use_ch2} {0}
set_instance_parameter_value modular_adc_0 {use_ch3} {0}
set_instance_parameter_value modular_adc_0 {use_ch4} {0}
set_instance_parameter_value modular_adc_0 {use_ch5} {0}
set_instance_parameter_value modular_adc_0 {use_ch6} {0}
set_instance_parameter_value modular_adc_0 {use_ch7} {0}
set_instance_parameter_value modular_adc_0 {use_ch8} {0}

add_interface clock clock sink
set_interface_property clock EXPORT_OF modular_adc_0.clock
add_interface reset_sink reset sink
set_interface_property reset_sink EXPORT_OF modular_adc_0.reset_sink
add_interface adc_pll_clock clock sink
set_interface_property adc_pll_clock EXPORT_OF modular_adc_0.adc_pll_clock
add_interface adc_pll_locked conduit end
set_interface_property adc_pll_locked EXPORT_OF modular_adc_0.adc_pll_locked
add_interface command avalon_streaming sink
set_interface_property command EXPORT_OF modular_adc_0.command
add_interface response avalon_streaming source
set_interface_property response EXPORT_OF modular_adc_0.response

save_system {ip/adc_a0.qsys}
