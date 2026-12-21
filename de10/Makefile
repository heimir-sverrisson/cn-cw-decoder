PROJECT  := top
SOF      := output_files/$(PROJECT).sof
POF      := output_files/$(PROJECT).pof
JTAG_QIP := ip/jtag_uart/synthesis/jtag_uart.qip
ADC_QIP  := ip/adc_a0/synthesis/adc_a0.qip
UFM_QIP  := ip/ufm_rom/synthesis/ufm_rom.qip

VGA_SRCS := rtl/vga_font_8x16.sv rtl/vga_cw_console.sv
DSP_SRCS := rtl/rfft256_hann.sv rtl/log_ema_agc.sv rtl/cw_stft_agc.sv
ADC_SRCS := rtl/adc_fir_rom.sv rtl/max10_audio_adc.sv
TCN_SRCS := rtl/sdram_ctrl_64b.sv rtl/ufm_weight_loader.sv rtl/tcn_roms.sv \
            rtl/tcn_mac8_engine.sv rtl/ctc_greedy_decoder.sv rtl/cw_tcn_core.sv
RTL_SRCS := rtl/jtag_uart_link.sv rtl/hex_marquee.sv $(VGA_SRCS) \
            rtl/cmd_parser.sv $(ADC_SRCS) $(DSP_SRCS) $(TCN_SRCS) top.sv
ROM_HEXS := rom/weights_64b.hex rom/weights_sdram_16b.hex \
            rom/weights_ufm_32b.hex rom/weights_ufm_32b.mif \
            rom/bias_i32.hex rom/mult_i16.hex rom/layer_desc.hex

QUARTUS_FALLBACK := $(firstword $(wildcard $(HOME)/intelFPGA_lite/*/quartus/bin/quartus_sh))
QUARTUS_SH  := $(if $(shell command -v quartus_sh 2>/dev/null),quartus_sh,$(if $(QUARTUS_FALLBACK),$(QUARTUS_FALLBACK),quartus_sh))
QUARTUS_BIN := $(dir $(shell command -v $(QUARTUS_SH) 2>/dev/null))
QUARTUS_PGM := $(if $(QUARTUS_BIN),$(QUARTUS_BIN)quartus_pgm,quartus_pgm)
QSYS_DIR    := $(if $(wildcard $(QUARTUS_BIN)../../qsys/bin/qsys-script),$(QUARTUS_BIN)../../qsys/bin,$(QUARTUS_BIN)../sopc_builder/bin)
QSYS_SCRIPT := $(if $(shell command -v qsys-script 2>/dev/null),qsys-script,$(QSYS_DIR)/qsys-script)
QSYS_GEN    := $(if $(shell command -v qsys-generate 2>/dev/null),qsys-generate,$(QSYS_DIR)/qsys-generate)

.PHONY: all ip project build program flash sim sim-sdram sim-ufm sim-f2 sim-f3 sim-f4 sim-f5 sim-vga lint clean

all: build

ip: $(JTAG_QIP) $(ADC_QIP) $(UFM_QIP)

$(JTAG_QIP): ip/gen_jtag_uart.tcl
	mkdir -p ip
	rm -rf ip/jtag_uart
	$(QSYS_SCRIPT) --script=ip/gen_jtag_uart.tcl
	$(QSYS_GEN) ip/jtag_uart.qsys --synthesis=VERILOG --output-directory=ip/jtag_uart

$(ADC_QIP): ip/gen_adc.tcl
	mkdir -p ip
	rm -rf ip/adc_a0
	$(QSYS_SCRIPT) --script=ip/gen_adc.tcl
	$(QSYS_GEN) ip/adc_a0.qsys --synthesis=VERILOG --output-directory=ip/adc_a0

$(UFM_QIP): ip/gen_ufm.tcl
	mkdir -p ip
	rm -rf ip/ufm_rom
	$(QSYS_SCRIPT) --script=ip/gen_ufm.tcl
	$(QSYS_GEN) ip/ufm_rom.qsys --synthesis=VERILOG --output-directory=ip/ufm_rom

rtl/adc_fir_rom.sv: tools/gen_adc_fir.py
	python3 tools/gen_adc_fir.py

project: $(PROJECT).qpf

$(PROJECT).qpf: project.tcl $(JTAG_QIP) $(ADC_QIP) $(UFM_QIP)
	$(QUARTUS_SH) -t project.tcl
	touch $(PROJECT).qpf

build: $(SOF)

$(SOF): $(PROJECT).qpf $(RTL_SRCS) $(ROM_HEXS) top.sdc
	$(QUARTUS_SH) --flow compile $(PROJECT)

program: $(SOF)
	$(QUARTUS_PGM) -m jtag -o "p;$(SOF)@1"

flash: $(POF)
	$(QUARTUS_PGM) -m jtag -o "pv;$(POF)@1"

sim: sim-sdram sim-ufm sim-f2 sim-f3 sim-f4 sim-f5 sim-vga

sim-sdram: rtl/sdram_ctrl_64b.sv tb/sim_is42s16320d.sv tb/tb_sdram_ctrl.sv
	mkdir -p sim_out
	verilator --binary -Wall -DSIMULATION -Wno-DECLFILENAME -Wno-TIMESCALEMOD \
		--top-module tb_sdram_ctrl rtl/sdram_ctrl_64b.sv \
		tb/sim_is42s16320d.sv tb/tb_sdram_ctrl.sv \
		-o tb_sdram_sim --Mdir sim_out/vsdram
	./sim_out/vsdram/tb_sdram_sim

sim-ufm: $(RTL_SRCS) $(ROM_HEXS) tb/sim_is42s16320d.sv tb/tb_ufm_loader.sv
	mkdir -p sim_out
	verilator --binary -Wall -DSIMULATION -Wno-DECLFILENAME -Wno-TIMESCALEMOD \
		--top-module tb_ufm_loader $(RTL_SRCS) tb/sim_is42s16320d.sv \
		tb/tb_ufm_loader.sv -o tb_ufm_sim --Mdir sim_out/vufm
	./sim_out/vufm/tb_ufm_sim

sim-f2: $(RTL_SRCS) $(ROM_HEXS) tb/sim_is42s16320d.sv tb/tb_phase_f2.sv
	mkdir -p sim_out
	iverilog -g2012 -DSIMULATION -o sim_out/tb_f2.vvp $(RTL_SRCS) tb/sim_is42s16320d.sv tb/tb_phase_f2.sv
	vvp sim_out/tb_f2.vvp

sim-f3: $(TCN_SRCS) $(ROM_HEXS) tb/sim_is42s16320d.sv tb/tb_phase_f3.sv
	mkdir -p sim_out
	verilator --binary -Wall -DSIMULATION -Wno-DECLFILENAME -Wno-TIMESCALEMOD \
		--top-module tb_phase_f3 $(TCN_SRCS) tb/sim_is42s16320d.sv \
		tb/tb_phase_f3.sv -o tb_f3_sim --Mdir sim_out/vf3
	./sim_out/vf3/tb_f3_sim

sim-f4: $(RTL_SRCS) $(ROM_HEXS) tb/sim_is42s16320d.sv tb/tb_phase_f4.sv
	mkdir -p sim_out
	verilator --binary -Wall -DSIMULATION -Wno-DECLFILENAME -Wno-TIMESCALEMOD \
		--top-module tb_phase_f4 $(RTL_SRCS) tb/sim_is42s16320d.sv \
		tb/tb_phase_f4.sv -o tb_f4_sim --Mdir sim_out/vf4
	./sim_out/vf4/tb_f4_sim

sim-f5: $(RTL_SRCS) $(ROM_HEXS) tb/sim_is42s16320d.sv tb/tb_phase_f5.sv
	mkdir -p sim_out
	verilator --binary -Wall -DSIMULATION -Wno-DECLFILENAME -Wno-TIMESCALEMOD \
		--top-module tb_phase_f5 $(RTL_SRCS) tb/sim_is42s16320d.sv \
		tb/tb_phase_f5.sv -o tb_f5_sim --Mdir sim_out/vf5
	./sim_out/vf5/tb_f5_sim

sim-vga: $(VGA_SRCS) tb/tb_vga_console.sv
	mkdir -p sim_out
	verilator --binary -Wall -Wno-DECLFILENAME -Wno-TIMESCALEMOD \
		--top-module tb_vga_console $(VGA_SRCS) tb/tb_vga_console.sv \
		-o tb_vga_sim --Mdir sim_out/vvga
	./sim_out/vvga/tb_vga_sim

lint: $(RTL_SRCS)
	verilator --lint-only -Wall -DSIMULATION --top-module top $(RTL_SRCS)

clean:
	rm -rf db incremental_db output_files sim_out ip/jtag_uart ip/jtag_uart.qsys ip/adc_a0 ip/adc_a0.qsys ip/ufm_rom ip/ufm_rom.qsys ip/*.sopcinfo $(PROJECT).qpf $(PROJECT).qsf *.rpt *.chg
