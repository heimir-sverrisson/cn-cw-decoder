PROJECT  := top
SOF      := output_files/$(PROJECT).sof
POF      := output_files/$(PROJECT).pof
JTAG_QIP := ip/jtag_uart/synthesis/jtag_uart.qip

DSP_SRCS := rtl/rfft256_hann.sv rtl/log_ema_agc.sv rtl/cw_stft_agc.sv
TCN_SRCS := rtl/tcn_roms.sv rtl/tcn_fifo_arena.sv rtl/tcn_mac8_engine.sv \
            rtl/ctc_greedy_decoder.sv rtl/cw_tcn_core.sv
RTL_SRCS := rtl/jtag_uart_link.sv rtl/hex_marquee.sv rtl/cmd_parser.sv \
            $(DSP_SRCS) $(TCN_SRCS) top.sv
ROM_HEXS := rom/weights_bank0_64b.hex rom/weights_bank1_64b.hex \
            rom/bias_i32.hex rom/mult_i16.hex rom/layer_desc.hex

QUARTUS_BIN := $(dir $(shell command -v quartus_sh 2>/dev/null))
QSYS_DIR    := $(if $(wildcard $(QUARTUS_BIN)../../qsys/bin/qsys-script),$(QUARTUS_BIN)../../qsys/bin,$(QUARTUS_BIN)../sopc_builder/bin)
QSYS_SCRIPT := $(if $(shell command -v qsys-script 2>/dev/null),qsys-script,$(QSYS_DIR)/qsys-script)
QSYS_GEN    := $(if $(shell command -v qsys-generate 2>/dev/null),qsys-generate,$(QSYS_DIR)/qsys-generate)

.PHONY: all ip project build program flash sim sim-f2 sim-f3 sim-f4 lint clean

all: build

ip: $(JTAG_QIP)

$(JTAG_QIP): ip/gen_jtag_uart.tcl
	mkdir -p ip
	rm -rf ip/jtag_uart
	$(QSYS_SCRIPT) --script=ip/gen_jtag_uart.tcl
	$(QSYS_GEN) ip/jtag_uart.qsys --synthesis=VERILOG --output-directory=ip/jtag_uart

project: $(PROJECT).qpf

$(PROJECT).qpf: project.tcl $(JTAG_QIP)
	quartus_sh -t project.tcl
	touch $(PROJECT).qpf

build: $(SOF)

$(SOF): $(PROJECT).qpf $(RTL_SRCS) $(ROM_HEXS) top.sdc
	quartus_sh --flow compile $(PROJECT)

program: $(SOF)
	quartus_pgm -m jtag -o "p;$(SOF)@1"

flash: $(POF)
	quartus_pgm -m jtag -o "pv;$(POF)@1"

sim: sim-f2 sim-f3 sim-f4

sim-f2: $(RTL_SRCS) $(ROM_HEXS) tb/tb_phase_f2.sv
	mkdir -p sim_out
	iverilog -g2012 -DSIMULATION -o sim_out/tb_f2.vvp $(RTL_SRCS) tb/tb_phase_f2.sv
	vvp sim_out/tb_f2.vvp

sim-f3: $(TCN_SRCS) $(ROM_HEXS) tb/tb_phase_f3.sv
	mkdir -p sim_out
	verilator --binary -Wall -Wno-DECLFILENAME -Wno-TIMESCALEMOD \
		--top-module tb_phase_f3 $(TCN_SRCS) tb/tb_phase_f3.sv \
		-o tb_f3_sim --Mdir sim_out/vf3
	./sim_out/vf3/tb_f3_sim

sim-f4: $(RTL_SRCS) $(ROM_HEXS) tb/tb_phase_f4.sv
	mkdir -p sim_out
	verilator --binary -Wall -DSIMULATION -Wno-DECLFILENAME -Wno-TIMESCALEMOD \
		--top-module tb_phase_f4 $(RTL_SRCS) tb/tb_phase_f4.sv \
		-o tb_f4_sim --Mdir sim_out/vf4
	./sim_out/vf4/tb_f4_sim

lint: $(RTL_SRCS)
	verilator --lint-only -Wall -DSIMULATION --top-module top $(RTL_SRCS)

clean:
	rm -rf db incremental_db output_files sim_out ip/jtag_uart ip/jtag_uart.qsys ip/*.sopcinfo $(PROJECT).qpf $(PROJECT).qsf *.rpt *.chg
