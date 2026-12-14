PROJECT := top
SOF     := output_files/$(PROJECT).sof
POF     := output_files/$(PROJECT).pof
JTAG_QIP := ip/jtag_uart/synthesis/jtag_uart.qip
RTL_SRCS := rtl/jtag_uart_link.sv rtl/hex_marquee.sv rtl/cmd_parser.sv top.sv

QUARTUS_BIN := $(dir $(shell command -v quartus_sh 2>/dev/null))
SOPC_BIN    := $(QUARTUS_BIN)../sopc_builder/bin
QSYS_SCRIPT := $(if $(shell command -v qsys-script 2>/dev/null),qsys-script,$(SOPC_BIN)/qsys-script)
QSYS_GEN    := $(if $(shell command -v qsys-generate 2>/dev/null),qsys-generate,$(SOPC_BIN)/qsys-generate)

.PHONY: all ip project build program flash sim lint clean

all: build

ip: $(JTAG_QIP)

$(JTAG_QIP): ip/gen_jtag_uart.tcl
	mkdir -p ip
	$(QSYS_SCRIPT) --script=ip/gen_jtag_uart.tcl
	$(QSYS_GEN) ip/jtag_uart.qsys --synthesis=VERILOG --output-directory=ip/jtag_uart

project: $(PROJECT).qpf

$(PROJECT).qpf: project.tcl $(JTAG_QIP)
	quartus_sh -t project.tcl

build: $(SOF)

$(SOF): $(PROJECT).qpf $(RTL_SRCS) top.sdc
	quartus_sh --flow compile $(PROJECT)

program: $(SOF)
	quartus_pgm -m jtag -o "p;$(SOF)@1"

flash: $(POF)
	quartus_pgm -m jtag -o "pv;$(POF)@1"

sim: $(RTL_SRCS) tb/tb_phase_f2.sv
	mkdir -p sim_out
	iverilog -g2012 -DSIMULATION -o sim_out/tb_f2.vvp $(RTL_SRCS) tb/tb_phase_f2.sv
	vvp sim_out/tb_f2.vvp

lint: $(RTL_SRCS)
	verilator --lint-only -Wall -DSIMULATION --top-module top $(RTL_SRCS)

clean:
	rm -rf db incremental_db output_files sim_out ip/jtag_uart ip/jtag_uart.qsys $(PROJECT).qpf $(PROJECT).qsf *.rpt *.chg
