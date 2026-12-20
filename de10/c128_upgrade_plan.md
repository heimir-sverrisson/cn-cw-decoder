# DE10-Lite `C = 128` (8-Block, `16.34 s` RF) Upgrade Implementation Plan

## 1. Goal & Motivation

Upgrade the DE10-Lite standalone hardware CW decoder from the M9K-constrained
**`C = 64`, 7-block (`d = 1..64`, `8.15 s` RF, `72,248` trainable params)**
network to the full **`C = 128`, 8-block (`d = 1..128`, `16.34 s` RF,
`294,200` trainable / `289,976` folded params)** network already trained in
`checkpoints/best_model.pt` and QAT-exported in `fpga_export/weights_int8.npz`:

* **Overall 1,000-QSO Streaming CER**: improves from **`5.45%` → `3.16%`**
  (`42%` fewer character errors).
* **Slow QRS CW (`5–12 WPM`)**: improves from **`40.76%` → `10.05%` CER**
  (`4×` error reduction enabled by the 8th `d = 128` dilated block).
* **Weak-Signal (`-10..0 dB` SNR)**: improves from **`28.53%` → `23.10%` CER**.
* **Zero Retraining Needed**: `fpga_export/weights_int8.npz` (`3.51%` INT8 CER)
  and `fpga_export/golden_vectors/golden_vectors.npz` are already generated.

---

## 2. Memory & Clocking Architecture (`M9K` + `64 MB SDRAM` + `MAX 10 UFM`)

Because `C = 128` requires **`279.00 KiB` of `INT8` weights** plus
**`255.25 KiB` of causal delay-line state** (`559.13 KiB` total > `182 KiB`
on-chip M9K), we activate the DE10-Lite's onboard **`64 MB` SDRAM
(`IS42S16320D-7TL`, `32M × 16-bit`)** alongside the MAX 10's internal
**User Flash Memory (`UFM`)** for 100% standalone power-on operation:

```mermaid
flowchart LR
    subgraph Flash["MAX 10 Internal UFM Flash"]
        UFM["On-Chip UFM (279 KiB)<br/>C=128 INT8 Weights in .pof"]
    end
    subgraph SDRAM["Onboard 64 MB SDRAM (100 MHz, 4:1 sync to clk_25)"]
        WBANK["SDRAM Bank 0 (279 KiB)<br/>35,712 x 64-bit Weights"]
        ABANK["SDRAM Bank 1 (256 KiB)<br/>2,048 x 128 B Delay Arena"]
        CTRL["BL=4 64-Bit SDRAM Arbiter<br/>+ 8-Word Weight Prefetch"]
    end
    subgraph Core["MAX 10 On-Chip Logic & M9K (~51 / 182 M9Ks = 28%)"]
        BOOT["Power-On UFM -> SDRAM<br/>Boot Copier & JTAG Loader"]
        ROMS["On-Chip M9K ROMs (28 M9K)<br/>4,280 Bias/Mult + 35 Descs"]
        TCN["34-Layer C=128 8-Lane<br/>cw_tcn_core (25 MHz)"]
    end

    UFM -->|"Power-on (<20 ms)"| BOOT --> CTRL
    CTRL <--> WBANK
    CTRL <--> ABANK
    CTRL <-->|"64-bit Weight & Arena Ports"| TCN
    ROMS --> TCN
```

### Exact Resource & Bandwidth Budget

1. **Onboard `64 MB` SDRAM (`< 0.9%` of `64 MB` used)**:
   * **Bank 0 (`0x00_0000`)**: `35,712 × 64-bit` (`142,848 × 16-bit` =
     `279.00 KiB`) read-only `INT8` convolution weights.
   * **Bank 1 (`0x40_0000`)**: `2,048 × 16 × 64-bit` (`131,072 × 16-bit` =
     `256.00 KiB`) circular causal delay-line arena (`2,042` active frame slots
     × `128 B` per frame).
2. **On-Chip M9K SRAM (`~51 / 182` M9Ks = `28%`, freeing `~118` M9Ks)**:
   * `bias_rom` (`8,192 × 32-bit`, `4,280` used): `16` M9Ks.
   * `mult_rom` (`8,192 × 16-bit`, `4,280` used): `8` M9Ks.
   * `desc_rom` (`64 × 128-bit`, `35` used): `4` M9Ks.
   * Weight prefetch buffer + JTAG-UART (`10`) + VGA (`5`) + STFT (`3`) +
     Audio ADC (`3`): `~23` M9Ks.
3. **Synchronous `4:1` Clocking (`100 MHz` SDRAM / `25 MHz` Core)**:
   * A dedicated PLL (`altpll` from `PIN_P11` `50 MHz`) generates synchronous
     `clk_25` (`25 MHz` core/VGA), `clk_100` (`100 MHz` SDRAM controller), and
     `clk_100_ext` (`100 MHz`, `-3.0 ns` phase shift to `PIN_L14` `DRAM_CLK` to
     meet `IS42S16320D` setup/hold window), eliminating asynchronous CDC
     between `cw_tcn_core` and `sdram_ctrl_64b`.
4. **Real-Time Frame Throughput Budget (`8.00 ms` per STFT Hop)**:
   * Per frame: `35,712` sequential `64-bit` weight reads + `~1,536` `64-bit`
     arena reads + `258` `64-bit` arena writes = **`37,506` `64-bit` transfers**.
   * At `100 MHz` (`BL=4` = `4 × 16-bit = 64-bit` per command, plus sequential
     row burst prefetch for weights), total frame execution takes
     **`~1.8–3.2 ms`** out of the **`8.00 ms`** budget (**`2.5×–4.4×` faster
     than real-time**).
5. **Dual Weight Initialization (Standalone `.pof` + Fast Volatile `.sof`)**:
   * **Standalone Power-On (`make flash`)**: `altera_onchip_flash` (`UFM0/1` +
     `CFM1/2` in *Single Compressed Image with Memory Initialization* mode, up
     to `736 KiB` on `10M50`) holds the `279.00 KiB` weights inside `top.pof`
     and copies them to SDRAM in `< 20 ms` on power-up.
   * **Volatile JTAG Session (`make program`)**: `cmd_parser.sv` &
     `de10_host.py` gain fast SDRAM weight upload & checksum commands so `.sof`
     builds can load/verify weights over USB-Blaster in ~2 seconds without
     erasing flash.

---

## 3. Phased Execution Plan

### Phase C1: `C = 128` 34-Layer Packer & Descriptor Schema (`pack_de10_roms.py`)
* **Files**: `pack_de10_roms.py`, `tests/test_pack_de10_roms.py`
* **Tasks**:
  1. Widen `LayerDescriptor` (`128-bit`) using existing spare bits `[11:0]` so
     `in_slices` supports `1..16` (`5` bits, `C = 128`), `bias_base` supports
     `0..8191` (`13` bits, `4,280` channels), `fifo_base` supports `0..4095`
     (`2,042` slots), and `DESC_ROM_DEPTH = 64` (`34` layers + end sentinel).
  2. Emit `de10/rom/` initialization files from `fpga_export/` (`C = 128`):
     `weights_64b.hex` (`35,712 × 64-bit`), `weights_ufm_32b.hex` / `.mif` for
     on-chip UFM flash, `bias_i32.hex` (`8,192`), `mult_i16.hex` (`8,192`),
     `layer_desc.hex` (`64`), and `512`-frame golden STFT/PCM/argmax vectors.
* **Verification**: `simulate_packed_roms()` bit-exact match (`0` LSB error)
  against `fpga_export/golden_vectors/golden_vectors.npz` + `ruff` + `pytest`.

### Phase C2: `100 MHz` 64-Bit SDRAM Controller & Verilator SDRAM Model
* **Files**: `de10/rtl/sdram_ctrl_64b.sv`, `de10/tb/sim_is42s16320d.sv`,
  `de10/tb/tb_sdram_ctrl.sv`, `de10/Makefile`
* **Tasks**:
  1. Implement `sdram_ctrl_64b.sv` driving `IS42S16320D` (`CAS = 2` or `3` @
     `100 MHz`): `200 µs` power-up init, distributed `7.8 µs` auto-refresh,
     3-port arbiter (`boot/host loader` write/readback port, `weight`
     sequential burst prefetch port, and `arena` `BL=4` `64-bit` read/write
     port).
  2. Build a cycle-accurate Verilator behavioral `IS42S16320D` SDRAM model
     enforcing bank/row activation, precharge, `CAS` latency, burst length, and
     refresh timing.
* **Verification**: Standalone Verilator testbench (`make sim-sdram`) testing
  boot write/verify of `35,712` weight words, interleaved `BL=4` arena
  reads/writes across row boundaries, and auto-refresh preemption.

### Phase C3: 34-Layer `C = 128` TCN Core (`cw_tcn_core.sv`) & End-to-End Sim
* **Files**: `de10/rtl/tcn_roms.sv`, `de10/rtl/cw_tcn_core.sv`,
  `de10/tb/tb_phase_f2.sv`, `de10/tb/tb_phase_f3.sv`, `de10/tb/tb_phase_f4.sv`,
  `de10/tb/tb_phase_f5.sv`
* **Tasks**:
  1. Upgrade `cw_tcn_core.sv` to `C = 128` (`vbuf[0:3][0:15]`,
     `scratch_dst[0:15]`, `6-bit` `layer_idx`, `11-bit` `wr_ptrs[0:63]` &
     `tap_slot_q`, `12-bit` `frames_seen`, `16-bit` `w_ptr`, `13-bit`
     `rom_bm_addr`) and replace fixed 1-cycle M9K weight/arena reads with
     `req/rvalid` SDRAM port handshakes.
  2. Update `tcn_roms.sv` to hold `8,192 × 32-bit` `bias_rom`, `8,192 × 16-bit`
     `mult_rom`, and `64 × 128-bit` `desc_rom` in M9K.
* **Verification**: Run all Verilator testbenches (`make sim`) against the
  `C = 128` golden vectors and assert **100% bit-exact match** across all 56
  `INT16` head logits and end-to-end PCM / Arduino `A0` `"CQ CQ"` decoding,
  plus verify frame cycle count fits comfortably inside `8.0 ms`.

### Phase C4: UFM Boot Loader, JTAG Weight Loader, Quartus Fit & Timing Closure
* **Files**: `de10/ip/gen_ufm.tcl`, `de10/rtl/ufm_weight_loader.sv`,
  `de10/rtl/cmd_parser.sv`, `de10/rtl/vga_cw_console.sv`, `de10/top.sv`,
  `de10/project.tcl`, `de10/top.sdc`, `de10_host.py`,
  `tests/test_de10_host.py`, `de10/resource_usage.md`, `de10/resource_usage.pdf`
* **Tasks**:
  1. Generate `altera_onchip_flash` via CLI (`qsys-script` — zero GUI) preloaded
     with `C = 128` weights and implement `ufm_weight_loader.sv` to burst-copy
     UFM → SDRAM Bank 0 at power-on (`< 20 ms`), holding `cw_tcn_core` in reset
     until `weights_ready` asserts.
  2. Add JTAG-UART SDRAM weight upload & CRC/checksum verification commands in
     `cmd_parser.sv` and `de10_host.py` (`--load-weights`, `--diag` SDRAM test)
     so volatile `make program` `.sof` runs work without reflashing `.pof`.
  3. Add DE10-Lite SDRAM pin assignments (`DRAM_ADDR[12:0]`, `DRAM_DQ[15:0]`,
     `DRAM_BA[1:0]`, `DRAM_CLK`, `RAS/CAS/WE/CS/CKE/DQM`) in `project.tcl` and
     `100 MHz` / `-3 ns` external SDRAM I/O constraints in `top.sdc`.
  4. Run full `make ip && make build` Quartus compilation, confirm `0.000 ns`
     TNS across all corners, and regenerate `resource_usage.md` & `.pdf`.
