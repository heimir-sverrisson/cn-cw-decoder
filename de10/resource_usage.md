# DE10-Lite (`Intel MAX 10 10M50DAF484C7G`) Resource Utilization Report

**Project**: Standalone Causal `C = 128` CW Morse Neural Decoder (Phases F1–F5 & C1–C4 Complete)  
**Board**: Terasic DE10-Lite (`64 MB` ISSI `IS42S16320D-7TL` SDRAM)  
**FPGA Device**: Intel MAX 10 `10M50DAF484C7G` (`484-pin FBGA`, Speed Grade `C7`)  
**Toolchain**: Quartus Prime `23.1std.0 Build 991 Lite Edition` (Final Post-Fit & Multi-Corner Sign-Off STA)  
**Source Reports**: `de10/output_files/top.fit.rpt`, `top.sta.rpt`, `top.flow.rpt`, `top.asm.rpt`

---

## 1. Executive Summary

The DE10-Lite hardware decoder now runs the **full `C = 128`, 8-block, 34-layer `INT8` (`W8A8`) `CausalCwTcn` (`294,200` trainable / `289,976` BN-folded parameters, `16.34 s` causal receptive field, `3.16%` streaming CER)** alongside the **MAX 10 Modular ADC + `200 kHz → 8 kHz` CIC/64-tap Kaiser FIR decimator**, **256-point causal Radix-2 RFFT + Log-EMA AGC**, **`100 MHz` 64-bit burst SDRAM controller & sequential weight prefetcher**, **power-on UFM flash boot loader**, **`640×480 @ 60 Hz` VGA spectrum scope & `80×26` terminal**, **6-digit 7-segment marquee**, and **USB-Blaster JTAG-UART streaming & hot-reload link**.

By storing the unified `"CW12"` neural model image (`313.45 KiB`) in **MAX 10 User Flash Memory (`UFM`)** under `"SINGLE IMAGE"` (zero-ERAM) mode and auto-copying weights into **SDRAM Bank 0 (`279.0 KiB`)** and biases/multipliers/descriptors into **on-chip M9K SRAM (`52` M9Ks)** at power-on (`< 20 ms`), M9K block utilization drops from `92.86%` (`C = 64`) down to **`38.46%` (`70 / 182` M9Ks)** while operating 100% standalone from `.pof` flash with no host PC required.

| Resource Category | Used | Available | Utilization | Free / Remaining | Status |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **FPGA Logic Elements (LEs)** | `31,036` | `49,760` | **62.37%** | `18,724` (`37.63%`) | Comfortable logic margin |
| **Dedicated Logic Registers** | `13,429` (+`65` I/O) | `49,760` | **26.99%** | `36,331` (`73.01%`) | Light register pressure |
| **M9K SRAM Blocks (`9 Kb` each)** | `70` | `182` | **38.46%** | `112` (`61.54%`) | `112` M9Ks freed via SDRAM |
| **Logical Block Memory Payload** | `505,728 bits` (`61.7 KiB`) | `1,677,312 bits` (`204.8 KiB`) | **30.15%** | `1,171,584 bits` | Zero ERAM init required |
| **User Flash Memory (`UFM`)** | `313.45 KiB` (`1 / 1` block) | `448.00 KiB` (`114,688 × 32b`) | **69.97%** | `134.55 KiB` (`30.03%`) | Standalone `"CW12"` boot image |
| **DSP `9×9` Multiplier Elements** | `48` (`24` `18×18` blocks) | `288` (`144` `18×18` blocks) | **16.67%** | `240` (`120` `18×18` blocks) | >83% DSP capacity free |
| **On-Die 12-Bit SAR ADC Blocks** | `1` (`ADC1`, Ch. 1 / `A0`) | `2` (`ADC1`, `ADC2`) | **50.00%** | `1` block + `15` analog inputs | `A1..A5` & `ADC2` free |
| **Phase-Locked Loops (PLLs)** | `1` (`PLL_1`: `10` & `100 MHz`) | `4` | **25.00%** | `3` PLLs | Single `500 MHz`-VCO PLL |
| **Global Clock Networks** | `7` | `20` | **35.00%** | `13` networks | `65%` free |
| **FPGA User I/O Pins** | `124` (`85` UI + `39` SDRAM) | `360` | **34.44%** | `236` pins (`65.56%`) | All GPIO/Arduino I/O free |
| **Onboard External SDRAM** | `535.0 KiB` (`0.52 MiB`) | `64 MB` (`65,536 KiB`) | **0.82%** | `63.48 MB` (`99.18%`) | Bank 0 weights + Bank 1 arena |

```mermaid
xychart-beta
    title "MAX 10 (10M50DAF484C7G) & DE10-Lite C=128 Resource Utilization (%)"
    x-axis ["LABs", "UFM Payload", "Logic (LEs)", "ADC Blocks", "M9K Blocks", "Global Clks", "User I/O", "Mem Bits", "Registers", "PLLs", "DSP Mults", "Ext SDRAM"]
    y-axis "Utilization (%)" 0 --> 100
    bar [75.7, 70.0, 62.4, 50.0, 38.5, 35.0, 34.4, 30.2, 27.0, 25.0, 16.7, 0.8]
```

### Key Takeaways
1. **4× Larger Neural Model (`294k` Params, `16.34 s` RF, `3.16%` CER)**: Doubling channel width from `C = 64` to `C = 128` and adding dilation `d = 128` (`8` blocks / `34` conv layers) reduces overall quantized streaming CER by **42% relatively (`5.45% → 3.16%`)** and cuts slow `5–12 WPM` Morse error by **`4.06×` (`40.76% → 10.05%`)**.
2. **Zero-ERAM Standalone `.pof` Boot (`70.0%` UFM, `38.5%` M9K, `0.82%` SDRAM)**: Mapping the four tiny constant DSP/font tables (~`3.4 KiB`) to LUT logic eliminates Quartus ERAM flash partitioning, unlocking the full **`448 KiB` MAX 10 UFM** for the `313.45 KiB` `"CW12"` weight/bias/descriptor image while freeing **`112` on-chip M9K blocks**.
3. **Full Sign-Off Timing Closure (`0.000 ns` TNS Across All Corners)**: Unified `PLL_1` (`500 MHz` VCO) drives `ADC1` (`10 MHz` on `C0`), internal `clk_sdram` (`100 MHz`, **`109.75 MHz` worst-case `85 °C` Fmax**, `+0.888 ns` setup slack), and external `dram_clk` (`100 MHz` `-3.0 ns`, `+3.733 ns` setup / `+2.569 ns` hold slack), while `clk_25` achieves **`40.61 MHz` `85 °C` Fmax** (`+15.377 ns` setup slack) and completes all `285,696` MACs/frame in **`4.70 ms` (`58.8%` of the `8.00 ms` hop)**.

---

## 2. MAX 10 (`10M50DAF484C7G`) Silicon Resource Breakdown

All figures below come directly from the Quartus Fitter (`top.fit.rpt` → *Fitter Resource Usage Summary*, *Fitter DSP Block Usage Summary*, and *Routing Usage Summary*).

### 2.1 Logic, Registers & Routing Fabric

| Silicon Resource | Used | Available | % Used | Remaining | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Total Logic Elements (LEs)** | `31,036` | `49,760` | `62.37%` | `18,724` | `+11,838` LEs vs. `C = 64` (`128 B` vector regs + SDRAM + UFM) |
| ↳ Combinational with no register | `17,607` | — | `35.38%` | — | Pure LUT logic (incl. LUT-mapped font/Hann/twiddle/FIR tables) |
| ↳ Combinational with a register | `9,348` | — | `18.79%` | — | Packed LUT + flip-flop in single LE |
| ↳ Register-only LEs | `4,081` | — | `8.20%` | — | Activation buffers & pipeline registers without LUT |
| **Total Combinational Functions** | `26,955` | `49,760` | `54.17%` | `22,805` | `18,459` 4-LUT, `5,453` 3-LUT, `3,043` ≤2-LUT |
| ↳ Normal LUT mode | `23,688` | — | `47.60%` | — | General boolean logic, muxes & LUT ROMs |
| ↳ Arithmetic LUT mode | `3,267` | — | `6.57%` | — | Carry-chain adders, accumulators, counters |
| **Total Registers** | `13,494` | `51,509` | `26.20%` | `38,015` | Excludes internal M9K & DSP pipeline regs |
| ↳ Dedicated logic registers | `13,429` | `49,760` | `26.99%` | `36,331` | Core fabric flip-flops (`3× 128 B` ping-pong vectors, etc.) |
| ↳ I/O cell fast registers | `65` | `1,749` | `3.72%` | `1,684` | `FAST_OUTPUT` / `FAST_INPUT` / `FAST_OE` on `dram_*` pins |
| **Logic Array Blocks (LABs)** | `2,355` | `3,110` | `75.72%` | `755` | Partially or completely occupied `16-LE` LABs |
| **Interconnect Routing (Average)** | — | — | `24.7%` | `75.3%` | `23.7%` horizontal / `26.2%` vertical |
| **Interconnect Routing (Peak)** | — | — | `59.4%` | `40.6%` | `58.5%` horizontal / `62.9%` vertical (uncongested) |

### 2.2 Memory, Flash, DSP & Mixed-Signal / System Hard Blocks

| Hard IP / Memory Block | Used | Available | % Used | Remaining | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **M9K Block RAMs** | `70` | `182` | `38.46%` | `112` | `9,216` raw bits (`1,024 B` non-parity) per M9K |
| **Logical Block Memory Bits** | `505,728` | `1,677,312` | `30.15%` | `1,171,584` | `61.73 KiB` active on-chip SRAM payload (`0` ERAM bits) |
| **Physical Implementation Bits** | `645,120` | `1,677,312` | `38.46%` | `1,032,192` | `70 × 9,216` physical bits allocated |
| **User Flash Memory (`UFM`)** | `1` (`80,244 × 32b`) | `1` (`114,688 × 32b`) | `69.97%` payload | `34,444 × 32b` (`134.6 KiB`) | `"SINGLE IMAGE"` mode (`448.0 KiB` contiguous UFM) |
| **Embedded `18×18` DSP Blocks** | `24` | `144` | `16.67%` | `120` | Configured as `19 × 18×18` + `10 × 9×9` multipliers |
| **Embedded `9-bit` DSP Elements** | `48` | `288` | `16.67%` | `240` | Identical multiplier count to `C = 64` (8-lane MAC reused) |
| **12-Bit 1 MSPS SAR ADC Blocks** | `1` | `2` | `50.00%` | `1` | `ADC1` Ch. 1 (`PIN_F5` / Arduino `A0`) @ `200 kSPS` |
| **Analog PLLs** | `1` | `4` | `25.00%` | `3` | Unified `PLL_1` (`500 MHz` VCO): `10 MHz` ADC + `2× 100 MHz` SDRAM |
| **Global Clock Networks (`GCLK`)** | `7` | `20` | `35.00%**` | `13` | `clk_50`, `clk_25`, `3× PLL_1`, `TCK`, `rst` |
| **JTAG TAP Controller (`sld_hub`)** | `1` | `1` | `100.00%` | `0` | Multiplexes programming & `jtag_uart` over USB |
| **CRC / Remote Update / Int. Osc.** | `0` | `1` each | `0.00%` | `1` each | Unused hard system primitives |

### 2.3 `C = 64` (Phase F5) vs. `C = 128` (Phase C4) Post-Fit Silicon Comparison

| Metric | Phase F5 (`C = 64`, M9K-Only) | Phase C4 (`C = 128`, SDRAM + UFM) | Delta & Architectural Driver |
| :--- | ---: | ---: | :--- |
| **BN-Folded Parameters** | `70,392` (`8.15 s` RF) | **`289,976` (`16.34 s` RF)** | **`+4.12×` parameters**, **`2.00×` receptive field**, **`3.16%` CER** |
| **M9K Blocks** | `169 / 182` (`92.86%`) | **`70 / 182` (`38.46%`)** | **`−99` M9Ks (`−58.6%`)**; weights & delay arena moved to SDRAM |
| **Logic Elements (LEs)** | `19,198 / 49,760` (`38.58%`) | **`31,036 / 49,760` (`62.37%`)** | `+11,838` LEs (`16×64b` TCN vector regs, `sdram_ctrl_64b`, `ufm_weight_loader`, LUT ROMs, JTAG loader) |
| **`18×18` DSP Blocks** | `24 / 144` (`16.67%`) | **`24 / 144` (`16.67%`)** | **`+0` DSPs** (same 8-lane `INT8×INT8` MAC time-multiplexed across 34 layers) |
| **Analog PLLs** | `1 / 4` (`25.00%`) | **`1 / 4` (`25.00%`)** | **`+0` PLLs** (`10 MHz` ADC + `2× 100 MHz` SDRAM consolidated on `PLL_1`) |
| **MAX 10 UFM Payload** | `0 / 64 KiB` (ERAM in CFM) | **`313.5 / 448.0 KiB` (`70.0%`)** | Zero-ERAM `"SINGLE IMAGE"` unlocks full `448 KiB` UFM for standalone boot |
| **External SDRAM Used** | `0 / 64 MB` (`0.00%`) | **`535.0 KiB / 64 MB` (`0.82%`)** | `279.0 KiB` Bank 0 weights + `256.0 KiB` Bank 1 circular delay arena |

---

## 3. Subsystem-by-Subsystem Resource Utilization

Extracted from `top.fit.rpt` → *Fitter Resource Utilization by Entity*:

| Hierarchy Module (`Instance`) | Role in Pipeline | Logic Elements | % of Chip LEs | Dedicated Registers | Memory Bits | Physical M9Ks | DSP `9-bit` Elem. (`9×9` / `18×18`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`cw_tcn_core`** (`u_tcn_core`) | 34-layer `C=128` `INT8` TCN + 8-lane MAC + CTC | **`15,630`** | `31.41%` | `7,939` | `400,768` | **`52`** (`28.6%`) | **`14`** (`8` / `3`) |
| ↳ `tcn_roms` (`u_roms`) | Dual-port `8,192`-deep Bias/Mult & `64`-deep Desc RAMs | `0` | `0.00%` | `0` | `400,768` | `52` | `0` |
| ↳ `tcn_mac8_engine` (`u_mac8`) | 8-lane `INT8×INT8` MAC + dyadic shift-clamp | `1,533` | `3.08%` | `201` | `0` | `0` | `14` (`8` / `3`) |
| ↳ `ctc_greedy_decoder` (`u_ctc`) | 56-way `INT16` argmax + blank/repeat collapse | `114` | `0.23%` | `39` | `0` | `0` | `0` |
| ↳ Sequencer & `128 B` vector regs | 34-layer micro-sequencer & `3× 128 B` activation regs | `13,983` | `28.10%` | `7,699` | `0` | `0` | `0` |
| **`cmd_parser`** (`u_parser`) | JTAG-UART parser (`P/R/M/F/S/A/W` + `Q/B/L/U` loader) | **`4,013`** | `8.06%` | `1,475` | `0` | **`0`** (`0.0%`) | **`0`** |
| **`sdram_ctrl_64b`** (`u_sdram_ctrl`) | `100 MHz` `IS42S16320D` controller + `64×64b` prefetch | **`3,590`** | `7.21%` | `565` (+`65` I/O) | `4,096` | **`2`** (`1.1%`) | **`0`** |
| **`cw_stft_agc`** (`u_stft_agc`) | `8 kHz` 128-pt Hann + 256-pt RFFT + Log-EMA AGC | **`2,884`** | `5.80%` | `1,220` | `2,048` | **`1`** (`0.5%`) | **`26`** (`2` / `12`) |
| ↳ `log_ema_agc` (`u_agc`) | `10·log10` LUT, 16-bin bitonic sort, causal EMA | `1,716` | `3.45%` | `847` | `0` | `0` | `6` (`0` / `3`) |
| ↳ `rfft256_hann` (`u_rfft`) | PCM ring (`1` M9K), LUT Hann/twiddles, Radix-2 RFFT | `1,166` | `2.34%` | `373` | `2,048` | `1` | `20` (`2` / `9`) |
| **`vga_cw_console`** (`u_vga`) | `640×480@60Hz` 16-bin CW scope + `80×26` TTY + LUT font | **`2,154`** | `4.33%` | `450` | `14,848` | **`3`** (`1.6%`) | **`0`** |
| **`max10_audio_adc`** (`u_audio_adc`) | Modular ADC (`ADC1`) + CIC/64-tap LUT FIR `200k→8k` | **`1,158`** | `2.33%` | `682` | `9,728` | **`2`** (`1.1%`) | **`8`** (`0` / `4`) |
| **`ufm_weight_loader`** (`u_weight_loader`) | Power-on `ufm_rom` boot copier + `"CW12"` XOR verifier | **`1,033`** | `2.08%` | `713` | `0` (`1` UFM) | **`0`** (`0.0%`) | **`0`** |
| **`hex_marquee`** (`u_marquee`) | 6-digit 7-segment scrolling CW character ticker | **`377`** | `0.76%` | `48` | `0` | **`0`** (`0.0%`) | **`0`** |
| **`jtag_uart_link`** (`u_link`) | `alt_jtag_atlantic` + `8 KiB` RX / `1 KiB` TX FIFOs | **`327`** | `0.66%` | `224` | `74,240` | **`10`** (`5.5%`) | **`0`** |
| **`sld_hub` + `top` + `u_sdram_pll`** | JTAG hub (`135` LEs), `PLL_1`, clock/mux/LEDs (`135` LEs) | **`270`** | `0.54%` | `113` | `0` | **`0`** (`0.0%`) | **`0`** |
| **Total Post-Fit Design** *(1)* | **Complete Standalone `C=128` DE10-Lite CW Decoder** | **`31,036`** | **`62.37%`** | **`13,429`** (+`65` I/O) | **`505,728`** | **`70`** (`38.46%`) | **`48`** (`10` / `19`) |

*(1) Module LE sum is `31,436`; Quartus packs `400` LUT/register pairs across module boundaries, yielding `31,036` physical LEs.*

---

## 4. Memory Hierarchy Allocation (UFM Flash + External SDRAM + On-Chip M9K)

### 4.1 Three-Tier Memory Architecture

| Tier | Physical Medium | Total Capacity | Active Payload | Allocated Footprint | % Used | Stored Tensors & Role |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Non-Volatile Boot** | MAX 10 Internal `UFM` (`Sectors 1..3`) | `448.00 KiB` (`114,688 × 32b`) | `313.45 KiB` (`80,244 × 32b`) | `313.45 KiB` | **`69.97%`** | Unified `"CW12"` header + weights + biases + mults + descriptors |
| **External DRAM** | Onboard `IS42S16320D` (`100 MHz` `BL=4`) | `65,536 KiB` (`64.00 MiB`) | `534.00 KiB` | `535.00 KiB` | **`0.82%`** | Bank 0: `35,712 × 64b` weights (`279 KiB`); Bank 1: `2,048 × 128B` arena (`256 KiB`) |
| **On-Chip SRAM** | MAX 10 `M9K` Dual-Port RAMs (`0` ERAM) | `182` M9Ks (`1,677,312` bits) | `61.73 KiB` (`505,728` bits) | `70` M9Ks | **`38.46%`** | TCN bias/mult/desc tables (`52`), JTAG/VGA/ADC/STFT FIFOs (`16`), SDRAM prefetch (`2`) |

### 4.2 Detailed On-Chip M9K Block RAM Allocation (`70 / 182` Blocks)

Across all **12 block RAM instances** in `top.fit.rpt` → *Fitter RAM Summary* (**zero ROMs / zero ERAM initialization** — all tables are Simple Dual-Port SRAMs populated at boot or runtime):

| Subsystem | Memory Instance | Mode | Organization (`Depth × Width`) | Logical Bits | Physical M9Ks | % of Chip M9Ks |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| **TCN Core** | `tcn_roms\|bias_rom` (`INT32` folded BN biases, `4,280` active) | Simple Dual-Port | `8,192 × 32` | `262,144` (`32.0 KiB`) | `32` | `17.58%` |
| **TCN Core** | `tcn_roms\|mult_rom` (`INT16` dyadic multipliers, `4,280` active) | Simple Dual-Port | `8,192 × 16` | `131,072` (`16.0 KiB`) | `16` | `8.79%` |
| **TCN Core** | `tcn_roms\|desc_rom` (`34` layer micro-descriptors + sentinel) | Simple Dual-Port | `64 × 118` (`128b` RTL) | `7,552` (`0.92 KiB`) | `4` | `2.20%` |
| **SDRAM Ctrl** | `u_sdram_ctrl\|pf_ram` (`100→25 MHz` Gray-FIFO weight cache) | Dual-Clock SDP | `64 × 64` | `4,096` (`512 B`) | `2` | `1.10%` |
| **JTAG-UART** | `jtag_uart_0\|rfifo` (host→FPGA burst RX FIFO) | Simple Dual-Port | `8,192 × 8` | `65,536` (`8.0 KiB`) | `8` | `4.40%` |
| **JTAG-UART** | `jtag_uart_0\|wfifo` (FPGA→host TX FIFO) | Simple Dual-Port | `1,024 × 8` | `8,192` (`1.0 KiB`) | `1` | `0.55%` |
| **JTAG-UART** | `u_link\|tx_fifo` (response framing queue) | Simple Dual-Port | `64 × 8` | `512` (`64 B`) | `1` | `0.55%` |
| **VGA Console** | `u_vga\|text_ram` (`80 × 26` character VRAM) | Simple Dual-Port | `2,048 × 7` | `14,336` (`1.75 KiB`) | `2` | `1.10%` |
| **VGA Console** | `u_vga\|rx_fifo` (decoded char line-wrap queue) | Simple Dual-Port | `64 × 8` | `512` (`64 B`) | `1` | `0.55%` |
| **STFT + AGC** | `u_rfft\|pcm_ring` (128-sample sliding hop buffer) | Simple Dual-Port | `128 × 16` | `2,048` (`256 B`) | `1` | `0.55%` |
| **Audio ADC** | `u_audio_adc\|fifo_mem` (`8 kHz` PCM burst FIFO) | Simple Dual-Port | `512 × 16` | `8,192` (`1.0 KiB`) | `1` | `0.55%` |
| **Audio ADC** | `u_audio_adc\|fbuf` (64-sample `24-bit` FIR history) | Simple Dual-Port | `64 × 24` | `1,536` (`192 B`) | `1` | `0.55%` |
| **Total** | **12 Simple Dual-Port Block Memories (`0` ERAM)** | — | — | **`505,728` (`61.73 KiB`)** | **`70 / 182`** | **`38.46%`** |
| **Free** | **Unallocated M9K Blocks** | — | — | **`1,171,584` (`112` M9Ks)** | **`112 / 182`** | **`61.54%`** |

---

## 5. Embedded DSP Multiplier Allocation (`24 / 144` `18×18` Blocks)

The 8-lane `INT8 × INT8` MAC engine is time-multiplexed across all 34 TCN layers, so upgrading from `C = 64` to `C = 128` requires **zero additional DSP multipliers** (`24 / 144` `18×18` blocks = `16.67%`):

| Subsystem | Arithmetic Operations | `9×9` Multipliers | `18×18` Multipliers | `9-bit` Elements Used | Equivalent `18×18` Blocks | % of Chip DSPs |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`rfft256_hann`** | `Q1.15` Hann windowing, Radix-2 complex butterfly, $I^2 + Q^2$ bin power (`Mult0..Mult4`) | `2` | `9` | `20` | `10.0` | `6.94%` |
| **`tcn_mac8_engine`** | 8 parallel `INT8 × INT8` MAC lanes (`Mult0..Mult7`), `INT32 × INT16` dyadic requantizer (`Mult8`), residual branch scaler (`Mult9`) | `8` | `3` | `14` | `7.0` | `4.86%` |
| **`max10_audio_adc`** | 64-tap `24 × 18` Kaiser FIR MAC (`Mult0`) and `×16/625` CIC gain normalizer (`Mult1`) | `0` | `4` | `8` | `4.0` | `2.78%` |
| **`log_ema_agc`** | Linear excess-SNR to `[0..127]` `INT8` scaling (`Mult0..Mult1`) | `0` | `3` | `6` | `3.0` | `2.08%` |
| **Total Used** | **All DSP Front-End + Neural Inference Stages** | **`10`** | **`19`** | **`48 / 288`** | **`24 / 144`** | **`16.67%`** |
| **Free** | **Remaining Hardware Multipliers** | — | — | **`240 / 288`** | **`120 / 144`** | **`83.33%`** |

---

## 6. DE10-Lite Board-Level Peripherals & I/O Pin Utilization

### 6.1 Board-Level Hardware Inventory (Used vs. Available)

| DE10-Lite Onboard Peripheral | Available on Board | Used by CW Decoder | % Used | Free / Unused | Role / Notes |
| :--- | :--- | :--- | ---: | :--- | :--- |
| **External SDRAM (`IS42S16320D`)** | `64 MB` (`32M × 16-bit`, `39` pins) | **`535.0 KiB`** (`39` pins) | **0.82%** | **`63.48 MB` (`99.18%`)** | Bank 0 weights (`279 KiB`) + Bank 1 delay arena (`256 KiB`) |
| **Clock Oscillators** | `3` (`2× 50 MHz`, `1× 10 MHz`) | **`1`** (`MAX10_CLK1_50` `PIN_P11`) | **33.3%** | **`2`** (`CLK2_50`, `ADC_CLK_10`) | `PIN_P11` drives `25 MHz` core + unified `PLL_1` (`10`/`100 MHz`) |
| **USB-Blaster JTAG / UART Port** | `1` (Mini-USB B via MAX II CPLD) | **`1`** | **100.0%** | `0` | Programming + `jtag_uart` PCM/STFT/`--listen`/`--load-weights` |
| **VGA `4:4:4` Video DAC (`DB-15`)** | `1` (`12-bit` RGB + `HS`/`VS`, `14` pins) | **`1`** (`14` pins) | **100.0%** | `0` | `640×480 @ 60 Hz` 16-bin CW scope + `80×26` TTY (`16.34 s` RF) |
| **7-Segment Displays (`HEX5..0`)** | `6` digits (`48` segment/DP pins) | **`6` digits** (`48` pins) | **100.0%** | `0` digits (`6` DPs held off) | Live left-scrolling decoded CW marquee |
| **User Red LEDs (`LEDR9..0`)** | `10` LEDs (`10` pins) | **`10` LEDs** (`10` pins) | **100.0%** | `0` | 4 views: S-meter, A0 ADC, pipeline (`sdram`/`model_ready`), link |
| **Slide Switches (`SW9..0`)** | `10` switches (`10` pins) | **`7` active** (`10` wired) | **70.0%** | **`3` spare** (`SW[7:5]`) | `SW[0]` A0/USB, `SW[1]` amber, `SW[4:2]` gain, `SW[9:8]` LEDs |
| **Pushbuttons (`KEY1..0`)** | `2` Schmitt-trigger keys (`2` pins) | **`1` active** (`2` wired) | **50.0%** | **`1` spare** (`KEY[1]`) | `KEY[0]` resets DSP/TCN/SDRAM & triggers fresh UFM boot |
| **Arduino Analog Inputs (`A0..A5`)** | `6` channels (`0–5 V` op-amp `÷2`) | **`1` channel** (`A0` / `PIN_F5`) | **16.7%** | **`5` channels** (`A1..A5`) | Live transceiver AF audio in (`2.5 V` bias + `RC` LPF) |
| **Arduino Digital Header (`IO0..15`)** | `16` digital I/O + `RESET_N` (`17` pins) | **`0` pins** | **0.0%** | **`17` pins (`100%`)** | Completely free for shields / audio DAC / PTT |
| **`2×20` GPIO Expansion (`JP1`)** | `36` `3.3 V` digital I/O pins | **`0` pins** | **0.0%** | **`36` pins (`100%`)** | Completely free for external RF/audio hardware |
| **`ADXL345` 3-Axis Accelerometer** | `1` digital G-Sensor (`6` pins) | **`0`** (`0` pins) | **0.0%** | **`1` sensor (`100%`)** | Completely unused |

### 6.2 FPGA Package Pin & I/O Bank Occupancy

Out of **`360` user-capable I/O pins** on the `484-FBGA` package, **`124` User RTL Pins (`34.44%`)** are assigned by `top.sv` (`85` UI/clock pins + `39` `3.3-V LVTTL` SDRAM pins in Banks `5` and `6` using `65` dedicated IOE fast input/output/OE registers), leaving **`236` user digital I/O pins (`65.56%`)** free:

| I/O Bank | `VCCIO` | Pins Used / Total | % Used | Assigned Board Signals |
| :--- | ---: | ---: | ---: | :--- |
| **Bank `1A`** | `2.5 V` | `16 / 16` | `100.0%` | Dual-function `ADC1IN[8:1]` & `ADC2IN[8:1]` (`PIN_F5` = Arduino `A0`) |
| **Bank `1B`** | `2.5 V` | `4 / 24` | `16.7%` | JTAG TAP (`TMS`, `TCK`, `TDI`, `TDO`) |
| **Bank `2`** | `3.3 V` | `11 / 36` | `30.6%` | VGA (`vga_b[3:0]`, `vga_g[3:0]`, `vga_r[1]`, `vga_hs`, `vga_vs`) |
| **Bank `3`** | `3.3 V` | `4 / 48` | `8.3%` | `clk_50` (`PIN_P11`) + `vga_r[3:2]`, `vga_r[0]` |
| **Bank `4`** | `2.5 V` | `0 / 48` | `0.0%` | Completely free (`JP1` GPIO expansion bank) |
| **Bank `5`** | `3.3 V` | `30 / 40` | `75.0%` | External SDRAM address, control, and data bus (`dram_*`) |
| **Bank `6`** | `3.3 V` | `39 / 60` | `65.0%` | 7-Segment displays (`HEX5..HEX1`) + `9` SDRAM pins (`dram_clk` `PIN_L14`, `dram_dq`) |
| **Bank `7`** | `3.3 V` | `40 / 52` | `76.9%` | `KEY[1:0]`, `SW[9:0]`, `LEDR[9:0]`, `HEX0..HEX3` |
| **Bank `8`** | `2.5 V` | `4 / 36` | `11.1%` | Configuration pins (`CONFIG_SEL`, `nCONFIG`, `nSTATUS`, `CONF_DONE`) |

---

## 7. Clock Domains, Timing Slack & Compute Duty-Cycle Headroom

### 7.1 Multi-Corner Sign-Off Static Timing Summary (`top.sta.rpt`)

| Clock Domain | Target Freq. (Period) | Worst-Case `85 °C` `Fmax` | Worst Setup Slack (`85 °C`) | Worst Hold Slack (All Corners) | Total Negative Slack (TNS) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`clk_25`** (Core DSP, `C=128` TCN, UFM, VGA) | `25.00 MHz` (`40.000 ns`) | **`40.61 MHz`** (`43.73 MHz` @ `0 °C`) | `+15.377 ns` | `+0.052 ns` (`Fast 0 °C`) | **`0.000 ns`** |
| **`pll1\|clk[1]`** (`clk_sdram` Controller & Read Capture) | `100.00 MHz` (`10.000 ns`) | **`109.75 MHz`** (`120.06 MHz` @ `0 °C`) | `+0.888 ns` | `+0.159 ns` (`Fast 0 °C`) | **`0.000 ns`** |
| **`dram_clk_pin`** (`PIN_L14`, `-3.0 ns` External SDRAM I/O) | `100.00 MHz` (`10.000 ns`) | — *(External SDRAM bus)* | `+3.733 ns` (`Fast 0 °C`) | `+2.569 ns` (`Fast 0 °C`) | **`0.000 ns`** |
| **`pll1\|clk[0]`** (`PLL_1` `C0` Modular ADC SAR) | `10.00 MHz` (`100.000 ns`) | — *(Async CDC in ADC IP)* | — | Min pulse width `+44.575 ns` | **`0.000 ns`** |
| **`clk_50`** (Input Osc. & `÷2` Divider) | `50.00 MHz` (`20.000 ns`) | — | `+15.871 ns` | `+1.574 ns` (`Fast 0 °C`) | **`0.000 ns`** |
| **`altera_reserved_tck`** (USB-Blaster JTAG) | `10.00 MHz` (`100.000 ns`) | **`131.75 MHz`** (`143.02 MHz` @ `0 °C`) | `+46.205 ns` | `+0.147 ns` (`Fast 0 °C`) | **`0.000 ns`** |

### 7.2 Real-Time Compute Duty Cycle (`200,000` Cycles per `8.00 ms` Audio Hop @ `25.0 MHz`)

| Pipeline Stage | Cycles per `8.00 ms` Frame | Time @ `25.0 MHz` | % of Real-Time Frame Budget | Idle Compute Headroom |
| :--- | ---: | ---: | ---: | ---: |
| **Power-On UFM → SDRAM/M9K Boot Loader** | `~432,000` cycles *(one-time at boot)* | `17.3 ms` *(boot only)* | `0.00%` during streaming | Completed `< 20 ms` after reset |
| **ADC CIC + 64-Tap FIR Decimator** | `64` MAC bursts (`8` samples × `64` cycles) | `20.5 µs` | `0.26%` | `99.74%` |
| **256-Point Radix-2 RFFT + Log-EMA AGC** | `~1,350` cycles | `54.0 µs` | `0.68%` | `99.32%` |
| **34-Layer `C=128` 8-Lane `INT8` TCN + SDRAM + CTC** | `117,615` cycles (`285,696` MACs + SDRAM bursts) | `4.705 ms` | **`58.81%`** | **`41.19%`** |
| **Combined End-to-End Streaming Compute** | *(Pipelined across stages; peak A0 FIFO `37 / 512`)* | **`4.705 ms`** | **`58.81%`** | **`41.19%` (`1.70×` real-time)** |

---

## 8. `CausalCwTcn` Parameter Count, Accuracy & Model Sizing (`C = 64` vs. `C = 128`)

| Metric | Previous M9K-Only Model (`C = 64`, `d = 1..64`) | Deployed DE10-Lite Model (`C = 128`, `d = 1..128`) |
| :--- | ---: | ---: |
| **Residual Blocks / Conv Layers** | `7` blocks (`30` conv layers) | **`8` blocks (`34` conv layers)** |
| **Causal Receptive Field** | `1,019` frames (`8.15 s`) | **`2,043` frames (`16.34 s`)** |
| **Trainable PyTorch Parameters** | `72,248` | **`294,200`** |
| *+ Non-trainable BN running stats* | `3,712` (`29` BN layers) | `8,448` (`33` BN layers) |
| **BN-Folded Inference Parameters** | `70,392` | **`289,976`** |
| ↳ Folded `INT8` Conv Weights | `68,480` (`66.88 KiB` in M9K) | **`285,696` (`279.00 KiB` in SDRAM Bank 0)** |
| ↳ Folded `INT32` Biases | `1,912` (`7.47 KiB` in M9K) | **`4,280` (`16.72 KiB` in M9K `bias_rom`)** |
| *+ `INT16` Dyadic Requant Multipliers* | `1,919` (`3.75 KiB` in M9K) | **`4,288` (`8.38 KiB` in M9K `mult_rom` + `desc_rom`)** |
| **Causal Delay-Line State (`INT8`)** | `65,056 B` (`64 KiB` in M9K) | **`261,120 B` (`2,040 × 128 B` = `255.00 KiB` in SDRAM Bank 1)** |
| **MACs per `8.0 ms` STFT Frame** | `68,480` (`8.56 MMAC/s`) | **`285,696` (`35.71 MMAC/s`)** |
| **1,000-QSO Streaming `INT8` CER (Overall)** | `5.45%` CER | **`3.16%` CER (`−42.0%` relative error)** |
| **1,000-QSO Slow-Morse CER (`5–12 WPM`)** | `40.76%` CER | **`10.05%` CER (`4.06×` error reduction)** |

### Layer Breakdown of the Deployed DE10-Lite Model (`C = 128`)
1. **Causal Stem (`16 → 128`, `k = 3` + `BatchNorm1d(128)`)**: `6,144` conv weights + `256` BN ($\gamma, \beta$) = **`6,400` trainable** (**`6,272` folded**: `6,144` `INT8` weights + `128` `INT32` biases).
2. **8× `CausalTcnBlock` (`C = 128`, `k = 5`, `d = 1, 2, 4, 8, 16, 32, 64, 128`)**: `2 × (640 DW + 256 BN + 16,384 PW + 256 BN)` = **`35,072` trainable per block** (`34,048` weights + `512` biases = **`34,560` folded per block**) → **`280,576` trainable** (**`276,480` folded**) across all 8 blocks.
3. **`1×1` CTC Output Head (`128 → 56`, `k = 1`, with bias)**: `7,168` weights + `56` biases = **`7,224` trainable & folded**.

---

## 9. Remaining Capacity & Future Expansion Headroom on DE10-Lite

With the `C = 128` model weights and delay arena hosted in external SDRAM (`99.18%` of `64 MB` still free!), the MAX 10 FPGA now has **`112` free M9K blocks (`61.54%`)**, **`18,724` free LEs (`37.63%`)**, **`120` free `18×18` DSP blocks (`83.33%`)**, **`3` free PLLs**, and **`41.2%` idle frame compute cycles**:

1. **Hardware CTC Prefix Beam-Search & Callsign Dictionary LM**: **`112` free M9K blocks (`112 KiB` on-chip SRAM)** and `18.7K` free LEs easily accommodate a `K = 8` CTC beam-search decoder with an on-chip contest callsign / prosign trie.
2. **Multi-Channel Panoramic CW Skimmer (`3 kHz` SSB Passband)**: **`ADC2`** (`1` full 1 MSPS SAR ADC block), **`5` Arduino analog inputs (`A1..A5`)**, **`120` free `18×18` DSP blocks**, and **`63.48 MB` free SDRAM** can support multi-channel subband tracking across an entire `3 kHz` receiver passband.
3. **VGA Waterfall & Audio Sidetone / Keyer Shield**: `112` free M9Ks provide ample dual-port VRAM for a high-resolution scrolling pixel waterfall alongside the 16-bin bar scope, while all **`53` GPIO + Arduino digital pins** remain 100% free.

---

## 10. Alternative & Lower-Cost FPGA Board Evaluation

With external SDRAM + UFM flash boot unlocked, the DE10-Lite (`~$140–$150`) runs the **full `C = 128` (`3.16%` CER) model standalone** with comfortable margin across every resource. For new hardware builds targeting lower BOM cost or single-chip BRAM operation without external SDRAM:

| Board (FPGA Device) | Typical Price | Logic Capacity | On-Chip BRAM + Dist. RAM | DSP Multipliers | Audio In & Video Out | Fits `C=64` (`160 KiB`) On-Chip? | Fits Full `C=128` (`559 KiB`)? |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **Terasic DE10-Lite** (`MAX 10 10M50`) *(current)* | **~$140–$150** | `49.8K` LE | `182 KiB` M9K + `448 KiB` UFM | `144` (`18×18`) | On-die `12-bit` ADC, VGA | **Yes** (`93%` M9K) | **Deployed!** (`38%` M9K + `0.8%` of `64 MB` SDRAM + UFM) |
| **Colorlight i9 + Ext. Dock** (`Lattice ECP5-45F`) | **~$35–$50** | `44K` LUT4 | `216 KiB` EBR + `~85 KiB` dist. | `72` (`18×18`) | Ext. `$4` I2S ADC, **HDMI** | **Yes** (`~74%` EBR) | **Yes** (via onboard `8 MB` SDRAM + SPI Flash) |
| **Wukong / QMTECH `XC7A100T`** (`Xilinx Artix-7 100T`) | **~$75–$105** | `63.4K` LUT6 (`~101K` LC) | **`540 KiB` BRAM** (`607 KiB` w/ parity) + **`148 KiB` LUTRAM** | `240` (`25×18`) | On-die `12-bit` **XADC**, **HDMI** | **Yes** (`~27%` BRAM) | **Yes — 100% on-chip BRAM!** |
| **Sipeed Tang Console / Mega 60K** (`Gowin GW5AT-60`) | **~$70–$90** | `59.7K` LUT4 | `236 KiB` BSRAM + `57 KiB` SSRAM | `118` (`27×18`) | Ext. `$4` I2S ADC, **HDMI** | **Yes** (`~68%` BSRAM) | **Yes** (via onboard DDR3/SDRAM) |
| **Sipeed Tang Nano 20K** (`Gowin GW2AR-18`) | **~$22–$28** | `20.7K` LUT4 | `92 KiB` BSRAM + `8 MB` in-pkg SDRAM | `48` (`18×18`) | Ext. `$4` I2S ADC, **HDMI** | Arena in BSRAM + SDRAM | **Yes** (via `8 MB` in-pkg SDRAM, `16`-lane / `50 MHz` core) |
