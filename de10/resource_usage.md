# DE10-Lite (`Intel MAX 10 10M50DAF484C7G`) Resource Utilization Report

**Project**: Standalone Causal CW Morse Neural Decoder (Phases F1–F5 Complete)  
**Board**: Terasic DE10-Lite  
**FPGA Device**: Intel MAX 10 `10M50DAF484C7G` (`484-pin FBGA`, Speed Grade `C7`)  
**Toolchain**: Quartus Prime `23.1std.0 Build 991 Lite Edition` (Final Post-Fit & Sign-Off STA Models)  
**Source Reports**: `de10/output_files/top.fit.rpt`, `top.sta.rpt`, `top.flow.rpt`, `top.asm.rpt`

---

## 1. Executive Summary

The complete standalone CW decoder—comprising the **MAX 10 Modular ADC + 200 kHz → 8 kHz CIC/64-tap Kaiser FIR decimator**, **256-point causal Radix-2 RFFT + Log-EMA AGC**, **30-layer 8-lane `INT8` (`W8A8`) dilated TCN + greedy CTC decoder**, **640×480 @ 60 Hz VGA spectrum scope & 80×26 scrolling terminal**, **6-digit 7-segment marquee**, and **USB-Blaster JTAG-UART streaming link**—fits comfortably inside the MAX 10 FPGA **without touching external SDRAM**.

| Resource Category | Used | Available | Utilization | Free / Remaining | Status |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **FPGA Logic Elements (LEs)** | `19,198` | `49,760` | **38.58%** | `30,562` (`61.42%`) | Ample logic headroom |
| **Dedicated Logic Registers** | `7,956` | `49,760` | **15.99%** | `41,804` (`84.01%`) | Light register pressure |
| **M9K SRAM Blocks (`9 Kb` each)** | `169` | `182` | **92.86%** | `13` (`7.14%`) | Primary capacity anchor |
| **Logical Block Memory Payload** | `1,311,840 bits` (`160.1 KiB`) | `1,677,312 bits` (`204.8 KiB`) | **78.21%** | `365,472 bits` | High packing efficiency |
| **DSP `9×9` Multiplier Elements** | `48` (`24` `18×18` blocks) | `288` (`144` `18×18` blocks) | **16.67%** | `240` (`120` `18×18` blocks) | >83% DSP capacity free |
| **On-Die 12-Bit SAR ADC Blocks** | `1` (`ADC1`, Ch. 1 / `A0`) | `2` (`ADC1`, `ADC2`) | **50.00%** | `1` block + `15` analog inputs | `A1..A5` & `ADC2` free |
| **Phase-Locked Loops (PLLs)** | `1` (`10 MHz` ADC clock) | `4` | **25.00%** | `3` PLLs | `75%` free |
| **Global Clock Networks** | `3` | `20` | **15.00%** | `17` networks | `85%` free |
| **FPGA User I/O Pins** | `85` | `360` | **23.61%** | `275` pins (`76.39%`) | All GPIO/Arduino I/O free |
| **User Flash Memory (UFM)** | `0` (CFM holds ERAM `.pof`) | `1` | **0.00%** | `1` UFM interface | Runtime UFM unused |
| **Onboard External SDRAM** | `0 MB` | `64 MB` (`32M × 16-bit`) | **0.00%** | `64 MB` (`100.00%`) | Completely unused |

```mermaid
xychart-beta
    title "MAX 10 (10M50DAF484C7G) & DE10-Lite Resource Utilization (%)"
    x-axis ["M9K Blocks", "Mem Bits", "ADC Blocks", "LABs", "Logic (LEs)", "PLLs", "User I/O", "DSP Mults", "Registers", "Global Clks", "Ext SDRAM"]
    y-axis "Utilization (%)" 0 --> 100
    bar [92.9, 78.2, 50.0, 51.2, 38.6, 25.0, 23.6, 16.7, 16.0, 15.0, 0.0]
```

### Key Takeaways
1. **100% On-Chip Memory Architecture (`92.9%` M9K, `0%` SDRAM)**: By packing the `C = 64`, 7-block TCN weights (`68.5 KB`), biases/multipliers, and the `1,017`-frame (`8.15 s`) causal receptive-field delay arena into unified power-of-two M9K arrays, the entire neural decoder runs out of deterministic single-cycle on-chip SRAM while leaving all **`64 MB` of onboard SDRAM untouched**.
2. **Low Arithmetic & Logic Density (`38.6%` LEs, `16.7%` DSPs, `16.2%` Avg. Routing)**: Over **61% of logic elements** and **83% of hardware multipliers** remain available.
3. **Wide Timing & Compute Margin**: At the `25.0 MHz` core clock (`40.0 ns` period), worst-case `85 °C` slow-corner `Fmax` is **`43.89 MHz`** (`+17.218 ns` setup slack), and each `8.0 ms` audio hop (`200,000` clock cycles) is processed in **`~11,500` cycles (`0.46 ms`, ~5.8% NPU duty cycle — >17× real-time speed)**.

---

## 2. MAX 10 (`10M50DAF484C7G`) Silicon Resource Breakdown

All figures below come directly from the Quartus Fitter (`top.fit.rpt` → *Fitter Resource Usage Summary*, *Fitter DSP Block Usage Summary*, and *Routing Usage Summary*).

### 2.1 Logic, Registers & Routing Fabric

| Silicon Resource | Used | Available | % Used | Remaining | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Total Logic Elements (LEs)** | `19,198` | `49,760` | `38.58%` | `30,562` | `49,760` physical LEs in `10M50` (`50K` nominal class) |
| ↳ Combinational with no register | `11,242` | — | `22.59%` | — | Pure LUT logic |
| ↳ Combinational with a register | `5,650` | — | `11.35%` | — | Packed LUT + flip-flop in single LE |
| ↳ Register-only LEs | `2,306` | — | `4.63%` | — | Pipeline / shift registers without LUT |
| **Total Combinational Functions** | `16,892` | `49,760` | `33.95%` | `32,868` | `10,244` 4-LUT, `5,051` 3-LUT, `1,597` ≤2-LUT |
| ↳ Normal LUT mode | `13,945` | — | `28.02%` | — | General boolean logic & multiplexers |
| ↳ Arithmetic LUT mode | `2,947` | — | `5.92%` | — | Carry-chain adders, accumulators, counters |
| **Total Registers** | `7,956` | `51,509` | `15.45%` | `43,553` | Excludes internal M9K & DSP pipeline regs |
| ↳ Dedicated logic registers | `7,956` | `49,760` | `15.99%` | `41,804` | Core fabric flip-flops |
| ↳ I/O cell fast registers | `0` | `1,749` | `0.00%` | `1,749` | All I/O registers unused |
| **Logic Array Blocks (LABs)** | `1,592` | `3,110` | `51.19%` | `1,518` | Partially or completely occupied `16-LE` LABs |
| **Interconnect Routing (Average)** | — | — | `16.2%` | `83.8%` | `15.6%` horizontal / `17.0%` vertical |
| **Interconnect Routing (Peak)** | — | — | `50.5%` | `49.5%` | `48.6%` horizontal / `53.1%` vertical (zero congestion) |

### 2.2 Memory, DSP & Mixed-Signal / System Hard Blocks

| Hard IP / Memory Block | Used | Available | % Used | Remaining | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **M9K Block RAMs** | `169` | `182` | `92.86%` | `13` | `9,216` raw bits (`1,024 B` non-parity) per M9K |
| **Logical Block Memory Bits** | `1,311,840` | `1,677,312` | `78.21%` | `365,472` | `160.14 KiB` active RAM/ROM payload |
| **Physical Implementation Bits** | `1,557,504` | `1,677,312` | `92.86%` | `119,808` | `169 × 9,216` physical bits allocated |
| **Embedded `18×18` DSP Blocks** | `24` | `144` | `16.67%` | `120` | Configured as `19 × 18×18` + `10 × 9×9` multipliers |
| **Embedded `9-bit` DSP Elements** | `48` | `288` | `16.67%` | `240` | `2` `9-bit` elements per `18×18` DSP block |
| **12-Bit 1 MSPS SAR ADC Blocks** | `1` | `2` | `50.00%` | `1` | `ADC1` Ch. 1 (`PIN_F5` / Arduino `A0`) @ `200 kSPS` |
| **Analog PLLs** | `1` | `4` | `25.00%` | `3` | `PLL_1`: `50 MHz → 10 MHz` Modular ADC clock |
| **Global Clock Networks (`GCLK`)** | `3` | `20` | `15.00%` | `17` | `clk_50`, `clk_25`, `altera_reserved_tck` |
| **JTAG TAP Controller (`sld_hub`)** | `1` | `1` | `100.00%` | `0` | Multiplexes programming & `jtag_uart` over USB |
| **On-Chip Flash (`CFM` / `UFM`)** | `CFM` (`0` `UFM`) | `1,376 Kb` `UFM+CFM` | `Single Image + ERAM` | `1` `UFM` block | Stores standalone `.pof` bitstream + M9K ROM init |
| **CRC / Remote Update / Int. Osc.** | `0` | `1` each | `0.00%` | `1` each | Unused hard system primitives |

### 2.3 Planned Budget vs. Actual Post-Fit Silicon Usage

Compared to the initial Phase F1–F3 architectural estimate in `de10/fpga_plan.md` (which omitted VGA, the `8 KiB` JTAG-UART burst FIFO, and the Phase F5 on-die ADC decimator), the final Phase F5 build adds three major capabilities while staying well inside every silicon ceiling:

| Metric | Initial Pre-RTL Budget (No VGA / No ADC) | Final Phase F5 Post-Fit (`top.fit.rpt`) | Delta & Reason |
| :--- | ---: | ---: | :--- |
| **M9K Blocks** | `156 / 182` (`85.7%`) | **`169 / 182` (`92.9%`)** | `+13` M9Ks (`+8` for `8 KiB` JTAG RX FIFO, `+5` for VGA console, `+3` for ADC FIR/FIFO, `+3` descriptor ROM width, `−6` saved in STFT/scratchpad) |
| **`18×18` DSP Blocks** | `13 / 144` (`9.0%`) | **`24 / 144` (`16.7%`)** | `+11` blocks (`4` in ADC FIR/gain, `13` in 256-pt RFFT + AGC, `7` in 8-lane TCN MAC + requant) |
| **Logic Elements** | `~5,850 / 49,760` (`11.8%`) | **`19,198 / 49,760` (`38.6%`)** | Register-resident TCN ping-pong buffers, pipelined ASCII hex `cmd_parser`, `640×480` VGA scope/terminal, and 4th-order CIC + FIR ADC chain |

---

## 3. Subsystem-by-Subsystem Resource Utilization

Extracted from `top.fit.rpt` → *Fitter Resource Utilization by Entity*:

| Hierarchy Module (`Instance`) | Role in Pipeline | Logic Elements | % of Chip LEs | Dedicated Registers | Memory Bits | Physical M9Ks | DSP `9-bit` Elem. (`9×9` / `18×18`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`cw_tcn_core`** (`u_tcn_core`) | 30-layer `C=64` `INT8` TCN + 8-lane MAC + CTC | **`9,790`** | `19.67%` | `3,887` | `1,183,200` | **`148`** (`81.3%`) | **`14`** (`8` / `3`) |
| ↳ `tcn_roms` (`u_roms`) | Weight (`68.5 KB`), Bias, Mult & Layer Desc ROMs | `65` | `0.13%` | `1` | `658,912` | `84` | `0` |
| ↳ `tcn_fifo_arena` (`u_arena`) | `1,024 × 64 B` (`64 KiB`) circular causal delay RAM | `1` | `<0.01%` | `1` | `524,288` | `64` | `0` |
| ↳ `tcn_mac8_engine` (`u_mac8`) | 8-lane `INT8×INT8` MAC + dyadic shift-clamp | `1,520` | `3.05%` | `201` | `0` | `0` | `14` (`8` / `3`) |
| ↳ `ctc_greedy_decoder` (`u_ctc`) | 56-way `INT16` argmax + blank/repeat collapse | `114` | `0.23%` | `39` | `0` | `0` | `0` |
| ↳ Sequencer & ping-pong regs | 30-layer micro-sequencer & activation scratchpad | `8,090` | `16.26%` | `3,645` | `0` | `0` | `0` |
| **`cmd_parser`** (`u_parser`) | JTAG-UART ASCII command parser (`P/R/M/S/A/W/Q`) | **`3,615`** | `7.26%` | `1,419` | `0` | **`0`** (`0.0%`) | **`0`** |
| **`cw_stft_agc`** (`u_stft_agc`) | `8 kHz` 128-pt Hann + 256-pt RFFT + Log-EMA AGC | **`2,323`** | `4.67%` | `1,141` | `12,288` | **`3`** (`1.6%`) | **`26`** (`2` / `12`) |
| ↳ `log_ema_agc` (`u_agc`) | `10·log10` LUT, 16-bin bitonic sort, causal EMA | `1,729` | `3.47%` | `847` | `0` | `0` | `6` (`0` / `3`) |
| ↳ `rfft256_hann` (`u_rfft`) | Sliding PCM ring, Hann window, Radix-2 RFFT | `592` | `1.19%` | `294` | `12,288` | `3` | `20` (`2` / `9`) |
| **`vga_cw_console`** (`u_vga`) | `640×480@60Hz` 16-bin spectrum scope + `80×26` TTY | **`1,418`** | `2.85%` | `442` | `31,232` | **`5`** (`2.7%`) | **`0`** |
| **`max10_audio_adc`** (`u_audio_adc`) | `10 MHz` PLL + Modular ADC + CIC/FIR `200k→8k` | **`1,083`** | `2.18%` | `684` | `10,880` | **`3`** (`1.6%`) | **`8`** (`0` / `4`) |
| ↳ `adc_a0` (`u_adc`) | Altera Modular ADC control core (`ADC1` Ch. 1) | `111` | `0.22%` | `68` | `0` | `0` | `0` |
| ↳ CIC + 64-tap FIR + DC/Gain/FIFO | `÷5` 4th-order CIC, `÷5` Kaiser FIR, 512-word FIFO | `972` | `1.95%` | `616` | `10,880` | `3` | `8` (`0` / `4`) |
| **`hex_marquee`** (`u_marquee`) | 6-digit 7-segment scrolling CW character ticker | **`383`** | `0.77%` | `48` | `0` | **`0`** (`0.0%`) | **`0`** |
| **`jtag_uart_link`** (`u_link`) | `alt_jtag_atlantic` + `8 KiB` RX / `1 KiB` TX FIFOs | **`325`** | `0.65%` | `224` | `74,240` | **`10`** (`5.5%`) | **`0`** |
| **`sld_hub`** (`auto_hub`) | Quartus JTAG System-Level Debug hub fabric | **`134`** | `0.27%` | `75` | `0` | **`0`** (`0.0%`) | **`0`** |
| **`top` Glue Logic** (`top`) | `25 MHz` clock divider, `SW[0]` mux, LED views | **`135`** | `0.27%` | `36` | `0` | **`0`** (`0.0%`) | **`0`** |
| **Total Post-Fit Design** *(1)* | **Complete Standalone DE10-Lite CW Decoder** | **`19,198`** | **`38.58%`** | **`7,956`** | **`1,311,840`** | **`169`** (`92.86%`) | **`48`** (`10` / `19`) |

*(1) Entity LE sum is `19,206`; the Fitter packs `8` LUT/register pairs across module boundaries, yielding `19,198` physical LEs.*

---

## 4. Detailed M9K Block RAM Allocation (`169 / 182` Blocks)

Each MAX 10 M9K block provides **`9,216` raw bits** (`8,192` data bits = `1 KiB` in `×8`/`×16`/`×32`/`×64` non-parity widths, or `9,216` bits in `×9`/`×18`/`×36` wide modes). Across all 18 memory instances in `top.fit.rpt` → *Fitter RAM Summary*:

| Subsystem | Memory Instance | Mode | Organization (`Depth × Width`) | Logical Bits | Physical M9Ks | % of Chip M9Ks |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| **TCN Core** | `tcn_roms\|bank0_rom` (`INT8` weights bank 0) | ROM | `8,192 × 64` | `524,288` (`64.0 KiB`) | `64` | `35.16%` |
| **TCN Core** | `tcn_roms\|bank1_rom` (`INT8` weights bank 1) | ROM | `512 × 64` | `32,768` (`4.0 KiB`) | `4` | `2.20%` |
| **TCN Core** | `tcn_roms\|bias_rom` (`INT32` folded BN biases) | ROM | `2,048 × 32` | `65,536` (`8.0 KiB`) | `9` *(shared)* | `4.95%` |
| **TCN Core** | `tcn_roms\|mult_rom` (`INT16` dyadic multipliers) | ROM | `2,048 × 16` | `32,768` (`4.0 KiB`) | `3` net (`5` − `2` shared) *(2)* | `1.65%` |
| **TCN Core** | `tcn_roms\|desc_rom` (`30` layer micro-descriptors) | ROM | `32 × 128` (`111b` active) | `3,552` (`0.43 KiB`) | `4` | `2.20%` |
| **TCN Core** | `tcn_fifo_arena\|arena_ram` (causal delay lines) | Simple Dual-Port | `8,192 × 64` | `524,288` (`64.0 KiB`) | `64` | `35.16%` |
| **JTAG-UART** | `jtag_uart_0\|rfifo` (host→FPGA burst RX FIFO) | Simple Dual-Port | `8,192 × 8` | `65,536` (`8.0 KiB`) | `8` | `4.40%` |
| **JTAG-UART** | `jtag_uart_0\|wfifo` (FPGA→host TX FIFO) | Simple Dual-Port | `1,024 × 8` | `8,192` (`1.0 KiB`) | `1` | `0.55%` |
| **JTAG-UART** | `u_link\|tx_fifo` (response framing queue) | Simple Dual-Port | `64 × 8` | `512` (`64 B`) | `1` | `0.55%` |
| **VGA Console** | `vga_font_8x16\|font_rom` (`128` ASCII glyphs) | ROM | `2,048 × 8` | `16,384` (`2.0 KiB`) | `2` | `1.10%` |
| **VGA Console** | `u_vga\|text_ram` (`80 × 26` character VRAM) | Simple Dual-Port | `2,048 × 7` | `14,336` (`1.75 KiB`) | `2` | `1.10%` |
| **VGA Console** | `u_vga\|rx_fifo` (decoded char line-wrap queue) | Simple Dual-Port | `64 × 8` | `512` (`64 B`) | `1` | `0.55%` |
| **STFT + AGC** | `u_rfft\|twiddle_rom` (`256`-pt cos/sin twiddles) | ROM | `256 × 32` | `8,192` (`1.0 KiB`) | `1` | `0.55%` |
| **STFT + AGC** | `u_rfft\|hann_rom` (`Q1.15` 128-pt Hann window) | ROM | `128 × 16` | `2,048` (`256 B`) | `1` | `0.55%` |
| **STFT + AGC** | `u_rfft\|pcm_ring` (128-sample sliding hop buffer) | Simple Dual-Port | `128 × 16` | `2,048` (`256 B`) | `1` | `0.55%` |
| **Audio ADC** | `u_audio_adc\|fifo_mem` (`8 kHz` PCM burst FIFO) | Simple Dual-Port | `512 × 16` | `8,192` (`1.0 KiB`) | `1` | `0.55%` |
| **Audio ADC** | `u_audio_adc\|fbuf` (64-sample `24-bit` FIR history) | Simple Dual-Port | `64 × 24` | `1,536` (`192 B`) | `1` | `0.55%` |
| **Audio ADC** | `adc_fir_rom\|Ram0` (`Q1.17` 64-tap Kaiser FIR) | ROM | `64 × 18` | `1,152` (`144 B`) | `1` | `0.55%` |
| **Total** | **18 Inferred / IP Block Memories** | — | — | **`1,311,840` (`160.14 KiB`)** | **`169 / 182`** | **`92.86%`** |
| **Free** | **Unallocated M9K Blocks** | — | — | **`365,472` (`13` M9Ks)** | **`13 / 182`** | **`7.14%`** |

*(2) `bias_rom` (`9` M9K slices) and `mult_rom` (`5` M9K slices) share two physical M9K locations (`M9K_X73_Y36_N0` and `M9K_X73_Y38_N0`) via dual independent single-port ROM packing (`9 + 5 − 2 = 12` physical M9Ks combined).*

---

## 5. Embedded DSP Multiplier Allocation (`24 / 144` `18×18` Blocks)

The MAX 10 provides **`144` Embedded Multiplier Blocks**, each splittable into either **one `18×18` multiplier** or **two independent `9×9` multipliers** (`288` `9-bit` elements total):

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

Beyond the MAX 10 die itself, the Terasic DE10-Lite board provides external memory, clocks, analog conditioning, human-interface controls, video output, sensors, and expansion headers.

### 6.1 Board-Level Hardware Inventory (Used vs. Available)

| DE10-Lite Onboard Peripheral | Available on Board | Used by CW Decoder | % Used | Free / Unused | Role / Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **External SDRAM (`IS42S16320D`)** | `64 MB` (`32M × 16-bit`, `39` pins) | **`0 MB`** (`0` pins) | **0.0%** | **`64 MB` (`100%`)** | Entire model & VRAM fit in on-chip M9K |
| **Clock Oscillators** | `3` (`2× 50 MHz`, `1× 10 MHz`) | **`1`** (`MAX10_CLK1_50` `PIN_P11`) | **33.3%** | **`2`** (`CLK2_50`, `ADC_CLK_10`) | `PIN_P11` drives `25 MHz` core + `10 MHz` ADC PLL |
| **USB-Blaster JTAG / UART Port** | `1` (Mini-USB B via MAX II CPLD) | **`1`** | **100.0%** | `0` | Programming + `jtag_uart` PCM/STFT/`--listen` |
| **VGA `4:4:4` Video DAC (`DB-15`)** | `1` (`12-bit` RGB + `HS`/`VS`, `14` pins) | **`1`** (`14` pins) | **100.0%** | `0` | `640×480 @ 60 Hz` 16-bin CW scope + `80×26` TTY |
| **7-Segment Displays (`HEX5..0`)** | `6` digits (`48` segment/DP pins) | **`6` digits** (`48` pins) | **100.0%** | `0` digits (`6` DPs held off) | Live left-scrolling decoded CW marquee |
| **User Red LEDs (`LEDR9..0`)** | `10` LEDs (`10` pins) | **`10` LEDs** (`10` pins) | **100.0%** | `0` | 4 views: S-meter, A0 ADC status, pipeline, link |
| **Slide Switches (`SW9..0`)** | `10` switches (`10` pins) | **`7` active** (`10` wired) | **70.0%** | **`3` spare** (`SW[7:5]`) | `SW[0]` A0/USB, `SW[1]` amber, `SW[4:2]` gain, `SW[9:8]` LEDs |
| **Pushbuttons (`KEY1..0`)** | `2` Schmitt-trigger keys (`2` pins) | **`1` active** (`2` wired) | **50.0%** | **`1` spare** (`KEY[1]`) | `KEY[0]` resets DSP/TCN & clears screen |
| **Arduino Analog Inputs (`A0..A5`)** | `6` channels (`0–5 V` op-amp `÷2`) | **`1` channel** (`A0` / `PIN_F5`) | **16.7%** | **`5` channels** (`A1..A5`) | Live transceiver AF audio in (`2.5 V` bias + `RC` LPF) |
| **Arduino Digital Header (`IO0..15`)** | `16` digital I/O + `RESET_N` (`17` pins) | **`0` pins** | **0.0%** | **`17` pins (`100%`)** | Completely free for shields / audio DAC / PTT |
| **`2×20` GPIO Expansion (`JP1`)** | `36` `3.3 V` digital I/O pins | **`0` pins** | **0.0%** | **`36` pins (`100%`)** | Completely free for external RF/audio hardware |
| **`ADXL345` 3-Axis Accelerometer** | `1` digital G-Sensor (`6` pins) | **`0`** (`0` pins) | **0.0%** | **`1` sensor (`100%`)** | Completely unused |

### 6.2 FPGA Package Pin & I/O Bank Occupancy

Out of **`360` user-capable I/O pins** on the `484-FBGA` package:
* **`85` User RTL Pins (`23.61%`)** are explicitly assigned by `top.sv` (`13` inputs: `clk_50`, `key_n[1:0]`, `sw[9:0]`; `72` outputs: `hex0..5[7:0]`, `ledr[9:0]`, `vga_r/g/b[3:0]`, `vga_hs`, `vga_vs`).
* **`16` Dual-Function Analog ADC Pins (Bank `1A`, `100%`)** are reserved in `2.5 V` analog mode by enabling the Modular ADC block (`~ALTERA_ADC1IN1~` on `PIN_F5` samples Arduino `A0`; the remaining 15 `ADC1`/`ADC2` pins in Bank `1A` are held as analog inputs).
* **`8` Dual-Purpose JTAG & Config Pins** (`TMS`, `TCK`, `TDI`, `TDO`, `CONFIG_SEL`, `nCONFIG`, `nSTATUS`, `CONF_DONE`) are reserved for JTAG-UART and internal flash configuration.
* **`251` Package I/O Pins** remain unallocated (configured as tri-stated inputs with weak pull-up).

| I/O Bank | `VCCIO` | Pins Used / Total | % Used | Assigned Board Signals |
| :--- | ---: | ---: | ---: | :--- |
| **Bank `1A`** | `2.5 V` | `16 / 16` | `100.0%` | Dual-function `ADC1IN[8:1]` & `ADC2IN[8:1]` (`PIN_F5` = Arduino `A0`) |
| **Bank `1B`** | `2.5 V` | `4 / 24` | `16.7%` | JTAG TAP (`TMS`, `TCK`, `TDI`, `TDO`) |
| **Bank `2`** | `3.3 V` | `11 / 36` | `30.6%` | VGA (`vga_b[3:0]`, `vga_g[3:0]`, `vga_r[1]`, `vga_hs`, `vga_vs`) |
| **Bank `3`** | `3.3 V` | `4 / 48` | `8.3%` | `clk_50` (`PIN_P11`) + `vga_r[3:2]`, `vga_r[0]` |
| **Bank `4`** | `2.5 V` | `0 / 48` | `0.0%` | Unused (GPIO / SDRAM bank) |
| **Bank `5`** | `2.5 V` | `0 / 40` | `0.0%` | Unused (GPIO / SDRAM bank) |
| **Bank `6`** | `3.3 V` | `30 / 60` | `50.0%` | 7-Segment displays (`HEX5..HEX1`) |
| **Bank `7`** | `3.3 V` | `40 / 52` | `76.9%` | `KEY[1:0]`, `SW[9:0]`, `LEDR[9:0]`, `HEX0..HEX3` |
| **Bank `8`** | `2.5 V` | `4 / 36` | `11.1%` | Configuration pins (`CONFIG_SEL`, `nCONFIG`, `nSTATUS`, `CONF_DONE`) |

---

## 7. Clock Domains, Timing Slack & Compute Duty-Cycle Headroom

### 7.1 Sign-Off Static Timing Summary (`top.sta.rpt`)

| Clock Domain | Target Freq. (Period) | Worst-Case `85 °C` `Fmax` | Worst Setup Slack (`85 °C`) | Worst Hold Slack (All Corners) | Total Negative Slack (TNS) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`clk_25`** (Core DSP, TCN, VGA, Parser) | `25.00 MHz` (`40.000 ns`) | **`43.89 MHz`** (`47.35 MHz` @ `0 °C`) | `+17.218 ns` | `+0.075 ns` (`Fast 0 °C`) | **`0.000 ns`** |
| **`clk_50`** (Input Osc. & `÷2` Divider) | `50.00 MHz` (`20.000 ns`) | — | `+16.455 ns` | `+1.308 ns` (`Fast 0 °C`) | **`0.000 ns`** |
| **`adc_pll\|clk[0]`** (Modular ADC SAR) | `10.00 MHz` (`100.000 ns`) | — | Async CDC inside ADC IP | Min pulse width `+44.575 ns` | **`0.000 ns`** |
| **`altera_reserved_tck`** (USB-Blaster JTAG) | `10.00 MHz` (`100.000 ns`) | **`129.70 MHz`** | `+46.145 ns` | `+0.147 ns` (`Fast 0 °C`) | **`0.000 ns`** |

### 7.2 Real-Time Compute Duty Cycle (Temporal Resource Usage)

In addition to spatial silicon area, the `25.0 MHz` clock provides **`200,000` cycles per `8.0 ms` (`125 Hz`) STFT audio hop**:

| Pipeline Stage | Cycles per `8.0 ms` Frame | Time @ `25.0 MHz` | % of Real-Time Frame Budget | Idle Compute Headroom |
| :--- | ---: | ---: | ---: | ---: |
| **ADC CIC + 64-Tap FIR Decimator** | `64` MAC bursts (`8` samples × `64` cycles) | `20.5 µs` | `0.26%` | `99.74%` |
| **256-Point Radix-2 RFFT + Log-EMA AGC** | `~1,350` cycles | `54.0 µs` | `0.68%` | `99.32%` |
| **30-Layer 8-Lane `INT8` TCN + CTC** | `~11,500` cycles (`68,480` MACs) | `460.0 µs` | `5.75%` | `94.25%` |
| **Combined End-to-End Frame Compute** | *(Pipelined across stages)* | **`< 0.52 ms`** | **`< 6.5%`** | **`> 93.5%` (`> 15×` real-time)** |

---

## 8. `CausalCwTcn` Parameter Count & Model Sizing Comparison

The project defines two `CausalCwTcn` configurations (`cw_model.py`): the **DE10-Lite M9K-resident model (`C = 64`, 7 blocks)** synthesized into `cw_tcn_core.sv`, and the **full reference model (`C = 128`, 8 blocks)** documented in `model_structure.md`.

| Metric | DE10-Lite FPGA Model (`C = 64`, `d = 1..64`) | Full Reference Model (`C = 128`, `d = 1..128`) |
| :--- | ---: | ---: |
| **Residual Blocks / Conv Layers** | `7` blocks (`30` conv layers) | `8` blocks (`34` conv layers) |
| **Causal Receptive Field** | `1,019` frames (`8.15 s`) | `2,043` frames (`16.34 s`) |
| **Trainable PyTorch Parameters** | **`72,248`** | **`294,200`** |
| *+ Non-trainable BN running stats* | `3,712` (`29` BN layers) | `8,448` (`33` BN layers) |
| **BN-Folded Inference Parameters** | **`70,392`** | **`289,976`** |
| ↳ Folded `INT8` Conv Weights | `68,480` (`66.88 KiB`) | `285,696` (`279.00 KiB`) |
| ↳ Folded `INT32` Biases | `1,912` (`7.47 KiB`) | `4,280` (`16.72 KiB`) |
| *+ `INT16` Dyadic Requant Multipliers* | `1,919` (`3.75 KiB`) | `4,288` (`8.38 KiB`) |
| **Causal Delay-Line State (`INT8`)** | `65,056 B` (`63.53 KiB`, packed in `64 KiB`) | `261,152 B` (`255.03 KiB`) |
| **Combined Neural Memory (Params + State)** | `~143.1 KiB` (`148` M9Ks w/ desc ROM) | `559.13 KiB` |
| **MACs per `8.0 ms` STFT Frame** | `68,480` (`8.56 MMAC/s`) | `285,696` (`35.71 MMAC/s`) |
| **Quantized `INT8` Test CER / WER** | `8.35%` CER / `12.08%` WER | `3.51%` CER / `6.49%` WER |

### Layer Breakdown of the Deployed DE10-Lite Model (`C = 64`)
1. **Causal Stem (`16 → 64`, `k = 3` + `BatchNorm1d(64)`)**: `3,072` conv weights + `128` BN ($\gamma, \beta$) = **`3,200` trainable** (**`3,136` folded**: `3,072` `INT8` weights + `64` `INT32` biases).
2. **7× `CausalTcnBlock` (`C = 64`, `k = 5`, 2 depthwise-separable units/block)**: `2 × (320 DW + 128 BN + 4,096 PW + 128 BN)` = **`9,344` trainable per block** (`8,832` weights + `256` biases = **`9,088` folded per block**) → **`65,408` trainable** (**`63,616` folded**) across all 7 blocks.
3. **`1×1` CTC Output Head (`64 → 56`, `k = 1`, with bias)**: `3,584` weights + `56` biases = **`3,640` trainable & folded**.

---

## 9. Remaining Capacity & Future Expansion Headroom on DE10-Lite

Because only **M9K SRAM (`92.9%`)** is near capacity while **LEs (`61.4%` free)**, **DSPs (`83.3%` free)**, **SDRAM (`100%` free)**, and **expansion headers (`53` digital + `5` analog pins free)** have large reserves, several upgrades remain straightforward:

1. **Full `C = 128`, 8-Block (`559 KB`, `3.51%` CER) Model via Onboard SDRAM**: Adding a lightweight burst SDRAM controller (~`600` LEs, `39` unused pins in Banks `4`/`5`) unlocks all **`64 MB`** of external memory (`>100×` the size of the `C = 128` checkpoint) while freeing `68` M9K weight-ROM blocks on-chip.
2. **Hardware CTC Prefix Beam-Search Decoder**: With **`30,562` free LEs**, **`13` free M9K blocks (`13 KiB`)**, and **`>93%` idle clock cycles** between `8 ms` frames, a `K = 8` beam-search decoder or callsign dictionary language model easily fits in fabric.
3. **Multi-Channel / Diversity Receiver Audio**: **`ADC2`** (`1` full 1 MSPS SAR ADC block) and **`5` Arduino analog inputs (`A1..A5`)** remain unused, alongside **`120` free `18×18` DSP blocks**, enabling dual-receiver diversity or simultaneous multi-subband CW decoding across a wider `3 kHz` SSB passband.
4. **External Audio Sidetone DAC, Rotary VFO Encoder, or Keyer I/O**: All **`36` GPIO pins** and **`17` Arduino digital pins** (`53` pins total), plus **`3` spare slide switches (`SW[7:5]`)** and **`1` spare pushbutton (`KEY[1]`)**, remain completely free.

---

## 10. Alternative & Lower-Cost FPGA Board Evaluation

The **Terasic DE10-Lite (~$140–$150)** is priced as an academic teaching kit, and its **`182 KiB` M9K ceiling** is the sole bottleneck preventing 100% on-chip deployment of the larger `C = 128` (`3.51%` CER) model. Because the arithmetic workload is modest (`~19k` LUT4s, `24` `18×18` DSPs, `< 36 MMAC/s`), several boards at **1/3 to 2/3 the price** are both less expensive and better matched to this project:

| Board (FPGA Device) | Typical Price | Logic Capacity | On-Chip BRAM + Dist. RAM | DSP Multipliers | Audio In & Video Out | Fits `C=64` (`160 KiB`) On-Chip? | Fits Full `C=128` (`559 KiB`) On-Chip? |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **Terasic DE10-Lite** (`MAX 10 10M50`) *(current)* | **~$140–$150** | `49.8K` LE | `182 KiB` M9K | `144` (`18×18`) | On-die `12-bit` ADC, VGA | **Yes** (`93%` M9K) | No (needs `64 MB` SDRAM) |
| **Colorlight i9 + Ext. Dock** (`Lattice ECP5-45F`) | **~$35–$50** | `44K` LUT4 | `216 KiB` EBR + `~85 KiB` dist. | `72` (`18×18`) | Ext. `$4` I2S ADC, **HDMI** | **Yes** (`~74%` EBR) | Via onboard `8 MB` SDRAM |
| **Wukong / QMTECH `XC7A100T`** (`Xilinx Artix-7 100T`) | **~$75–$105** | `63.4K` LUT6 (`~101K` LC) | **`540 KiB` BRAM** (`607 KiB` w/ parity) + **`148 KiB` LUTRAM** | `240` (`25×18`) | On-die `12-bit` **XADC**, **HDMI** | **Yes** (`~27%` BRAM) | **Yes — 100% on-chip!** |
| **Sipeed Tang Console / Mega 60K** (`Gowin GW5AT-60`) | **~$70–$90** | `59.7K` LUT4 | `236 KiB` BSRAM + `57 KiB` SSRAM | `118` (`27×18`) | Ext. `$4` I2S ADC, **HDMI** | **Yes** (`~68%` BSRAM) | Via onboard DDR3/SDRAM |
| **Sipeed Tang Nano 20K** (`Gowin GW2AR-18`) | **~$22–$28** | `20.7K` LUT4 | `92 KiB` BSRAM + `8 MB` in-pkg SDRAM | `48` (`18×18`) | Ext. `$4` I2S ADC, **HDMI** | Arena in BSRAM + weights in SDRAM | Arena + weights in SDRAM |

### Recommended Choices by Goal
1. **Best Value + 100% Open-Source CLI Flow (~$40–$50 total): Muse Lab Colorlight i9 (`LFE5U-45F`) + `$4` `PCM1808` 24-Bit I2S ADC**
   * **1/3 the price** of DE10-Lite with **+19% more on-chip block RAM (`216 KiB` vs. `182 KiB`)**, native **HDMI/DVI** output, `8 MB` onboard SDRAM, and ~15-second compiles using the open-source `Yosys` + `nextpnr-ecp5` + `openFPGALoader` toolchain.
   * Pairing a `$4` `PCM1808` (or `$15` Pmod I2S2) **24-bit $\Delta\Sigma$ audio ADC** delivers **>95 dB dynamic range** with built-in anti-alias filtering—superior weak-signal CW dynamic range compared to a 12-bit SAR ADC—while simplifying the RTL interface to a ~35-line I2S receiver.
2. **Best Performance Upgrade at Half the Price (~$80–$100): Wukong or QMTECH Xilinx Artix-7 `XC7A100T`**
   * Provides **`3.3×` the on-chip block RAM** (`135 × 36 Kb` BRAM + `148 KiB` distributed LUTRAM) and **`240` `DSP48E1` (`25×18`) slices**, fitting the **entire `294k`-parameter `C = 128` (`3.51%` CER) TCN 100% in on-chip SRAM** with zero external DRAM controller.
   * Includes Xilinx's on-die **12-bit 1 MSPS XADC** (reusing the exact 4-component passive `RC` audio bias/filter circuit) plus native **HDMI**.
3. **Lowest Possible Cost (~$25–$30 total): Sipeed Tang Nano 20K (`GW2AR-18`) + `PCM1808` I2S ADC**
   * Breadboard-sized with native **HDMI**, `20.7K` LUT4s, `48` `18×18` DSPs, `92 KiB` BSRAM (holding the `64 KiB` TCN delay arena, STFT buffers, and VGA/HDMI text buffer on-chip), and `8 MB` co-packaged internal SDRAM for linear burst streaming of read-only TCN weights.
