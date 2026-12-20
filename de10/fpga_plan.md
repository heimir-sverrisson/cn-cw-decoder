# DE10-Lite (`Intel MAX 10 10M50DAF484C7G`) CW Decoder Implementation Plan

## 1. Goal & Design Strategy

Deploy the trained `INT8` (`W8A8`) causal CW Morse neural decoder onto the
**Terasic DE10-Lite** (`10M50DAF484C7G`) using a **100% command-line workflow**
(`quartus_sh`, `quartus_pgm`, `Makefile`, and open-source RTL simulation via
`iverilog` / `verilator` — zero Quartus GUI required).

To avoid debugging analog audio, FFT scaling, 30+ neural layers, and external
SDRAM refresh timing all at once, we bring up the hardware in **five
incremental, bit-verified phases**, starting with a **pure on-chip M9K BRAM
design** (zero external SDRAM controller needed).

```mermaid
flowchart LR
    subgraph Input["Audio / Test Input"]
        ADC["MAX 10 On-Die 12-bit ADC<br/>(Pin A0 -> 8 kHz Decimator)"]
        USB["USB-Blaster JTAG UART<br/>(alt_jtag_atlantic Stream)"]
    end
    subgraph DSP["Causal DSP Front-End (8 M9K)"]
        FFT["128-Sample Hann +<br/>256-pt Radix-2 RFFT"]
        AGC["16-Bin Slice (Bins 17..32)<br/>Bitonic Floor + Log-EMA AGC"]
    end
    subgraph NPU["Table-Driven INT8 TCN Core (146 M9K, 8x DSP)"]
        SEQ["30-Layer Descriptor<br/>Micro-Sequencer"]
        MAC["8-Lane INT8xINT8 MAC +<br/>18x18 Dyadic Shift-Clamp"]
        ARENA["Unified 1024x64B M9K<br/>Circular Delay Arena"]
    end
    subgraph Out["Decoded Text & Display (6 M9K)"]
        CTC["56-Way INT16 Argmax +<br/>1-Reg CTC Collapse"]
        HEX["6-Digit 7-Seg Marquee<br/>& 10-LED Tone Bar"]
    end

    ADC --> MUX{"SW[0]"}
    USB --> MUX
    MUX --> FFT --> AGC --> SEQ
    SEQ <--> MAC
    SEQ <--> ARENA
    MAC --> CTC
    CTC --> USB
    CTC --> HEX
```

---

## 2. Exact MAX 10 (`10M50DAF484C7G`) Resource & M9K Packing Budget

The `10M50DAF484C7G` provides **50,000 Logic Elements**, **144 `18×18` DSP
multipliers**, and **182 M9K dual-port RAM blocks** (`1,024` usable data bytes
per M9K block in 8/16/32/64-bit modes = `182 KiB` total).

### Avoiding Quartus M9K Block Fragmentation
If 30+ convolution layers are synthesized as separate small arrays, Quartus
rounds each array up to an M9K depth boundary, wasting 30–40% of M9K blocks.
Instead, we use a **`C = 64`, 7-block (`d = 1..64`) M9K-resident TCN**
(`8.15 s` causal receptive field, `75,640` trainable / `73,720` folded
parameters) packed into **three unified flat M9K arenas**:

1. **Unified 64-Bit `INT8` Weight ROM (`68,480 B` = `8,560 × 64-bit` words)**:
   * Stem (`16->64, k=3`): `3,072 B`
   * 7 Residual Blocks (`4 convs/block, C=64, k=5`): `7 × 8,832 = 61,824 B`
   * Head (`64->56, k=1`): `3,584 B`
   * Banked as `8,192 × 64-bit` (`64 M9K`) + `512 × 64-bit` (`4 M9K`) =
     **`68` M9K blocks** (`98.3%` packing efficiency).
2. **Unified Bias (`INT32`) + Multiplier (`INT16`) ROM (`1,912` channels)**:
   * Packed into `2,048 × 32-bit` (`8 M9K`) + `2,048 × 16-bit` (`4 M9K`) =
     **`12` M9K blocks**.
3. **Unified Circular Causal Delay-Line Arena (`1,017 × 64-byte` vectors)**:
   * Total causal delay across 14 depthwise convs ($d = 1 \dots 64$,
     $\text{pad} = 4d$): $2 \times 4 \times 127 = \mathbf{1,016}$ frames (`64 B`
     each) + `1` stem buffer slot (`2 × 16 B = 32 B`) = **`1,017` slots**.
   * Because $1,017 \le \mathbf{1,024 = 2^{10}}$, a single `1,024 × 64-byte`
     (`8,192 × 64-bit`) dual-port RAM maps to **exactly `64` M9K blocks** with
     **99.3% utilization and zero power-of-2 waste**.

### Full Chip Resource Allocation Summary

| Subsystem | M9K Blocks (`182` max) | `18×18` DSPs (`144` max) | Est. Logic (`50,000` LEs) |
| :--- | ---: | ---: | ---: |
| Unified `INT8` Weight ROM (`68.5 KB`) | `68` | `0` | ~200 LEs |
| Unified `INT32` Bias + `INT16` Mult ROM | `12` | `0` | ~100 LEs |
| Unified `1024×64B` Circular Delay Arena | `64` | `0` | ~450 LEs |
| Ping-Pong Activation Scratchpad (`4×64B`) | `2` | `0` | ~150 LEs |
| 8-Lane MAC + Dyadic Requant + Micro-Sequencer | `1` | `9` | ~1,800 LEs |
| Causal `256`-pt RFFT + Hann/Log10 + Bitonic AGC | `8` | `4` | ~2,600 LEs |
| JTAG-UART + 7-Seg Marquee + LED Bargraph | `1` | `0` | ~550 LEs |
| **Total Used** | **`156 / 182` (`85.7%`)** | **`13 / 144` (`9.0%`)** | **~5,850 / 50,000 (`11.7%`)** |

### Latency & Throughput at `50 MHz` (`PIN_P11` Native Clock — No PLL Needed for Core)
* **MACs per STFT frame (`C = 64`, 7 blocks)**: `68,480` MACs.
* **8-Lane Parallel `INT8` MAC Engine @ `50 MHz`**: `400 MMAC/s` peak ->
  completes all 30 layers of an `8.0 ms` (`400,000`-cycle) frame in
  **~11,500 cycles (`0.23 ms` — `34×` faster than real-time)**.
* **Single-Butterfly `256`-pt Radix-2 FFT @ `50 MHz`**:
  $\frac{256}{2} \log_2(256) = 1,024$ butterfly cycles (`~25 µs` per frame).

*(Note: Once this M9K-resident pipeline is running end-to-end, scaling up to
the full `C = 128` `559 KB` checkpoint is an optional drop-in memory swap using
the DE10-Lite's onboard `64 MB` SDRAM.)*

---

## 3. Phased Implementation Roadmap

### Phase F1: Train `C = 64` M9K Checkpoint & Unified ROM Packer
* **Python Files**: `train_decoder.py` (expose `--channels` & `--dilations` CLI
  flags), `pack_de10_roms.py`, `tests/test_pack_de10_roms.py`
* **Tasks**:
  1. Train the M9K-sized `CausalCwTcn` (`channels=64`,
     `dilations=(1, 2, 4, 8, 16, 32, 64)`) on `dataset/manifest.jsonl` and run
     `export_fpga.py` (2 QAT epochs) to verify INT8 CER on the 1,000-QSO test
     set.
  2. Implement `pack_de10_roms.py` converting `weights_int8.npz` and
     `golden_vectors.npz` into Quartus-ready `$readmemh` initialization files in
     `de10/rom/`:
     * `weights_bank0_64b.hex` (`8,192 × 64-bit`) & `weights_bank1_64b.hex`
       (`512 × 64-bit`), padded along `C_in` to multiples of 8 lanes.
     * `bias_i32.hex` (`2,048 × 32-bit`) & `mult_i16.hex` (`2,048 × 16-bit`).
     * `layer_desc.hex` (`30` micro-instruction words encoding layer type,
       `in_ch`, `out_ch`, `kernel_size`, `dilation`, `shift`, `relu`,
       `res_mult`, `res_shift`, `weight_base`, `bias_base`, `fifo_base`,
       `fifo_depth`).
* **Verification**: Python reference interpreter executing the exact packed
  `.hex` tables bit-for-bit against `Int8CausalCwTcn` (`0` bit difference on
  `golden_vectors.npz`).

### Phase F2: USB-Blaster JTAG-UART Link & 7-Segment Marquee Shell
* **RTL & Host Files**: `de10/rtl/jtag_uart_link.sv`,
  `de10/rtl/hex_marquee.sv`, `de10/rtl/de10_shell_top.sv`,
  `de10/tb/tb_shell.sv`, `de10_host.py`
* **Tasks**:
  1. Instantiate `alt_jtag_atlantic` directly in SystemVerilog (zero Platform
     Designer GUI) to stream framed packets over the existing USB-Blaster cable
     via `juart-terminal` / `nios2-terminal` (with a clean `ifdef SIMULATION`
     FIFO stub for `iverilog`/`verilator`).
  2. Implement `hex_marquee.sv` mapping ASCII CW characters (`A–Z`, `0–9`,
     `=`, `+`, `?`, `/`, space) onto the DE10-Lite's 6 seven-segment displays
     (`HEX5..HEX0`) as a live left-scrolling 6-character ticker, plus frame
     activity & tone level on `LEDR[9:0]`.
  3. Implement a lightweight host packet protocol (`0xA5` magic, `cmd`:
     `PING`, `PUSH_STFT_FRAME`, `PUSH_PCM_CHUNK`, `RESET_STATE`; device replies
     with decoded ASCII characters and optional debug logits).
* **Verification**: RTL simulation of packet framing + `make build && make
  program` hardware test sending `"CQ DE W1ANT K"` from `de10_host.py` and
  verifying live scrolling on `HEX5..HEX0` and loopback echo over USB.

### Phase F3: 8-Lane `INT8` TCN + Greedy CTC Hardware Core (`cw_tcn_core.sv`)
* **RTL Files**: `de10/rtl/tcn_roms.sv`, `de10/rtl/tcn_fifo_arena.sv`,
  `de10/rtl/tcn_mac8_engine.sv`, `de10/rtl/ctc_greedy_decoder.sv`,
  `de10/rtl/cw_tcn_core.sv`, `de10/tb/tb_cw_tcn_core.sv`
* **Tasks**:
  1. Implement the 8-lane `int8 × int8` dot-product datapath, `int32` bias add,
     `18×18` DSP dyadic requantizer `((acc * mult + (1 << (S-1))) >>> S)`,
     block residual scaler/adder, and `ReLU` clamp `[0..127]`.
  2. Implement the `1,024 × 64-byte` circular M9K delay-line arena with
     per-layer modular tap addressing (`(wr_ptr - k * dilation) mod depth`).
  3. Implement the 30-entry descriptor micro-sequencer and 56-way `int16`
     `argmax` + 1-register CTC collapse emitting ASCII bytes.
* **Verification**:
  1. **RTL Simulation (`iverilog` / `verilator`)**: Run `golden_stft_i8.mem`
     through `tb_cw_tcn_core.sv` and assert **100% bit-exact match** against
     `golden_logits_i16.mem` and `decoded_int8_text`.
  2. **Quartus Fit & Timing Check**: Confirm `M9K <= 155 / 182` and
     `50 MHz` timing closure (`Slack > 0 ns` in `top.sta.rpt`).
  3. **Live Hardware Bit-Exact Test**: Stream `golden_stft_i8.mem` (and full
     test QSO STFTs) from `de10_host.py` over USB-Blaster to the DE10-Lite and
     verify identical decoded transcripts from physical silicon.

### Phase F4: On-Chip `8 kHz` Causal STFT + Log-EMA AGC (`cw_stft_agc.sv`)
* **RTL Files**: `de10/rtl/rfft256_hann.sv`, `de10/rtl/log_ema_agc.sv`,
  `de10/rtl/cw_stft_agc.sv`, `de10/tb/tb_cw_stft_agc.sv`
* **Tasks**:
  1. Implement the `128`-sample sliding PCM ring buffer (`64`-sample hop),
     Q1.15 Hann window ROM, and single-butterfly `256`-pt Radix-2 FFT extracting
     passband bins `17..32` (`531.25–1000.0 Hz`) and $I^2 + Q^2$ power.
  2. Implement leading-zero + 64-entry LUT `10*log10` conversion (`Q8.8 dB`,
     `-60.0 dB` floor), 16-bin bitonic sort averaging the bottom 8 bins, `>>> 7`
     causal EMA leaky integrator, `-40.0 dB` peak sidelobe guard, and linear
     `[0..127]` `int8` scaler connected directly into `cw_tcn_core.sv`.
* **Verification**:
  1. Verify fixed-point RTL STFT+AGC matches `StreamingCwFrontend` within
     `<= 1` INT8 LSB and achieves `< 0.2%` CER delta on test QSOs.
  2. Stream raw `8 kHz` 16-bit PCM audio from `.wav.gz` files (`de10_host.py
     --wav dataset/test/0009_qso.wav.gz`) into the DE10-Lite and decode entire
     QSOs end-to-end on the FPGA in real time (and at accelerated `>20×`
     speed).

### Phase F5: Standalone Radio Audio Input (MAX 10 ADC) & VGA Console
* **RTL & CLI IP Files**: `de10/ip/gen_adc.tcl`, `de10/rtl/max10_audio_adc.sv`,
  `de10/rtl/vga_cw_console.sv`
* **Tasks**:
  1. Generate the MAX 10 Modular ADC IP core via CLI (`qsys-script` /
     `qsys-generate` — zero GUI) sampling Arduino analog pin `A0` (`ADC_IN0`),
     paired with a multi-stage CIC + FIR anti-alias decimator down to exact
     `8,000 Hz` 16-bit signed PCM (with DC-offset removal).
  2. Document the 4-component passive audio input circuit (`10 kΩ / 10 kΩ`
     divider to `2.5 V`, `1 µF` AC coupling cap, `4.7 kΩ + 10 nF` `3.4 kHz` RC
     low-pass filter) for connecting a transceiver headphone/AF-out jack to
     `A0` and `GND`.
  3. Add optional `640×480 @ 60 Hz` VGA output (`PIN_N3` HSYNC, `PIN_N1` VSYNC,
     12-bit RGB) rendering a live 16-bin CW tuning spectrum bar at the top and
     an `80×26` scrolling decoded QSO terminal below; use `SW[0]` to switch
     between USB PCM stream and live `A0` analog audio, and `KEY[0]` to clear
     screen / reset state.
  4. Flash permanent `.pof` image (`make flash`) for standalone power-on
     operation.

---

## 4. Confirmed Hardware & Toolchain Choices

1. **RTL Simulators**: **`iverilog` (`13.0`)** and **`verilator` (`5.046`)**
   for bit-exact pre-synthesis verification against golden vectors.
2. **Host Transport**: **JTAG-UART over USB-Blaster** (`alt_jtag_atlantic` +
   `juart-terminal` / `nios2-terminal`, zero extra hardware wires).
3. **Display Scope**: **USB terminal + 6-digit 7-segment marquee + 10-LED tone
   bar** (VGA omitted for now, keeping M9K utilization at `156 / 182`).

---

## 5. Phase F5 Implementation Notes (as built)

### Signal chain (`rtl/max10_audio_adc.sv`)

| Stage | Rate | Detail |
| :--- | ---: | :--- |
| `altpll` | 10 MHz | `clk_50 / 5` → Modular ADC clock (the ADC block needs a PLL C0 clock) |
| Modular ADC (`ip/gen_adc.tcl`, "ADC control core only") | 200 kHz | ADC1 channel 1 = Arduino **A0**, internal 2.5 V ref, one Avalon-ST command every 125 `clk_sys` cycles |
| 4th-order CIC, R = 5 | 40 kHz | 24-bit wrap-around, gain 625 |
| 64-tap Kaiser FIR, ↓5 (`rtl/adc_fir_rom.sv`, from `tools/gen_adc_fir.py`) | 8 kHz | Q1.17 taps, ±0.004 dB to 2.5 kHz, ≤ −70 dB above 5.5 kHz (−78 dB at the 7.0–7.47 kHz band that folds onto the CW bins) |
| DC removal | 8 kHz | leaky integrator, ~1.2 Hz corner |
| Normalize + gain | 8 kHz | ×16/625 (12-bit FS → 16-bit FS), then `<< SW[4:2]` with saturation |
| 512-sample FIFO (1 M9K) | 8 kHz | absorbs STFT/TCN frame bursts (sim peak fill: 32) |

`SW[0]` selects A0 vs. host USB PCM into `cw_stft_agc`. Any change to `SW[0]`
resets the STFT/AGC + TCN state; the unselected source is drained so host
`A`/`W` pushes never hang.

### Board controls

| Control | Function |
| :--- | :--- |
| `SW[0]` | 0 = USB host stream, 1 = live Arduino A0 audio |
| `SW[1]` | VGA amber theme |
| `SW[4:2]` | A0 digital gain ×2^n (0 = ADC full scale ↔ PCM full scale; start at 2–3 for line-level audio) |
| `SW[9:8]` | LED view: `00` tone bar, `01` A0 status, `10` pipeline, `11` link |
| `KEY[0]` | reset / clear screen |

A0 status view (`SW[8]` up, `SW[9]` down): `LEDR9` PLL locked, `LEDR8` ADC
heartbeat (~12 Hz blink), `LEDR7` PCM overrun (sticky), `LEDR6` gain clipping
(sticky; lower `SW[4:2]`), `LEDR5..0` A0 peak level −36…−6 dBFS in 6 dB steps
(independent of gain). Sticky flags clear on `KEY[0]`, a host `R`, or toggling
`SW[0]`.

### Audio input circuit (Arduino header)

The DE10-Lite buffers and halves each Arduino analog input, so the header
accepts 0–5 V and mid-scale is **2.5 V**:

```
             +5V (Arduino 5V pin)
              |
             10k
              |
 AF out ---||-+---4.7k---+---- A0
          1uF |          |
             10k        10nF
              |          |
 AF gnd -----GND--------GND--- GND
```

* 10 k / 10 k divider biases the input at 2.5 V (mid-scale).
* 1 µF AC coupling into the 5 kΩ bias node: ~32 Hz high-pass.
* 4.7 kΩ + 10 nF: 3.4 kHz anti-alias low-pass ahead of the 200 kHz sampler.
* Keep the swing well under ±2.5 V; with headphone-level audio, raise
  `SW[4:2]` until the level LEDs show about −18…−12 dBFS and `LEDR6` stays dark.

### Build / verify / run

```
make ip            # JTAG-UART + Modular ADC IP (qsys-script/qsys-generate)
make sim-f5        # ADC chain unit tests + end-to-end A0 -> "CQ CQ" decode
make build         # full Quartus compile
make program       # volatile .sof over JTAG
make flash         # permanent .pof in MAX 10 internal flash (standalone)
python de10_host.py --listen        # print text decoded from A0 (SW[0] up)
```
