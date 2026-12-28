# Causal Neural CW (Morse Code) Decoder & Standalone DE10-Lite FPGA Implementation

<img width="8160" height="6128" alt="cn-screen" src="https://github.com/user-attachments/assets/a9503239-a56d-4f4e-ab14-bab6c97d7d93" />


An end-to-end amateur radio **Continuous Wave (CW / Morse code)** audio
synthesizer, **causal Temporal Convolutional Network (`CausalCwTcn`)** trainer,
**bit-exact `INT8` (`W8A8`) quantization & RTL export** toolkit, and
**100% standalone hardware decoder** targeting the **Terasic DE10-Lite**
(`Intel MAX 10 10M50DAF484C7G`) FPGA.

Every stage of the signal-processing and neural-inference pipeline—from `8 kHz`
audio sampling through STFT feature extraction, causal log-EMA automatic gain
control (AGC), 34-layer dilated depthwise-separable `INT8` convolutions, and
60-class greedy CTC decoding—operates with **strictly zero future lookahead**,
enabling identical streaming behavior in Python, PyTorch, Verilator RTL
simulation, and live MAX 10 silicon.

---

## Table of Contents

1. [System Architecture](#1-system-architecture)
2. [Repository Layout](#2-repository-layout)
3. [Prerequisites & Toolchain Setup](#3-prerequisites--toolchain-setup)
4. [Step-by-Step Replication Guide](#4-step-by-step-replication-guide)
   * [Step 1: Synthesize & Inspect Standalone CW Audio](#step-1-synthesize--inspect-standalone-cw-audio)
   * [Step 2: Generate the 10,000-QSO Two-Party `.wav.gz` Dataset](#step-2-generate-the-10000-qso-two-party-wavgz-dataset)
   * [Step 3: Train the 60-Class Causal Neural Decoder](#step-3-train-the-60-class-causal-neural-decoder)
   * [Step 4: Evaluate Full-QSO Causal Streaming Accuracy](#step-4-evaluate-full-qso-causal-streaming-accuracy)
   * [Step 5: INT8 (`W8A8`) QAT Export & DE10-Lite ROM Packing](#step-5-int8-w8a8-qat-export--de10-lite-rom-packing)
   * [Step 6: Cycle-Accurate RTL Simulation (No FPGA Required)](#step-6-cycle-accurate-rtl-simulation-no-fpga-required)
   * [Step 7: Compile & Program the DE10-Lite FPGA](#step-7-compile--program-the-de10-lite-fpga)
   * [Step 8: Host Streaming, Diagnostics, & Live Audio Decoding](#step-8-host-streaming-diagnostics--live-audio-decoding)
5. [Hardware Setup & Analog Audio Coupling to the MAX 10 ADC](#5-hardware-setup--analog-audio-coupling-to-the-max-10-adc)
   * [Required Hardware & Bill of Materials](#51-required-hardware--bill-of-materials)
   * [Analog Audio Coupling Circuit (`AF Out` $\rightarrow$ Arduino `A0`)](#52-analog-audio-coupling-circuit-af-out--arduino-a0)
   * [On-Chip A/D Decimation & Gain Staging (`max10_audio_adc.sv`)](#53-on-chip-ad-decimation--gain-staging-max10_audio_adcsv)
   * [Audio Level Calibration Procedure](#54-audio-level-calibration-procedure)
   * [DE10-Lite Switches, Buttons, LEDs, & Displays](#55-de10-lite-switches-buttons-leds--displays)
6. [Benchmark Accuracy & FPGA Resource Summary](#6-benchmark-accuracy--fpga-resource-summary)

---

## 1. System Architecture

```mermaid
flowchart LR
    subgraph Analog["Radio / Host Audio Input"]
        AF["Transceiver AF Out<br/>Passive Bias + 3.4 kHz RC LPF<br/>-> Arduino A0 (PIN_F5)"]
        ADC["MAX 10 12-Bit SAR ADC<br/>200 kSPS -> CIC(R=5) -> 64-Tap FIR(R=5)<br/>+ DC Blocker + SW[4:2] Gain"]
        USB["USB-Blaster JTAG-UART<br/>Base64 8 kHz PCM / STFT /<br/>Hot-Swap 'CW12' Model Upload"]
    end

    subgraph DSP["Causal 8 kHz Front-End"]
        FFT["128-Sample Hann (16 ms) +<br/>256-pt Radix-2 RFFT<br/>(64-Sample Hop = 125 fps)"]
        AGC["16-Bin CW Slice<br/>(Bins 14..29 = 437.5–906.25 Hz)<br/>Bottom-8 Floor + Causal Log-EMA AGC"]
    end

    subgraph TCN["C=128 INT8 Causal Dilated TCN + SDRAM/UFM"]
        UFM["MAX 10 Internal UFM Flash<br/>314 KiB 'CW12' Boot Image"]
        SDRAM["Onboard 64 MB SDRAM (100 MHz)<br/>Bank 0: 35,776x64b INT8 Weights<br/>Bank 1: 2,048x128B Delay Arena"]
        CORE["34-Layer Micro-Sequencer +<br/>8-Lane INT8 MAC & Requantizer<br/>(d = 1..128, 16.34 s Causal RF)"]
        CTC["60-Class INT16 Argmax +<br/>1-Reg CTC Collapse &<br/>4-Byte <PROSIGN> Serializer"]
    end

    subgraph UI["Real-Time Outputs"]
        VGA["640x480 @ 60 Hz VGA<br/>16-Bin Spectrum Scope +<br/>21x80 Scrolling QSO Terminal"]
        HEX["6-Digit 7-Seg Marquee &<br/>10-LED S-Meter / Diagnostics"]
    end

    AF --> ADC --> MUX{"SW[0]"}
    USB --> MUX
    MUX --> FFT --> AGC --> CORE
    UFM -->|"Power-on (<20 ms)"| SDRAM
    SDRAM <--> CORE
    CORE --> CTC
    CTC --> VGA
    CTC --> HEX
    CTC --> USB
```

### Signal & Vocabulary Specifications

* **Two-Party QSO Realism**:
  * **Sending Speed (`wpm`)**: `5.0–35.0 WPM` (centered around `20 WPM`), with
    Party A and Party B differing by **`0.5–5.0 WPM`**.
  * **Tone Pitch (`tone_hz`)**: **`500.0–850.0 Hz`** (mode near `700 Hz`), with
    Party A and Party B differing by **`5.0–100.0 Hz`**.
  * **Turn-Switching Delay**: **`0.5–1.0 s`** of continuous receiver noise floor
    whenever transmission switches between stations.
  * **Keying Weight (`dah_ratio`)**: Independent per station across
    `2.35–3.65` (`80%` near `3.0`, `10%` light `~2.5`, `10%` heavy `~3.5`).
  * **Channel Impairments**: Additive white Gaussian noise across
    **`-10 dB` to `+25 dB` SNR** (`4 kHz` receiver bandwidth at `8 kHz` sample
    rate) plus sinusoidal **QSB propagation fading** (`5–10 dB` depth,
    `10–20 s` period, independent initial phase per station).
* **60-Class CTC Output Vocabulary (`cw_tokenizer.py`)**:
  * `0`: `<blank>` (CTC blank)
  * `1`: `" "` (word/turn separator)
  * `2..27`: `A`–`Z` (`26` letters)
  * `28..37`: `0`–`9` (`10` digits)
  * `38..55`: `18` ITU / amateur radio punctuation symbols
    (`. , ? ' ! / ( ) & : ; = + - _ " $ @`, including `=` for **BT** and `+`
    for **AR**)
  * `56..59`: Four uninterrupted single-symbol prosigns:
    * **`<BK>`** (`-...-.-`, *Back to you / break-in*)
    * **`<SK>`** (`...-.-`, *End of contact / signing off* — disambiguated from
      two-letter QTH province abbreviations such as `SASKATOON, SK`)
    * **`<AS>`** (`.-...`, *Wait / standby*)
    * **`<KN>`** (`-.--.`, *Go ahead, invited station only*)

---

## 2. Repository Layout

```text
.
├── morse_generator.py       # CW synthesizer: 3–40 WPM, AWGN, QSB, prosigns, 2-party QSOs, .wav/.wav.gz
├── wav_spectrogram.py       # 2D STFT spectrogram viewer, audio player, and WAV/.wav.gz loader
├── cw_dataset_builder.py    # Deterministic 2-party parameter sampler & multiprocessing .wav.gz builder
├── cw_tokenizer.py          # Bijective 60-class CTC symbol/prosign tokenizer, greedy decoder, CER/WER
├── cw_features.py           # Causal 8 kHz 16-bin (437.5–906.25 Hz) STFT + power-of-2 Log-EMA AGC
├── cw_model.py              # FPGA-targeted CausalCwTcn (Conv1D+BN+ReLU) & CausalCwConvGru baseline
├── cw_torch_dataset.py      # Word-aligned 8–16 s window Dataset + 2-party <AS>/<BK> on-the-fly synth
├── train_decoder.py         # 2-stage SNR curriculum CTC trainer (AMP, AdamW, cosine LR, checkpoints)
├── evaluate_decoder.py      # Full-QSO chunked causal streaming evaluator with stratified CER/WER
├── export_fpga.py           # BN folding, STE INT8 (W8A8) QAT, ONNX export, C header, & golden vectors
├── pack_de10_roms.py        # Packs INT8 weights into DE10 SDRAM/M9K/UFM .hex/.mif & bit-simulates RTL
├── de10_host.py             # USB-Blaster JTAG-UART host CLI (PCM/STFT streaming, diagnostics, --listen)
├── samples/                 # 10,000 two-way amateur CW QSO transcripts (0000_qso.txt .. 9999_qso.txt)
├── tests/                   # 61 headless pytest unit & end-to-end integration tests
└── de10/                    # Standalone Terasic DE10-Lite (MAX 10 10M50DAF484C7G) hardware project
    ├── Makefile             # CLI build & sim flow (ip, project, build, program, flash, lint, sim)
    ├── project.tcl          # Pin assignments (clock, SW, KEY, LEDR, HEX5..0, VGA, 64 MB SDRAM)
    ├── top.sdc              # Multi-corner timing constraints (50/25 MHz core, 100 MHz SDRAM, ADC, JTAG)
    ├── top.sv               # Top-level FPGA integration (PLL, SDRAM, UFM boot, ADC, STFT, TCN, VGA)
    ├── ip/                  # Headless qsys-script TCL generators (JTAG-UART, Modular ADC A0, UFM ROM)
    ├── tools/gen_adc_fir.py # Generates rtl/adc_fir_rom.sv (64-tap Q1.17 Kaiser anti-alias FIR)
    ├── rtl/                 # Synthesizable SystemVerilog RTL modules
    └── tb/                  # Verilator & Icarus Verilog cycle-accurate testbenches + IS42S16320D model
```

---

## 3. Prerequisites & Toolchain Setup

### 3.1 Python & ML Pipeline
* **OS**: Linux (x86_64)
* **Python**: `>= 3.14` managed via [`uv`](https://docs.astral.sh/uv/)
* **GPU** *(recommended for full 10,000-QSO training/QAT)*: CUDA-capable GPU
  with `>= 6 GB` VRAM (e.g., RTX 4050; CPU execution is also supported via
  `--device cpu`).

Create the virtual environment and run the full verification suite:

```bash
# Create .venv and install all dependencies from uv.lock
uv sync --python 3.14

# Run linter, strict type checker, and all 61 unit tests
uv run --python 3.14 ruff check .
uv run --python 3.14 mypy .
QT_QPA_PLATFORM=offscreen PYTHONPATH=. uv run --python 3.14 pytest
```

### 3.2 RTL Simulation & FPGA Synthesis *(Steps 6–8)*
* **Open-Source RTL Simulators** (for `make -C de10 lint` and `make -C de10 sim`):
  * `verilator` (`>= 5.0`) and `g++`
  * `iverilog` (`>= 12.0`, Icarus Verilog with `-g2012` SystemVerilog support)
* **FPGA Compilation & JTAG Programming** (for `make -C de10 ip build program flash` and `de10_host.py`):
  * **Intel Quartus Prime Lite Edition** (`23.1std` or compatible) with
    **MAX 10 FPGA device support** installed. Either add `quartus/bin` to
    `PATH` or install under `~/intelFPGA_lite/<version>/quartus/bin/`
    (auto-detected by `de10/Makefile` and `de10_host.py`).
  * **USB-Blaster udev rules** on Linux so non-root users can access the
    DE10-Lite over USB (`09fb:6001` / `09fb:6010`).

---

## 4. Step-by-Step Replication Guide

### Step 1: Synthesize & Inspect Standalone CW Audio

`morse_generator.py` synthesizes CW audio from files or live `stdin` to the
system speaker and/or `.wav` / `.wav.gz` files, with configurable WPM, sidetone
pitch, dah-to-dot ratio, AWGN SNR, QSB fading, and single-symbol prosigns
(`<BK>`, `<SK>`, `<AS>`, `<KN>`):

```bash
# Synthesize a QSO transcript at 22 WPM, 650 Hz, 12 dB SNR, 8 dB QSB fading
# (--prosigns sends standalone BK, SK, AS, KN words as single symbols)
uv run --python 3.14 python morse_generator.py \
    --wpm 22 --tone 650 --ratio 3.0 \
    --snr 12 --fading-db 8 --fading-period 14 \
    --sample-rate 8000 --prosigns --no-speaker \
    --input samples/0000_qso.txt \
    --output /tmp/sample_0000.wav.gz

# Render a 2D STFT spectrogram (400–1000 Hz) to a PNG image without opening a GUI
MPLBACKEND=Agg uv run --python 3.14 python wav_spectrogram.py \
    /tmp/sample_0000.wav.gz \
    --min-freq 400 --max-freq 1000 \
    --no-show --save /tmp/sample_0000_spec.png
```

---

### Step 2: Generate the 10,000-QSO Two-Party `.wav.gz` Dataset

`cw_dataset_builder.py` converts `samples/0000_qso.txt`–`9999_qso.txt` into
`8,000 Hz` compressed `dataset/{train,val,test}/NNNN_qso.wav.gz` files
(`8,000` train / `1,000` val / `1,000` test, ~`43 GB` on disk) plus
`dataset/manifest.jsonl` containing exact per-word sample spans, two-party
WPM/tone/ratio metadata, `0.5–1.0 s` turn-switching delays, and normalized
prosign transcripts:

```bash
# Optional fast smoke run (20 QSOs) to verify output & disk throughput
uv run --python 3.14 python cw_dataset_builder.py \
    --samples-dir samples \
    --output-dir /tmp/cw_dataset_smoke \
    --workers 4 \
    --limit 20

# Full 10,000-QSO parallel dataset build (adjust --workers to your CPU core count;
# add --skip-existing to resume an interrupted run)
uv run --python 3.14 python cw_dataset_builder.py \
    --samples-dir samples \
    --output-dir dataset \
    --sample-rate 8000 \
    --seed 20261212 \
    --workers 20
```

---

### Step 3: Train the 60-Class Causal Neural Decoder

`train_decoder.py` runs a 2-stage SNR curriculum:
1. **Stage A (Warm-up, 3 epochs)**: `SNR >= 10 dB` windows to lock in CTC
   alignment across `5–35 WPM` and `500–850 Hz`.
2. **Stage B (Full distribution, 12 epochs)**: Full `-10..+25 dB` SNR +
   `5–10 dB` QSB fading, with `15%` fresh on-the-fly two-party windows
   (`--on-the-fly-prob 0.15`) injecting `<AS>` and `<BK>` standby/break-in
   exchanges so all `60` CTC classes receive supervision.

```bash
# Train the full C=128, 8-block (d=1..128, 16.34 s RF) decoder (~48 min on RTX 4050)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
uv run --python 3.14 python train_decoder.py \
    --manifest dataset/manifest.jsonl \
    --output-dir checkpoints \
    --backbone tcn \
    --channels 128 \
    --dilations 1,2,4,8,16,32,64,128 \
    --batch-size 32 \
    --warmup-epochs 3 \
    --full-epochs 12 \
    --on-the-fly-prob 0.15 \
    --workers 8
```

This writes `checkpoints/best_model.pt`, `checkpoints/last_model.pt`, and
per-epoch metrics in `checkpoints/history.json`.

---

### Step 4: Evaluate Full-QSO Causal Streaming Accuracy

`evaluate_decoder.py` streams all `1,000` held-out `test` QSOs in causal
`0.5 s` (`4,000`-sample) PCM chunks through `StreamingCwFrontend`,
`CausalCwTcn.forward_stream`, and `StreamingCtcDecoder`, reporting overall and
stratified Character Error Rate (CER) and Word Error Rate (WER):

```bash
uv run --python 3.14 python evaluate_decoder.py \
    --checkpoint checkpoints/best_model.pt \
    --manifest dataset/manifest.jsonl \
    --split test \
    --chunk-samples 4000 \
    --output-json checkpoints/eval_test.json
```

---

### Step 5: INT8 (`W8A8`) QAT Export & DE10-Lite ROM Packing

1. **`export_fpga.py`** algebraically folds all 33 `BatchNorm1d` layers into
   their preceding `Conv1d` weights/biases, runs 2 epochs of Straight-Through
   Estimator (STE) Quantization-Aware Training, benchmarks bit-exact `INT8` vs
   `FP32` CER across the `1,000`-QSO test split, and writes ONNX graphs,
   `weights_int8.npz`, `cw_tcn_weights.h`, `.mem` tables, and `golden_vectors/`.
2. **`pack_de10_roms.py`** packs the `INT8` weights, `INT32` biases, `INT16`
   dyadic multipliers, and `128-bit` layer micro-descriptors into DE10-Lite
   SDRAM, M9K, and MAX 10 UFM flash images (`de10/rom/weights_64b.hex`,
   `weights_sdram_16b.hex`, `weights_ufm_32b.hex`, `weights_ufm_32b.mif`,
   `bias_i32.hex`, `mult_i16.hex`, `layer_desc.hex`) and bit-verifies the
   Python RTL micro-sequencer simulator against `512` golden frames (`0` LSB
   error).

```bash
# 1. Fold BatchNorm, run 2 QAT epochs, benchmark FP32 vs INT8, and export artifacts
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
uv run --python 3.14 python export_fpga.py \
    --checkpoint checkpoints/best_model.pt \
    --manifest dataset/manifest.jsonl \
    --output-dir fpga_export \
    --qat-epochs 2

# 2. Pack DE10-Lite SDRAM/M9K/UFM tables and verify 512 golden frames bit-for-bit
uv run --python 3.14 python pack_de10_roms.py \
    --export-dir fpga_export \
    --rom-dir de10/rom
```

---

### Step 6: Cycle-Accurate RTL Simulation (No FPGA Required)

Verify the anti-alias FIR ROM, lint all 18 SystemVerilog modules under
`verilator -Wall`, and run all 7 cycle-accurate RTL testbenches (behavioral
`IS42S16320D` SDRAM, UFM boot & JTAG loader, JTAG-UART shell, 34-layer `C=128`
TCN + 60-class prosign CTC burst decoder, on-chip `8 kHz` STFT+AGC, `200 kHz`
MAX 10 ADC decimator chain, and `640×480 @ 60 Hz` VGA console):

```bash
# Verify the committed 64-tap Kaiser FIR ROM matches tools/gen_adc_fir.py
uv run --python 3.14 python de10/tools/gen_adc_fir.py --check

# Run strict Verilator lint across the full chip hierarchy
make -C de10 lint

# Run all 7 RTL simulations (or individual targets: sim-sdram, sim-ufm,
# sim-f2, sim-f3, sim-f4, sim-f5, sim-vga)
make -C de10 sim
```

---

### Step 7: Compile & Program the DE10-Lite FPGA

The Quartus build flow is 100% command-line driven (zero GUI required):

```bash
# 1. Generate Platform Designer IP cores (JTAG-UART, Modular ADC A0, UFM Flash ROM)
make -C de10 ip

# 2. Create Quartus project & run full synthesis, fitter, assembler, and STA
make -C de10 build
```

You can load the compiled design onto the DE10-Lite in two ways over the
onboard USB-Blaster cable:

* **Option A — Standalone Permanent Flash (`.pof`, Recommended)**:
  Programs both the FPGA configuration and the `314 KiB` `"CW12"` neural model
  image into MAX 10 internal flash (`CFM` + `UFM`). On every power-up,
  `ufm_weight_loader.sv` automatically copies the model into external SDRAM and
  M9K RAMs in `< 20 ms`, verifying its 32-bit rotate-XOR digest before
  enabling live decoding—**no host computer required**:
  ```bash
  make -C de10 flash
  ```
* **Option B — Fast Volatile SRAM Session (`.sof`)**:
  Configures FPGA SRAM in ~2 seconds without erasing flash. When `top.sof`
  boots over blank/stale UFM, `de10_host.py` automatically uploads and
  checksum-verifies `de10/rom/weights_ufm_32b.hex` over JTAG-UART in ~2 seconds:
  ```bash
  make -C de10 program
  uv run --python 3.14 python de10_host.py --load-weights
  ```

---

### Step 8: Host Streaming, Diagnostics, & Live Audio Decoding

With the DE10-Lite connected via USB:

```bash
# 1. Check link health, SDRAM init, and loaded 'CW12' model checksum
uv run --python 3.14 python de10_host.py --ping --status
uv run --python 3.14 python de10_host.py --diag

# 2. Stream raw 8 kHz 16-bit PCM from a test QSO .wav.gz through the FPGA's
#    on-chip STFT + Log-EMA AGC + C=128 INT8 TCN + CTC at >10x real-time
#    (Ensure SW[0] is DOWN for USB host mode)
uv run --python 3.14 python de10_host.py \
    --wav dataset/test/0009_qso.wav.gz \
    --fast

# 3. Live radio reception: flip SW[0] UP to select Arduino A0 analog audio
#    and mirror decoded CW characters to your terminal (Ctrl-C to stop)
uv run --python 3.14 python de10_host.py --listen
```

---

## 5. Hardware Setup & Analog Audio Coupling to the MAX 10 ADC

### 5.1 Required Hardware & Bill of Materials

* **FPGA Board**: Terasic **DE10-Lite** (`Intel MAX 10 10M50DAF484C7G`, onboard
  `64 MB` `IS42S16320D-7TL` SDRAM, onboard USB-Blaster).
* **USB Cable**: USB Type-A to Mini-B cable (supplies 5 V board power, JTAG
  programming, and optional `de10_host.py` JTAG-UART terminal streaming).
* **Optional Display**: Standard VGA monitor (`640×480 @ 60 Hz`) connected to
  the DE10-Lite 15-pin D-Sub VGA connector (`CON2`).
* **Audio Source**: Amateur HF/VHF transceiver `AF OUT` / external speaker /
  headphone jack (or PC/phone `3.5 mm` line/headphone output playing CW audio).
* **Passive Analog Coupling Network** (5 standard through-hole or breadboard
  components on the DE10-Lite Arduino `JP8` / power header):

| Ref | Component | Value & Tolerance | Purpose |
| :--- | :--- | :--- | :--- |
| **`R1`** | Resistor | `10 kΩ` (`1%` or `5%`, 1/4 W) | Upper leg of `2.5 V` DC mid-scale voltage divider from Arduino `+5V` |
| **`R2`** | Resistor | `10 kΩ` (`1%` or `5%`, 1/4 W) | Lower leg of `2.5 V` DC mid-scale voltage divider to Arduino `GND` |
| **`C1`** | Capacitor | `1 µF` (non-polarized film or X7R ceramic, `>= 16 V`) | AC audio coupling & `~31.8 Hz` high-pass filter into the `5 kΩ` bias node |
| **`R3`** | Resistor | `4.7 kΩ` (`1%` or `5%`, 1/4 W) | Series anti-alias RC resistor & input current-limiting protection |
| **`C2`** | Capacitor | `10 nF` (`0.01 µF` film or C0G/X7R ceramic) | Shunt anti-alias RC capacitor to `GND` (`f_c ≈ 3.39 kHz`) ahead of `A0` |

---

### 5.2 Analog Audio Coupling Circuit (`AF Out` $\rightarrow$ Arduino `A0`)

#### Why Bias at `2.5 V`?
The MAX 10's internal 12-bit SAR ADC (`ADC1`, `0.0–2.5 V` native range) is
**not** wired directly to the Arduino header pins on the DE10-Lite. Instead,
Terasic places an onboard unity/attenuating op-amp front-end with a **`2:1`
resistive divider** between each Arduino analog header pin (`A0`–`A5`) and the
MAX 10 ADC die pins (`A0` $\rightarrow$ `PIN_F5`, `ADC1_IN1`). Consequently:
* The **Arduino `A0` header pin** accepts **`0.0 V` to `5.0 V`** single-ended.
* Mid-scale (`12-bit ADC code 2048`) corresponds to **`+2.50 V`** at the `A0`
  header pin.

#### Schematic

Wire the 5-component coupling network between your radio's mono audio output
(`AF Tip` and `AF Sleeve/GND`) and the DE10-Lite Arduino header (`5V`, `GND`,
and `A0`):

```text
                       DE10-Lite Arduino Power Header (+5V)
                                       |
                                      [R1] 10 kΩ
                                       |
   Radio AF Out (Tip) ----||-----------+----[R3] 4.7 kΩ----+----> DE10-Lite Arduino A0
                          C1           |                   |      (Maps to MAX 10 PIN_F5,
                         1 µF         [R2] 10 kΩ          === C2   0..5 V -> ADC1 Ch. 1)
                                       |                 10 nF
                                       |                   |
   Radio AF GND (Sleeve) --------------+-------------------+----> DE10-Lite Arduino GND
```

*(If tapping a stereo `3.5 mm` headphone jack, connect the Left tip to `C1`,
leave the Right ring unconnected—or sum Left and Right through two `1 kΩ`
resistors into `C1`—and connect Sleeve to `GND`. Never short Left and Right
headphone amplifier outputs directly together.)*


<img width="1532" height="2040" alt="cn-analog-circuit_small" src="https://github.com/user-attachments/assets/ed864574-91c4-453d-b630-bf27ea2407a0" />



#### Electrical Characteristics
1. **Mid-Scale DC Operating Point**: `R1` (`10 kΩ`) and `R2` (`10 kΩ`) divide
   the Arduino `+5.0 V` rail to **`+2.50 V`** (`ADC code ~2048`), presenting a
   `R1 || R2 = 5.0 kΩ` load to the audio source (gentle on both line-out and
   headphone jacks). Any small resistor tolerance offset is stripped
   automatically on-chip by the digital DC blocker (`~1.2 Hz` corner).
2. **Low-Frequency Cut-Off**: `C1` (`1 µF`) into `5.0 kΩ` forms a single-pole
   high-pass filter at
   $f_{\text{HP}} = \frac{1}{2\pi \cdot 5\text{ k}\Omega \cdot 1\,\mu\text{F}} \approx \mathbf{31.8\text{ Hz}}$,
   blocking DC from the radio and suppressing key-thump / power-supply bounce
   well below the `500–850 Hz` CW passband.
3. **Passive Anti-Alias Low-Pass Filter & Pin Protection**: `R3` (`4.7 kΩ`) and
   `C2` (`10 nF`) form a low-pass filter at
   $f_{\text{LP}} = \frac{1}{2\pi \cdot 4.7\text{ k}\Omega \cdot 10\text{ nF}} \approx \mathbf{3.39\text{ kHz}}$
   (`-0.17 dB` at `850 Hz`), attenuating RF pickup and ultrasonic switching
   noise ahead of the **`200 kSPS`** ADC sampler (whose first Nyquist zone
   extends to `100 kHz`, where `C2` provides `~30 dB` of analog rejection before
   the on-chip CIC + 64-tap Kaiser FIR provides `> 70 dB` digital rejection).
   `R3` also limits fault current into the DE10-Lite analog buffer if the input
   swings transiently outside `0–5 V`.
4. **Safe Voltage Swing**: Keep the peak-to-peak AC audio swing at `C1` below
   **`4.5 Vpp`** (`±2.25 V` around the `2.5 V` bias, ~`1.6 Vrms`). Typical
   transceiver line-out / headphone levels (`100 mVpp` to `1.5 Vpp`) sit well
   inside the linear window and are boosted cleanly in digital fixed-point via
   slide switches `SW[4:2]`.

---

### 5.3 On-Chip A/D Decimation & Gain Staging (`max10_audio_adc.sv`)

Once digitized at `A0`, `max10_audio_adc.sv` converts the raw `12-bit` stream
into studio-clean `8,000 Hz` signed `16-bit` PCM:

| Stage | Sample Rate | Hardware Implementation |
| :--- | ---: | :--- |
| **1. PLL & SAR Sampler** | `200,000 Hz` | `PLL_1` `C0` supplies a dedicated `10.0 MHz` ADC clock; a `/125` timer on `clk_25` triggers exact `200 kSPS` conversions on `ADC1` Channel 1 (`A0`). |
| **2. Mid-Scale Centering** | `200,000 Hz` | Subtracts nominal mid-scale (`raw_code - 2048` $\rightarrow$ signed `12-bit` in `[-2048, +2047]`). |
| **3. 4th-Order CIC (`R = 5`)** | `40,000 Hz` | 4 cascaded `24-bit` integrators + 4 comb stages decimate `200 kHz → 40 kHz` (DC gain `5^4 = 625`), placing deep spectral nulls across multiples of `40 kHz`. |
| **4. 64-Tap Kaiser FIR (`R = 5`)** | `8,000 Hz` | Convolves with `Q1.17` symmetric taps (`adc_fir_rom.sv`, `beta = 6.76`): `±0.004 dB` ripple across `0–2.5 kHz`, `≤ −70.1 dB` stopband `≥ 5.5 kHz`, and **`−77.8 dB`** across the `7.09–7.56 kHz` band that aliases onto CW bins `14..29`. |
| **5. Digital DC Blocker** | `8,000 Hz` | Leaky integrator (`~1.2 Hz` high-pass corner) removes any residual `R1/R2` divider bias error to `< 0.5 mV` (`< 8` PCM16 LSBs). |
| **6. Gain & Saturation** | `8,000 Hz` | Multiplies by `16 / 625` (mapping `12-bit` full scale to `16-bit` full scale), shifts left by `SW[4:2]` (`×1, ×2, ×4, ..., ×128` = `0..+42 dB`), saturates to `[-32768, +32767]`, and flags `clip_sticky` on overload. |
| **7. Burst Elasticity FIFO** | `8,000 Hz` | `512 × 16-bit` (`64 ms`, `1` M9K) FIFO buffers incoming samples while `cw_stft_agc` and `cw_tcn_core` execute frame bursts (peak fill `~37 / 512`). |

---

### 5.4 Audio Level Calibration Procedure

1. Connect the passive coupling circuit to **`5V`**, **`GND`**, and **`A0`**,
   plug in a VGA monitor (optional), and power on the flashed DE10-Lite.
2. Flip **`SW[0]` UP** (`1` = live Arduino `A0` analog audio input).
3. Flip **`SW[8]` UP** and **`SW[9]` DOWN** (`SW[9:8] = 01`, **A0 ADC Status
   View** on `LEDR[9:0]`):
   * Confirm **`LEDR[9]`** is solid ON (`PLL_1` locked) and **`LEDR[8]`**
     blinks steadily at `~12 Hz` (ADC `200 kSPS` conversion heartbeat).
4. Set initial digital gain **`SW[4:2] = 010` (`×4`, `+12 dB`)** or **`011`
   (`×8`, `+18 dB`)** for typical headphone/line-level receiver audio.
5. Tune your receiver across a CW signal (`500–850 Hz` pitch) and watch the
   6-LED input peak meter **`LEDR[5:0]`** (`−36, −30, −24, −18, −12, −6 dBFS`,
   measured *before* digital gain) and **`LEDR[6]`** (sticky post-gain clip):
   * Increase radio AF volume or `SW[4:2]` until CW peaks light up
     `LEDR[3..4]` and the VGA spectrum bar peaks green/yellow without lighting
     **`LEDR[6]`** (clipping).
   * If `LEDR[6]` latches ON, lower `SW[4:2]` by one step and press **`KEY[0]`**
     once to clear the sticky flag.
6. Return **`SW[9:8]` to `00`** for the live 10-LED CW S-meter bargraph. Decoded
   QSO text—including `<BK>`, `<SK>`, `<AS>`, and `<KN>` prosigns—scrolls live
   across both **`HEX5..HEX0`** and the **`640×480` VGA QSO console**.

---

### 5.5 DE10-Lite Switches, Buttons, LEDs, & Displays

| Control / Output | Setting | Function |
| :--- | :---: | :--- |
| **`SW[0]`** | `0` / `1` | **Audio Source**: `0` = USB-Blaster JTAG-UART host stream; `1` = Live Arduino `A0` analog audio (toggling resets STFT/AGC & TCN state). |
| **`SW[1]`** | `0` / `1` | **VGA Terminal Theme**: `0` = Phosphor Green (`#4F7`); `1` = Vintage Amber (`#FB3`). |
| **`SW[4:2]`** | `000`..`111` | **A0 Digital Gain**: `×2^n` (`000` = `×1 / 0 dB`, `001` = `×2 / +6 dB`, `010` = `×4 / +12 dB`, `011` = `×8 / +18 dB`, ..., `111` = `×128 / +42 dB`). |
| **`SW[9:8]`** | `00` | **LED Mode 0 — CW S-Meter**: 10-segment post-AGC CW tone strength bargraph (`LEDR[0]` blinks `~1.5 Hz` heartbeat when idle). |
| **`SW[9:8]`** | `01` | **LED Mode 1 — A0 ADC Status**: `LEDR9` PLL lock, `LEDR8` `12 Hz` ADC alive, `LEDR7` FIFO overrun (sticky), `LEDR6` gain clip (sticky), `LEDR5..0` raw input level (`-36..-6 dBFS`). |
| **`SW[9:8]`** | `10` | **LED Mode 2 — Pipeline Telemetry**: `LEDR9` `rx_ready`, `8` `dsp_busy`, `7` `tcn_busy`, `6` `pcm_valid`, `5` `pcm_ready`, `4` `sdram_init_done`, `3` `model_ready`, `2..0` heartbeat. |
| **`SW[9:8]`** | `11` | **LED Mode 3 — JTAG-UART Link Debug**: `LEDR9..5` `cmd_parser` state flags, `4` `tx_ready`, `3` heartbeat, `2..0` `jtag_uart_link` FSM state. |
| **`KEY[0]`** | Pushbutton | **Clear / Soft Reset**: Clears VGA terminal, `HEX5..0` marquee, sticky ADC clip/overrun LEDs, STFT/AGC floor, and TCN delay buffers. |
| **`HEX5..HEX0`** | 7-Segment | Live 6-character left-scrolling decoded CW ticker (`DE10  ` at cold reset). |
| **VGA `CON2`** | `640×480@60` | Top title/signal bar + 16-bin (`438–906 Hz`) real-time spectrum scope with peak-hold & `<700HZ>` tuning reticle + `21×80` hardware-scrolled QSO terminal. |

---

## 6. Benchmark Accuracy & FPGA Resource Summary

### 6.1 Held-Out 1,000-QSO Streaming Test Split (`500–850 Hz`, Two-Party, 60 Classes)

| Evaluation Slice | Test QSOs | FP32 Streaming CER | FP32 Streaming WER | Notes |
| :--- | ---: | ---: | ---: | :--- |
| **Overall (`test` split)** | `1,000` | **`3.55%`** | **`6.25%`** | Includes `-10..0 dB` buried-in-noise QSOs (`INT8` W8A8 CER: **`3.70%`**, `0.11%` QAT delta) |
| **SNR `15..25 dB`** | `691` | **`0.11%`** | **`0.63%`** | Typical armchair / S7–S9+ CW copy |
| **SNR `10..15 dB`** | `71` | **`0.11%`** | **`0.69%`** | Moderate noise + `5–10 dB` QSB fading |
| **SNR `0..10 dB`** | `115` | **`0.56%`** | **`2.64%`** | Weak-signal CW near receiver noise floor |
| **SNR `-10..0 dB`** | `123` | `27.68%` | `44.50%` | Sub-noise-floor (`4 kHz` BW) extreme stress regime |
| **Slow QRS (`5–12 WPM`)** | `73` | **`4.95%`** | **`11.23%`** | Enabled by `16.34 s` (`d = 1..128`) causal receptive field |
| **Mid Speed (`12–25 WPM`)** | `779` | **`3.32%`** | **`5.61%`** | Primary ragchew & DX QSO regime |
| **Fast QRQ (`25–35 WPM`)** | `148` | **`4.06%`** | **`7.26%`** | `4.3` STFT frames/dot at `35 WPM` (`8.0 ms` hop) |
| **Party Tone Diff `< 35 Hz`** | `358` | **`3.20%`** | **`5.96%`** | Closely zero-beat stations |
| **Party Tone Diff `35–70 Hz`** | `334` | **`3.47%`** | **`6.20%`** | Moderate transceiver offset |
| **Party Tone Diff `70–100 Hz`** | `308` | **`4.04%`** | **`6.65%`** | Wide `<= 100 Hz` RIT/split pitch separation |

### 6.2 MAX 10 (`10M50DAF484C7G`) Hardware Footprint (`C = 128`, 34 Layers)

| Hardware Resource | Used | Available | Utilization |
| :--- | ---: | ---: | ---: |
| **Logic Elements (LEs)** | `~31,100` | `49,760` | **`~62.5%`** |
| **On-Chip M9K RAM Blocks** | `70` | `182` | **`38.46%`** (`112` M9Ks free) |
| **Embedded `18×18` DSP Multipliers** | `24` | `144` | **`16.67%`** (`120` DSPs free) |
| **MAX 10 Internal UFM Flash** | `313.98 KiB` (`80,380 × 32b`) | `448.00 KiB` (`114,688 × 32b`) | **`70.08%`** (standalone `.pof` boot) |
| **Onboard External SDRAM (`100 MHz`)** | `535.50 KiB` (`35,776 × 64b` W + `256 KiB` Arena) | `64.00 MiB` | **`0.82%`** |
| **Frame Inference Time (`25 MHz` core)** | `~4.71 ms` / frame | `8.00 ms` STFT hop budget | **`1.7×` faster than real-time** |
