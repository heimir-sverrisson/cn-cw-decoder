# CW Morse Neural Decoder & FPGA Transfer Plan

## 1. Objectives & Constraints

Build an end-to-end training, evaluation, and hardware-export pipeline that uses
the 10,000 CW QSO transcripts in `samples/0000_qso.txt`–`9999_qso.txt` and
`morse_generator.py` to train a neural network that decodes noisy, fading Morse
code audio into text, engineered from day one for transfer to an FPGA for
low-latency streaming inference.

### Target Signal Parameter Distributions

| Parameter | Target Range & Shape | Proposed Sampling Distribution |
| :--- | :--- | :--- |
| **Speed (`wpm`)** | Mostly ~20 WPM, down to 5 and up to 35 WPM | Mixture: 75% truncated $\mathcal{N}(20.0, 3.5^2)$ + 25% $\text{Uniform}(5.0, 35.0)$, clamped to $[5.0, 35.0]$ so extremes (5–10 and 30–35 WPM) have sufficient training support |
| **Tone (`tone_hz`)** | Around 700 Hz, down to 650 and up to 850 Hz | Scaled Beta: $650.0 + 200.0 \cdot \text{Beta}(2.5, 5.5)$ — exact mode at $700.0\text{ Hz}$, smooth support on $[650.0, 850.0]\text{ Hz}$ |
| **Dah Ratio (`dah_ratio`)** | Mostly 3.0, occasional senders ~2.5 and ~3.5 | 3-way mixture: 80% $\mathcal{N}(3.0, 0.05^2)$ + 10% $\mathcal{N}(2.5, 0.08^2)$ + 10% $\mathcal{N}(3.5, 0.08^2)$, clamped to $[2.35, 3.65]$ |
| **SNR (`snr_db`)** | `-10 dB` to `25 dB`, most samples `> 15 dB` | 2-regime mixture: 70% $\text{Uniform}(15.0, 25.0)\text{ dB}$ + 30% $\text{Uniform}(-10.0, 15.0)\text{ dB}$ |
| **QSB Depth (`fading_db`)** | `5 dB` to `10 dB` | 85% $\text{Uniform}(5.0, 10.0)\text{ dB}$ + 15% unfaded (`0.0 dB`, configurable to 100% faded if preferred), with randomized initial fade phase $\phi_0 \sim \text{Uniform}(0, 2\pi)$ |
| **QSB Period (`fading_period`)** | `10` to `20` seconds | $\text{Uniform}(10.0, 20.0)\text{ s}$ |
| **Audio Storage** | Compressed WAV on disk | Gzip-compressed PCM WAV (`.wav.gz`) + JSONL metadata manifest |

---

## 2. System, DSP, & Hardware Sizing Analysis

### Sample Rate & `.wav.gz` Storage Budget
* The 10,000 QSOs average **481 characters** (~96 PARIS words), corresponding
  to ~4.8 minutes of audio at 20 WPM (~805 hours across all 10,000 QSOs).
* Because additive white Gaussian noise (AWGN) has high sample entropy, gzip
  achieves modest compression on noisy 16-bit PCM (~20–35% size reduction).
* **Recommendation — Synthesize dataset at `sample_rate = 8000 Hz`**
  (already supported by `MorseCodeGenerator`):
  1. **Nyquist Margin**: `4,000 Hz` Nyquist is 4.7x higher than the `850 Hz`
     maximum CW tone.
  2. **Disk Footprint**: Cuts storage by **5.5x** compared to 44.1 kHz —
     reducing all 10,000 QSOs from ~200 GB down to **~30–36 GB** in `.wav.gz`
     (well within the 1.0 TB free disk space on this machine).
  3. **Realistic SSB Receiver Bandwidth SNR**: `MorseCodeGenerator` defines
     `snr_db` across `[0, sample_rate / 2]`. At `8,000 Hz`, the 4 kHz noise
     bandwidth closely approximates an amateur SSB/CW audio passband, making
     `-10 dB` to `+25 dB` physically realistic.
  4. **FPGA DSP Efficiency**: An `8,000 Hz` ADC/decimated stream uses a
     128-sample (`16 ms`) window and 256-point radix-2 FFT instead of a
     1024/2048-point FFT at 44.1 kHz, saving significant FPGA BRAM and DSP
     slices.

### Local Compute Fit (`Intel Core Ultra 7 155H` 22 Threads + `RTX 4050 6 GB`)
* **22 CPU threads** allow parallel `.wav.gz` synthesis of all 10,000 QSOs via
  `ProcessPoolExecutor` and fast background `DataLoader` decompression.
* **6 GB GPU VRAM** favors training on **8–16 second word/line-aligned slices**
  (`1,000–2,000` STFT frames per sample) rather than feeding an entire
  5–19 minute QSO (`35,000–140,000` frames) into CTC at once. Recording exact
  line/word sample offsets in the manifest during synthesis lets us store one
  `NNNN_qso.wav.gz` per QSO while slicing clean aligned windows during training
  and running full-QSO streaming inference during evaluation.

---

## 3. FPGA-First Architectural Decisions

To make later FPGA transfer (`hls4ml`, FINN, Vitis HLS, or custom SystemVerilog
RTL) straightforward and deterministic, every stage avoids FPGA-hostile
constructs:

1. **Power-of-2 Causal STFT Passband (`cw_features.py`)**:
   * At `8,000 Hz`: `win_samples = 128` (`16.0 ms` Hann window),
     `hop_samples = 64` (`8.0 ms` hop = `125 frames/s`), `n_fft = 256`
     (`31.25 Hz/bin`).
   * At **35 WPM**, a single dot (`34.3 ms`) spans **4.3 frames** — ample
     temporal resolution for CTC character + blank emissions.
   * Keep only **16 frequency bins** (`bins 17..32` = `531.25–1000.0 Hz`),
     covering `650–850 Hz` with `>100 Hz` guard bands while cutting input
     bandwidth and first-layer MACs by ~6x.
2. **Causal Streaming AGC Instead of Whole-File Peak Normalization**:
   * `WavSpectrogram` currently normalizes by `np.max(power)` over the entire
     file, which requires non-causal future lookahead and distorts levels under
     10 dB QSB fading.
   * Replace with **log2/dB power + causal Exponential Moving Average (EMA)
     noise-floor/level normalization** using a power-of-2 decay constant
     ($\alpha = 2^{-7}$, ~1 s time constant) that maps directly to a shift-add
     leaky integrator register on an FPGA.
3. **Causal Dilated Depthwise-Separable TCN Backbone (`CausalCwTcn`)**:
   * **Why TCN over BiLSTM / Transformer for FPGA**:
     * **Strictly causal** (zero future lookahead; immediate streaming output).
     * **100% 1D Convolutions + folded BatchNorm + ReLU**: requires **zero**
       transcendental activation LUTs (`tanh`, `sigmoid`, `exp`) and **zero**
       quadratic attention buffers.
     * **Multi-scale receptive field for 5–35 WPM**: At 5 WPM, a 7-dot word
       space lasts `1.68 s` (`210` frames), versus `0.24 s` (`30` frames) at
       35 WPM. Using 8 causal residual blocks with kernel size $k = 5$ and
       power-of-2 dilations $d \in \{1, 2, 4, 8, 16, 32, 64, 128\}$ yields a
       **1,021-frame (`8.17 s`) causal receptive field** in only ~220k
       parameters (~220 KB in `INT8`, fitting entirely in on-chip FPGA BRAM
       with zero external DRAM traffic).
   * *Optional Modular Comparison Backbone*: Also provide a compact
     unidirectional `CausalCwConvGru` behind the same model interface to
     benchmark recurrent vs convolutional state retention at 5 WPM.
4. **Hardware-Free Greedy CTC Output Stage**:
   * **56-token CTC vocabulary**: `<blank>` (`0`), explicit word space `" "`
     (`1`), `A–Z` (`26`), `0–9` (`10`), and the `18` punctuation symbols in
     `MORSE_CODE_TABLE`.
   * Training uses `torch.nn.CTCLoss`. At inference time, greedy decoding only
     needs `argmax` over the 56 `INT8`/`INT16` logits (no `softmax` / `exp` on
     FPGA), collapsing repeated indices and dropping `<blank>`.

```mermaid
flowchart LR
    A["8 kHz PCM Stream<br/>(.wav.gz / ADC)"] --> B["128-sample Hann +<br/>256-pt Radix-2 RFFT<br/>(hop = 64, 8 ms)"]
    B --> C["16-Bin CW Slice<br/>(531–1000 Hz) +<br/>Causal Log-EMA AGC"]
    C --> D["8x Causal Dilated<br/>SepConv1D + ReLU<br/>(INT8 W8A8, d=1..128)"]
    D --> E["1x1 Conv Head<br/>(56 Logits)"]
    E --> F["Argmax + CTC<br/>Deduplicate / Drop Blank<br/>-> ASCII Stream"]
```

---

## 4. Phased Implementation Plan

Following project standards (`<= 79` chars/line, `ruff` + `C901 <= 10`,
`mypy --strict`, headless `pytest`, and one atomic git commit per verified
phase):

### Phase 1: `MorseCodeGenerator` & `WavSpectrogram` `.wav.gz` + 35 WPM Support
* **Files**: `morse_generator.py`, `wav_spectrogram.py`,
  `tests/test_morse_generator.py`, `tests/test_wav_spectrogram.py`
* **Changes**:
  1. Raise `MAX_WPM` from `30.0` to `40.0` (or `50.0`) so `35.0` WPM is valid
     via API and CLI.
  2. Add optional `initial_fading_phase: float | None = None` to
     `MorseCodeGenerator` so QSB fades do not always start at `0 dB` crest.
  3. Add native `.wav.gz` write support to `MorseCodeGenerator`:
     * Standard `wave.Wave_write.close()` seeks backward to offset 4/40 to
       patch RIFF chunk sizes, which fails on non-seekable `gzip.GzipFile`
       streams unless frame counts are pre-set or buffered. Implement clean
       non-seeking WAV header construction / streaming gzip writer when
       `output_file` ends with `.wav.gz` (configurable `compresslevel`).
  4. Add public span-tracking synthesis (`synthesize_with_spans`) returning the
     mono audio array alongside exact `(start_sample, end_sample, line_text)`
     offsets per line/transmission.
  5. Update `load_wav_mono` in `wav_spectrogram.py` to transparently open both
     `.wav` and `.wav.gz` files (checking `.gz` suffix / gzip magic header).
* **Verification**: Unit tests for 35 WPM generation, `.wav.gz` round-trip
  synthesis/loading, initial fading phase, and span accuracy.

### Phase 2: Parameter Sampler & Parallel `.wav.gz` Dataset Generator
* **Files**: `cw_dataset_builder.py`, `tests/test_cw_dataset_builder.py`
* **Changes**:
  1. Implement `SampleParams` & `ParameterSampler` encoding the exact target
     distributions for `wpm`, `tone_hz`, `dah_ratio`, `snr_db`, `fading_db`,
     and `fading_period`, seeded deterministically per QSO ID.
  2. Implement parallel dataset synthesis (`ProcessPoolExecutor`) converting
     `samples/0000_qso.txt`–`9999_qso.txt` into compressed
     `dataset/{train,val,test}/NNNN_qso.wav.gz` (`8000 / 1000 / 1000` split at
     `8,000 Hz` default sample rate) plus `manifest.jsonl` containing sampled
     parameters, normalized transcript, and per-line sample offsets.
  3. Support resumable generation (`--skip-existing`), subset slicing
     (`--start-id`, `--end-id`, `--limit`) for fast experimentation, and
     configurable worker counts.
* **Verification**: Unit tests validating empirical distribution quantiles
  (median WPM ~20, min/max `[5, 35]`, tone mode ~700 in `[650, 850]`, >65% SNR
  samples above 15 dB, ratio modes at 2.5/3.0/3.5, fading bounds) and
  multiprocessing `.wav.gz` + manifest output.

### Phase 3: FPGA-Aligned Streaming Front-End & CTC Tokenizer
* **Files**: `cw_tokenizer.py`, `cw_features.py`, `tests/test_cw_features.py`
* **Changes**:
  1. Implement `CwTokenizer` mapping normalized QSO text (newlines collapsed to
     `" "`) bijectively to integer IDs `1..55` with `<blank> = 0`, plus CTC
     greedy sequence decoding and Levenshtein CER/WER metric helpers.
  2. Implement `StreamingCwFrontend` (NumPy + PyTorch-compatible STFT):
     * `8,000 Hz`, `128`-sample Hann window, `64`-sample hop, `256`-pt RFFT,
       `16` passband bins (`531.25–1000.0 Hz`).
     * Causal log-power + power-of-2 EMA baseline normalization
       ($\alpha = 2^{-7}$) so Python training features match fixed-point FPGA
       streaming hardware without future lookahead.
* **Verification**: Unit tests confirming token round-trips, zero lookahead
  causality (prefix features identical whether computed on 2 s or 20 s), and
  tone peak localization across `650–850 Hz`.

### Phase 4: FPGA-Ready Neural Decoder Architecture
* **Files**: `pyproject.toml` (add `torch` / `onnx`), `cw_model.py`,
  `tests/test_cw_model.py`
* **Changes**:
  1. Implement `CausalCwTcn`:
     * Causal `Conv1d` stem + 8 residual dilated depthwise-separable causal
       `Conv1d` blocks ($k = 5$, dilations $1 \dots 128$, `BatchNorm1d`,
       `ReLU`, channels `C = 96` or `128`) + `1x1 Conv1d` projection to `56`
       CTC classes.
     * Support explicit streaming state buffers (ring buffers per dilated block)
       so chunk-by-chunk streaming inference produces bit-identical logits to
       full-sequence forward passes.
  2. Implement optional `CausalCwConvGru` baseline under the same `CwDecoder`
     protocol for comparison.
* **Verification**: Unit tests verifying strict causality (output at frame $t$
  independent of frames $> t$), parameter count budget (<350k params), and
  equivalence between full-sequence and chunked streaming inference.

### Phase 5: Windowed CTC Training, Curriculum, & Stratified Evaluation
* **Files**: `cw_torch_dataset.py`, `train_decoder.py`, `evaluate_decoder.py`,
  `tests/test_train_pipeline.py`
* **Changes**:
  1. Implement `CwWindowDataset` reading `.wav.gz` files from `manifest.jsonl`,
     extracting line/word-aligned `8–16 s` audio windows (with optional random
     on-the-fly waveform synthesis augmentation), and collating variable-length
     feature/target batches for `nn.CTCLoss(zero_infinity=True)`.
  2. Implement `train_decoder.py` with mixed precision / FP32, `AdamW`, cosine
     annealing, gradient clipping, checkpointing, and a **2-stage SNR
     curriculum**:
     * *Stage A (Warm-up)*: `SNR >= 10 dB` to lock in CTC alignment rapidly
       across `5–35 WPM`.
     * *Stage B (Full Distribution)*: Full `-10` to `+25 dB` SNR + `5–10 dB`
       QSB fading.
  3. Implement `evaluate_decoder.py` running full-QSO streaming inference on
     the held-out `test` split and reporting CER & WER broken down by WPM
     bucket (`5–12`, `12–25`, `25–35`), SNR bucket (`-10..0`, `0..10`,
     `10..15`, `15..25` dB), and dah-ratio bucket.
* **Verification**: End-to-end smoke-training test on a small synthetic mini-set
  verifying loss convergence and greedy decoding accuracy.

### Phase 6: INT8 Quantization (QAT), ONNX Export, & FPGA Golden Vectors
* **Files**: `export_fpga.py`, `tests/test_export_fpga.py`
* **Changes**:
  1. Fold `Conv1d + BatchNorm1d` layers into fused `Conv1d` weights/biases.
  2. Support Quantization-Aware Training (QAT) fine-tuning and static symmetric
     **INT8 (`W8A8`)** quantization, comparing FP32 vs INT8 CER/WER on the test
     split (targeting `< 0.5%` absolute CER difference).
  3. Export:
     * Static/streaming **ONNX** graph for `hls4ml` / FINN / Vitis HLS.
     * Packed `INT8` weights, `INT32` biases, and fixed-point scale shifts in
       `.npz` and hex `.mem` / C header formats for custom RTL.
     * **Golden testbench vectors** (input 16-bit 8 kHz PCM, 16-bin STFT frames,
       per-block quantized activations, output logits, and expected ASCII text)
       to verify bit-accuracy during FPGA simulation.
* **Verification**: Unit tests validating BN-folding numerical equivalence,
  ONNX export validity, and golden vector schema/reproducibility.

---

## 5. Confirmed Design Decisions

1. **Audio Sample Rate**: **`8,000 Hz`** for the `.wav.gz` training dataset and
   FPGA narrowband STFT front-end.
2. **Fading Mix**: **85% faded (`5–10 dB`, `10–20 s` period)** / **15% steady
   (`0 dB`)**, with randomized initial fading phase.
3. **Primary Model Backbone**: **Causal Dilated TCN (`Conv1D + ReLU`,
   INT8-ready)** as the primary FPGA-targeted decoder architecture.
