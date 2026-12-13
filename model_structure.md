# CW Morse Neural Decoder — Model Structure & Hardware Sizing

This document details the architecture, tensor shapes, parameter counts, memory
footprint, and arithmetic complexity of the CW Morse audio-to-text decoder
implemented across `cw_features.py`, `cw_model.py`, `cw_tokenizer.py`, and
`export_fpga.py`.

---

## 1. End-to-End Streaming Pipeline

The decoder is strictly **causal** (zero future lookahead) from raw `8,000 Hz`
audio samples through ASCII character emission, allowing identical behavior in
batch training, chunked software streaming, and real-time FPGA hardware.

```mermaid
flowchart LR
    A["8 kHz Mono PCM<br/>(16-bit int16)"] --> B["128-Sample Hann +<br/>256-pt Radix-2 RFFT<br/>(hop = 64, 125 fps)"]
    B --> C["16-Bin CW Slice<br/>(531.25–1000.0 Hz) +<br/>Causal Log-EMA AGC"]
    C --> D["Causal Stem Conv1d<br/>(16 -> 128, k=3, d=1)"]
    D --> E["8x Residual Dilated<br/>Causal SepConv1d Blocks<br/>(C=128, k=5, d=1..128)"]
    E --> F["1x1 Conv1d Head<br/>(128 -> 56 Logits)"]
    F --> G["Argmax + 1-Reg<br/>CTC Collapse<br/>-> ASCII Text"]
```

---

## 2. Stage 1 — Causal DSP Front-End (`StreamingCwFrontend`)

Defined in `cw_features.py`, the front-end converts `8,000 Hz` mono audio into
bounded `[0.0, 1.0]` narrowband time-frequency frames (`[0, 127]` `int8` on
FPGA):

| Parameter | Value | Physical Meaning |
| :--- | :--- | :--- |
| `sample_rate` | `8,000 Hz` | `4,000 Hz` Nyquist (~4 kHz receiver audio passband) |
| `win_samples` | `128` (`16.0 ms`) | Hann analysis window (~0.47 dot at 35 WPM) |
| `hop_samples` | `64` (`8.0 ms`) | `125.0 frames/s` (~4.3 frames per dot at 35 WPM) |
| `n_fft` | `256` | `31.25 Hz` bin spacing (2x zero-padded radix-2 RFFT) |
| `start_bin .. end_bin` | `17 .. 32` (`16` bins) | `531.25 Hz` to `1000.0 Hz` passband (covers `650–850 Hz` tones with guard bands) |
| `ema_shift` | `7` ($\alpha = 2^{-7}$) | Causal noise-floor leaky integrator ($\tau \approx 1.02\text{ s}$) |

### Causal Noise-Floor Tracking & AGC
For each frame $t$ and passband bin $f \in \{0 \dots 15\}$:
1. Compute clamped log-power $P_{\text{dB}}[t, f] = \max(10\log_{10}(P[t, f]), -60.0)$.
2. Estimate instantaneous background floor $F[t]$ as the **mean of the lowest 8
   of the 16 bins** (which remain outside the Hann mainlobe even during
   continuous 5 WPM key-down dahs, preventing carrier droop).
3. Update the single scalar causal EMA register:
   $$b[t] = b[t-1] + 2^{-7}\,(F[t] - b[t-1]), \qquad b[0] = F[0]$$
4. Apply an instantaneous Hann-sidelobe guard:
   $$R[t] = \max\!\big(b[t],\; \max_f P_{\text{dB}}[t, f] - 40.0\big)$$
5. Map excess SNR above $R[t]$ into `[0.0, 1.0]`:
   $$X[t, f] = \text{clip}\!\left(\frac{P_{\text{dB}}[t, f] - R[t] + 4.0}{44.0},\; 0.0,\; 1.0\right)$$

* **Front-End Streaming State**: `< 128` overlap PCM samples + `1` scalar EMA
  register (`0` learnable parameters).

---

## 3. Stage 2 — Primary Neural Network: `CausalCwTcn`

Defined in `cw_model.py`, `CausalCwTcn` is a **Causal Dilated
Depthwise-Separable Temporal Convolutional Network** mapping input features of
shape `(B, T, 16)` to CTC class logits of shape `(B, T, 56)`.

### Building Blocks
* **`CausalConv1d(C_in, C_out, k, d)`**: Prepends `pad_len = (k - 1) * d` frames
  on the **left only** (from zero-padding in batch mode or a fixed-length FIFO
  ring buffer in streaming mode) before applying a standard `Conv1d(padding=0)`.
  Output at frame $t$ has zero dependence on frames $> t$.
* **`CausalTcnBlock(C=128, k=5, dilation=d)`**: Contains two sequential
  depthwise-separable causal convolution units around an identity residual skip
  connection:

```mermaid
flowchart TD
    X["Block Input x<br/>(B, 128, T)"] --> DW1["Unit 1 Depthwise CausalConv1d<br/>(128->128, k=5, groups=128, pad=4d)"]
    DW1 --> BN1["BatchNorm1d(128) + ReLU"]
    BN1 --> PW1["Unit 1 Pointwise Conv1d<br/>(128->128, k=1)"]
    PW1 --> BN2["BatchNorm1d(128) + ReLU + Dropout(0.1)"]
    BN2 --> DW2["Unit 2 Depthwise CausalConv1d<br/>(128->128, k=5, groups=128, pad=4d)"]
    DW2 --> BN3["BatchNorm1d(128) + ReLU"]
    BN3 --> PW2["Unit 2 Pointwise Conv1d<br/>(128->128, k=1)"]
    PW2 --> BN4["BatchNorm1d(128) + Dropout(0.1)"]
    BN4 --> ADD["Residual Add (y + x)"]
    X --> ADD
    ADD --> OUT["ReLU -> Block Output<br/>(B, 128, T)"]
```

### Layer-by-Layer Architecture & Parameter Breakdown

#### A. Per-Block Internal Breakdown (`CausalTcnBlock`, `C = 128`, `k = 5`)

| Sub-Layer | Operation & Kernel Shape | Trainable Params | Folded FPGA Params | MACs / Frame |
| :--- | :--- | ---: | ---: | ---: |
| `unit1.depthwise` | Causal DW `Conv1d` `(128, 1, 5)`, no bias | `640` | `640` w + `128` b | `640` |
| `unit1.dw_bn` | `BatchNorm1d(128)` ($\gamma, \beta$) + `ReLU` | `256` | *(folded)* | `0` |
| `unit1.pointwise` | PW `Conv1d` `(128, 128, 1)`, no bias | `16,384` | `16,384` w + `128` b | `16,384` |
| `unit1.pw_bn` | `BatchNorm1d(128)` ($\gamma, \beta$) + `ReLU` | `256` | *(folded)* | `0` |
| `unit2.depthwise` | Causal DW `Conv1d` `(128, 1, 5)`, no bias | `640` | `640` w + `128` b | `640` |
| `unit2.dw_bn` | `BatchNorm1d(128)` ($\gamma, \beta$) + `ReLU` | `256` | *(folded)* | `0` |
| `unit2.pointwise` | PW `Conv1d` `(128, 128, 1)`, no bias | `16,384` | `16,384` w + `128` b | `16,384` |
| `unit2.pw_bn` | `BatchNorm1d(128)` ($\gamma, \beta$) + Skip + `ReLU` | `256` | *(folded)* | `0` |
| **Single Block Total** | **2x Depthwise-Separable Causal Units** | **`35,072`** | **`34,560`** | **`34,048`** |

#### B. Full `CausalCwTcn` Network Stack

| Stage | Dilation $d$ | Causal Delay Buffer (`pad_len`) | Cumulative Receptive Field | Output Shape | Trainable Params | Folded Params | MACs / Frame |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| **Input** | — | — | `1` frame (`8 ms`) | `(B, T, 16)` | `0` | `0` | `0` |
| **Stem** (`k=3` + BN + ReLU) | `1` | `2` frames | `3` frames (`24 ms`) | `(B, 128, T)` | `6,400` | `6,272` | `6,144` |
| **Block 0** (`k=5` x2) | `1` | `4 + 4 = 8` | `11` frames (`88 ms`) | `(B, 128, T)` | `35,072` | `34,560` | `34,048` |
| **Block 1** (`k=5` x2) | `2` | `8 + 8 = 16` | `27` frames (`0.22 s`) | `(B, 128, T)` | `35,072` | `34,560` | `34,048` |
| **Block 2** (`k=5` x2) | `4` | `16 + 16 = 32` | `59` frames (`0.47 s`) | `(B, 128, T)` | `35,072` | `34,560` | `34,048` |
| **Block 3** (`k=5` x2) | `8` | `32 + 32 = 64` | `123` frames (`0.98 s`) | `(B, 128, T)` | `35,072` | `34,560` | `34,048` |
| **Block 4** (`k=5` x2) | `16` | `64 + 64 = 128` | `251` frames (`2.01 s`) | `(B, 128, T)` | `35,072` | `34,560` | `34,048` |
| **Block 5** (`k=5` x2) | `32` | `128 + 128 = 256` | `507` frames (`4.06 s`) | `(B, 128, T)` | `35,072` | `34,560` | `34,048` |
| **Block 6** (`k=5` x2) | `64` | `256 + 256 = 512` | `1,019` frames (`8.15 s`) | `(B, 128, T)` | `35,072` | `34,560` | `34,048` |
| **Block 7** (`k=5` x2) | `128` | `512 + 512 = 1,024` | **`2,043` frames (`16.34 s`)** | `(B, 128, T)` | `35,072` | `34,560` | `34,048` |
| **Head** (`1x1` Conv1d) | `1` | `0` | `2,043` frames (`16.34 s`) | `(B, T, 56)` | `7,224` | `7,224` | `7,168` |
| **Total** | — | **`2,042` frames** | **`2,043` frames (`16.34 s`)** | **`(B, T, 56)`** | **`294,200`** | **`289,976`** | **`285,696`** |

*(Note: During training, the 33 `BatchNorm1d(128)` layers also track `8,448`
non-trainable running mean/variance statistics, which fold algebraically into
the `Conv1d` weights and biases at export time.)*

### Why a `16.34 s` Receptive Field Matters
At **35 WPM**, a dot is `34.3 ms` (`4.3` frames), whereas at **5 WPM**, a
single 7-dot word gap is `1.68 s` (`210` frames) and a 5-dah digit `"0"` lasts
`4.56 s` (`570` frames). The exponential dilation schedule ($1 \dots 128$)
spans `16.34 s` of causal history in only `294k` parameters, allowing the
network to infer the sender's local WPM and dah-to-dot ratio (`2.5–3.5`)
simultaneously across a 7x speed range.

---

## 4. Output Vocabulary (`56` Classes) & CTC Decoding

Defined in `cw_tokenizer.py`, the `56` output logits correspond to:
* **Index `0`**: `<blank>` (CTC blank token; `head.bias[0]` is initialized to
  `+3.0` to match the ~90% frame-level blank prior and accelerate alignment).
* **Index `1`**: `" "` (explicit word/line separator token).
* **Indices `2 .. 27`** (`26` classes): Uppercase ASCII letters `A`–`Z`.
* **Indices `28 .. 37`** (`10` classes): Digits `0`–`9`.
* **Indices `38 .. 55`** (`18` classes): Amateur radio & ITU-R M.1677-1
  punctuation symbols (`. , ? ' ! / ( ) & : ; = + - _ " $ @`, including `=` for
  prosign **BT** and `+` for prosign **AR**).

**Hardware-Free Greedy Decoding (`StreamingCtcDecoder`)**:
Because $\arg\max_k \text{softmax}(z)_k = \arg\max_k z_k$, runtime inference
requires **no `exp()` or `softmax()`**. Each frame selects the maximum of the
56 `INT16` head logits, compares against a single 6-bit previous-token register
to collapse consecutive duplicates, and drops `0` (`<blank>`).

---

## 5. `INT8` (`W8A8`) FPGA Quantization & Resource Footprint

`export_fpga.py` folds all 33 `BatchNorm1d` layers into their preceding
convolutions and converts the network into a bit-exact integer-only pipeline
(`Int8CausalCwTcn`):

* **Arithmetic Format (`DSP48` `27x18` Compatible)**:
  * **Activations**: `int8` in `[0, 127]` after ReLU (input scale $1/127$).
  * **Weights**: Per-channel symmetric `int8` in `[-127, 127]`.
  * **Accumulators & Biases**: `int32` MAC accumulation + `int32` fused bias.
  * **Dyadic Requantization**: Signed `int16` positive multiplier
    $M_c \in [1, 32767]$ and per-layer bit-shift $S \in [8, 28]$:
    $$y_q[c] = \text{clip}\!\Big(\big((\text{acc}[c] \cdot M_c) + 2^{S-1}\big) \gg S,\; y_{\min},\; y_{\max}\Big)$$
  * **Head Output**: `int16` logits fed directly to the 56-way `argmax` tree.
  * **Nonlinearities**: `ReLU` (`max(0, x)`) only — **zero** transcendental
    `tanh`, `sigmoid`, or `exp` LUTs anywhere in the neural core.

### On-Chip FPGA Memory & Compute Summary (`batch_size = 1`)

| Resource Category | Element Count | Precision | Exact Size |
| :--- | ---: | :--- | ---: |
| Folded Convolution Weights | `285,696` | `int8` (1 B) | `279.00 KB` (`285,696 B`) |
| Folded Convolution Biases | `4,280` | `int32` (4 B) | `16.72 KB` (`17,120 B`) |
| Requantization Multipliers ($M_c$ + 8 skip) | `4,288` | `int16` (2 B) | `8.38 KB` (`8,576 B`) |
| **Total Parameter Storage (ROM / BRAM)** | — | — | **`304.10 KB` (`311,392 B`)** |
| Stem Causal FIFO (`16 ch x 2 frames`) | `32` | `int8` (1 B) | `0.03 KB` (`32 B`) |
| 16x Block Depthwise FIFOs (`128 ch x 2,040 frames`) | `261,120` | `int8` (1 B) | `255.00 KB` (`261,120 B`) |
| **Total Streaming Delay-Line State (BRAM)** | **`261,152`** | **`int8`** | **`255.03 KB` (`261,152 B`)** |
| **Combined Total Neural Memory (Params + State)** | — | — | **`559.13 KB` (`572,544 B`)** |

* **Real-Time Throughput Requirement**:
  * `285,696 MACs/frame` $\times$ `125 frames/s` = **`35.71 MMAC/s`**.
  * A **single** time-shared `100 MHz` MAC unit (`100 MMAC/s`) completes each
    `8.0 ms` frame in **`2.86 ms`** (`2.8x` real-time); a 16-lane MAC array at
    `100 MHz` completes each frame in **`179 µs`** (`44.8x` real-time), while
    fitting all weights and streaming buffers entirely in `< 560 KB` of on-chip
    FPGA BRAM with zero external DRAM access.

---

## 6. Optional Comparison Baseline (`CausalCwConvGru`)

For architectural benchmarking, `cw_model.py` also provides `CausalCwConvGru`
(`--backbone conv_gru`), totaling **`225,720` trainable parameters**:
1. **Causal Conv Stem**: `CausalConv1d(16 -> 96, k=3, d=1)` + BN + ReLU
   (`4,800` params) followed by `CausalConv1d(96 -> 96, k=3, d=2)` + BN + ReLU
   (`27,840` params).
2. **Unidirectional 2-Layer GRU**: `GRU(input=96, hidden=128, layers=2)`
   (`86,784 + 99,072 = 185,856` params).
3. **Linear Head**: `Linear(128 -> 56)` (`7,224` params).

While `CausalCwConvGru` has slightly fewer parameters (`225.7k` vs `294.2k`)
and tiny recurrent hidden state (`2 x 128` elements), it requires sequential
frame-by-frame feedback matrices and `sigmoid`/`tanh` gate approximations on
hardware, making `CausalCwTcn` the primary target for `INT8` FPGA deployment.

---

## 7. Reference Training Snapshot (`CausalCwTcn`)

Trained with the 2-stage SNR curriculum (`train_decoder.py`, 3 high-SNR warmup
epochs at `SNR >= 10 dB` + 12 full-distribution epochs across `5–35 WPM`,
`650–850 Hz`, `2.5–3.5` dah ratio, `-10..25 dB` SNR, and `85/15` `5–10 dB` QSB
fading), `CausalCwTcn` converged to **`3.65%` validation CER** (`7.64%` WER) by
Epoch 13 (`checkpoints/history.json`).
