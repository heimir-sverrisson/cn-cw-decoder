# Two-Party QSO Audio, 500–850 Hz Passband, & Prosign Implementation Plan

## 1. Objectives & Corpus Analysis

Update the CW Morse synthesis, dataset generation, neural decoding, and FPGA
export pipeline to regenerate the `10,000` QSO audio files from
`samples/0000_qso.txt`–`9999_qso.txt` with realistic two-station QSO dynamics,
a wider `500–850 Hz` audio pitch range, and atomic single-symbol prosigns:

1. **Two-Party QSO Distinction**:
   * Distinguish Party A (CQ caller) and Party B (answering station) across
     turns within each synthesized QSO `.wav.gz` file.
   * Assign slightly different CW tone pitches up to **`100 Hz` apart**
     ($5.0 \le |f_B - f_A| \le 100.0\text{ Hz}$, both within
     `[500.0, 850.0] Hz`).
   * Assign slightly different sending speeds up to **`5 WPM` apart**
     ($0.5 \le |\text{wpm}_B - \text{wpm}_A| \le 5.0\text{ WPM}$, both within
     `[5.0, 35.0] WPM`), plus independent per-operator dah-to-dot ratios and
     QSB fading phases over a shared, continuous receiver noise floor.
   * Insert a randomized **`0.5`–`1.0 s` turn-switching delay** (continuous
     receiver white noise, key-up) whenever transmission switches between
     parties, replacing the previous fixed `7-dot` newline word gap.
2. **Expanded `500–850 Hz` Audio Frequency Range**:
   * Expand sampled CW tones from `650–850 Hz` to **`500–850 Hz`**.
   * Shift the `8,000 Hz` / `256`-pt RFFT `16`-bin causal STFT slice from
     bins `17..32` (`531.25–1000.0 Hz`, which clips `500–530 Hz` carriers) to
     **bins `14..29` (`437.50–906.25 Hz`)**, providing $\ge 56\text{ Hz}$
     (`~2` RFFT bins) of Hann-mainlobe guard band outside both `500 Hz` and
     `850 Hz` while keeping the `16`-bin tensor width unchanged.
3. **Single-Symbol Prosigns (`BK`, `SK`, `AS`, `KN`)**:
   * Encode and decode the four prosigns as uninterrupted single Morse symbols
     (`1-dot` intra-symbol element spacing, **no** `3-dot` inter-letter gap)
     and single CTC output classes (`VOCAB_SIZE`: `56` $\rightarrow$ `60`):
     * **`<BK>`** (*Back to you*): `"-...-.-"` (`B` + `K` run together, 7 els)
     * **`<SK>`** (*End of contact / signing off*): `"...-.-"` (`S` + `K`, 6 els)
     * **`<AS>`** (*Wait / standby*): `".-..."` (`A` + `S`, 5 els)
     * **`<KN>`** (*Go ahead, specific station*): `"-.--."` (`K` + `N`, 5 els)

---

### Findings from Auditing `samples/0000_qso.txt`–`9999_qso.txt`

An automated scan of all `10,000` transcript files in `samples/` established
four key invariants that guide the implementation:

| Audit Check | Result Across `10,000` QSOs | Design Consequence |
| :--- | :--- | :--- |
| **Turn Alternation** | **100% (`10,000 / 10,000`)** strict line alternation (`5–8` lines/file; `0` mismatches against `DE <CALL>`) | Even lines (`0, 2, 4, 6`) are Party A and odd lines (`1, 3, 5, 7`) are Party B, including final `TU E E` / `E E` / `TU 73` lines. |
| **`SK` Disambiguation** | **`19,074`** end-of-line sign-offs (`... DE <CALL> SK`) vs **`131`** mid-line `, SK` QTH tokens (`SASKATOON, SK`) | Standalone `SK` becomes `<SK>` **except** when preceded by a comma token (`","`), preserving `S` + `K` for Saskatchewan QTHs. |
| **`KN` & `BK` Tokens** | **`14,884`** standalone `KN` tokens (all end-of-turn); **`416`** standalone `BK` tokens (all after `=`) | Unambiguously normalized to `<KN>` and `<BK>` in QSO prosign mode (`0` false positives). |
| **`AS` & Pattern Sharing** | **`0`** occurrences of `AS`, `(`, or `&` in `samples/*.txt` | Keep `@samples/*.txt` unmodified on disk; inject `<AS>` (and extra `<BK>`) via `CwWindowDataset` on-the-fly synthesis during training so all 60 CTC classes receive supervision. |

---

### Updated Target Parameter Distributions & Pipeline Overview

| Parameter | Target Range / Rule | Updated Sampling Distribution |
| :--- | :--- | :--- |
| **Party A Speed (`wpm_a`)** | `5.0–35.0 WPM` (center `~20 WPM`) | 75% truncated $\mathcal{N}(20.0, 3.5^2)$ + 25% $\text{Uniform}(5.0, 35.0)$ |
| **Party B Speed (`wpm_b`)** | Within `5.0 WPM` of Party A, distinct | $\text{Uniform}$ on $[\max(5, w_A - 5), w_A - 0.5] \cup [w_A + 0.5, \min(35, w_A + 5)]$ |
| **Party A Tone (`tone_hz_a`)** | **`500.0–850.0 Hz`** (mode `700 Hz`) | 80% $[500 + 350 \cdot \text{Beta}(3.0, 2.5)]$ + 20% $\text{Uniform}(500.0, 850.0)$ |
| **Party B Tone (`tone_hz_b`)** | Within `100.0 Hz` of Party A, distinct | $\text{Uniform}$ on $[\max(500, f_A - 100), f_A - 5] \cup [f_A + 5, \min(850, f_A + 100)]$ |
| **Turn-Switch Delay** | **`0.5–1.0 s`** per party switch | $\text{Uniform}(0.5, 1.0)\text{ s}$ continuous-noise key-up segment per turn boundary |
| **Per-Party `dah_ratio`** | `2.35–3.65` (independent per station) | Independent draws per party from existing `80/10/10` (`3.0 / 2.5 / 3.5`) mixture |
| **Receiver `snr_db` & QSB** | `-10..25 dB` SNR; `85/15` `5–10 dB` QSB | Shared continuous receiver noise floor `snr_db`; independent QSB initial phase per party |

```mermaid
flowchart LR
    A["samples/NNNN_qso.txt<br/>(Alternating Party A/B +<br/>BK, SK, AS, KN Prosigns)"] --> B["morse_generator.py &<br/>cw_dataset_builder.py<br/>(500–850 Hz, dF<=100 Hz,<br/>dWPM<=5, 0.5–1.0 s Turn Gap)"]
    B --> C["dataset/{train,val,test}/<br/>NNNN_qso.wav.gz (8 kHz) +<br/>manifest.jsonl"]
    C --> D["cw_features.py<br/>(Bins 14..29 = 437.5–906.25 Hz<br/>16-Bin Causal STFT + EMA AGC)"]
    D --> E["cw_model.py (CausalCwTcn)<br/>& cw_tokenizer.py<br/>(60-Class CTC incl. Prosigns)"]
    E --> F["export_fpga.py &<br/>pack_de10_roms.py -> de10/<br/>(INT8 W8A8 + RTL Bins 14..29)"]
```

---

## 2. Phased Implementation Plan

All Python edits adhere strictly to project conventions (`<= 79` chars/line,
full `Python 3.14` type annotations, `ruff` with `C901 <= 10`, `mypy --strict`,
headless `pytest`, and one atomic git commit per verified step).

---

### Step 1: Single-Symbol Prosigns & Two-Party QSO Synthesis in `morse_generator.py`

#### Existing Code to Change
* **`morse_generator.py`**:
  1. **Prosign Symbol Table & Token Scanner**:
     * Add `PROSIGN_CODE_TABLE: Final[dict[str, str]]`:
       ```python
       PROSIGN_CODE_TABLE: Final[dict[str, str]] = {
           "<BK>": "-...-.-",
           "<SK>": "...-.-",
           "<AS>": ".-...",
           "<KN>": "-.--.",
       }
       ```
     * Add `normalize_qso_prosigns(text: str) -> str` converting standalone
       whitespace-delimited QSO tokens `BK` $\rightarrow$ `<BK>`,
       `KN` $\rightarrow$ `<KN>`, `AS` $\rightarrow$ `<AS>`, and
       `SK` $\rightarrow$ `<SK>` **unless** `SK` immediately follows a token
       ending in `","` (preserving `SASKATOON, SK` as letters `S` + `K`).
     * Add `encode_symbol(symbol: str) -> str | None` supporting both single
       characters in `MORSE_CODE_TABLE` and bracketed prosigns in
       `PROSIGN_CODE_TABLE` (case-insensitive), while keeping
       `encode_char(char)` backward-compatible for 1-character lookups.
     * Update `encode_text(text)` and add `iter_cw_tokens(text)` so inline
       `<BK>`, `<SK>`, `<AS>`, `<KN>` tags are scanned and synthesized as single
       uninterrupted Morse symbols (`1-dot` intra-element gaps, `3-dot` gap
       only if adjacent to another symbol within the same word, `7-dot` gap
       across whitespace) across `synthesize_text`, `synthesize_with_spans`,
       `transmit_text`, `transmit_text_with_spans`, `transmit_file`, and
       `transmit_stdin` (buffering `<...>` up to 4 characters across chunk/pipe
       boundaries).
  2. **Span Tracking with Turn Delays & Party Attribution**:
     * Extend `AudioSpan` with `party_index: int = 0` (defaulting to `0` so
       existing 4-argument `AudioSpan(...)` callers remain unbroken).
     * Add `on_turn_switch(pause_samples: int, party_index: int)` to
       `_SpanAccumulator` so `self._total_samples` advances by the exact sample
       length of each `0.5–1.0 s` turn-switching delay, keeping every
       `AudioSpan.start_sample` and `end_sample` sample-accurate.
  3. **Two-Party QSO Turn Parser & Synthesizer**:
     * Add `@dataclass(frozen=True) class PartyConfig` (`wpm: float`,
       `tone_hz: float`, `dah_ratio: float = 3.0`,
       `initial_fading_phase: float = 0.0`) and `parse_qso_turns(text: str) ->
       list[tuple[int, str]]` (attributing each non-empty line to Party `0` or
       `1` via `DE <CALL>` callsign tracking with strict alternation fallback
       for final `TU E E` / `E E` / `TU 73` lines).
     * Add `synthesize_qso_with_spans(...)` and `transmit_qso_with_spans(...)`
       on `MorseCodeGenerator` accepting `turns`, `parties: tuple[PartyConfig,
       PartyConfig]`, and `turn_delays_s: Sequence[float]`:
       * Maintains per-party oscillator/QSB `(tone_phase, fading_phase)` state
         while keeping `snr_db` fixed so receiver white-noise `sigma` and
         carrier headroom stay continuous across the entire file.
       * On every party switch between consecutive turns, synthesizes
         `_synthesize_segment(delay_s, key_down=False)` (`0.5–1.0 s` of
         continuous receiver background noise without carrier), resets
         `_pending_gap = "none"` (preventing an extra `7-dot` gap from stacking
         onto the turn delay), switches `wpm`, `tone_hz`, and `dah_ratio` to
         the next party, and records exact `AudioSpan` offsets.
  4. **CLI Support**:
     * Add `--prosigns` flag to `build_arg_parser()` / `main()` in
       `morse_generator.py` to apply `normalize_qso_prosigns` when transmitting
       plain-text QSO files from the command line.
* **`tests/test_morse_generator.py`**:
  * Add unit tests verifying:
    1. `<BK>`, `<SK>`, `<AS>`, `<KN>` dot/dah durations equal a single symbol
       (shorter by `2 * dot_samples` than the two separate letters `"B"+"K"`,
       `"S"+"K"`, `"A"+"S"`, `"K"+"N"`).
    2. `normalize_qso_prosigns` converts end-of-turn `SK`, `KN`, `BK`, `AS`
       while keeping `"QTH IS SASKATOON, SK"` as two letters `SK`.
    3. Two-party QSO synthesis produces distinct FFT tone peaks for Party A vs
       Party B, exact `0.5–1.0 s` continuous-noise turn gaps, and sample-exact
       `AudioSpan` boundaries on `.wav` and `.wav.gz` outputs.

#### What to Run for Step 1
```bash
uv run --python 3.14 ruff check morse_generator.py tests/test_morse_generator.py
uv run --python 3.14 mypy morse_generator.py tests/test_morse_generator.py
PYTHONPATH=. uv run --python 3.14 pytest tests/test_morse_generator.py
```

---

### Step 2: Two-Party `500–850 Hz` Sampler & `.wav.gz` Dataset Regeneration in `cw_dataset_builder.py`

#### Existing Code to Change
* **`cw_dataset_builder.py`**:
  1. **`SamplerConfig` Updates**:
     * Change `min_tone_hz` from `650.0` to **`500.0`**, keep
       `max_tone_hz: float = 850.0`, and set `tone_beta_a: float = 3.0`,
       `tone_beta_b: float = 2.5` (mode at $500 + 350 \times \frac{2.0}{3.5} =
       700.0\text{ Hz}$ with full `[500.0, 850.0] Hz` support).
     * Add two-party differential and turn-delay hyper-parameters:
       * `min_party_tone_diff_hz: float = 5.0`
       * `max_party_tone_diff_hz: float = 100.0`
       * `min_party_wpm_diff: float = 0.5`
       * `max_party_wpm_diff: float = 5.0`
       * `min_turn_delay_s: float = 0.5`
       * `max_turn_delay_s: float = 1.0`
  2. **`SampleParams` & `ParameterSampler`**:
     * Extend `SampleParams` with Party A and Party B fields (`wpm_a`, `wpm_b`,
       `tone_hz_a`, `tone_hz_b`, `dah_ratio_a`, `dah_ratio_b`,
       `initial_fading_phase_a`, `initial_fading_phase_b`) plus summary aliases
       (`wpm = round(0.5 * (wpm_a + wpm_b), 3)`, `tone_hz = tone_hz_a`,
       `dah_ratio = dah_ratio_a`).
     * Add `_sample_bounded_offset(...)` in `ParameterSampler` drawing Party B's
       tone from $[\max(500, f_A - 100), f_A - 5] \cup [f_A + 5, \min(850,
       f_A + 100)]$ and Party B's speed from $[\max(5, w_A - 5), w_A - 0.5]
       \cup [w_A + 0.5, \min(35, w_A + 5)]$, guaranteeing
       $|f_B - f_A| \le 100\text{ Hz}$ and $|w_B - w_A| \le 5\text{ WPM}$
       without boundary rejection failures.
     * Add `sample_turn_delays(qso_id: int, num_switches: int) ->
       tuple[float, ...]` drawing deterministic delays in `[0.5, 1.0] s`.
  3. **`RawManifestDict`, `ManifestRecord`, & `_execute_synthesis_job`**:
     * Extend `RawManifestDict` and `ManifestRecord` with `wpm_a`, `wpm_b`,
       `tone_hz_a`, `tone_hz_b`, `dah_ratio_a`, `dah_ratio_b`, and
       `turn_delays_s: list[float]` (keeping `from_dict` backward-compatible
       with legacy manifests if optional keys are absent, and storing
       `(start_sample, end_sample, line_index, text, party_index)` or
       4/5-element span tuples cleanly).
     * Update `_execute_synthesis_job` to normalize QSO prosigns via
       `normalize_qso_prosigns(raw_text)`, split turns via `parse_qso_turns`,
       draw `turn_delays_s` for each party switch, and call
       `gen.transmit_qso_with_spans(...)` to write each atomic `8,000 Hz`
       `.wav.gz` file and `ManifestRecord` (whose `transcript` now contains
       `<KN>`, `<SK>`, `<BK>`, `<AS>` tokens).
* **`tests/test_cw_dataset_builder.py`**:
  * Update distribution assertions for `[500.0, 850.0] Hz` tones, verify
    $5.0 \le |f_B - f_A| \le 100.0\text{ Hz}$ and
    $0.5 \le |w_B - w_A| \le 5.0\text{ WPM}$ across all `10,000` QSO IDs,
    verify `0.5 <= delay <= 1.0 s` turn gaps between alternating lines in
    synthesized `.wav.gz` files, and verify `<KN>` / `<SK>` / `<BK>` appear as
    single prosign spans in `manifest.jsonl`.

#### What to Run for Step 2
```bash
# 1. Lint, typecheck, and run dataset builder unit tests
uv run --python 3.14 ruff check cw_dataset_builder.py tests/test_cw_dataset_builder.py
uv run --python 3.14 mypy cw_dataset_builder.py tests/test_cw_dataset_builder.py
PYTHONPATH=. uv run --python 3.14 pytest tests/test_cw_dataset_builder.py

# 2. Smoke-test 20 QSOs into a temporary directory and inspect a 2-party spectrogram
uv run --python 3.14 python cw_dataset_builder.py \
    --samples-dir samples --output-dir /tmp/cw_ds_smoke --workers 4 --limit 20
uv run --python 3.14 python wav_spectrogram.py \
    /tmp/cw_ds_smoke/train/0000_qso.wav.gz \
    --min-freq 400 --max-freq 1000 --no-show --save /tmp/qso_0000_2party.png

# 3. Regenerate all 10,000 two-party 8 kHz .wav.gz audio files & manifest.jsonl
#    (Omit --skip-existing so all previous single-party files are replaced)
uv run --python 3.14 python cw_dataset_builder.py \
    --samples-dir samples --output-dir dataset --workers 20
```

---

### Step 3: 60-Class Prosign Tokenizer & `500–850 Hz` STFT Passband (`cw_tokenizer.py`, `cw_features.py`)

#### Existing Code to Change
* **`cw_tokenizer.py`**:
  1. Import `PROSIGN_CODE_TABLE` from `morse_generator` and append
     `PROSIGN_SYMBOLS: Final[tuple[str, ...]] = tuple(PROSIGN_CODE_TABLE.keys())`
     (`"<BK>"`, `"<SK>"`, `"<AS>"`, `"<KN>"`) to `VOCAB_TOKENS`:
     * `0`: `"<blank>"`
     * `1`: `" "`
     * `2..55`: existing `54` characters of `MORSE_CODE_TABLE`
     * `56`: `"<BK>"`, `57`: `"<SK>"`, `58`: `"<AS>"`, `59`: `"<KN>"`
       (`VOCAB_SIZE = 60`).
  2. Add `tokenize_symbols(text: str) -> list[str]` and `symbol_to_id` /
     `id_to_symbol` (keeping `char_to_id` and `id_to_char` working for both
     single characters and `<BK>`/`<SK>`/`<AS>`/`<KN>` symbols).
  3. Update `CwTokenizer.normalize_text(text)` to preserve valid `<BK>`,
     `<SK>`, `<AS>`, `<KN>` prosign tokens alongside `MORSE_CODE_TABLE`
     characters while stripping unsupported characters.
  4. Update `CwTokenizer.encode(text)` to map each symbol from
     `tokenize_symbols(normalize_text(text))` to its single integer ID in
     `1..59`, preserving strict bijectivity (`decode_ids(encode(s)) ==
     normalize_text(s)`).
  5. Update `compute_cer` and `accumulate_error_stats` to run `edit_distance`
     over `tokenize_symbols(norm_text)` so each single-symbol prosign (`<KN>`,
     `<SK>`, `<BK>`, `<AS>`) counts as **1 symbol** rather than 4 ASCII chars.
* **`cw_features.py`**:
  1. Update `FRONTEND_START_BIN` from `17` (`531.25 Hz`) to **`14`**
     (`437.50 Hz`) while keeping `FRONTEND_NUM_BINS: Final[int] = 16`:
     * At `8,000 Hz` / `256`-pt RFFT (`31.25 Hz/bin`), bins `14..29` span
       **`437.50 Hz` to `906.25 Hz`**, covering the full `500.0–850.0 Hz`
       carrier range with `62.5 Hz` lower and `56.25 Hz` upper Hann-sidelobe
       guard bands and leaving `num_bins = 16` unchanged.
     * Even when both stations' tones appear within the same causal EMA window,
       a single CW carrier occupies `~3` Hann bins, leaving `13` of `16` bins at
       the noise floor so the bottom-half (`8`-bin) noise-floor estimator in
       `_normalize_causal_ema` remains completely unbiased.
* **`tests/test_cw_features.py`**:
  * Update `VOCAB_SIZE` assertions from `56` to `60`, test bijective encoding,
    CTC collapse, and symbol-level CER/WER on transcripts containing `<BK>`,
    `<SK>`, `<AS>`, `<KN>`, and update passband localization tests to verify
    tones across **`500.0–850.0 Hz`** (`500, 575, 700, 850 Hz`) within the
    `437.50–906.25 Hz` 16-bin passband.

#### What to Run for Step 3
```bash
uv run --python 3.14 ruff check cw_tokenizer.py cw_features.py tests/test_cw_features.py
uv run --python 3.14 mypy cw_tokenizer.py cw_features.py tests/test_cw_features.py
PYTHONPATH=. uv run --python 3.14 pytest tests/test_cw_features.py
```

---

### Step 4: Two-Party & `<AS>` Windowed Training and Streaming Evaluation

#### Existing Code to Change
* **`cw_model.py`**:
  * `TcnConfig.vocab_size` and `ConvGruConfig.vocab_size` already default to
    `VOCAB_SIZE` (`60`); update docstrings from `56` to `60` (`CausalCwTcn`
    `C=128` grows from `294,200` to `294,716` trainable parameters).
* **`cw_torch_dataset.py`**:
  * Update `CwWindowDataset._synthesize_on_the_fly` to synthesize two-party
    audio turns (using `ParameterSampler`'s `500–850 Hz` two-party tone, speed,
    and `0.5–1.0 s` turn-switch delay parameters) when consecutive spans cross
    a `line_index` boundary.
  * When on-the-fly synthesis triggers, occasionally append or insert realistic
    prosign exchanges containing **`<AS>`** and **`<BK>`** (e.g., `"PSE <AS>"`,
    `"QRX <AS>"`, `"= <BK>"`) into both the synthesized audio and target
    transcript so class `58` (`<AS>`, absent from raw `samples/*.txt`) and
    class `56` (`<BK>`) receive regular CTC training examples.
* **`train_decoder.py`**:
  * Set default `on_the_fly_prob` to `0.15` (configurable via
    `--on-the-fly-prob`) so 85% of training windows slice directly from the
    regenerated two-party `.wav.gz` dataset on disk while 15% provide fresh
    two-party realizations with `<AS>` / `<BK>` coverage.
* **`evaluate_decoder.py`**:
  * Update `decode_audio_streaming` / `build_stratified_report` to work seamlessly
    with two-party `ManifestRecord` metadata (mean `wpm` bucket, `snr_db`,
    `dah_ratio`, `fading_db`) and add a `by_tone_diff` stratification bucket
    (`<35 Hz`, `35–70 Hz`, `70–100 Hz`) to measure two-party separation
    performance directly.
* **`tests/test_cw_model.py` & `tests/test_train_pipeline.py`**:
  * Update expected logit dimension assertions from `56` to `60` and add a
    smoke test covering two-party multi-line windows with `<KN>`, `<SK>`,
    `<BK>`, and `<AS>`.

#### What to Run for Step 4
```bash
# 1. Lint, typecheck, and run model + training pipeline unit tests
uv run --python 3.14 ruff check cw_model.py cw_torch_dataset.py \
    train_decoder.py evaluate_decoder.py \
    tests/test_cw_model.py tests/test_train_pipeline.py
uv run --python 3.14 mypy cw_model.py cw_torch_dataset.py \
    train_decoder.py evaluate_decoder.py \
    tests/test_cw_model.py tests/test_train_pipeline.py
PYTHONPATH=. uv run --python 3.14 pytest \
    tests/test_cw_model.py tests/test_train_pipeline.py

# 2. Train the 60-class C=128 CausalCwTcn decoder on the new 2-party dataset
uv run --python 3.14 python train_decoder.py \
    --manifest dataset/manifest.jsonl \
    --output-dir checkpoints \
    --on-the-fly-prob 0.15

# 3. Evaluate full-QSO causal streaming CER & WER across the 1,000-QSO test split
uv run --python 3.14 python evaluate_decoder.py \
    --checkpoint checkpoints/best_model.pt \
    --manifest dataset/manifest.jsonl \
    --output-json checkpoints/eval_test.json
```

---

### Step 5: INT8 FPGA Export, DE10-Lite ROM Packing, & RTL Passband/Prosign Sync

Because the repository includes an end-to-end bit-exact FPGA export and
SystemVerilog verification flow (`export_fpga.py` $\rightarrow$
`pack_de10_roms.py` $\rightarrow$ `de10/`), updating the STFT start bin
(`17` $\rightarrow$ `14`) and vocabulary size (`56` $\rightarrow$ `60`) requires
a small, deterministic sync in the hardware export and RTL modules so all tests
and simulations remain 100% bit-exact.

#### Existing Code to Change
* **`export_fpga.py` & `pack_de10_roms.py`**:
  * Both modules infer `vocab_size` dynamically from `model.config.vocab_size` /
    `head_weight_i8.shape[0]` (`60 <= 128`). For `C = 128`, `60` classes produce
    `35,776` 64-bit SDRAM weight words (`+64` over `35,712`), `4,284` bias/mult
    entries (`< 8,192` M9K depth), and `80,380` 32-bit UFM flash words
    (`313.98 KiB`, well within the `448.0 KiB` MAX 10 UFM budget).
  * Update `56`-logit docstrings/comments and update `tests/test_export_fpga.py`
    and `tests/test_pack_de10_roms.py` for `vocab_size == 60`.
* **`de10_host.py` & `tests/test_de10_host.py`**:
  * Update `_infer_reference_text` in `de10_host.py` to normalize reference
    `samples/NNNN_qso.txt` transcripts with `normalize_qso_prosigns` so live
    board CER comparisons score `<BK>`, `<SK>`, `<AS>`, `<KN>` accurately.
* **`de10/rtl/` & `de10/tb/`**:
  1. `de10/rtl/rfft256_hann.sv`: Change `k_val` offset from `6'd17` to
     **`6'd14`** (`bins 14..29 = 437.50–906.25 Hz`) to match
     `FRONTEND_START_BIN = 14`; update `de10/tools/gen_adc_fir.py` alias check
     band (`7,094–7,563 Hz`, still `<= -75 dB`) and `de10/rtl/vga_cw_console.sv`
     Row 7 frequency ruler (`438 .. <700HZ> .. 906 HZ`, reticle at bins `8/9`).
  2. `de10/rtl/ctc_greedy_decoder.sv` & `de10/rtl/cmd_parser.sv`: `logit_ch
     [5:0]` already supports IDs `0..62` (`6'h3F` = `63` is the reset
     sentinel); add a 4-cycle character burst state for token IDs `56..59`
     emitting `"<BK>"`, `"<SK>"`, `"<AS>"`, `"<KN>"` on `char_out`, and widen
     `cmd_parser.sv`'s 1-byte `pending_dec_char` into an 8-byte FIFO so all 4
     characters stream over JTAG-UART (`"D <HH> <C>\n"`), VGA, and `HEX5..0`.
  3. `de10/top.sv`, `de10/rtl/ufm_weight_loader.sv`, `de10/tb/tb_phase_f3.sv`,
     `de10/tb/tb_phase_f4.sv`: Update `MAX_WEIGHT_WORDS` (`35712` $\rightarrow$
     `35776`) and `SIM_UFM_WORDS` (`80244` $\rightarrow$ `80380`), and update
     golden-vector expected prefix checks if `records[0]`'s new random seed/tone
     changes the first 512 frames.

#### What to Run for Step 5
```bash
# 1. Run full Python quality suite (<=79 chars, ruff, mypy --strict, full pytest)
~/.gemini/config/skills/python-standards/scripts/check_python.sh
uv run --python 3.14 mypy .
PYTHONPATH=. uv run --python 3.14 pytest

# 2. Export BN-folded ONNX, 2-epoch QAT INT8 weights, and golden FPGA vectors
uv run --python 3.14 python export_fpga.py \
    --checkpoint checkpoints/best_model.pt \
    --manifest dataset/manifest.jsonl \
    --output-dir fpga_export \
    --qat-epochs 2

# 3. Pack DE10-Lite SDRAM/M9K/UFM hex & mif images and bit-verify against golden
uv run --python 3.14 python pack_de10_roms.py \
    --export-dir fpga_export \
    --rom-dir de10/rom

# 4. Run Verilator lint and bit-exact RTL simulations (STFT+AGC+TCN+ADC+VGA)
uv run --python 3.14 python de10/tools/gen_adc_fir.py --check
make -C de10 lint
make -C de10 sim

# 5. (Optional hardware deployment) Regenerate UFM IP & compile MAX 10 bitstream
make -C de10 ip
make -C de10 build
```
