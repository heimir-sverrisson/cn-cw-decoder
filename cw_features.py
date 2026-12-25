"""FPGA-aligned causal 16-bin 8 kHz STFT and log-EMA AGC CW front-end."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

from wav_spectrogram import load_wav_mono

FRONTEND_SAMPLE_RATE: Final[int] = 8000
FRONTEND_WIN_SAMPLES: Final[int] = 128
FRONTEND_HOP_SAMPLES: Final[int] = 64
FRONTEND_N_FFT: Final[int] = 256
FRONTEND_START_BIN: Final[int] = 14
FRONTEND_NUM_BINS: Final[int] = 16
DEFAULT_EMA_SHIFT: Final[int] = 7

MIN_POWER_DB: Final[float] = -60.0
SIDELOBE_GUARD_DB: Final[float] = 40.0
NOISE_OFFSET_DB: Final[float] = 4.0
SCALE_SPAN_DB: Final[float] = 44.0


@dataclass(frozen=True)
class CwFrontendConfig:
    """Configuration for the power-of-2 causal CW STFT feature extractor."""

    sample_rate: int = FRONTEND_SAMPLE_RATE
    win_samples: int = FRONTEND_WIN_SAMPLES
    hop_samples: int = FRONTEND_HOP_SAMPLES
    n_fft: int = FRONTEND_N_FFT
    start_bin: int = FRONTEND_START_BIN
    num_bins: int = FRONTEND_NUM_BINS
    ema_shift: int = DEFAULT_EMA_SHIFT
    min_power_db: float = MIN_POWER_DB
    sidelobe_guard_db: float = SIDELOBE_GUARD_DB
    noise_offset_db: float = NOISE_OFFSET_DB
    scale_span_db: float = SCALE_SPAN_DB

    def __post_init__(self) -> None:
        """Validate power-of-2 FFT parameters and passband bin indices."""
        if self.sample_rate < 8000:
            raise ValueError(
                f"sample_rate must be >= 8000, got {self.sample_rate}"
            )
        if self.win_samples < 2 or self.hop_samples < 1:
            raise ValueError("win_samples >= 2 and hop_samples >= 1 required")
        if self.n_fft < self.win_samples:
            raise ValueError(
                f"n_fft ({self.n_fft}) must be >= win_samples "
                f"({self.win_samples})"
            )
        max_rfft_bins = self.n_fft // 2 + 1
        if self.start_bin < 0 or self.num_bins < 2:
            raise ValueError("start_bin >= 0 and num_bins >= 2 required")
        if self.start_bin + self.num_bins > max_rfft_bins:
            raise ValueError(
                f"Passband bins [{self.start_bin}, "
                f"{self.start_bin + self.num_bins}) exceed RFFT size "
                f"{max_rfft_bins}"
            )
        if not (1 <= self.ema_shift <= 15):
            raise ValueError(
                f"ema_shift must be in 1..15, got {self.ema_shift}"
            )
        if self.scale_span_db <= 0.0:
            raise ValueError("scale_span_db must be positive")

    @property
    def frame_rate_hz(self) -> float:
        """Output STFT feature frames per second (125.0 Hz at default)."""
        return float(self.sample_rate) / float(self.hop_samples)

    @property
    def frequencies_hz(self) -> NDArray[np.float32]:
        """Center frequencies in Hz of the selected CW passband bins."""
        all_freqs = np.fft.rfftfreq(self.n_fft, d=1.0 / self.sample_rate)
        end_bin = self.start_bin + self.num_bins
        return all_freqs[self.start_bin : end_bin].astype(np.float32)


class StreamingCwFrontend:
    """Strictly causal 16-bin CW STFT + power-of-2 log-EMA feature frontend.

    Maintains only a <128-sample input overlap buffer and a single scalar EMA
    noise-floor register so chunk-by-chunk streaming produces identical
    (T, 16) float32 features in [0.0, 1.0] to batch extraction without any
    future lookahead.
    """

    def __init__(self, config: CwFrontendConfig | None = None) -> None:
        self._cfg: CwFrontendConfig = (
            config if config is not None else CwFrontendConfig()
        )
        self._window: NDArray[np.float64] = np.hanning(
            self._cfg.win_samples
        ).astype(np.float64)
        self._win_norm: float = 2.0 / max(float(np.sum(self._window)), 1e-12)
        self._alpha: float = float(2.0 ** (-self._cfg.ema_shift))

        self._sample_buffer: NDArray[np.float32] = np.zeros(
            0, dtype=np.float32
        )
        self._ema_floor_db: float | None = None

    @property
    def config(self) -> CwFrontendConfig:
        """Active front-end DSP configuration."""
        return self._cfg

    @property
    def frequencies_hz(self) -> NDArray[np.float32]:
        """Passband bin frequencies in Hz (shape: (num_bins,))."""
        return self._cfg.frequencies_hz

    def reset(self) -> None:
        """Clear streaming overlap buffer and causal EMA floor state."""
        self._sample_buffer = np.zeros(0, dtype=np.float32)
        self._ema_floor_db = None

    def process_chunk(
        self,
        samples: NDArray[np.float32],
        finalize: bool = False,
    ) -> NDArray[np.float32]:
        """Process a mono PCM chunk causally and emit ready (T, F) frames."""
        chunk = np.asarray(samples, dtype=np.float32).reshape(-1)
        if chunk.size > 0:
            if self._sample_buffer.size == 0:
                self._sample_buffer = chunk.copy()
            else:
                self._sample_buffer = np.concatenate(
                    (self._sample_buffer, chunk)
                )

        if finalize:
            self._pad_final_tail()

        win_n = self._cfg.win_samples
        hop_n = self._cfg.hop_samples
        avail = self._sample_buffer.size
        if avail < win_n:
            if finalize:
                self._sample_buffer = np.zeros(0, dtype=np.float32)
            return np.zeros((0, self._cfg.num_bins), dtype=np.float32)

        num_frames = 1 + (avail - win_n) // hop_n
        frames = sliding_window_view(self._sample_buffer, win_n)[
            : num_frames * hop_n : hop_n
        ]
        power_db = self._compute_passband_db(frames)
        features = self._normalize_causal_ema(power_db)

        consumed = num_frames * hop_n
        if finalize:
            self._sample_buffer = np.zeros(0, dtype=np.float32)
        else:
            self._sample_buffer = self._sample_buffer[consumed:].copy()
        return features

    def extract_features(
        self,
        samples: NDArray[np.float32],
        pad_end: bool = True,
    ) -> NDArray[np.float32]:
        """Reset state and extract causal (T, F) features for an utterance."""
        self.reset()
        out = self.process_chunk(samples, finalize=pad_end)
        self.reset()
        return out

    def _pad_final_tail(self) -> None:
        """Zero-pad trailing leftover samples at end of stream if needed."""
        total = self._sample_buffer.size
        if total == 0:
            return
        win_n = self._cfg.win_samples
        hop_n = self._cfg.hop_samples
        if total < win_n:
            pad_len = win_n - total
        else:
            rem = (total - win_n) % hop_n
            pad_len = 0 if rem == 0 else (hop_n - rem)
        if pad_len > 0:
            self._sample_buffer = np.pad(
                self._sample_buffer,
                (0, pad_len),
                mode="constant",
            )

    def _compute_passband_db(
        self,
        frames: NDArray[np.float32],
    ) -> NDArray[np.float64]:
        """Compute clamped log10 dB power across the 16 CW passband bins."""
        cfg = self._cfg
        windowed = frames.astype(np.float64, copy=False) * self._window
        spectrum = np.fft.rfft(windowed, n=cfg.n_fft, axis=1)
        end_bin = cfg.start_bin + cfg.num_bins
        sub_spec = spectrum[:, cfg.start_bin : end_bin]
        mag = self._win_norm * np.abs(sub_spec)
        power = np.square(mag, dtype=np.float64)
        raw_db = 10.0 * np.log10(np.maximum(power, 1e-12))
        return np.maximum(raw_db, cfg.min_power_db)

    def _normalize_causal_ema(
        self,
        power_db: NDArray[np.float64],
    ) -> NDArray[np.float32]:
        """Track causal bottom-half bin noise floor EMA and scale to [0, 1]."""
        cfg = self._cfg
        half_bins = max(1, cfg.num_bins // 2)
        part = np.partition(power_db, half_bins - 1, axis=1)
        inst_floors = np.mean(part[:, :half_bins], axis=1)
        frame_peaks = np.max(power_db, axis=1)

        num_t = power_db.shape[0]
        ref_db = np.empty(num_t, dtype=np.float64)
        alpha = self._alpha
        ema = self._ema_floor_db
        guard = cfg.sidelobe_guard_db

        for t in range(num_t):
            fl = float(inst_floors[t])
            if ema is None:
                ema = fl
            else:
                ema = ema + alpha * (fl - ema)
            peak_guard = float(frame_peaks[t]) - guard
            ref_db[t] = ema if ema >= peak_guard else peak_guard

        self._ema_floor_db = ema
        delta_db = power_db - ref_db[:, np.newaxis]
        scaled = (delta_db + cfg.noise_offset_db) / cfg.scale_span_db
        return np.clip(scaled, 0.0, 1.0).astype(np.float32)


def sample_to_frame_index(
    sample_index: int,
    hop_samples: int = FRONTEND_HOP_SAMPLES,
) -> int:
    """Map an audio sample offset to its corresponding STFT frame index."""
    if sample_index <= 0:
        return 0
    return int(sample_index // hop_samples)


def extract_wav_features(
    wav_path: str | Path,
    config: CwFrontendConfig | None = None,
) -> NDArray[np.float32]:
    """Load an 8 kHz .wav/.wav.gz file and return causal (T, 16) features."""
    frontend = StreamingCwFrontend(config=config)
    rate, samples = load_wav_mono(wav_path)
    if rate != frontend.config.sample_rate:
        raise ValueError(
            f"Expected sample_rate={frontend.config.sample_rate} Hz, "
            f"got {rate} Hz in {wav_path}"
        )
    return frontend.extract_features(samples, pad_end=True)
