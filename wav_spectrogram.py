"""STFT 2D spectrogram viewer, audio player, and LSTM feature extractor."""

from __future__ import annotations

import argparse
import gzip
import math
import threading
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Final, Literal, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

from morse_generator import AudioOutputSink, SoundDeviceSink

DEFAULT_WINDOW_MS: Final[float] = 20.0
DEFAULT_HOP_MS: Final[float] = 10.0
DEFAULT_MIN_FREQ_HZ: Final[float] = 0.0
DEFAULT_MAX_FREQ_HZ: Final[float] = 2000.0
DEFAULT_TOP_DB: Final[float] = 80.0
PLAYBACK_CHUNK_FRAMES: Final[int] = 2048

WindowName = Literal["hann", "hamming", "rect"]
NormalizationMode = Literal["minmax", "zscore"]


@dataclass(frozen=True)
class SpectrogramData:
    """Computed STFT spectrogram and normalized LSTM input sequence."""

    times_s: NDArray[np.float32]
    frequencies_hz: NDArray[np.float32]
    power_db: NDArray[np.float32]
    lstm_features: NDArray[np.float32]
    sample_rate: int
    window_samples: int
    hop_samples: int


def _validate_positive_finite(name: str, value: float) -> float:
    """Validate that a floating-point parameter is finite and > 0."""
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be a positive finite number, got {val}")
    return val


def _decode_pcm_bytes(
    raw_bytes: bytes,
    sample_width: int,
    num_channels: int,
) -> NDArray[np.float32]:
    """Decode 8/16/24/32-bit PCM WAV bytes into mono float32 in [-1, 1]."""
    if sample_width == 1:
        u8 = np.frombuffer(raw_bytes, dtype=np.uint8).astype(np.float32)
        samples = (u8 - 128.0) / 128.0
    elif sample_width == 2:
        i16 = np.frombuffer(raw_bytes, dtype="<i2").astype(np.float32)
        samples = i16 / 32768.0
    elif sample_width == 3:
        samples = _decode_pcm24(raw_bytes)
    elif sample_width == 4:
        i32 = np.frombuffer(raw_bytes, dtype="<i4").astype(np.float32)
        samples = i32 / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sample_width} bytes")

    if num_channels > 1:
        reshaped = samples.reshape(-1, num_channels)
        return np.mean(reshaped, axis=1, dtype=np.float32)
    return samples


def _decode_pcm24(raw_bytes: bytes) -> NDArray[np.float32]:
    """Unpack 24-bit signed little-endian PCM bytes into float32."""
    triplets = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(-1, 3)
    padded = np.zeros((triplets.shape[0], 4), dtype=np.uint8)
    padded[:, 1:4] = triplets
    i32 = padded.view("<i4").reshape(-1) >> 8
    return (i32.astype(np.float32)) / 8388608.0


def _is_gzip_file(path: Path) -> bool:
    """Return True if path begins with the two-byte gzip magic header."""
    with path.open("rb") as probe:
        return probe.read(2) == b"\x1f\x8b"


def _read_wave_stream(
    reader: wave.Wave_read,
) -> tuple[int, int, int, int, bytes]:
    """Extract PCM metadata and raw frame bytes from an open Wave_read."""
    channels = reader.getnchannels()
    sampwidth = reader.getsampwidth()
    sample_rate = reader.getframerate()
    num_frames = reader.getnframes()
    raw = reader.readframes(num_frames)
    return channels, sampwidth, sample_rate, num_frames, raw


def load_wav_mono(wav_path: str | Path) -> tuple[int, NDArray[np.float32]]:
    """Read a PCM .wav or .wav.gz file and return (rate, float32_samples)."""
    path = Path(wav_path)
    if not path.is_file():
        raise FileNotFoundError(f"WAV file not found: {path}")

    if _is_gzip_file(path):
        with (
            gzip.open(path, "rb") as gz_file,
            wave.open(cast(IO[bytes], gz_file), "rb") as reader,
        ):
            channels, sampwidth, sample_rate, num_frames, raw = (
                _read_wave_stream(reader)
            )
    else:
        with wave.open(str(path), "rb") as reader:
            channels, sampwidth, sample_rate, num_frames, raw = (
                _read_wave_stream(reader)
            )

    if num_frames == 0 or len(raw) == 0:
        raise ValueError(f"WAV file contains no audio samples: {path}")

    samples = _decode_pcm_bytes(raw, sampwidth, channels)
    return sample_rate, samples


class WavSpectrogram:
    """Compute and display a 2D STFT spectrogram and LSTM features from WAV.

    Computes a Short-Time Fourier Transform (STFT) over short windows
    (default 20 ms Hann window with 10 ms hop), restricts frequency bins to
    a configurable CW passband (default 0-2000 Hz), renders a 2D log-power
    spectrogram via Matplotlib, optionally plays the WAV audio to the
    speaker, and exposes normalized (time_steps, freq_bins) float32 tensors
    for downstream LSTM sequence models.
    """

    def __init__(
        self,
        wav_path: str | Path,
        window_ms: float = DEFAULT_WINDOW_MS,
        hop_ms: float | None = DEFAULT_HOP_MS,
        min_freq_hz: float = DEFAULT_MIN_FREQ_HZ,
        max_freq_hz: float | None = DEFAULT_MAX_FREQ_HZ,
        n_fft: int | None = None,
        window_fn: WindowName = "hann",
        top_db: float = DEFAULT_TOP_DB,
        normalization: NormalizationMode = "minmax",
        play_audio: bool = False,
        speaker_sink_factory: (
            Callable[[int], AudioOutputSink] | None
        ) = None,
    ) -> None:
        self._wav_path: Path = Path(wav_path)
        self._sample_rate, self._samples = load_wav_mono(self._wav_path)

        self._window_ms: float = _validate_positive_finite(
            "window_ms", window_ms
        )
        effective_hop = (
            self._window_ms / 2.0 if hop_ms is None else float(hop_ms)
        )
        self._hop_ms: float = _validate_positive_finite(
            "hop_ms", effective_hop
        )
        self._top_db: float = _validate_positive_finite("top_db", top_db)

        nyquist = self._sample_rate / 2.0
        min_f = float(min_freq_hz)
        if not math.isfinite(min_f) or min_f < 0.0:
            raise ValueError(f"min_freq_hz must be >= 0.0, got {min_freq_hz}")
        max_f = (
            nyquist
            if max_freq_hz is None
            else min(float(max_freq_hz), nyquist)
        )
        if not math.isfinite(max_f) or max_f <= min_f:
            raise ValueError(
                f"max_freq_hz ({max_f}) must exceed min_freq_hz ({min_f})"
            )
        self._min_freq_hz: float = min_f
        self._max_freq_hz: float = max_f

        if window_fn not in ("hann", "hamming", "rect"):
            raise ValueError(f"Unsupported window_fn: {window_fn!r}")
        self._window_fn: WindowName = window_fn

        if normalization not in ("minmax", "zscore"):
            raise ValueError(f"Unsupported normalization: {normalization!r}")
        self._normalization: NormalizationMode = normalization

        win_samples = max(
            2, int(round((self._window_ms / 1000.0) * self._sample_rate))
        )
        if n_fft is not None and n_fft < win_samples:
            raise ValueError(
                f"n_fft ({n_fft}) must be >= window samples ({win_samples})"
            )
        self._n_fft: int = win_samples if n_fft is None else int(n_fft)

        self._play_audio: bool = bool(play_audio)
        self._sink_factory: Callable[[int], AudioOutputSink] = (
            speaker_sink_factory
            if speaker_sink_factory is not None
            else SoundDeviceSink
        )

        self._cached_data: SpectrogramData | None = None
        self._stop_event: threading.Event = threading.Event()
        self._playback_thread: threading.Thread | None = None

    @property
    def wav_path(self) -> Path:
        """Path to the loaded WAV file."""
        return self._wav_path

    @property
    def sample_rate(self) -> int:
        """Sample rate of the loaded WAV file in Hz."""
        return self._sample_rate

    @property
    def samples(self) -> NDArray[np.float32]:
        """Mono audio waveform normalized to [-1.0, 1.0]."""
        return self._samples

    @property
    def duration_seconds(self) -> float:
        """Total duration of the loaded WAV audio in seconds."""
        return float(self._samples.size) / float(self._sample_rate)

    @property
    def window_ms(self) -> float:
        """STFT analysis window length in milliseconds."""
        return self._window_ms

    @property
    def hop_ms(self) -> float:
        """STFT frame hop length in milliseconds."""
        return self._hop_ms

    @property
    def play_audio(self) -> bool:
        """Whether speaker playback is enabled by default on display()."""
        return self._play_audio

    @play_audio.setter
    def play_audio(self, value: bool) -> None:
        self._play_audio = bool(value)

    def compute_stft(self) -> SpectrogramData:
        """Compute and cache the 2D STFT spectrogram and LSTM features."""
        if self._cached_data is not None:
            return self._cached_data

        win_n = max(
            2, int(round((self._window_ms / 1000.0) * self._sample_rate))
        )
        hop_n = max(
            1, int(round((self._hop_ms / 1000.0) * self._sample_rate))
        )
        frames = self._frame_signal(win_n, hop_n)
        window = self._build_window(win_n)
        windowed = frames * window

        spectrum = np.fft.rfft(windowed, n=self._n_fft, axis=1)
        all_freqs = np.fft.rfftfreq(self._n_fft, d=1.0 / self._sample_rate)
        freq_mask = self._select_freq_mask(all_freqs)

        win_sum = max(float(np.sum(window)), 1e-12)
        mag = (2.0 / win_sum) * np.abs(spectrum[:, freq_mask])
        power = np.square(mag, dtype=np.float64)

        power_db_tf, lstm_features = self._scale_power(power)
        num_frames = frames.shape[0]
        centers = np.arange(num_frames, dtype=np.float64) * hop_n + win_n / 2.0
        times_s = (centers / float(self._sample_rate)).astype(np.float32)
        freqs_hz = all_freqs[freq_mask].astype(np.float32)

        self._cached_data = SpectrogramData(
            times_s=times_s,
            frequencies_hz=freqs_hz,
            power_db=np.ascontiguousarray(power_db_tf.T, dtype=np.float32),
            lstm_features=np.ascontiguousarray(
                lstm_features, dtype=np.float32
            ),
            sample_rate=self._sample_rate,
            window_samples=win_n,
            hop_samples=hop_n,
        )
        return self._cached_data

    def get_lstm_features(self) -> NDArray[np.float32]:
        """Return (time_steps, freq_bins) float32 matrix for LSTM input."""
        return self.compute_stft().lstm_features

    def play(self, blocking: bool = True) -> None:
        """Play the loaded WAV waveform to the configured speaker sink."""
        self.stop_playback()
        self._stop_event.clear()
        if blocking:
            self._playback_worker()
            return
        thread = threading.Thread(target=self._playback_worker, daemon=True)
        self._playback_thread = thread
        thread.start()

    def wait_playback(self) -> None:
        """Wait for any active background speaker playback to complete."""
        if self._playback_thread is not None:
            self._playback_thread.join()
            self._playback_thread = None

    def stop_playback(self) -> None:
        """Stop any active background speaker playback cleanly."""
        self._stop_event.set()
        if self._playback_thread is not None:
            self._playback_thread.join(timeout=2.0)
            self._playback_thread = None

    def display(
        self,
        show: bool = True,
        save_path: str | Path | None = None,
        play_audio: bool | None = None,
        cmap: str = "inferno",
        title: str | None = None,
    ) -> tuple[Figure, Axes]:
        """Render the 2D STFT spectrogram and optionally play audio."""
        data = self.compute_stft()
        should_play = self._play_audio if play_audio is None else play_audio

        fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
        mesh = ax.pcolormesh(
            data.times_s,
            data.frequencies_hz,
            data.power_db,
            shading="auto",
            cmap=cmap,
            vmin=-self._top_db,
            vmax=0.0,
        )
        heading = (
            title
            if title is not None
            else (
                f"STFT Spectrogram: {self._wav_path.name} "
                f"({self._window_ms:g} ms window, {self._hop_ms:g} ms hop)"
            )
        )
        ax.set_title(heading)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Frequency (Hz)")
        cbar = fig.colorbar(mesh, ax=ax)
        cbar.set_label("Relative Power (dB)")

        if save_path is not None:
            out_path = Path(save_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(str(out_path), dpi=150)

        if should_play:
            self.play(blocking=not show)
        if show:
            try:
                plt.show()
                if should_play:
                    self.wait_playback()
            except BaseException:
                if should_play:
                    self.stop_playback()
                raise
        return fig, ax

    def _frame_signal(
        self,
        win_samples: int,
        hop_samples: int,
    ) -> NDArray[np.float64]:
        """Slice mono samples into overlapping (num_frames, win_samples)."""
        total = self._samples.size
        if total <= win_samples:
            pad_len = win_samples - total
        else:
            rem = (total - win_samples) % hop_samples
            pad_len = 0 if rem == 0 else (hop_samples - rem)

        if pad_len > 0:
            padded = np.pad(self._samples, (0, pad_len), mode="constant")
        else:
            padded = self._samples

        windows = sliding_window_view(padded, win_samples)[::hop_samples]
        return windows.astype(np.float64, copy=False)

    def _build_window(self, win_samples: int) -> NDArray[np.float64]:
        """Construct the 1D analysis window of length win_samples."""
        if self._window_fn == "hann":
            return np.hanning(win_samples).astype(np.float64)
        if self._window_fn == "hamming":
            return np.hamming(win_samples).astype(np.float64)
        return np.ones(win_samples, dtype=np.float64)

    def _select_freq_mask(
        self,
        all_freqs: NDArray[np.float64],
    ) -> NDArray[np.bool_]:
        """Select FFT frequency bins within [min_freq_hz, max_freq_hz]."""
        mask: NDArray[np.bool_] = (all_freqs >= self._min_freq_hz) & (
            all_freqs <= self._max_freq_hz
        )
        if not np.any(mask):
            mid = 0.5 * (self._min_freq_hz + self._max_freq_hz)
            nearest = int(np.argmin(np.abs(all_freqs - mid)))
            mask[nearest] = True
        return mask

    def _scale_power(
        self,
        power: NDArray[np.float64],
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Convert linear power (T, F) to relative dB and LSTM features."""
        peak = float(np.max(power))
        if peak <= 1e-20:
            silent_db = np.full(power.shape, -self._top_db, dtype=np.float32)
            zeros = np.zeros(power.shape, dtype=np.float32)
            return silent_db, zeros

        rel_db = 10.0 * np.log10(np.maximum(power, 1e-20) / peak)
        clamped = np.clip(rel_db, -self._top_db, 0.0)

        if self._normalization == "minmax":
            features = (clamped + self._top_db) / self._top_db
        else:
            mean = float(np.mean(clamped))
            std = max(float(np.std(clamped)), 1e-8)
            features = (clamped - mean) / std

        return clamped.astype(np.float32), features.astype(np.float32)

    def _playback_worker(self) -> None:
        """Stream mono waveform chunks to the speaker sink until done."""
        sink = self._sink_factory(self._sample_rate)
        try:
            total = self._samples.size
            offset = 0
            while offset < total and not self._stop_event.is_set():
                end = min(offset + PLAYBACK_CHUNK_FRAMES, total)
                sink.write(self._samples[offset:end])
                offset = end
        finally:
            sink.close()


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for WAV spectrogram inspection."""
    parser = argparse.ArgumentParser(
        description="Display a 2D STFT spectrogram for a Morse .wav file."
    )
    parser.add_argument(
        "wav_file",
        type=Path,
        help="Input .wav or .wav.gz file path.",
    )
    parser.add_argument(
        "-w",
        "--window-ms",
        type=float,
        default=DEFAULT_WINDOW_MS,
        help="STFT window duration in ms (default: 20.0).",
    )
    parser.add_argument(
        "--hop-ms",
        type=float,
        default=DEFAULT_HOP_MS,
        help="STFT hop duration in ms (default: 10.0).",
    )
    parser.add_argument(
        "--min-freq",
        type=float,
        default=DEFAULT_MIN_FREQ_HZ,
        help="Minimum displayed frequency in Hz (default: 0.0).",
    )
    parser.add_argument(
        "--max-freq",
        type=float,
        default=DEFAULT_MAX_FREQ_HZ,
        help="Maximum displayed frequency in Hz (default: 2000.0).",
    )
    parser.add_argument(
        "-p",
        "--play",
        action="store_true",
        help="Play the .wav file to the speaker.",
    )
    parser.add_argument(
        "-s",
        "--save",
        type=Path,
        default=None,
        help="Optional path to save the spectrogram image (e.g. out.png).",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do not open an interactive Matplotlib GUI window.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the WAV spectrogram viewer from command-line arguments."""
    args = build_arg_parser().parse_args(argv)
    viewer = WavSpectrogram(
        wav_path=args.wav_file,
        window_ms=args.window_ms,
        hop_ms=args.hop_ms,
        min_freq_hz=args.min_freq,
        max_freq_hz=args.max_freq,
        play_audio=args.play,
    )
    fig, _ = viewer.display(
        show=not args.no_show,
        save_path=args.save,
    )
    if args.no_show:
        plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
