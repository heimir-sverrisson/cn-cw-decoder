"""Morse code audio generator with white noise, fading, and streaming I/O."""

from __future__ import annotations

import argparse
import codecs
import gzip
import io
import logging
import math
import os
import select
import shutil
import sys
import tempfile
import termios
import threading
import time
import tty
import wave
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import IO, Final, Literal, Protocol, TextIO, cast

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

MIN_WPM: Final[float] = 3.0
MAX_WPM: Final[float] = 40.0
DEFAULT_WPM: Final[float] = 20.0
DEFAULT_TONE_HZ: Final[float] = 800.0
DEFAULT_DAH_RATIO: Final[float] = 3.0
DEFAULT_SAMPLE_RATE: Final[int] = 44100
DEFAULT_GZIP_COMPRESSLEVEL: Final[int] = 6
GZIP_SPOOL_MAX_BYTES: Final[int] = 32 * 1024 * 1024
BASE_CARRIER_AMPLITUDE: Final[float] = 0.5
KEY_RAMP_SECONDS: Final[float] = 0.005

GapKind = Literal["none", "char", "word"]

MORSE_CODE_TABLE: Final[dict[str, str]] = {
    # ASCII Alphabet (A-Z)
    "A": ".-",
    "B": "-...",
    "C": "-.-.",
    "D": "-..",
    "E": ".",
    "F": "..-.",
    "G": "--.",
    "H": "....",
    "I": "..",
    "J": ".---",
    "K": "-.-",
    "L": ".-..",
    "M": "--",
    "N": "-.",
    "O": "---",
    "P": ".--.",
    "Q": "--.-",
    "R": ".-.",
    "S": "...",
    "T": "-",
    "U": "..-",
    "V": "...-",
    "W": ".--",
    "X": "-..-",
    "Y": "-.--",
    "Z": "--..",
    # Numbers (0-9)
    "0": "-----",
    "1": ".----",
    "2": "..---",
    "3": "...--",
    "4": "....-",
    "5": ".....",
    "6": "-....",
    "7": "--...",
    "8": "---..",
    "9": "----.",
    # Common Amateur Radio & ITU-R M.1677-1 Punctuation
    ".": ".-.-.-",
    ",": "--..--",
    "?": "..--..",
    "'": ".----.",
    "!": "-.-.--",
    "/": "-..-.",
    "(": "-.--.",
    ")": "-.--.-",
    "&": ".-...",
    ":": "---...",
    ";": "-.-.-.",
    "=": "-...-",
    "+": ".-.-.",
    "-": "-....-",
    "_": "..--.-",
    '"': ".-..-.",
    "$": "...-..-",
    "@": ".--.-.",
}


class AudioOutputSink(Protocol):
    """Protocol for real-time mono audio output sinks."""

    def write(self, samples: NDArray[np.float32]) -> None:
        """Write mono float32 audio samples in [-1.0, 1.0]."""

    def close(self) -> None:
        """Stop and release audio hardware resources."""


class SoundDeviceSink:
    """Real-time speaker output sink backed by PortAudio via sounddevice."""

    def __init__(self, sample_rate: int) -> None:
        import sounddevice as sd

        self._stream = sd.OutputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
        )
        self._stream.start()

    def write(self, samples: NDArray[np.float32]) -> None:
        """Write mono float32 samples to the active PortAudio stream."""
        if samples.size == 0:
            return
        column = np.ascontiguousarray(samples, dtype=np.float32).reshape(-1, 1)
        self._stream.write(column)

    def close(self) -> None:
        """Stop and close the PortAudio stream."""
        self._stream.stop()
        self._stream.close()


@dataclass(frozen=True)
class AudioSpan:
    """Sample-accurate boundary for one encoded word in synthesized audio."""

    text: str
    start_sample: int
    end_sample: int
    line_index: int


class _WavWriterProtocol(Protocol):
    """Internal protocol for plain .wav and compressed .wav.gz writers."""

    def writeframes(self, data: bytes) -> None:
        """Append packed little-endian 16-bit PCM frame bytes."""

    def close(self) -> None:
        """Finalize WAV headers and close underlying file streams."""


class _GzipWavWriter:
    """Seekable spooled WAV builder that flushes sequentially to .wav.gz."""

    def __init__(
        self,
        target_file: Path,
        sample_rate: int,
        compresslevel: int,
    ) -> None:
        self._target_file: Path = target_file
        self._compresslevel: int = compresslevel
        self._closed: bool = False
        self._spool: tempfile.SpooledTemporaryFile[bytes] = (
            tempfile.SpooledTemporaryFile(
                max_size=GZIP_SPOOL_MAX_BYTES,
                mode="w+b",
            )
        )
        wav_obj = wave.open(cast(IO[bytes], self._spool), "wb")
        wav_obj.setnchannels(1)
        wav_obj.setsampwidth(2)
        wav_obj.setframerate(sample_rate)
        self._wav: wave.Wave_write = wav_obj

    def writeframes(self, data: bytes) -> None:
        """Write raw 16-bit PCM bytes into the spooled WAV container."""
        self._wav.writeframes(data)

    def close(self) -> None:
        """Patch RIFF headers in spool and compress sequentially to disk."""
        if self._closed:
            return
        self._closed = True
        try:
            self._wav.close()
            self._spool.seek(0)
            with gzip.open(
                self._target_file,
                "wb",
                compresslevel=self._compresslevel,
            ) as gz_out:
                shutil.copyfileobj(self._spool, gz_out, length=65536)
        finally:
            self._spool.close()


class _SpanAccumulator:
    """Track word-level sample offsets while streaming character segments."""

    def __init__(self) -> None:
        self.spans: list[AudioSpan] = []
        self._total_samples: int = 0
        self._line_index: int = 0
        self._word_chars: list[str] = []
        self._word_start: int = 0
        self._word_end: int = 0

    def on_whitespace(self, char: str) -> None:
        """Flush any active word span and advance line index on newline."""
        self.flush_word()
        if char == "\n":
            self._line_index += 1

    def on_encoded_char(
        self,
        upper_char: str,
        segments: list[NDArray[np.float32]],
        had_leading_gap: bool,
    ) -> None:
        """Advance sample counters across leading gap and tone segments."""
        if not segments:
            return
        if had_leading_gap:
            gap_len = int(segments[0].size)
            char_len = sum(int(seg.size) for seg in segments[1:])
        else:
            gap_len = 0
            char_len = sum(int(seg.size) for seg in segments)

        char_start = self._total_samples + gap_len
        char_end = char_start + char_len
        self._total_samples = char_end

        if not self._word_chars:
            self._word_start = char_start
        self._word_chars.append(upper_char)
        self._word_end = char_end

    def flush_word(self) -> None:
        """Emit an AudioSpan if characters were collected for a word."""
        if self._word_chars:
            self.spans.append(
                AudioSpan(
                    text="".join(self._word_chars),
                    start_sample=self._word_start,
                    end_sample=self._word_end,
                    line_index=self._line_index,
                )
            )
            self._word_chars = []


def _validate_finite(name: str, value: float) -> float:
    """Ensure a numeric parameter is finite."""
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return val


class MorseCodeGenerator:
    """Generate Morse code audio with configurable timing, noise, and QSB.

    Supports simultaneous output to the system speaker (enabled by default)
    and a 16-bit mono PCM WAV file, optional additive white Gaussian noise
    specified as SNR in dB, periodic sinusoidal signal fading (QSB) in dB
    without fading the noise floor, and streaming text from files or
    non-blocking standard input.
    """

    def __init__(
        self,
        wpm: float = DEFAULT_WPM,
        tone_hz: float = DEFAULT_TONE_HZ,
        dah_ratio: float = DEFAULT_DAH_RATIO,
        speaker_enabled: bool = True,
        output_file: str | Path | None = None,
        snr_db: float | None = None,
        fading_db: float = 0.0,
        fading_period: float = 0.0,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        seed: int | None = None,
        speaker_sink_factory: (
            Callable[[int], AudioOutputSink] | None
        ) = None,
        initial_fading_phase: float | None = 0.0,
        gzip_compresslevel: int = DEFAULT_GZIP_COMPRESSLEVEL,
    ) -> None:
        if sample_rate < 8000:
            raise ValueError(
                f"sample_rate must be >= 8000 Hz, got {sample_rate}"
            )
        self._sample_rate: int = int(sample_rate)
        self._wpm: float = DEFAULT_WPM
        self._tone_hz: float = DEFAULT_TONE_HZ
        self._dah_ratio: float = DEFAULT_DAH_RATIO
        self._speaker_enabled: bool = bool(speaker_enabled)
        self._output_file: Path | None = None
        self._snr_db: float | None = None
        self._fading_db: float = 0.0
        self._fading_period: float = 0.0
        self._initial_fading_phase: float | None = 0.0
        self._gzip_compresslevel: int = DEFAULT_GZIP_COMPRESSLEVEL

        self._rng: np.random.Generator = np.random.default_rng(seed)
        self.wpm = wpm
        self.tone_hz = tone_hz
        self.dah_ratio = dah_ratio
        self.output_file = output_file
        self.snr_db = snr_db
        self.fading_db = fading_db
        self.fading_period = fading_period
        self.gzip_compresslevel = gzip_compresslevel

        self._sink_factory: Callable[[int], AudioOutputSink] = (
            speaker_sink_factory
            if speaker_sink_factory is not None
            else SoundDeviceSink
        )

        self._tone_phase: float = 0.0
        self._fading_phase: float = 0.0
        self.initial_fading_phase = initial_fading_phase
        self._pending_gap: GapKind = "none"
        self._stop_event: threading.Event = threading.Event()

        self._context_depth: int = 0
        self._speaker_sink: AudioOutputSink | None = None
        self._wav_writer: _WavWriterProtocol | None = None

    @property
    def sample_rate(self) -> int:
        """Audio sample rate in Hz."""
        return self._sample_rate

    @property
    def wpm(self) -> float:
        """Transmission speed in words per minute (PARIS standard)."""
        return self._wpm

    @wpm.setter
    def wpm(self, value: float) -> None:
        val = _validate_finite("wpm", value)
        if not (MIN_WPM <= val <= MAX_WPM):
            raise ValueError(
                f"wpm must be between {MIN_WPM} and {MAX_WPM}, got {val}"
            )
        self._wpm = val

    @property
    def tone_hz(self) -> float:
        """Sidetone carrier frequency in Hz."""
        return self._tone_hz

    @tone_hz.setter
    def tone_hz(self, value: float) -> None:
        val = _validate_finite("tone_hz", value)
        nyquist = self._sample_rate / 2.0
        if not (0.0 < val < nyquist):
            raise ValueError(
                f"tone_hz must be in (0, {nyquist}), got {val}"
            )
        self._tone_hz = val

    @property
    def dah_ratio(self) -> float:
        """Ratio of dah duration to dot duration."""
        return self._dah_ratio

    @dah_ratio.setter
    def dah_ratio(self, value: float) -> None:
        val = _validate_finite("dah_ratio", value)
        if val <= 0.0:
            raise ValueError(f"dah_ratio must be positive, got {val}")
        self._dah_ratio = val

    @property
    def speaker_enabled(self) -> bool:
        """Whether generated audio is sent to the speaker."""
        return self._speaker_enabled

    @speaker_enabled.setter
    def speaker_enabled(self, value: bool) -> None:
        self._speaker_enabled = bool(value)

    @property
    def output_file(self) -> Path | None:
        """Optional WAV file path to record generated audio."""
        return self._output_file

    @output_file.setter
    def output_file(self, value: str | Path | None) -> None:
        self._output_file = Path(value) if value is not None else None

    @property
    def snr_db(self) -> float | None:
        """Signal-to-Noise ratio in dB for white noise, or None if off."""
        return self._snr_db

    @snr_db.setter
    def snr_db(self, value: float | None) -> None:
        if value is None:
            self._snr_db = None
        else:
            self._snr_db = _validate_finite("snr_db", value)

    @property
    def fading_db(self) -> float:
        """Peak QSB signal fade depth in dB (0.0 disables fading)."""
        return self._fading_db

    @fading_db.setter
    def fading_db(self, value: float) -> None:
        val = _validate_finite("fading_db", value)
        if val < 0.0:
            raise ValueError(f"fading_db must be >= 0.0, got {val}")
        self._fading_db = val

    @property
    def fading_period(self) -> float:
        """Fading cycle period in seconds (0.0 disables fading)."""
        return self._fading_period

    @fading_period.setter
    def fading_period(self, value: float) -> None:
        val = _validate_finite("fading_period", value)
        if val < 0.0:
            raise ValueError(f"fading_period must be >= 0.0, got {val}")
        self._fading_period = val

    @property
    def initial_fading_phase(self) -> float | None:
        """Initial QSB phase in radians, or None for seeded random phase."""
        return self._initial_fading_phase

    @initial_fading_phase.setter
    def initial_fading_phase(self, value: float | None) -> None:
        if value is None:
            self._initial_fading_phase = None
        else:
            val = _validate_finite("initial_fading_phase", value)
            self._initial_fading_phase = val
        self._fading_phase = self._resolve_fading_phase()

    @property
    def gzip_compresslevel(self) -> int:
        """Gzip compression level (0-9) used when writing .wav.gz files."""
        return self._gzip_compresslevel

    @gzip_compresslevel.setter
    def gzip_compresslevel(self, value: int) -> None:
        level = int(value)
        if not (0 <= level <= 9):
            raise ValueError(
                f"gzip_compresslevel must be in 0..9, got {value}"
            )
        self._gzip_compresslevel = level

    @property
    def dot_duration(self) -> float:
        """Duration of a single dot element in seconds (1.2 / wpm)."""
        return 1.2 / self._wpm

    @property
    def dah_duration(self) -> float:
        """Duration of a dah element in seconds (dah_ratio * dot_duration)."""
        return self._dah_ratio * self.dot_duration

    def __enter__(self) -> MorseCodeGenerator:
        """Open configured audio outputs for a multi-call session."""
        if self._context_depth == 0:
            self._open_outputs(self._output_file)
        self._context_depth += 1
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Flush and close outputs when leaving the outermost context."""
        self._context_depth = max(0, self._context_depth - 1)
        if self._context_depth == 0:
            self.close()

    def stop(self) -> None:
        """Request graceful stop of an active streaming transmission."""
        self._stop_event.set()

    def reset_state(self) -> None:
        """Reset oscillator phases, spacing state, and stop flag."""
        self._tone_phase = 0.0
        self._fading_phase = self._resolve_fading_phase()
        self._pending_gap = "none"
        self._stop_event.clear()

    def _resolve_fading_phase(self) -> float:
        """Return starting QSB phase in [0, 2*pi) from setting or RNG."""
        if self._initial_fading_phase is None:
            return float(self._rng.uniform(0.0, 2.0 * math.pi))
        return float(self._initial_fading_phase % (2.0 * math.pi))

    def close(self) -> None:
        """Close active speaker stream and finalize any open WAV file."""
        if self._speaker_sink is not None:
            try:
                self._speaker_sink.close()
            finally:
                self._speaker_sink = None
        if self._wav_writer is not None:
            try:
                self._wav_writer.close()
            finally:
                self._wav_writer = None

    @staticmethod
    def encode_char(char: str) -> str | None:
        """Return the Morse dot/dah string for a character, or None."""
        if len(char) != 1:
            return None
        return MORSE_CODE_TABLE.get(char.upper())

    @classmethod
    def encode_text(cls, text: str) -> str:
        """Convert text into space-delimited Morse symbols ('/' for words)."""
        words_out: list[str] = []
        current_word: list[str] = []
        for ch in text:
            if ch.isspace():
                if current_word:
                    words_out.append(" ".join(current_word))
                    current_word = []
                continue
            pattern = cls.encode_char(ch)
            if pattern is not None:
                current_word.append(pattern)
        if current_word:
            words_out.append(" ".join(current_word))
        return " / ".join(words_out)

    def synthesize_text(self, text: str) -> NDArray[np.float32]:
        """Synthesize Morse audio for text into a mono float32 numpy array."""
        samples, _ = self.synthesize_with_spans(text)
        return samples

    def synthesize_with_spans(
        self,
        text: str,
    ) -> tuple[NDArray[np.float32], list[AudioSpan]]:
        """Synthesize Morse audio and sample-accurate word/line spans."""
        chunks: list[NDArray[np.float32]] = []
        tracker = _SpanAccumulator()
        self._pending_gap = "none"
        for ch in text:
            had_gap = self._pending_gap != "none"
            segments = self._iter_char_segments(ch)
            if ch.isspace():
                tracker.on_whitespace(ch)
                continue
            if segments:
                tracker.on_encoded_char(ch.upper(), segments, had_gap)
                chunks.extend(segments)
        tracker.flush_word()
        self._pending_gap = "none"
        if not chunks:
            return np.zeros(0, dtype=np.float32), tracker.spans
        return np.concatenate(chunks), tracker.spans

    def transmit_text(
        self,
        text: str,
        output_file: str | Path | None = None,
    ) -> None:
        """Generate and output Morse audio for an in-memory text string."""
        with self._managed_session(output_file):
            self._emit_chunk(text)

    def transmit_text_with_spans(
        self,
        text: str,
        output_file: str | Path | None = None,
    ) -> list[AudioSpan]:
        """Transmit text to outputs (.wav/.wav.gz/speaker) and return spans."""
        tracker = _SpanAccumulator()
        with self._managed_session(output_file):
            for ch in text:
                if self._stop_event.is_set():
                    break
                had_gap = self._pending_gap != "none"
                segments = self._iter_char_segments(ch)
                if ch.isspace():
                    tracker.on_whitespace(ch)
                    continue
                if segments:
                    tracker.on_encoded_char(ch.upper(), segments, had_gap)
                    for segment in segments:
                        if self._stop_event.is_set():
                            break
                        self._write_samples(segment)
            tracker.flush_word()
        return tracker.spans

    def transmit_file(
        self,
        input_path: str | Path,
        output_file: str | Path | None = None,
        encoding: str = "utf-8",
    ) -> None:
        """Read text from a file and transmit it as Morse code audio."""
        with (
            self._managed_session(output_file),
            Path(input_path).open("r", encoding=encoding) as handle,
        ):
            while not self._stop_event.is_set():
                chunk = handle.read(256)
                if not chunk:
                    break
                self._emit_chunk(chunk)

    def transmit_stdin(
        self,
        stream: TextIO | None = None,
        output_file: str | Path | None = None,
        poll_interval: float = 0.05,
    ) -> None:
        """Stream characters from stdin, pausing generation when idle."""
        if poll_interval <= 0.0:
            raise ValueError("poll_interval must be positive")
        source = sys.stdin if stream is None else stream
        with self._managed_session(output_file):
            fd = self._try_get_fileno(source)
            if fd is not None:
                self._stream_from_fd(fd, poll_interval)
            else:
                self._stream_from_textio(source, poll_interval)

    @contextmanager
    def _managed_session(
        self,
        output_file: str | Path | None,
    ) -> Iterator[None]:
        """Manage standalone audio outputs when not in a context block."""
        self._stop_event.clear()
        managed = self._context_depth == 0
        if managed:
            self._pending_gap = "none"
            target = (
                Path(output_file)
                if output_file is not None
                else self._output_file
            )
            self._open_outputs(target)
        try:
            yield
        finally:
            if managed:
                self._pending_gap = "none"
                self.close()

    def _open_outputs(self, target_file: Path | None) -> None:
        """Open speaker sink and/or WAV (.wav or .wav.gz) file writer."""
        self.close()
        if target_file is not None:
            target_file.parent.mkdir(parents=True, exist_ok=True)
            if target_file.name.lower().endswith(".gz"):
                self._wav_writer = _GzipWavWriter(
                    target_file=target_file,
                    sample_rate=self._sample_rate,
                    compresslevel=self._gzip_compresslevel,
                )
            else:
                wav_obj = wave.open(str(target_file), "wb")
                wav_obj.setnchannels(1)
                wav_obj.setsampwidth(2)
                wav_obj.setframerate(self._sample_rate)
                self._wav_writer = wav_obj
        if self._speaker_enabled:
            self._speaker_sink = self._sink_factory(self._sample_rate)

    def _write_samples(self, samples: NDArray[np.float32]) -> None:
        """Dispatch synthesized audio samples to WAV file and speaker."""
        if samples.size == 0:
            return
        if self._wav_writer is not None:
            clipped = np.clip(samples, -1.0, 1.0)
            pcm16 = np.round(clipped * 32767.0).astype("<i2")
            self._wav_writer.writeframes(pcm16.tobytes())
        if self._speaker_sink is not None:
            self._speaker_sink.write(samples)

    def _emit_chunk(self, chunk: str) -> None:
        """Emit all characters in a text chunk unless stopped."""
        for ch in chunk:
            if self._stop_event.is_set():
                break
            self._emit_char(ch)

    def _emit_char(self, char: str) -> None:
        """Synthesize and write all audio segments for a single character."""
        for segment in self._iter_char_segments(char):
            if self._stop_event.is_set():
                break
            self._write_samples(segment)

    def _iter_char_segments(self, char: str) -> list[NDArray[np.float32]]:
        """Build ordered audio segments (leading gap + elements) for char."""
        if char.isspace():
            if self._pending_gap == "char":
                self._pending_gap = "word"
            return []

        pattern = self.encode_char(char)
        if pattern is None:
            logger.debug("Skipping unsupported character: %r", char)
            return []

        segments: list[NDArray[np.float32]] = []
        t_dot = self.dot_duration
        if self._pending_gap == "char":
            segments.append(self._synthesize_segment(3.0 * t_dot, False))
        elif self._pending_gap == "word":
            segments.append(self._synthesize_segment(7.0 * t_dot, False))

        last_idx = len(pattern) - 1
        for idx, symbol in enumerate(pattern):
            dur = self.dah_duration if symbol == "-" else t_dot
            segments.append(self._synthesize_segment(dur, True))
            if idx < last_idx:
                segments.append(self._synthesize_segment(t_dot, False))

        self._pending_gap = "char"
        return segments

    def _carrier_amplitude(self) -> float:
        """Compute carrier amplitude with headroom to prevent noise clip."""
        if self._snr_db is None:
            return BASE_CARRIER_AMPLITUDE
        noise_per_amp = (1.0 / math.sqrt(2.0)) * math.pow(
            10.0, -self._snr_db / 20.0
        )
        safe_amp = 0.90 / (1.0 + 4.0 * noise_per_amp)
        return min(BASE_CARRIER_AMPLITUDE, safe_amp)

    def _build_envelope(
        self,
        num_samples: int,
        duration_s: float,
    ) -> NDArray[np.float64]:
        """Create a raised-cosine rise/fall envelope to suppress key clicks."""
        envelope = np.ones(num_samples, dtype=np.float64)
        ramp_s = min(KEY_RAMP_SECONDS, 0.25 * duration_s)
        ramp_n = int(round(ramp_s * self._sample_rate))
        if ramp_n > 1 and 2 * ramp_n <= num_samples:
            idx = np.arange(ramp_n, dtype=np.float64)
            rise = 0.5 * (1.0 - np.cos(math.pi * idx / ramp_n))
            fall = 0.5 * (1.0 + np.cos(math.pi * idx / ramp_n))
            envelope[:ramp_n] = rise
            envelope[-ramp_n:] = fall
        return envelope

    def _apply_fading(
        self,
        signal: NDArray[np.float64],
        num_samples: int,
        key_down: bool,
    ) -> NDArray[np.float64]:
        """Apply periodic QSB attenuation in dB to signal and advance phase."""
        if self._fading_db <= 0.0 or self._fading_period <= 0.0:
            return signal
        fade_omega = (2.0 * math.pi) / (
            self._fading_period * self._sample_rate
        )
        steps = np.arange(num_samples, dtype=np.float64)
        phases = self._fading_phase + fade_omega * steps
        self._fading_phase = float(
            (self._fading_phase + fade_omega * num_samples) % (2.0 * math.pi)
        )
        if not key_down:
            return signal
        gain_db = -0.5 * self._fading_db * (1.0 - np.cos(phases))
        gain_linear = np.power(10.0, gain_db / 20.0)
        return signal * gain_linear

    def _synthesize_segment(
        self,
        duration_s: float,
        key_down: bool,
    ) -> NDArray[np.float32]:
        """Synthesize one tone or space segment with fading and white noise."""
        num_samples = max(1, int(round(duration_s * self._sample_rate)))
        amp = self._carrier_amplitude()
        omega = (2.0 * math.pi * self._tone_hz) / self._sample_rate

        if key_down:
            steps = np.arange(num_samples, dtype=np.float64)
            phases = self._tone_phase + omega * steps
            envelope = self._build_envelope(num_samples, duration_s)
            signal = amp * envelope * np.sin(phases)
        else:
            signal = np.zeros(num_samples, dtype=np.float64)

        self._tone_phase = float(
            (self._tone_phase + omega * num_samples) % (2.0 * math.pi)
        )
        signal = self._apply_fading(signal, num_samples, key_down)

        if self._snr_db is not None:
            sigma = (amp / math.sqrt(2.0)) * math.pow(
                10.0, -self._snr_db / 20.0
            )
            noise = self._rng.normal(0.0, sigma, size=num_samples)
            combined = signal + noise
        else:
            combined = signal

        return np.clip(combined, -1.0, 1.0).astype(np.float32)

    @staticmethod
    def _try_get_fileno(stream: TextIO) -> int | None:
        """Return integer OS file descriptor for stream if supported."""
        try:
            return stream.fileno()
        except (AttributeError, io.UnsupportedOperation, ValueError, OSError):
            return None

    def _stream_from_fd(self, fd: int, poll_interval: float) -> None:
        """Read non-blockingly from an OS file descriptor, pausing on empty."""
        is_tty = os.isatty(fd)
        saved_attrs = termios.tcgetattr(fd) if is_tty else None
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        try:
            if is_tty:
                tty.setcbreak(fd)
            self._poll_fd_loop(fd, is_tty, poll_interval, decoder)
        finally:
            if saved_attrs is not None:
                termios.tcsetattr(fd, termios.TCSADRAIN, saved_attrs)

    def _poll_fd_loop(
        self,
        fd: int,
        is_tty: bool,
        poll_interval: float,
        decoder: codecs.IncrementalDecoder,
    ) -> None:
        """Poll fd with select, transmitting data and pausing while idle."""
        while not self._stop_event.is_set():
            ready, _, _ = select.select([fd], [], [], 0.0)
            if not ready:
                select.select([fd], [], [], poll_interval)
                continue
            raw = os.read(fd, 4096)
            if not raw:
                self._emit_chunk(decoder.decode(b"", final=True))
                break
            eof_hit, payload = self._split_tty_eof(raw, is_tty)
            if payload:
                self._emit_chunk(decoder.decode(payload, final=eof_hit))
            if eof_hit:
                break

    @staticmethod
    def _split_tty_eof(raw: bytes, is_tty: bool) -> tuple[bool, bytes]:
        """Detect Ctrl-D (ASCII EOT 0x04) when reading a TTY in cbreak mode."""
        if is_tty and b"\x04" in raw:
            before_eot, _, _ = raw.partition(b"\x04")
            return True, before_eot
        return False, raw

    def _stream_from_textio(
        self,
        stream: TextIO,
        poll_interval: float,
    ) -> None:
        """Read character-by-character from an in-memory TextIO object."""
        while not self._stop_event.is_set():
            ch = stream.read(1)
            if ch == "":
                break
            if ch is None:
                time.sleep(poll_interval)
                continue
            self._emit_char(ch)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for standalone execution."""
    parser = argparse.ArgumentParser(
        description="Generate amateur radio Morse code audio."
    )
    parser.add_argument(
        "-w",
        "--wpm",
        type=float,
        default=DEFAULT_WPM,
        help="Speed in words per minute (3 to 40, default: 20).",
    )
    parser.add_argument(
        "-t",
        "--tone",
        type=float,
        default=DEFAULT_TONE_HZ,
        help="Tone frequency in Hz (default: 800).",
    )
    parser.add_argument(
        "-r",
        "--ratio",
        type=float,
        default=DEFAULT_DAH_RATIO,
        help="Dah-to-dot length ratio (default: 3.0).",
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=None,
        help="Input text file path (reads from stdin if omitted).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional output WAV file path (.wav or .wav.gz).",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=DEFAULT_SAMPLE_RATE,
        help="Audio sample rate in Hz (>= 8000, default: 44100).",
    )
    parser.add_argument(
        "--no-speaker",
        action="store_true",
        help="Disable real-time speaker playback.",
    )
    parser.add_argument(
        "--snr",
        type=float,
        default=None,
        help="Enable white noise with the given SNR in dB (default: off).",
    )
    parser.add_argument(
        "--fading-db",
        type=float,
        default=0.0,
        help="QSB signal fade depth in dB (default: 0, off).",
    )
    parser.add_argument(
        "--fading-period",
        type=float,
        default=0.0,
        help="QSB signal fading period in seconds (default: 0, off).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the Morse code generator from command-line arguments."""
    args = build_arg_parser().parse_args(argv)
    generator = MorseCodeGenerator(
        wpm=args.wpm,
        tone_hz=args.tone,
        dah_ratio=args.ratio,
        speaker_enabled=not args.no_speaker,
        output_file=args.output,
        snr_db=args.snr,
        fading_db=args.fading_db,
        fading_period=args.fading_period,
        sample_rate=args.sample_rate,
    )
    try:
        if args.input is not None:
            generator.transmit_file(args.input)
        else:
            generator.transmit_stdin()
    except KeyboardInterrupt:
        generator.stop()
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
