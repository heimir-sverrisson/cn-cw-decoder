"""Unit tests for MorseCodeGenerator with mocked audio hardware."""

from __future__ import annotations

import gzip
import io
import math
import os
import threading
import time
import wave
from pathlib import Path
from typing import IO, TextIO, cast
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from numpy.typing import NDArray

from morse_generator import (
    DEFAULT_DAH_RATIO,
    DEFAULT_GZIP_COMPRESSLEVEL,
    DEFAULT_SAMPLE_RATE,
    DEFAULT_TONE_HZ,
    DEFAULT_WPM,
    MAX_WPM,
    MORSE_CODE_TABLE,
    PROSIGN_CODE_TABLE,
    AudioSpan,
    MorseCodeGenerator,
    PartyConfig,
    QsoTurn,
    SoundDeviceSink,
    iter_cw_tokens,
    main,
    normalize_qso_prosigns,
    parse_qso_turns,
)
from wav_spectrogram import load_wav_mono


class FakeAudioSink:
    """In-memory speaker sink test double that never touches audio devices."""

    def __init__(self, sample_rate: int) -> None:
        self.sample_rate: int = sample_rate
        self.chunks: list[NDArray[np.float32]] = []
        self.closed: bool = False

    def write(self, samples: NDArray[np.float32]) -> None:
        """Record copies of written audio chunks."""
        self.chunks.append(samples.copy())

    def close(self) -> None:
        """Mark the fake sink closed."""
        self.closed = True

    def all_samples(self) -> NDArray[np.float32]:
        """Concatenate all written chunks into a single 1D float32 array."""
        if not self.chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(self.chunks)


class PausingTextStream(io.TextIOBase):
    """Non-fd TextIO double that yields None once to simulate an idle pause."""

    def __init__(self, first: str, second: str) -> None:
        self._items: list[str | None] = (
            list(first) + [None, None] + list(second)
        )
        self._index: int = 0
        self.pause_count: int = 0

    def read(self, size: int | None = -1) -> str:
        """Return one character, None when paused, or '' at EOF."""
        _ = size
        if self._index >= len(self._items):
            return ""
        item = self._items[self._index]
        self._index += 1
        if item is None:
            self.pause_count += 1
            return None  # type: ignore[return-value]
        return item


def _read_wav_float(path: Path) -> tuple[int, NDArray[np.float32]]:
    """Read a 16-bit mono PCM WAV file into normalized float32 samples."""
    with wave.open(str(path), "rb") as reader:
        assert reader.getnchannels() == 1
        assert reader.getsampwidth() == 2
        rate = reader.getframerate()
        raw = reader.readframes(reader.getnframes())
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32767.0
    return rate, pcm


def test_default_parameters_and_mutations() -> None:
    """Verify required default parameters and runtime property setters."""
    gen = MorseCodeGenerator(speaker_enabled=False)
    assert gen.wpm == DEFAULT_WPM == 20.0
    assert gen.tone_hz == DEFAULT_TONE_HZ == 800.0
    assert gen.dah_ratio == DEFAULT_DAH_RATIO == 3.0
    assert gen.sample_rate == DEFAULT_SAMPLE_RATE == 44100
    assert gen.snr_db is None
    assert gen.fading_db == 0.0
    assert gen.fading_period == 0.0
    assert gen.output_file is None

    gen.wpm = 3.0
    assert gen.wpm == 3.0
    gen.wpm = 35.0
    assert gen.wpm == 35.0
    gen.wpm = MAX_WPM
    assert gen.wpm == 40.0
    assert gen.initial_fading_phase == 0.0
    assert gen.gzip_compresslevel == DEFAULT_GZIP_COMPRESSLEVEL == 6
    gen.initial_fading_phase = math.pi
    assert gen.initial_fading_phase == math.pi
    gen.initial_fading_phase = None
    assert gen.initial_fading_phase is None
    gen.gzip_compresslevel = 9
    assert gen.gzip_compresslevel == 9
    gen.tone_hz = 600.0
    assert gen.tone_hz == 600.0
    gen.dah_ratio = 3.5
    assert gen.dah_ratio == 3.5
    gen.snr_db = 12.5
    assert gen.snr_db == 12.5
    gen.snr_db = None
    assert gen.snr_db is None
    gen.fading_db = 10.0
    gen.fading_period = 4.0
    assert gen.fading_db == 10.0
    assert gen.fading_period == 4.0


def test_parameter_validation_errors() -> None:
    """Verify out-of-range and non-finite parameters raise ValueError."""
    with pytest.raises(ValueError, match="wpm"):
        MorseCodeGenerator(wpm=2.9, speaker_enabled=False)
    with pytest.raises(ValueError, match="wpm"):
        MorseCodeGenerator(wpm=40.1, speaker_enabled=False)
    with pytest.raises(ValueError, match="finite"):
        MorseCodeGenerator(wpm=math.nan, speaker_enabled=False)
    with pytest.raises(ValueError, match="initial_fading_phase"):
        MorseCodeGenerator(
            initial_fading_phase=math.inf,
            speaker_enabled=False,
        )
    with pytest.raises(ValueError, match="gzip_compresslevel"):
        MorseCodeGenerator(gzip_compresslevel=10, speaker_enabled=False)
    with pytest.raises(ValueError, match="tone_hz"):
        MorseCodeGenerator(tone_hz=0.0, speaker_enabled=False)
    with pytest.raises(ValueError, match="tone_hz"):
        MorseCodeGenerator(tone_hz=25000.0, speaker_enabled=False)
    with pytest.raises(ValueError, match="dah_ratio"):
        MorseCodeGenerator(dah_ratio=0.0, speaker_enabled=False)
    with pytest.raises(ValueError, match="fading_db"):
        MorseCodeGenerator(fading_db=-1.0, speaker_enabled=False)
    with pytest.raises(ValueError, match="fading_period"):
        MorseCodeGenerator(fading_period=-0.5, speaker_enabled=False)
    with pytest.raises(ValueError, match="sample_rate"):
        MorseCodeGenerator(sample_rate=4000, speaker_enabled=False)


def test_character_set_coverage() -> None:
    """Verify alphabet, digits, and all common amateur radio punctuation."""
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    digits = "0123456789"
    punctuation = ".,?'!/()&:;=+-_\"$@"

    for ch in alphabet:
        upper_code = MorseCodeGenerator.encode_char(ch)
        lower_code = MorseCodeGenerator.encode_char(ch.lower())
        assert upper_code is not None
        assert upper_code == lower_code

    for ch in digits + punctuation:
        assert ch in MORSE_CODE_TABLE
        assert MorseCodeGenerator.encode_char(ch) is not None

    qso = "CQ CQ DE TF3HR/P = RST 599/599? 73! +"
    encoded = MorseCodeGenerator.encode_text(qso)
    assert "-.-. --.-" in encoded
    assert "-..-." in encoded
    assert "-...-" in encoded
    assert "..--.." in encoded
    assert ".-.-." in encoded

    # Unsupported characters return None and do not crash synthesis.
    assert MorseCodeGenerator.encode_char("#") is None
    gen = MorseCodeGenerator(speaker_enabled=False)
    samples = gen.synthesize_text("E#E")
    expected = gen.synthesize_text("EE")
    assert samples.size == expected.size


@pytest.mark.parametrize("wpm", [3.0, 20.0, 35.0, 40.0])
def test_wpm_and_paris_timing(wpm: float) -> None:
    """Verify PARIS dot duration and word spacing from 3 WPM to 40 WPM."""
    rate = 44100
    gen = MorseCodeGenerator(wpm=wpm, sample_rate=rate, speaker_enabled=False)
    dot_samples = int(round((1.2 / wpm) * rate))

    assert gen.synthesize_text("E").size == dot_samples
    assert gen.synthesize_text("T").size == 3 * dot_samples
    assert gen.synthesize_text("EE").size == 5 * dot_samples
    assert gen.synthesize_text("E E").size == 9 * dot_samples
    # "PARIS" is 43 dot-units; "PARIS PARIS" is 43 + 7 + 43 = 93 dot-units.
    assert gen.synthesize_text("PARIS PARIS").size == 93 * dot_samples


def test_custom_dah_to_dot_ratio() -> None:
    """Verify varying the dah-to-dot ratio scales dah elements accurately."""
    rate = 40000
    gen = MorseCodeGenerator(
        wpm=20.0,
        dah_ratio=4.5,
        sample_rate=rate,
        speaker_enabled=False,
    )
    dot_len = gen.synthesize_text("E").size
    dah_len = gen.synthesize_text("T").size
    assert pytest.approx(dah_len / dot_len, rel=1e-4) == 4.5


def test_tone_frequency_accuracy() -> None:
    """Verify FFT dominant frequency matches configured tone_hz."""
    rate = 44100
    for target_hz in (550.0, 800.0, 1050.0):
        gen = MorseCodeGenerator(
            wpm=10.0,
            tone_hz=target_hz,
            sample_rate=rate,
            speaker_enabled=False,
        )
        # Single dah at 10 WPM is 0.36 s -> ~2.78 Hz FFT bin resolution.
        samples = gen.synthesize_text("T")
        spectrum = np.abs(np.fft.rfft(samples))
        freqs = np.fft.rfftfreq(samples.size, d=1.0 / rate)
        peak_hz = float(freqs[int(np.argmax(spectrum))])
        assert abs(peak_hz - target_hz) < 3.0


def test_default_speaker_and_simultaneous_wav_output(tmp_path: Path) -> None:
    """Verify speaker is active by default and matches WAV file output."""
    created_sinks: list[FakeAudioSink] = []

    def factory(sample_rate: int) -> FakeAudioSink:
        sink = FakeAudioSink(sample_rate)
        created_sinks.append(sink)
        return sink

    wav_path = tmp_path / "morse.wav"
    gen = MorseCodeGenerator(
        wpm=25.0,
        output_file=wav_path,
        speaker_sink_factory=factory,
    )
    assert gen.speaker_enabled is True
    gen.transmit_text("CQ DE K")

    assert len(created_sinks) == 1
    sink = created_sinks[0]
    assert sink.closed is True
    speaker_audio = sink.all_samples()
    assert speaker_audio.size > 0

    wav_rate, wav_audio = _read_wav_float(wav_path)
    assert wav_rate == gen.sample_rate
    assert wav_audio.size == speaker_audio.size
    max_diff = float(np.max(np.abs(wav_audio - speaker_audio)))
    assert max_diff < 1e-4


def test_sounddevice_sink_uses_mocked_portaudio() -> None:
    """Verify SoundDeviceSink interacts with sounddevice without real audio."""
    mock_stream = MagicMock()
    with patch("sounddevice.OutputStream", return_value=mock_stream) as ctor:
        sink = SoundDeviceSink(sample_rate=44100)
        ctor.assert_called_once_with(
            samplerate=44100,
            channels=1,
            dtype="float32",
        )
        mock_stream.start.assert_called_once()

        buf = np.zeros(128, dtype=np.float32)
        sink.write(buf)
        mock_stream.write.assert_called_once()
        written_arg = mock_stream.write.call_args[0][0]
        assert written_arg.shape == (128, 1)

        sink.close()
        mock_stream.stop.assert_called_once()
        mock_stream.close.assert_called_once()


def test_white_noise_snr_accuracy() -> None:
    """Verify white noise is off by default and matches target SNR in dB."""
    clean_gen = MorseCodeGenerator(wpm=15.0, speaker_enabled=False)
    clean = clean_gen.synthesize_text("T T")
    dot_n = int(round(clean_gen.dot_duration * clean_gen.sample_rate))
    # Word gap lies between sample [3*dot_n, 10*dot_n].
    gap_slice = slice(3 * dot_n + 10, 10 * dot_n - 10)
    assert float(np.max(np.abs(clean[gap_slice]))) == 0.0

    for target_snr_db in (20.0, 6.0, -3.0):
        gen_sig = MorseCodeGenerator(
            wpm=5.0,
            snr_db=target_snr_db,
            seed=42,
            speaker_enabled=False,
        )
        noisy = gen_sig.synthesize_text("T T")
        assert float(np.max(np.abs(noisy))) <= 1.0

        n_dot = int(round(gen_sig.dot_duration * gen_sig.sample_rate))
        # Steady interior of first dah (avoiding 5 ms rise/fall ramps)
        margin = int(0.02 * gen_sig.sample_rate)
        dah_interior = noisy[margin : 3 * n_dot - margin]
        # Pure noise during 7-dot inter-word space
        noise_only = noisy[3 * n_dot + margin : 10 * n_dot - margin]

        p_noise = float(np.mean(np.square(noise_only, dtype=np.float64)))
        p_total = float(np.mean(np.square(dah_interior, dtype=np.float64)))
        p_signal = p_total - p_noise
        measured_snr_db = 10.0 * math.log10(p_signal / p_noise)
        assert abs(measured_snr_db - target_snr_db) < 0.35


def test_signal_fading_attenuates_signal_not_noise() -> None:
    """Verify QSB fades signal by fading_db over fading_period, not noise."""
    rate = 44100
    # 1. Pure signal fading test: 12 dB fade depth, 1.0 s period.
    # At 12 WPM, t_dot = 0.1 s, so "E" + intra-space = 0.2 s; "5" = "....."
    # spans 0.9 s, and "55" spans 2.1 s across >2 full fading cycles.
    gen_fade = MorseCodeGenerator(
        wpm=12.0,
        fading_db=12.0,
        fading_period=1.0,
        sample_rate=rate,
        speaker_enabled=False,
    )
    audio = gen_fade.synthesize_text("000")
    win = int(0.02 * rate)
    # Near t = 0.05 s (close to 0 dB peak) vs near t = 0.50 s (-12 dB trough).
    # In "0" ("-----"), dah1 is [0.0, 0.3s], space [0.3, 0.4s],
    # dah2 is [0.4, 0.7s] (contains t = 0.50s!).
    peak_seg = audio[int(0.02 * rate) : int(0.02 * rate) + win]
    trough_seg = audio[int(0.49 * rate) : int(0.49 * rate) + win]
    rms_peak = float(np.sqrt(np.mean(np.square(peak_seg, dtype=np.float64))))
    rms_trough = float(
        np.sqrt(np.mean(np.square(trough_seg, dtype=np.float64)))
    )
    atten_db = 20.0 * math.log10(rms_peak / rms_trough)
    assert 11.2 <= atten_db <= 12.5

    # 2. Signal + noise test: verify noise floor does NOT fade at t ~ 0.5 s.
    gen_noisy_fade = MorseCodeGenerator(
        wpm=12.0,
        snr_db=6.0,
        fading_db=20.0,
        fading_period=1.2,
        sample_rate=rate,
        seed=12345,
        speaker_enabled=False,
    )
    # "E   E" -> dot1 [0.0, 0.1s], 7-dot word gap [0.1, 0.8s], dot2 [0.8, 0.9s]
    # Inside the 0.7s word gap, t=0.15s is near peak and t=0.60s is at trough!
    mixed = gen_noisy_fade.synthesize_text("E E")
    noise_early = mixed[int(0.12 * rate) : int(0.27 * rate)]
    noise_mid = mixed[int(0.52 * rate) : int(0.67 * rate)]
    var_early = float(np.var(noise_early, dtype=np.float64))
    var_mid = float(np.var(noise_mid, dtype=np.float64))
    noise_diff_db = abs(10.0 * math.log10(var_early / var_mid))
    assert noise_diff_db < 0.5


def test_transmit_file_and_context_manager(tmp_path: Path) -> None:
    """Verify reading from file and multi-call context manager sessions."""
    msg_file = tmp_path / "qso.txt"
    msg_file.write_text("CQ DE TF3HR K\n", encoding="utf-8")
    out_from_file = tmp_path / "from_file.wav"

    gen = MorseCodeGenerator(wpm=20.0, speaker_enabled=False)
    gen.transmit_file(msg_file, output_file=out_from_file)
    _, wav_samples = _read_wav_float(out_from_file)

    expected = gen.synthesize_text("CQ DE TF3HR K")
    assert wav_samples.size == expected.size

    ctx_wav = tmp_path / "session.wav"
    with MorseCodeGenerator(
        wpm=20.0,
        speaker_enabled=False,
        output_file=ctx_wav,
    ) as session:
        session.transmit_text("CQ ")
        session.wpm = 15.0
        session.transmit_text("K")

    _, session_samples = _read_wav_float(ctx_wav)
    assert session_samples.size > gen.synthesize_text("CQ").size


def test_transmit_stdin_pauses_when_no_data_available(tmp_path: Path) -> None:
    """Verify stdin streaming pauses generation while pipe has no data."""
    r_fd, w_fd = os.pipe()
    wav_out = tmp_path / "stdin_pipe.wav"
    pause_seconds = 0.20

    def delayed_writer() -> None:
        os.write(w_fd, b"SOS")
        time.sleep(pause_seconds)
        os.write(w_fd, b" K")
        os.close(w_fd)

    writer_thread = threading.Thread(target=delayed_writer, daemon=True)
    gen = MorseCodeGenerator(wpm=25.0, speaker_enabled=False)

    start = time.monotonic()
    writer_thread.start()
    with os.fdopen(r_fd, "r", encoding="utf-8") as reader:
        gen.transmit_stdin(
            stream=reader,
            output_file=wav_out,
            poll_interval=0.02,
        )
    elapsed = time.monotonic() - start
    writer_thread.join(timeout=2.0)

    assert elapsed >= pause_seconds
    _, pipe_samples = _read_wav_float(wav_out)
    expected_samples = gen.synthesize_text("SOS K")
    # Pausing while waiting for stdin must NOT write extra audio/silence!
    assert pipe_samples.size == expected_samples.size


def test_transmit_stdin_in_memory_streams_and_cli(tmp_path: Path) -> None:
    """Verify non-fd TextIO streams and CLI entry point execution."""
    raw_stream = PausingTextStream("HI", " 73")
    pausing_stream = cast(TextIO, raw_stream)
    wav_pausing = tmp_path / "pausing.wav"
    gen = MorseCodeGenerator(wpm=25.0, speaker_enabled=False)
    gen.transmit_stdin(
        stream=pausing_stream,
        output_file=wav_pausing,
        poll_interval=0.005,
    )
    assert raw_stream.pause_count == 2
    _, samples = _read_wav_float(wav_pausing)
    assert samples.size == gen.synthesize_text("HI 73").size

    in_txt = tmp_path / "cli_in.txt"
    out_wav = tmp_path / "cli_out.wav"
    in_txt.write_text("73!", encoding="utf-8")
    rc = main(
        [
            "--wpm",
            "20",
            "--tone",
            "700",
            "--ratio",
            "3.0",
            "--no-speaker",
            "--snr",
            "15",
            "--fading-db",
            "6",
            "--fading-period",
            "2",
            "--input",
            str(in_txt),
            "--output",
            str(out_wav),
        ]
    )
    assert rc == 0
    assert out_wav.exists()


def test_gzip_wav_output_and_8khz_cli(tmp_path: Path) -> None:
    """Verify .wav.gz compression, 8 kHz 35 WPM output, and CLI round-trip."""
    gz_path = tmp_path / "qso_8k.wav.gz"
    raw_path = tmp_path / "qso_8k.wav"
    text = "CQ CQ DE W1ANT = RST 579 K"

    gen = MorseCodeGenerator(
        wpm=35.0,
        tone_hz=700.0,
        sample_rate=8000,
        speaker_enabled=False,
    )
    gen.transmit_text(text, output_file=gz_path)
    gen.reset_state()
    gen.transmit_text(text, output_file=raw_path)

    assert gz_path.is_file()
    assert gz_path.read_bytes()[:2] == b"\x1f\x8b"
    assert gz_path.stat().st_size < raw_path.stat().st_size

    with (
        gzip.open(gz_path, "rb") as gz_in,
        wave.open(cast(IO[bytes], gz_in), "rb") as reader,
    ):
        assert reader.getframerate() == 8000
        assert reader.getnchannels() == 1
        assert reader.getsampwidth() == 2
        gz_pcm = np.frombuffer(
            reader.readframes(reader.getnframes()),
            dtype="<i2",
        )
    _, raw_float = _read_wav_float(raw_path)
    gz_float = gz_pcm.astype(np.float32) / 32767.0
    assert gz_float.size == raw_float.size
    assert float(np.max(np.abs(gz_float - raw_float))) == 0.0

    cli_in = tmp_path / "in35.txt"
    cli_gz = tmp_path / "cli_out.wav.gz"
    cli_in.write_text("TU 73", encoding="utf-8")
    rc = main(
        [
            "--wpm",
            "35",
            "--tone",
            "700",
            "--sample-rate",
            "8000",
            "--no-speaker",
            "--input",
            str(cli_in),
            "--output",
            str(cli_gz),
        ]
    )
    assert rc == 0
    assert cli_gz.read_bytes()[:2] == b"\x1f\x8b"


def test_initial_fading_phase_control() -> None:
    """Verify explicit and seeded-random initial QSB fading phases."""
    rate = 8000
    gen_trough = MorseCodeGenerator(
        wpm=10.0,
        tone_hz=700.0,
        fading_db=10.0,
        fading_period=2.0,
        sample_rate=rate,
        initial_fading_phase=math.pi,
        speaker_enabled=False,
    )
    audio = gen_trough.synthesize_text("000")
    win = int(0.04 * rate)
    # At phase=pi, t~0 starts in the -10 dB trough and t~1.0 s hits the peak.
    start_seg = audio[int(0.02 * rate) : int(0.02 * rate) + win]
    peak_seg = audio[int(0.98 * rate) : int(0.98 * rate) + win]
    rms_start = float(np.sqrt(np.mean(np.square(start_seg, dtype=np.float64))))
    rms_peak = float(np.sqrt(np.mean(np.square(peak_seg, dtype=np.float64))))
    atten_db = 20.0 * math.log10(rms_peak / rms_start)
    assert 9.2 <= atten_db <= 10.6

    gen_rand_a = MorseCodeGenerator(
        wpm=15.0,
        fading_db=8.0,
        fading_period=4.0,
        sample_rate=rate,
        seed=777,
        initial_fading_phase=None,
        speaker_enabled=False,
    )
    gen_rand_b = MorseCodeGenerator(
        wpm=15.0,
        fading_db=8.0,
        fading_period=4.0,
        sample_rate=rate,
        seed=777,
        initial_fading_phase=None,
        speaker_enabled=False,
    )
    assert np.array_equal(
        gen_rand_a.synthesize_text("CQ"),
        gen_rand_b.synthesize_text("CQ"),
    )


def test_synthesize_and_transmit_with_spans(tmp_path: Path) -> None:
    """Verify word/line sample spans match synthesized and transmitted PCM."""
    text = "CQ # DE\nW1ANT K\n\nTU 73"
    gen_a = MorseCodeGenerator(
        wpm=20.0,
        tone_hz=700.0,
        snr_db=12.0,
        sample_rate=8000,
        seed=123,
        speaker_enabled=False,
    )
    gen_b = MorseCodeGenerator(
        wpm=20.0,
        tone_hz=700.0,
        snr_db=12.0,
        sample_rate=8000,
        seed=123,
        speaker_enabled=False,
    )
    samples_span, spans = gen_a.synthesize_with_spans(text)
    samples_plain = gen_b.synthesize_text(text)
    assert np.array_equal(samples_span, samples_plain)

    expected_meta = [
        ("CQ", 0),
        ("DE", 0),
        ("W1ANT", 1),
        ("K", 1),
        ("TU", 3),
        ("73", 3),
    ]
    assert [(s.text, s.line_index) for s in spans] == expected_meta
    assert spans[0].start_sample == 0
    assert spans[-1].end_sample == samples_span.size

    clean_gen = MorseCodeGenerator(
        wpm=20.0,
        tone_hz=700.0,
        sample_rate=8000,
        speaker_enabled=False,
    )
    dot_n = int(round(clean_gen.dot_duration * clean_gen.sample_rate))
    for idx, span in enumerate(spans):
        assert isinstance(span, AudioSpan)
        word_len = clean_gen.synthesize_text(span.text).size
        assert (span.end_sample - span.start_sample) == word_len
        if idx > 0:
            gap = span.start_sample - spans[idx - 1].end_sample
            assert gap == 7 * dot_n

    gz_out = tmp_path / "spanned.wav.gz"
    tx_spans = clean_gen.transmit_text_with_spans(text, output_file=gz_out)
    assert tx_spans == spans
    assert gz_out.is_file()


def test_single_symbol_prosigns_encoding_and_timing() -> None:
    """Verify <BK>, <SK>, <AS>, <KN> encode as single uninterrupted symbols."""
    assert PROSIGN_CODE_TABLE == {
        "<BK>": "-...-.-",
        "<SK>": "...-.-",
        "<AS>": ".-...",
        "<KN>": "-.--.",
    }
    assert MorseCodeGenerator.encode_char("<KN>") is None
    assert MorseCodeGenerator.encode_symbol("A") == ".-"
    assert MorseCodeGenerator.encode_symbol("<kn>") == "-.--."
    assert MorseCodeGenerator.encode_symbol("<BK>") == "-...-.-"
    assert MorseCodeGenerator.encode_symbol("<SK>") == "...-.-"
    assert MorseCodeGenerator.encode_symbol("<AS>") == ".-..."
    assert MorseCodeGenerator.encode_symbol("<XX>") is None

    encoded = MorseCodeGenerator.encode_text("DE W1AW <kn> <AS> <bk> <SK>")
    assert encoded == (
        "-.. . / .-- .---- .- .-- / -.--. / .-... / -...-.- / ...-.-"
    )

    gen = MorseCodeGenerator(
        wpm=20.0,
        sample_rate=8000,
        speaker_enabled=False,
    )
    dot_n = int(round(gen.dot_duration * gen.sample_rate))
    pairs = (
        ("<BK>", "BK", 19),
        ("<SK>", "SK", 15),
        ("<AS>", "AS", 11),
        ("<KN>", "KN", 15),
    )
    for prosign, two_letters, expected_dots in pairs:
        pro_audio, spans = gen.synthesize_with_spans(prosign)
        pair_audio = gen.synthesize_text(two_letters)
        assert pro_audio.size == expected_dots * dot_n
        assert pair_audio.size - pro_audio.size == 2 * dot_n
        assert len(spans) == 1
        assert spans[0].text == prosign

    # Malformed or nested '<' sequences must not swallow valid CW letters.
    assert iter_cw_tokens("E<BAD>E") == ["E", "<", "B", "A", "D", ">", "E"]
    assert gen.synthesize_text("E<<kn>E").size == (
        gen.synthesize_text("E<KN>E").size
    )
    assert gen.synthesize_text("E<K").size == gen.synthesize_text("EK").size


def test_normalize_qso_prosigns_and_saskatchewan_disambiguation() -> None:
    """Verify QSO prosign word normalization preserves ', SK' province QTHs."""
    assert normalize_qso_prosigns("") == ""
    assert normalize_qso_prosigns("\n") == "\n"

    qso_line = (
        "AB2KC DE VE5LQF = QTH IS SASKATOON, SK = PSE AS = BK + "
        "AB2KC DE VE5LQF KN\n"
        "VE5LQF DE AB2KC = TU 73 + VE5LQF DE AB2KC SK\n"
    )
    expected = (
        "AB2KC DE VE5LQF = QTH IS SASKATOON, SK = PSE <AS> = <BK> + "
        "AB2KC DE VE5LQF <KN>\n"
        "VE5LQF DE AB2KC = TU 73 + VE5LQF DE AB2KC <SK>\n"
    )
    normalized = normalize_qso_prosigns(qso_line)
    assert normalized == expected
    assert normalize_qso_prosigns(normalized) == expected


def test_streaming_prosign_boundaries_and_cli_flag(tmp_path: Path) -> None:
    """Verify <PROSIGN> tags across 256-byte file chunks, stdin, and CLI."""
    gen = MorseCodeGenerator(
        wpm=25.0,
        sample_rate=8000,
        speaker_enabled=False,
    )
    # Place '<KN>' straddling byte 256 of transmit_file's 256-char read chunk.
    prefix = "E " * 127  # 254 chars -> chunk 1 ends with 'E <K' (256 chars)
    chunked_text = f"{prefix}<KN> T"
    in_chunked = tmp_path / "chunked.txt"
    out_chunked = tmp_path / "chunked.wav"
    in_chunked.write_text(chunked_text, encoding="utf-8")
    gen.transmit_file(in_chunked, output_file=out_chunked)
    _, wav_chunked = _read_wav_float(out_chunked)
    assert wav_chunked.size == gen.synthesize_text(chunked_text).size

    # Character-by-character non-fd stdin stream with pause inside '<SK>'.
    raw_stream = PausingTextStream("TU <S", "K>")
    out_stdin = tmp_path / "stdin_prosign.wav"
    gen.transmit_stdin(
        stream=cast(TextIO, raw_stream),
        output_file=out_stdin,
        poll_interval=0.002,
    )
    _, wav_stdin = _read_wav_float(out_stdin)
    assert wav_stdin.size == gen.synthesize_text("TU <SK>").size

    # CLI --prosigns flag normalizes plain QSO words (KN, SK) from input file.
    cli_qso = tmp_path / "qso_cli.txt"
    cli_wav = tmp_path / "qso_cli.wav"
    cli_qso.write_text("W1AW DE K1ABC KN\nTU SK\n", encoding="utf-8")
    rc = main(
        [
            "--wpm",
            "25",
            "--tone",
            "650",
            "--sample-rate",
            "8000",
            "--no-speaker",
            "--prosigns",
            "--input",
            str(cli_qso),
            "--output",
            str(cli_wav),
        ]
    )
    assert rc == 0
    _, cli_samples = _read_wav_float(cli_wav)
    assert cli_samples.size == gen.synthesize_text(
        "W1AW DE K1ABC <KN>\nTU <SK>\n"
    ).size


def test_parse_qso_turns_and_party_validation() -> None:
    """Verify two-party callsign turn attribution and PartyConfig bounds."""
    qso_text = (
        "CQ CQ DE ZS6DVC ZS6DVC + K\n"
        "ZS6DVC DE N6LQR KN\n"
        "\n"
        "N6LQR DE ZS6DVC = RST 599 + N6LQR DE ZS6DVC SK\n"
        "ZS6DVC DE N6LQR = TU 73 + ZS6DVC DE N6LQR SK\n"
        "TU E E\n"
        "E E\n"
    )
    turns = parse_qso_turns(qso_text)
    assert [(t.line_index, t.party_index) for t in turns] == [
        (0, 0),
        (1, 1),
        (3, 0),
        (4, 1),
        (5, 0),
        (6, 1),
    ]
    assert all(isinstance(t, QsoTurn) for t in turns)

    with pytest.raises(ValueError, match="wpm"):
        PartyConfig(wpm=2.0)
    with pytest.raises(ValueError, match="tone_hz"):
        PartyConfig(tone_hz=0.0)
    with pytest.raises(ValueError, match="dah_ratio"):
        PartyConfig(dah_ratio=-1.0)
    with pytest.raises(ValueError, match="initial_fading_phase"):
        PartyConfig(initial_fading_phase=math.nan)

    gen = MorseCodeGenerator(sample_rate=8000, speaker_enabled=False)
    valid_p = PartyConfig(wpm=20.0, tone_hz=600.0)
    nyquist_bad = PartyConfig(wpm=20.0, tone_hz=4500.0)
    with pytest.raises(ValueError, match="tone_hz"):
        gen.synthesize_qso_with_spans("CQ", (valid_p, nyquist_bad))
    with pytest.raises(ValueError, match="turn_delays_s"):
        gen.synthesize_qso_with_spans(
            "CQ DE W1AW K\nW1AW DE K1ABC KN",
            (valid_p, valid_p),
            turn_delays_s=[0.6, 0.8],
        )
    with pytest.raises(ValueError, match="positive"):
        gen.synthesize_qso_with_spans(
            "CQ DE W1AW K\nW1AW DE K1ABC KN",
            (valid_p, valid_p),
            turn_delays_s=[0.0],
        )


def _dominant_freq_hz(samples: NDArray[np.float32], rate: int) -> float:
    """Return dominant RFFT frequency bin in Hz for a tone slice."""
    spec = np.abs(np.fft.rfft(samples))
    freqs = np.fft.rfftfreq(samples.size, d=1.0 / rate)
    return float(freqs[int(np.argmax(spec))])


def test_two_party_qso_tones_speeds_delays_and_noise(tmp_path: Path) -> None:
    """Verify 2-party tones (500-850 Hz), WPM diff, 0.5-1.0s delays & spans."""
    rate = 8000
    party_a = PartyConfig(wpm=18.0, tone_hz=525.0, dah_ratio=3.0)
    party_b = PartyConfig(wpm=22.5, tone_hz=615.0, dah_ratio=3.1)
    qso = (
        "PARIS DE W1AW K\n"
        "W1AW DE K1ABC PARIS KN\n"
        "K1ABC DE W1AW = QTH SASKATOON, SK SK\n"
    )
    delays = [0.62, 0.88]

    gen = MorseCodeGenerator(
        wpm=25.0,
        tone_hz=750.0,
        dah_ratio=2.8,
        sample_rate=rate,
        speaker_enabled=False,
    )
    audio, spans = gen.synthesize_qso_with_spans(
        qso,
        parties=(party_a, party_b),
        turn_delays_s=delays,
    )
    # Generator base settings must be restored after QSO synthesis.
    assert gen.wpm == 25.0
    assert gen.tone_hz == 750.0
    assert gen.dah_ratio == 2.8

    assert [s.text for s in spans] == [
        "PARIS",
        "DE",
        "W1AW",
        "K",
        "W1AW",
        "DE",
        "K1ABC",
        "PARIS",
        "<KN>",
        "K1ABC",
        "DE",
        "W1AW",
        "=",
        "QTH",
        "SASKATOON,",
        "SK",
        "<SK>",
    ]
    assert spans[0].party_index == 0
    assert spans[4].party_index == 1
    assert spans[9].party_index == 0
    assert spans[-1].end_sample == audio.size

    # Verify Party A vs Party B speed & dah_ratio match dedicated generators.
    ref_a = MorseCodeGenerator(
        wpm=party_a.wpm,
        tone_hz=party_a.tone_hz,
        dah_ratio=party_a.dah_ratio,
        sample_rate=rate,
        speaker_enabled=False,
    ).synthesize_text("PARIS")
    ref_b = MorseCodeGenerator(
        wpm=party_b.wpm,
        tone_hz=party_b.tone_hz,
        dah_ratio=party_b.dah_ratio,
        sample_rate=rate,
        speaker_enabled=False,
    ).synthesize_text("PARIS")
    assert (spans[0].end_sample - spans[0].start_sample) == ref_a.size
    assert (spans[7].end_sample - spans[7].start_sample) == ref_b.size
    assert ref_b.size < ref_a.size

    # Verify exact 0.62 s and 0.88 s turn-switching delays between parties.
    gap_01 = spans[4].start_sample - spans[3].end_sample
    gap_12 = spans[9].start_sample - spans[8].end_sample
    assert gap_01 == int(round(0.62 * rate))
    assert gap_12 == int(round(0.88 * rate))
    quiet_turn_gap = audio[spans[3].end_sample : spans[4].start_sample]
    assert float(np.max(np.abs(quiet_turn_gap))) == 0.0

    # Verify distinct 525 Hz vs 615 Hz carrier pitches in [500, 850] Hz.
    freq_a = _dominant_freq_hz(
        audio[spans[0].start_sample : spans[3].end_sample],
        rate,
    )
    freq_b = _dominant_freq_hz(
        audio[spans[4].start_sample : spans[8].end_sample],
        rate,
    )
    assert abs(freq_a - 525.0) < 4.0
    assert abs(freq_b - 615.0) < 4.0

    # Verify seeded random turn delays default to [0.5, 1.0] s with continuous
    # receiver white noise floor during the turn-switching silence.
    noisy_a = MorseCodeGenerator(
        sample_rate=rate,
        snr_db=10.0,
        seed=909,
        speaker_enabled=False,
    )
    noisy_audio, noisy_spans = noisy_a.synthesize_qso_with_spans(
        qso,
        parties=(party_a, party_b),
    )
    rand_gap_s = (
        noisy_spans[4].start_sample - noisy_spans[3].end_sample
    ) / float(rate)
    assert 0.5 <= rand_gap_s <= 1.0
    pause_slice = noisy_audio[
        noisy_spans[3].end_sample : noisy_spans[4].start_sample
    ]
    assert float(np.std(pause_slice)) > 0.05

    gz_path = tmp_path / "two_party.wav.gz"
    noisy_b = MorseCodeGenerator(
        sample_rate=rate,
        snr_db=10.0,
        seed=909,
        speaker_enabled=False,
    )
    tx_spans = noisy_b.transmit_qso_with_spans(
        qso,
        parties=(party_a, party_b),
        output_file=gz_path,
    )
    assert tx_spans == noisy_spans
    gz_rate, gz_samples = load_wav_mono(gz_path)
    assert gz_rate == rate
    assert gz_samples.size == noisy_audio.size
    assert float(np.max(np.abs(gz_samples - noisy_audio))) < 1e-4
