"""Headless unit tests for WavSpectrogram, LSTM features, and playback."""

from __future__ import annotations

import wave
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

from morse_generator import MorseCodeGenerator  # noqa: E402
from wav_spectrogram import (  # noqa: E402
    DEFAULT_HOP_MS,
    DEFAULT_WINDOW_MS,
    WavSpectrogram,
    load_wav_mono,
    main,
)


class FakeSpeakerSink:
    """In-memory speaker test double so tests never open hardware devices."""

    def __init__(self, sample_rate: int) -> None:
        self.sample_rate: int = sample_rate
        self.chunks: list[NDArray[np.float32]] = []
        self.closed: bool = False

    def write(self, samples: NDArray[np.float32]) -> None:
        """Record copies of written audio frames."""
        self.chunks.append(samples.copy())

    def close(self) -> None:
        """Mark the fake speaker sink closed."""
        self.closed = True

    def total_samples(self) -> int:
        """Return total number of samples written across all chunks."""
        return sum(int(chunk.size) for chunk in self.chunks)


def _write_test_morse_wav(
    path: Path,
    text: str = "E E",
    tone_hz: float = 800.0,
    wpm: float = 20.0,
) -> Path:
    """Generate a deterministic Morse .wav file via MorseCodeGenerator."""
    gen = MorseCodeGenerator(
        wpm=wpm,
        tone_hz=tone_hz,
        speaker_enabled=False,
        output_file=path,
    )
    gen.transmit_text(text)
    return path


def test_stft_20ms_morse_peak_and_lstm_features(tmp_path: Path) -> None:
    """Verify 20 ms STFT locates CW tone and builds (T, F) LSTM features."""
    wav_path = _write_test_morse_wav(
        tmp_path / "morse_800.wav",
        text="T T",
        tone_hz=800.0,
        wpm=15.0,
    )
    spec = WavSpectrogram(wav_path)
    assert spec.wav_path == wav_path
    assert spec.sample_rate == 44100
    assert spec.window_ms == DEFAULT_WINDOW_MS == 20.0
    assert spec.hop_ms == DEFAULT_HOP_MS == 10.0
    assert spec.play_audio is False
    assert spec.duration_seconds > 0.5

    data = spec.compute_stft()
    assert data.window_samples == 882
    assert data.hop_samples == 441
    assert float(data.frequencies_hz[0]) == 0.0
    assert float(data.frequencies_hz[-1]) <= 2000.0

    num_freqs = int(data.frequencies_hz.size)
    num_frames = int(data.times_s.size)
    assert data.power_db.shape == (num_freqs, num_frames)

    features = spec.get_lstm_features()
    assert features.dtype == np.float32
    assert features.shape == (num_frames, num_freqs)
    assert float(np.min(features)) >= 0.0
    assert float(np.max(features)) == pytest.approx(1.0, abs=1e-5)

    # Verify dominant frequency bin matches the 800 Hz Morse tone.
    peak_bin = int(np.argmax(np.max(features, axis=0)))
    peak_hz = float(data.frequencies_hz[peak_bin])
    assert abs(peak_hz - 800.0) <= 50.0

    # Active dah frames must have much higher 800 Hz feature value than gap.
    tone_track = features[:, peak_bin]
    assert float(np.max(tone_track)) > 0.95
    assert float(np.min(tone_track)) < 0.25


def test_zscore_windows_and_zero_padded_nfft(tmp_path: Path) -> None:
    """Verify z-score normalization, alternate windows, and custom n_fft."""
    wav_path = _write_test_morse_wav(tmp_path / "cw.wav", text="CQ")
    spec = WavSpectrogram(
        wav_path,
        window_ms=20.0,
        hop_ms=None,
        min_freq_hz=300.0,
        max_freq_hz=1500.0,
        n_fft=2048,
        window_fn="hamming",
        normalization="zscore",
    )
    assert spec.hop_ms == 10.0
    features = spec.get_lstm_features()
    assert abs(float(np.mean(features))) < 1e-4
    assert float(np.std(features)) == pytest.approx(1.0, rel=1e-3)

    data = spec.compute_stft()
    assert float(data.frequencies_hz[0]) >= 300.0
    assert float(data.frequencies_hz[-1]) <= 1500.0

    rect_spec = WavSpectrogram(
        wav_path,
        max_freq_hz=None,
        window_fn="rect",
    )
    rect_data = rect_spec.compute_stft()
    assert float(rect_data.frequencies_hz[-1]) == pytest.approx(22050.0)


def test_silence_and_short_wav_handling(tmp_path: Path) -> None:
    """Verify silent and sub-window WAV files produce finite features."""
    short_wav = tmp_path / "short_silent.wav"
    with wave.open(str(short_wav), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16000)
        # Only 100 zero samples (< 20 ms = 320 samples at 16 kHz)
        writer.writeframes(np.zeros(100, dtype="<i2").tobytes())

    spec = WavSpectrogram(short_wav, window_ms=20.0, top_db=60.0)
    data = spec.compute_stft()
    assert data.times_s.size == 1
    assert np.all(np.isfinite(data.power_db))
    assert np.all(data.power_db == -60.0)
    assert np.all(data.lstm_features == 0.0)


def test_pcm_bit_depths_and_stereo_downmix(tmp_path: Path) -> None:
    """Verify 8-bit, 16-bit stereo, 24-bit, and 32-bit PCM WAV loading."""
    # 8-bit unsigned mono
    wav8 = tmp_path / "pcm8.wav"
    with wave.open(str(wav8), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(1)
        writer.setframerate(8000)
        writer.writeframes(np.full(400, 128, dtype=np.uint8).tobytes())
    rate8, s8 = load_wav_mono(wav8)
    assert rate8 == 8000
    assert float(np.max(np.abs(s8))) == 0.0

    # 16-bit stereo downmix
    wav16_st = tmp_path / "stereo16.wav"
    stereo = np.column_stack(
        [
            np.full(400, 16384, dtype="<i2"),
            np.full(400, -16384, dtype="<i2"),
        ]
    )
    with wave.open(str(wav16_st), "wb") as writer:
        writer.setnchannels(2)
        writer.setsampwidth(2)
        writer.setframerate(16000)
        writer.writeframes(stereo.tobytes())
    _, s16 = load_wav_mono(wav16_st)
    assert s16.size == 400
    assert float(np.max(np.abs(s16))) == 0.0

    # 24-bit mono (+0.5 full scale = 0x400000 -> little-endian 00 00 40)
    wav24 = tmp_path / "pcm24.wav"
    with wave.open(str(wav24), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(3)
        writer.setframerate(16000)
        writer.writeframes(b"\x00\x00\x40" * 320)
    _, s24 = load_wav_mono(wav24)
    assert float(s24[0]) == pytest.approx(0.5, abs=1e-5)

    # 32-bit signed mono
    wav32 = tmp_path / "pcm32.wav"
    with wave.open(str(wav32), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(4)
        writer.setframerate(16000)
        writer.writeframes(np.full(320, 1073741824, dtype="<i4").tobytes())
    _, s32 = load_wav_mono(wav32)
    assert float(s32[0]) == pytest.approx(0.5, abs=1e-5)


def test_validation_errors(tmp_path: Path) -> None:
    """Verify invalid paths and STFT parameters raise appropriate errors."""
    with pytest.raises(FileNotFoundError):
        WavSpectrogram(tmp_path / "missing.wav")

    empty_wav = tmp_path / "empty.wav"
    with wave.open(str(empty_wav), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16000)
        writer.writeframes(b"")
    with pytest.raises(ValueError, match="no audio samples"):
        WavSpectrogram(empty_wav)

    valid_wav = _write_test_morse_wav(tmp_path / "ok.wav", text="E")
    with pytest.raises(ValueError, match="window_ms"):
        WavSpectrogram(valid_wav, window_ms=0.0)
    with pytest.raises(ValueError, match="hop_ms"):
        WavSpectrogram(valid_wav, hop_ms=-5.0)
    with pytest.raises(ValueError, match="min_freq_hz"):
        WavSpectrogram(valid_wav, min_freq_hz=-10.0)
    with pytest.raises(ValueError, match="max_freq_hz"):
        WavSpectrogram(valid_wav, min_freq_hz=1000.0, max_freq_hz=500.0)
    with pytest.raises(ValueError, match="n_fft"):
        WavSpectrogram(valid_wav, window_ms=20.0, n_fft=64)


def test_display_and_optional_speaker_playback(tmp_path: Path) -> None:
    """Verify 2D spectrogram rendering, image saving, and mocked playback."""
    wav_path = _write_test_morse_wav(tmp_path / "plot.wav", text="SOS")
    sinks: list[FakeSpeakerSink] = []

    def factory(rate: int) -> FakeSpeakerSink:
        sink = FakeSpeakerSink(rate)
        sinks.append(sink)
        return sink

    viewer = WavSpectrogram(wav_path, speaker_sink_factory=factory)
    img_out = tmp_path / "spec.png"
    fig, ax = viewer.display(show=False, save_path=img_out)
    try:
        assert img_out.is_file()
        assert img_out.stat().st_size > 0
        assert ax.get_xlabel() == "Time (s)"
        assert ax.get_ylabel() == "Frequency (Hz)"
        assert len(sinks) == 0
    finally:
        plt.close(fig)

    # Enable optional audio playback while displaying (with plt.show mocked).
    viewer.play_audio = True
    assert viewer.play_audio is True
    with patch("matplotlib.pyplot.show") as mock_show:
        fig2, _ = viewer.display(show=True)
        plt.close(fig2)
    mock_show.assert_called_once()
    assert len(sinks) == 1
    assert sinks[0].closed is True
    assert sinks[0].total_samples() == viewer.samples.size


def test_cli_entry_point_headless(tmp_path: Path) -> None:
    """Verify CLI renders and saves a spectrogram PNG headlessly."""
    wav_path = _write_test_morse_wav(tmp_path / "cli.wav", text="73")
    png_path = tmp_path / "cli_spec.png"
    rc = main(
        [
            str(wav_path),
            "--window-ms",
            "20",
            "--hop-ms",
            "10",
            "--max-freq",
            "2000",
            "--save",
            str(png_path),
            "--no-show",
        ]
    )
    assert rc == 0
    assert png_path.is_file()


def test_gzip_wav_loading_and_8khz_spectrogram(tmp_path: Path) -> None:
    """Verify load_wav_mono and WavSpectrogram read 8 kHz .wav.gz files."""
    gz_path = tmp_path / "sample_8k.wav.gz"
    gen = MorseCodeGenerator(
        wpm=35.0,
        tone_hz=700.0,
        sample_rate=8000,
        speaker_enabled=False,
        output_file=gz_path,
    )
    gen.transmit_text("CQ DE W1ANT K")

    rate, mono = load_wav_mono(gz_path)
    assert rate == 8000
    assert mono.size > 0

    viewer = WavSpectrogram(
        gz_path,
        window_ms=16.0,
        hop_ms=8.0,
        min_freq_hz=500.0,
        max_freq_hz=1000.0,
        n_fft=256,
    )
    data = viewer.compute_stft()
    assert data.sample_rate == 8000
    assert data.window_samples == 128
    assert data.hop_samples == 64

    features = viewer.get_lstm_features()
    peak_bin = int(np.argmax(np.max(features, axis=0)))
    peak_hz = float(data.frequencies_hz[peak_bin])
    assert abs(peak_hz - 700.0) <= 32.0

    png_out = tmp_path / "gz_spec.png"
    rc = main([str(gz_path), "--save", str(png_out), "--no-show"])
    assert rc == 0
    assert png_out.is_file()
