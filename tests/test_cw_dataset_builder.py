"""Unit tests for CW parameter distributions and parallel .wav.gz builder."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from cw_dataset_builder import (
    DEFAULT_BASE_SEED,
    DEFAULT_DATASET_SAMPLE_RATE,
    ParameterSampler,
    assign_split,
    build_dataset,
    discover_qso_files,
    load_manifest,
    main,
)
from wav_spectrogram import load_wav_mono


def test_parameter_sampler_determinism_and_distributions() -> None:
    """Verify deterministic per-ID draws and target parameter distributions."""
    sampler = ParameterSampler(base_seed=DEFAULT_BASE_SEED)
    assert sampler.base_seed == DEFAULT_BASE_SEED
    assert sampler.sample_for_qso(42) == ParameterSampler().sample_for_qso(42)
    assert sampler.sample_for_qso(42) != sampler.sample_for_qso(43)

    with pytest.raises(ValueError, match="qso_id"):
        sampler.sample_for_qso(-1)

    draws = [sampler.sample_for_qso(i) for i in range(10000)]
    wpms = np.array([d.wpm for d in draws], dtype=np.float64)
    tones = np.array([d.tone_hz for d in draws], dtype=np.float64)
    ratios = np.array([d.dah_ratio for d in draws], dtype=np.float64)
    snrs = np.array([d.snr_db for d in draws], dtype=np.float64)
    fades = np.array([d.fading_db for d in draws], dtype=np.float64)
    periods = np.array([d.fading_period for d in draws], dtype=np.float64)
    phases = np.array(
        [d.initial_fading_phase for d in draws], dtype=np.float64
    )

    # 1. WPM: [5, 35], centered at 20, with meaningful slow & fast tails.
    assert float(np.min(wpms)) >= 5.0
    assert float(np.max(wpms)) <= 35.0
    assert 19.5 <= float(np.median(wpms)) <= 20.5
    assert int(np.sum((wpms >= 16.0) & (wpms <= 24.0))) >= 5500
    assert int(np.sum(wpms <= 10.0)) >= 300
    assert int(np.sum(wpms >= 30.0)) >= 300

    # 2. Tone: [650, 850] Hz, mode near 700 Hz.
    assert float(np.min(tones)) >= 650.0
    assert float(np.max(tones)) <= 850.0
    assert float(np.min(tones)) < 656.0
    assert float(np.max(tones)) > 840.0
    hist, edges = np.histogram(tones, bins=10, range=(650.0, 850.0))
    mode_center = 0.5 * float(
        edges[int(np.argmax(hist))] + edges[int(np.argmax(hist)) + 1]
    )
    assert 685.0 <= mode_center <= 725.0

    # 3. Dah ratio: mostly ~3.0, occasional ~2.5 and ~3.5.
    assert float(np.min(ratios)) >= 2.35
    assert float(np.max(ratios)) <= 3.65
    frac_3 = float(np.mean((ratios >= 2.85) & (ratios <= 3.15)))
    frac_low = float(np.mean(ratios < 2.70))
    frac_high = float(np.mean(ratios > 3.30))
    assert 0.77 <= frac_3 <= 0.83
    assert 0.08 <= frac_low <= 0.12
    assert 0.08 <= frac_high <= 0.12

    # 4. SNR: [-10, 25] dB, ~70% above 15 dB.
    assert float(np.min(snrs)) >= -10.0
    assert float(np.max(snrs)) <= 25.0
    assert float(np.min(snrs)) < -8.5
    assert float(np.max(snrs)) > 24.5
    frac_high_snr = float(np.mean(snrs >= 15.0))
    assert 0.67 <= frac_high_snr <= 0.73

    # 5. Fading: 85% faded (5-10 dB, 10-20 s, random phase), 15% steady (0 dB).
    unfaded_mask = fades == 0.0
    faded_mask = ~unfaded_mask
    assert 0.13 <= float(np.mean(unfaded_mask)) <= 0.17
    assert np.all(periods[unfaded_mask] == 0.0)
    assert np.all(phases[unfaded_mask] == 0.0)
    assert float(np.min(fades[faded_mask])) >= 5.0
    assert float(np.max(fades[faded_mask])) <= 10.0
    assert float(np.min(periods[faded_mask])) >= 10.0
    assert float(np.max(periods[faded_mask])) <= 20.0
    assert float(np.max(phases[faded_mask])) > 6.0


def test_assign_split_and_discover_qso_files(tmp_path: Path) -> None:
    """Verify deterministic 80/10/10 splits and filename filtering."""
    splits = [assign_split(i) for i in range(100)]
    assert splits.count("train") == 80
    assert splits.count("val") == 10
    assert splits.count("test") == 10

    sdir = tmp_path / "samples"
    sdir.mkdir()
    for idx in range(12):
        (sdir / f"{idx:04d}_qso.txt").write_text("CQ DE W1ANT K\n")
    (sdir / "notes.txt").write_text("ignore me")

    found = discover_qso_files(sdir, start_id=3, end_id=9, limit=4)
    assert [qid for qid, _ in found] == [3, 4, 5, 6]

    with pytest.raises(FileNotFoundError):
        discover_qso_files(tmp_path / "missing")
    with pytest.raises(ValueError, match="limit"):
        discover_qso_files(sdir, limit=0)


def test_build_dataset_parallel_manifest_and_skip_existing(
    tmp_path: Path,
) -> None:
    """Verify parallel 8 kHz .wav.gz synthesis, manifest spans, and resume."""
    sdir = tmp_path / "samples"
    sdir.mkdir()
    for idx in range(10):
        (sdir / f"{idx:04d}_qso.txt").write_text(
            f"CQ DE W1A{idx}\nW1A{idx} DE K7B{idx} = RST 579 K\n",
            encoding="utf-8",
        )

    out_par = tmp_path / "ds_parallel"
    records_par = build_dataset(
        samples_dir=sdir,
        output_dir=out_par,
        sample_rate=DEFAULT_DATASET_SAMPLE_RATE,
        workers=2,
    )
    assert len(records_par) == 10

    manifest_file = out_par / "manifest.jsonl"
    assert len(load_manifest(manifest_file, split="train")) == 8
    assert len(load_manifest(manifest_file, split="val")) == 1
    assert len(load_manifest(manifest_file, split="test")) == 1

    for rec in records_par:
        gz_path = out_par / rec.audio_path
        assert gz_path.is_file()
        assert gz_path.read_bytes()[:2] == b"\x1f\x8b"
        rate, samples = load_wav_mono(gz_path)
        assert rate == 8000
        assert samples.size == rec.num_samples
        assert rec.spans[-1].end_sample == rec.num_samples
        assert math.isclose(
            rec.duration_s,
            rec.num_samples / 8000.0,
            abs_tol=1e-3,
        )

    # Sequential build produces identical audio to parallel build.
    out_seq = tmp_path / "ds_seq"
    build_dataset(
        samples_dir=sdir,
        output_dir=out_seq,
        workers=1,
        limit=2,
    )
    _, s_par0 = load_wav_mono(out_par / "train/0000_qso.wav.gz")
    _, s_seq0 = load_wav_mono(out_seq / "train/0000_qso.wav.gz")
    assert np.array_equal(s_par0, s_seq0)

    # Test --skip-existing reuses intact files and rebuilds deleted ones.
    keep_path = out_par / "train/0000_qso.wav.gz"
    drop_path = out_par / "val/0008_qso.wav.gz"
    orig_bytes_keep = keep_path.read_bytes()
    keep_path.write_bytes(b"sentinel")
    drop_path.unlink()

    resumed = build_dataset(
        samples_dir=sdir,
        output_dir=out_par,
        workers=1,
        skip_existing=True,
    )
    assert len(resumed) == 10
    assert keep_path.read_bytes() == b"sentinel"
    assert drop_path.is_file()
    assert drop_path.read_bytes()[:2] == b"\x1f\x8b"
    keep_path.write_bytes(orig_bytes_keep)


def test_cli_entry_point_and_validation_errors(tmp_path: Path) -> None:
    """Verify CLI execution and invalid argument error handling."""
    sdir = tmp_path / "samples"
    sdir.mkdir()
    for idx in range(3):
        (sdir / f"{idx:04d}_qso.txt").write_text("CQ DE TF3HR K\n")

    out_dir = tmp_path / "cli_ds"
    rc = main(
        [
            "--samples-dir",
            str(sdir),
            "--output-dir",
            str(out_dir),
            "--workers",
            "1",
            "--limit",
            "2",
        ]
    )
    assert rc == 0
    assert len(load_manifest(out_dir / "manifest.jsonl")) == 2

    with pytest.raises(ValueError, match="workers"):
        build_dataset(samples_dir=sdir, output_dir=out_dir, workers=0)
    with pytest.raises(ValueError, match="sample_rate"):
        build_dataset(samples_dir=sdir, output_dir=out_dir, sample_rate=4000)
    with pytest.raises(ValueError, match="gzip_level"):
        build_dataset(samples_dir=sdir, output_dir=out_dir, gzip_level=11)
    with pytest.raises(FileNotFoundError):
        load_manifest(tmp_path / "missing_manifest.jsonl")
