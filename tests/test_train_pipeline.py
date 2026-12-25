"""End-to-end unit tests for windowed CW dataset, trainer, and evaluator."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from cw_dataset_builder import SamplerConfig, build_dataset
from cw_model import CausalCwConvGru, ConvGruConfig, TcnConfig
from cw_torch_dataset import (
    CwWindowDataset,
    WindowDatasetConfig,
    collate_cw_batch,
)
from evaluate_decoder import evaluate_split, format_report
from evaluate_decoder import main as eval_main
from train_decoder import (
    TrainConfig,
    load_checkpoint,
    save_checkpoint,
    train_model,
)


def _create_mini_dataset(tmp_path: Path) -> Path:
    """Build a 10-file 8 kHz .wav.gz mini-dataset and return manifest path."""
    sdir = tmp_path / "samples"
    sdir.mkdir()
    phrases = [
        "CQ DE W1ANT K\nW1ANT DE K7RMO = RST 599 K\nTU 73\n",
        "CQ DE W1ANT K\nRST 599 = TU 73\n",
    ]
    for idx in range(10):
        (sdir / f"{idx:04d}_qso.txt").write_text(
            phrases[idx % 2],
            encoding="utf-8",
        )

    out_dir = tmp_path / "dataset"
    cfg = SamplerConfig(
        min_wpm=18.0,
        max_wpm=22.0,
        center_wpm=20.0,
        wpm_std=0.5,
        min_tone_hz=695.0,
        max_tone_hz=705.0,
        snr_min_db=8.0,
        snr_high_threshold_db=18.0,
        snr_max_db=24.0,
        snr_high_weight=0.75,
        fading_prob=0.5,
    )
    build_dataset(
        samples_dir=sdir,
        output_dir=out_dir,
        workers=1,
        sampler_config=cfg,
    )
    return out_dir / "manifest.jsonl"


def test_window_dataset_slicing_on_the_fly_and_collation(
    tmp_path: Path,
) -> None:
    """Verify window extraction, SNR filtering, on-the-fly synth, & collate."""
    manifest = _create_mini_dataset(tmp_path)

    ds = CwWindowDataset(
        manifest_path=manifest,
        split="train",
        dataset_config=WindowDatasetConfig(
            min_window_s=1.5,
            max_window_s=4.0,
            windows_per_qso=2,
            random_windows=True,
        ),
    )
    assert len(ds) == 16
    s0 = ds[0]
    assert s0.features.ndim == 2
    assert s0.features.shape[1] == 16
    assert s0.targets.ndim == 1
    assert s0.targets.numel() > 0

    ds.set_epoch(3)
    batch = collate_cw_batch([ds[0], ds[1], ds[2]])
    assert batch.features.shape[0] == 3
    assert batch.features.shape[2] == 16
    assert int(batch.target_lengths.sum().item()) == int(batch.targets.numel())
    assert len(batch.transcripts) == 3

    # Test two-party on-the-fly waveform synthesis and <AS>/<BK> injection.
    otf_ds = CwWindowDataset(
        manifest_path=manifest,
        split="train",
        dataset_config=WindowDatasetConfig(
            min_window_s=1.0,
            max_window_s=3.0,
            windows_per_qso=3,
            on_the_fly_prob=1.0,
        ),
    )
    otf_samples = [otf_ds[i] for i in range(len(otf_ds))]
    assert all(s.features.shape[1] == 16 for s in otf_samples)
    # Bounded window cap keeps STFT frame length safe for GPU VRAM batching.
    assert all(s.features.shape[0] <= 750 for s in otf_samples)
    assert any("<AS>" in s.transcript for s in otf_samples)
    assert any("<BK>" in s.transcript for s in otf_samples)
    as_id = otf_ds.tokenizer.symbol_to_id("<AS>")
    assert any(as_id in s.targets.tolist() for s in otf_samples)

    with pytest.raises(IndexError):
        _ = ds[999]
    with pytest.raises(ValueError, match="No manifest records"):
        CwWindowDataset(
            manifest_path=manifest,
            split="train",
            dataset_config=WindowDatasetConfig(min_snr_db=99.0),
        )
    with pytest.raises(ValueError, match="Invalid window range"):
        WindowDatasetConfig(min_window_s=10.0, max_window_s=5.0)


def test_two_stage_smoke_training_convergence_and_streaming_eval(
    tmp_path: Path,
) -> None:
    """Verify 2-stage CTC training lowers loss and decodes via streaming."""
    manifest = _create_mini_dataset(tmp_path)
    ckpt_dir = tmp_path / "ckpts"

    train_cfg = TrainConfig(
        manifest_path=manifest,
        output_dir=ckpt_dir,
        backbone="tcn",
        batch_size=4,
        warmup_epochs=4,
        full_epochs=32,
        warmup_min_snr_db=15.0,
        learning_rate=4e-3,
        min_window_s=2.0,
        max_window_s=10.0,
        windows_per_qso=4,
        num_workers=0,
        use_amp=False,
        device="auto",
        seed=123,
    )
    small_tcn = TcnConfig(
        channels=48,
        kernel_size=5,
        dilations=(1, 2, 4, 8, 16),
        dropout=0.0,
    )
    history = train_model(train_cfg, tcn_config=small_tcn)
    assert len(history) == 36
    assert history[0].stage == "warmup"
    assert history[-1].stage == "full"
    assert history[-1].train_loss < 0.35 * history[0].train_loss

    best_ckpt = ckpt_dir / "best_model.pt"
    assert best_ckpt.is_file()
    assert (ckpt_dir / "last_model.pt").is_file()
    assert (ckpt_dir / "history.json").is_file()

    restored, meta = load_checkpoint(best_ckpt, map_location="cpu")
    assert meta["backbone"] == "tcn"

    report = evaluate_split(
        model=restored,
        manifest_path=manifest,
        split="test",
        device=torch.device("cpu"),
        chunk_samples=1024,
    )
    assert report.overall.count == 1
    assert report.overall.cer < 0.25
    assert sum(m.count for m in report.by_tone_diff.values()) == 1
    rendered = format_report(report)
    assert "CW Streaming Evaluation Report" in rendered
    assert "By Tone Diff" in rendered

    json_out = tmp_path / "eval.json"
    rc = eval_main(
        [
            "--checkpoint",
            str(best_ckpt),
            "--manifest",
            str(manifest),
            "--split",
            "test",
            "--device",
            "cpu",
            "--output-json",
            str(json_out),
        ]
    )
    assert rc == 0
    parsed = json.loads(json_out.read_text(encoding="utf-8"))
    assert parsed["overall"]["count"] == 1

    # Also verify Conv-GRU checkpoint save/load round-trip.
    gru_ckpt = tmp_path / "gru.pt"
    gru = CausalCwConvGru(
        ConvGruConfig(conv_channels=16, gru_hidden=24, gru_layers=1)
    )
    save_checkpoint(
        gru_ckpt,
        gru,
        epoch=1,
        val_loss=1.2,
        val_cer=0.5,
        val_wer=0.8,
    )
    loaded_gru, gru_meta = load_checkpoint(gru_ckpt)
    assert isinstance(loaded_gru, CausalCwConvGru)
    assert gru_meta["backbone"] == "conv_gru"
