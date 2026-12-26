"""Unit tests for BN folding, INT8 W8A8 QAT, ONNX, and FPGA golden vectors."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
from torch import nn

from cw_dataset_builder import SamplerConfig, build_dataset
from cw_model import CausalCwConvGru, CausalCwTcn, ConvGruConfig, TcnConfig
from export_fpga import (
    build_int8_tcn,
    calibrate_folded_tcn,
    evaluate_int8_split,
    export_fpga_pipeline,
    export_onnx_models,
    fold_tcn_batchnorm,
)
from export_fpga import main as export_main
from train_decoder import TrainConfig, save_checkpoint, train_model


def test_bn_folding_exact_numerical_and_streaming_equivalence() -> None:
    """Verify FoldedCausalCwTcn removes BN and matches eval CausalCwTcn."""
    torch.manual_seed(77)
    cfg = TcnConfig(channels=32, dilations=(1, 2, 4, 8), dropout=0.1)
    raw = CausalCwTcn(cfg)
    raw.train()
    for _ in range(5):
        _ = raw(torch.rand((4, 80, 16)))
    for mod in raw.modules():
        if isinstance(mod, nn.BatchNorm1d):
            with torch.no_grad():
                mod.weight.uniform_(0.6, 1.5)
                mod.bias.uniform_(-0.4, 0.4)
    raw.eval()

    folded = fold_tcn_batchnorm(raw)
    bn_count = sum(
        1 for m in folded.modules() if isinstance(m, nn.BatchNorm1d)
    )
    assert bn_count == 0

    probe = torch.rand((2, 120, 16), dtype=torch.float32)
    with torch.no_grad():
        y_raw = raw(probe)
        y_folded = folded(probe)
    assert torch.allclose(y_raw, y_folded, atol=1e-5)

    # Verify flat streaming buffers match full folded forward pass.
    with torch.no_grad():
        bufs = folded.init_flat_buffers(batch_size=2)
        parts: list[torch.Tensor] = []
        cursor = 0
        for step in (3, 19, 48, 50):
            out_c, bufs = folded.forward_stream_flat(
                probe[:, cursor : cursor + step, :],
                bufs,
            )
            parts.append(out_c)
            cursor += step
        y_stream = torch.cat(parts, dim=1)
    assert torch.allclose(y_stream, y_folded, atol=1e-5)


def test_int8_bit_exact_streaming_and_onnx_validity(tmp_path: Path) -> None:
    """Verify DSP48 INT8 bounds, bit-exact chunking, and ONNX graphs."""
    torch.manual_seed(99)
    cfg = TcnConfig(channels=24, dilations=(1, 2, 4), dropout=0.0)
    raw = CausalCwTcn(cfg)
    raw.train()
    _ = raw(torch.rand((3, 64, 16)))
    folded = fold_tcn_batchnorm(raw)

    cal_batches = [torch.rand((2, 96, 16)) for _ in range(3)]
    calibrate_folded_tcn(folded, cal_batches, torch.device("cpu"))
    int8_tcn = build_int8_tcn(folded)

    assert int8_tcn.stem.weight_i8.dtype == np.int8
    assert int8_tcn.stem.bias_i32.dtype == np.int32
    assert int8_tcn.stem.mult_i16.dtype == np.int16
    assert int(np.max(int8_tcn.stem.mult_i16)) <= 32767
    assert int(np.min(int8_tcn.stem.mult_i16)) >= 1

    # Bit-exact integer equivalence between batch and chunked streaming!
    feats_f32 = np.random.default_rng(12).random(
        (1, 75, 16), dtype=np.float32
    )
    q_in = int8_tcn.quantize_input(feats_f32)
    full_logits, _, taps = int8_tcn.forward_with_taps(q_in)
    assert "stem_out_q" in taps
    assert "block_2_out_q" in taps

    state = int8_tcn.init_stream_buffers(batch_size=1)
    chunks_out: list[np.ndarray[tuple[int, int, int], np.dtype[np.int16]]] = []
    cursor = 0
    for step in (4, 13, 29, 29):
        part, state, _ = int8_tcn.forward_with_taps(
            q_in[:, cursor : cursor + step, :],
            state,
        )
        chunks_out.append(part)
        cursor += step
    stream_logits = np.concatenate(chunks_out, axis=1)
    assert np.array_equal(stream_logits, full_logits)

    fast_cpu = int8_tcn.forward_float_features(
        feats_f32,
        device=torch.device("cpu"),
    )
    assert np.array_equal(fast_cpu, full_logits)
    if torch.cuda.is_available():
        fast_gpu = int8_tcn.forward_float_features(
            feats_f32,
            device=torch.device("cuda"),
        )
        assert np.array_equal(fast_gpu, full_logits)

    # Export and check ONNX batch + streaming step graphs.
    batch_onnx, stream_onnx = export_onnx_models(folded, tmp_path / "onnx")
    b_proto = onnx.load(str(batch_onnx))
    s_proto = onnx.load(str(stream_onnx))
    onnx.checker.check_model(b_proto)
    onnx.checker.check_model(s_proto)
    op_types = {node.op_type for node in b_proto.graph.node}
    assert "BatchNormalization" not in op_types
    assert "Conv" in op_types


def test_end_to_end_qat_fpga_export_and_golden_vectors(
    tmp_path: Path,
) -> None:
    """Verify QAT fine-tuning, INT8 parity, RTL files, and golden vectors."""
    sdir = tmp_path / "samples"
    sdir.mkdir()
    for idx in range(10):
        (sdir / f"{idx:04d}_qso.txt").write_text(
            "CQ DE W1ANT K\nTU 73\n",
            encoding="utf-8",
        )
    ds_dir = tmp_path / "dataset"
    build_dataset(
        samples_dir=sdir,
        output_dir=ds_dir,
        workers=1,
        sampler_config=SamplerConfig(
            min_wpm=19.0,
            max_wpm=21.0,
            center_wpm=20.0,
            wpm_std=0.3,
            min_tone_hz=698.0,
            max_tone_hz=702.0,
            snr_min_db=16.0,
            snr_high_threshold_db=18.0,
            snr_max_db=22.0,
            fading_prob=0.0,
        ),
    )
    manifest = ds_dir / "manifest.jsonl"
    ckpt_dir = tmp_path / "ckpts"

    train_model(
        TrainConfig(
            manifest_path=manifest,
            output_dir=ckpt_dir,
            batch_size=4,
            warmup_epochs=2,
            full_epochs=24,
            learning_rate=4e-3,
            min_window_s=1.5,
            max_window_s=8.0,
            windows_per_qso=3,
            num_workers=0,
            use_amp=False,
            device="auto",
            seed=321,
        ),
        tcn_config=TcnConfig(
            channels=32,
            dilations=(1, 2, 4, 8),
            dropout=0.0,
        ),
    )

    best_ckpt = ckpt_dir / "best_model.pt"
    fpga_dir = tmp_path / "fpga_out"
    res = export_fpga_pipeline(
        checkpoint_path=best_ckpt,
        manifest_path=manifest,
        output_dir=fpga_dir,
        qat_epochs=2,
        eval_split="test",
        device_spec="auto",
    )
    assert res.cer_delta <= 0.10
    assert res.batch_onnx.is_file()
    assert res.streaming_onnx.is_file()
    assert res.weights_npz.is_file()
    assert res.c_header.is_file()
    assert res.golden_npz.is_file()

    # Verify generated C header respects 79-char line limit and valid guards.
    c_lines = res.c_header.read_text(encoding="utf-8").splitlines()
    assert "#ifndef CW_TCN_WEIGHTS_H_" in c_lines[1]
    assert all(len(ln) <= 79 for ln in c_lines)
    assert (fpga_dir / "mem" / "stem_w.mem").is_file()

    # Verify golden testbench vector archive contents.
    with np.load(res.golden_npz) as g_data:
        assert g_data["pcm16"].dtype == np.int16
        assert g_data["stft_q_i8"].dtype == np.int8
        assert g_data["logits_i16"].dtype == np.int16
        assert g_data["logits_i16"].shape[1] == 60
        assert "stem_out_q" in g_data

    summary = json.loads(
        (fpga_dir / "golden_vectors" / "golden_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert summary["num_freq_bins"] == 16
    assert summary["vocab_size"] == 60

    # Verify CLI entry point (PTQ mode --qat-epochs 0) and evaluate_int8_split.
    cli_dir = tmp_path / "fpga_cli"
    rc = export_main(
        [
            "--checkpoint",
            str(best_ckpt),
            "--manifest",
            str(manifest),
            "--output-dir",
            str(cli_dir),
            "--qat-epochs",
            "0",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    assert (cli_dir / "quantization_report.json").is_file()

    folded_check = fold_tcn_batchnorm(
        CausalCwTcn(TcnConfig(channels=16, dilations=(1, 2)))
    )
    calibrate_folded_tcn(
        folded_check, [torch.rand((1, 40, 16))], torch.device("cpu")
    )
    i8_rep = evaluate_int8_split(build_int8_tcn(folded_check), manifest)
    assert i8_rep.overall.count == 1

    # Verify non-TCN checkpoint raises TypeError.
    gru_pt = tmp_path / "gru.pt"
    save_checkpoint(
        gru_pt,
        CausalCwConvGru(
            ConvGruConfig(conv_channels=16, gru_hidden=16, gru_layers=1)
        ),
        epoch=1,
        val_loss=1.0,
        val_cer=1.0,
        val_wer=1.0,
    )
    with pytest.raises(TypeError, match="CausalCwTcn"):
        export_fpga_pipeline(gru_pt, manifest, tmp_path / "bad_out")
