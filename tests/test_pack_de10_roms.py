"""Unit tests for DE10-Lite M9K ROM packing and RTL micro-sequencer sim."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from cw_model import CausalCwTcn, TcnConfig
from export_fpga import (
    build_int8_tcn,
    calibrate_folded_tcn,
    export_golden_vectors,
    export_rtl_weights,
    fold_tcn_batchnorm,
)
from morse_generator import MorseCodeGenerator
from pack_de10_roms import (
    LayerDescriptor,
    pack_8x_i8_to_u64,
    pack_export_for_de10,
    simulate_packed_roms,
    unpack_u64_to_8x_i8,
)
from pack_de10_roms import main as pack_main
from train_decoder import parse_dilations


def test_descriptor_u128_lane_packing_and_dilation_parser() -> None:
    """Verify 128-bit descriptor bijection, 8x int8 packing, and CLI parse."""
    desc = LayerDescriptor(
        valid=1,
        is_depthwise=1,
        has_fifo=1,
        has_res=1,
        relu=1,
        is_head=0,
        src_buf=2,
        dst_buf=1,
        res_buf=2,
        in_slices=8,
        out_ch=64,
        kernel_size=5,
        dilation=64,
        shift=19,
        res_shift=15,
        res_mult=23456,
        weight_base=4321,
        bias_base=1024,
        fifo_base=512,
        fifo_depth=256,
    )
    packed = desc.to_u128()
    assert 0 < packed < (1 << 128)
    assert LayerDescriptor.from_u128(packed) == desc

    lanes = [-127, -42, -1, 0, 1, 33, 99, 127]
    u64 = pack_8x_i8_to_u64(lanes)
    assert unpack_u64_to_8x_i8(u64) == lanes

    assert parse_dilations("1,2,4,8,16,32,64") == (1, 2, 4, 8, 16, 32, 64)
    with pytest.raises(ValueError, match="empty"):
        parse_dilations(" , ")
    with pytest.raises(ValueError, match=">= 1"):
        parse_dilations("1,0,4")


def test_c64_7block_m9k_budget_and_bit_exact_rom_simulation(
    tmp_path: Path,
) -> None:
    """Verify full DE10 C=64 7-block M9K geometry and 0-bit-error ROM sim."""
    torch.manual_seed(2026)
    de10_cfg = TcnConfig(
        channels=64,
        kernel_size=5,
        dilations=(1, 2, 4, 8, 16, 32, 64),
        dropout=0.0,
    )
    model = CausalCwTcn(de10_cfg)
    model.train()
    for _ in range(4):
        _ = model(torch.rand((2, 96, 16)))
    folded = fold_tcn_batchnorm(model)
    calibrate_folded_tcn(
        folded,
        [torch.rand((2, 128, 16))],
        torch.device("cpu"),
    )
    int8_model = build_int8_tcn(folded)

    exp_dir = tmp_path / "export_de10"
    export_rtl_weights(int8_model, exp_dir)
    audio = MorseCodeGenerator(
        wpm=25.0,
        tone_hz=700.0,
        snr_db=15.0,
        sample_rate=8000,
        seed=7,
        speaker_enabled=False,
    ).synthesize_text("CQ DE W1ANT K")
    export_golden_vectors(int8_model, audio, "CQ DE W1ANT K", exp_dir)

    rom_dir = tmp_path / "rom"
    summary = pack_export_for_de10(
        export_dir=exp_dir,
        rom_dir=rom_dir,
        verify_frames=200,
    )
    assert summary.channels == 64
    assert summary.num_blocks == 7
    assert summary.num_layers == 30
    assert summary.weight_words_64b == 8560
    assert summary.bias_entries == 1912
    assert summary.fifo_slots_used == 1018
    assert summary.golden_frames_verified > 100

    # Verify CLI execution and independent simulate_packed_roms call.
    cli_rom = tmp_path / "rom_cli"
    rc = pack_main(
        [
            "--export-dir",
            str(exp_dir),
            "--rom-dir",
            str(cli_rom),
            "--verify-frames",
            "64",
        ]
    )
    assert rc == 0
    assert (cli_rom / "rom_manifest.json").is_file()

    rng_stft = np.random.default_rng(55).integers(
        0, 128, size=(1, 90, 16), dtype=np.int8
    )
    ref_logits, _, _ = int8_model.forward_with_taps(rng_stft)
    rom_logits = simulate_packed_roms(cli_rom, rng_stft[0])
    assert np.array_equal(rom_logits, ref_logits[0])

    # C=128 model must reject M9K-only packing with a clear ValueError.
    big_exp = tmp_path / "export_128"
    big_folded = fold_tcn_batchnorm(CausalCwTcn())
    calibrate_folded_tcn(
        big_folded, [torch.rand((1, 32, 16))], torch.device("cpu")
    )
    export_rtl_weights(build_int8_tcn(big_folded), big_exp)
    with pytest.raises(ValueError, match="channels in \\{8..64\\}"):
        pack_export_for_de10(export_dir=big_exp, rom_dir=tmp_path / "bad_rom")
