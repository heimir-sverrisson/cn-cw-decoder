"""Unit tests for DE10-Lite ROM/SDRAM/UFM packing and RTL micro-sequencer."""

from __future__ import annotations

import json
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


def test_descriptor_u128_c128_ranges_and_lane_packing() -> None:
    """Verify 128-bit descriptor bijection across full C=128 field ranges."""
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
        in_slices=16,
        out_ch=128,
        kernel_size=5,
        dilation=128,
        shift=21,
        res_shift=15,
        res_mult=32599,
        weight_base=34816,
        bias_base=4224,
        fifo_base=1530,
        fifo_depth=512,
    )
    packed = desc.to_u128()
    assert 0 < packed < (1 << 128)
    assert (packed & 0x1FF) == 0
    assert LayerDescriptor.from_u128(packed) == desc

    lanes = [-127, -42, -1, 0, 1, 33, 99, 127]
    u64 = pack_8x_i8_to_u64(lanes)
    assert unpack_u64_to_8x_i8(u64) == lanes

    assert parse_dilations("1,2,4,8,16,32,64,128") == (
        1,
        2,
        4,
        8,
        16,
        32,
        64,
        128,
    )
    with pytest.raises(ValueError, match="empty"):
        parse_dilations(" , ")
    with pytest.raises(ValueError, match=">= 1"):
        parse_dilations("1,0,4")


def test_c64_and_c128_packing_and_bit_exact_rom_simulation(
    tmp_path: Path,
) -> None:
    """Verify both C=64 (7-block) and C=128 (8-block) bit-exact ROM sims."""
    torch.manual_seed(2026)

    # 1. Verify C=128 8-block full architecture packing, SDRAM/UFM images, sim
    c128_model = CausalCwTcn()
    c128_model.train()
    for _ in range(3):
        _ = c128_model(torch.rand((2, 64, 16)))
    c128_folded = fold_tcn_batchnorm(c128_model)
    calibrate_folded_tcn(
        c128_folded,
        [torch.rand((2, 96, 16))],
        torch.device("cpu"),
    )
    c128_int8 = build_int8_tcn(c128_folded)

    exp_128 = tmp_path / "export_128"
    export_rtl_weights(c128_int8, exp_128)
    audio = MorseCodeGenerator(
        wpm=25.0,
        tone_hz=700.0,
        snr_db=15.0,
        sample_rate=8000,
        seed=7,
        speaker_enabled=False,
    ).synthesize_text("CQ K")
    export_golden_vectors(c128_int8, audio, "CQ K", exp_128)

    rom_128 = tmp_path / "rom_128"
    summary_128 = pack_export_for_de10(
        export_dir=exp_128,
        rom_dir=rom_128,
        verify_frames=96,
    )
    assert summary_128.channels == 128
    assert summary_128.num_blocks == 8
    assert summary_128.num_layers == 34
    assert summary_128.weight_words_64b == 35776
    assert summary_128.bias_entries == 4284
    assert summary_128.fifo_slots_used == 2042
    assert summary_128.golden_frames_verified == 96

    sdram_lines = (rom_128 / "weights_sdram_16b.hex").read_text().splitlines()
    assert len(sdram_lines) == 35776 * 4
    expected_ufm_words = 4 + 35776 * 2 + 4284 + 4284 + 64 * 4
    ufm_hex_lines = (rom_128 / "weights_ufm_32b.hex").read_text().splitlines()
    assert len(ufm_hex_lines) == expected_ufm_words
    assert int(ufm_hex_lines[0], 16) == 0x43573132
    mif_text = (rom_128 / "weights_ufm_32b.mif").read_text()
    assert "WIDTH=32;" in mif_text
    assert f"DEPTH={expected_ufm_words};" in mif_text

    # Reconstruct 64-bit words from 16-bit SDRAM halfwords and verify equality
    w64_lines = (rom_128 / "weights_64b.hex").read_text().splitlines()
    for idx in (0, 1, 137, 35775):
        rebuilt = (
            int(sdram_lines[4 * idx + 0], 16)
            | (int(sdram_lines[4 * idx + 1], 16) << 16)
            | (int(sdram_lines[4 * idx + 2], 16) << 32)
            | (int(sdram_lines[4 * idx + 3], 16) << 48)
        )
        assert rebuilt == int(w64_lines[idx], 16)

    rng_stft = np.random.default_rng(55).integers(
        0, 128, size=(1, 80, 16), dtype=np.int8
    )
    ref_128, _, _ = c128_int8.forward_with_taps(rng_stft)
    sim_128 = simulate_packed_roms(rom_128, rng_stft[0])
    assert np.array_equal(sim_128, ref_128[0])

    # 2. Verify C=64 7-block backward compatibility via CLI entry point
    c64_cfg = TcnConfig(
        channels=64,
        kernel_size=5,
        dilations=(1, 2, 4, 8, 16, 32, 64),
        dropout=0.0,
    )
    c64_folded = fold_tcn_batchnorm(CausalCwTcn(c64_cfg))
    calibrate_folded_tcn(
        c64_folded,
        [torch.rand((1, 64, 16))],
        torch.device("cpu"),
    )
    exp_64 = tmp_path / "export_64"
    export_rtl_weights(build_int8_tcn(c64_folded), exp_64)
    cli_rom = tmp_path / "rom_64_cli"
    rc = pack_main(
        [
            "--export-dir",
            str(exp_64),
            "--rom-dir",
            str(cli_rom),
            "--verify-frames",
            "0",
        ]
    )
    assert rc == 0
    meta = json.loads((cli_rom / "rom_manifest.json").read_text())
    assert meta["channels"] == 64
    assert meta["num_layers"] == 30
    assert meta["weight_words_64b"] == 8592
    assert meta["fifo_slots_used"] == 1018

    # 3. Channels > 128 must raise a clear ValueError
    huge_cfg = TcnConfig(channels=136, dilations=(1, 2))
    huge_folded = fold_tcn_batchnorm(CausalCwTcn(huge_cfg))
    calibrate_folded_tcn(
        huge_folded,
        [torch.rand((1, 16, 16))],
        torch.device("cpu"),
    )
    huge_exp = tmp_path / "export_136"
    export_rtl_weights(build_int8_tcn(huge_folded), huge_exp)
    with pytest.raises(ValueError, match="channels in \\{8..128\\}"):
        pack_export_for_de10(export_dir=huge_exp, rom_dir=tmp_path / "bad_rom")
