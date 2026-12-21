"""Pack INT8 CW TCN weights into DE10-Lite M9K/SDRAM/UFM tables & verify."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray

from cw_tokenizer import CwTokenizer

logger = logging.getLogger(__name__)

MAX_DE10_CHANNELS: Final[int] = 128
LANE_WIDTH: Final[int] = 8
MAX_WEIGHT_WORDS: Final[int] = 65536
BIAS_MULT_DEPTH: Final[int] = 8192
FIFO_ARENA_SLOTS: Final[int] = 2048
DESC_ROM_DEPTH: Final[int] = 64


@dataclass(frozen=True)
class LayerDescriptor:
    """128-bit micro-instruction for one TCN hardware convolution stage.

    Bit layout [127:0] (matching cw_tcn_core.sv):
      [127]     valid          (1b)
      [126]     is_depthwise   (1b)
      [125]     has_fifo       (1b)
      [124]     has_res        (1b)
      [123]     relu           (1b)
      [122]     is_head        (1b)
      [121:120] src_buf        (2b)
      [119:118] dst_buf        (2b)
      [117:116] res_buf        (2b)
      [115:111] in_slices      (5b, 1..16 for C <= 128)
      [110:103] out_ch         (8b, 1..128)
      [102:99]  kernel_size    (4b, 1..15)
      [98:90]   dilation       (9b, 1..256)
      [89:84]   shift          (6b, 0..63)
      [83:78]   res_shift      (6b, 0..63)
      [77:62]   res_mult       (16b, 0..65535)
      [61:46]   weight_base    (16b, 0..65535)
      [45:33]   bias_base      (13b, 0..8191)
      [32:21]   fifo_base      (12b, 0..4095)
      [20:9]    fifo_depth     (12b, 0..4095)
      [8:0]     reserved       (9b, 0)
    """

    valid: int
    is_depthwise: int
    has_fifo: int
    has_res: int
    relu: int
    is_head: int
    src_buf: int
    dst_buf: int
    res_buf: int
    in_slices: int
    out_ch: int
    kernel_size: int
    dilation: int
    shift: int
    res_shift: int
    res_mult: int
    weight_base: int
    bias_base: int
    fifo_base: int
    fifo_depth: int

    def to_u128(self) -> int:
        """Pack fields into a 128-bit integer matching RTL layer_desc_t."""
        word = (
            ((self.valid & 0x1) << 127)
            | ((self.is_depthwise & 0x1) << 126)
            | ((self.has_fifo & 0x1) << 125)
            | ((self.has_res & 0x1) << 124)
            | ((self.relu & 0x1) << 123)
            | ((self.is_head & 0x1) << 122)
            | ((self.src_buf & 0x3) << 120)
            | ((self.dst_buf & 0x3) << 118)
            | ((self.res_buf & 0x3) << 116)
            | ((self.in_slices & 0x1F) << 111)
            | ((self.out_ch & 0xFF) << 103)
            | ((self.kernel_size & 0xF) << 99)
            | ((self.dilation & 0x1FF) << 90)
            | ((self.shift & 0x3F) << 84)
            | ((self.res_shift & 0x3F) << 78)
            | ((self.res_mult & 0xFFFF) << 62)
            | ((self.weight_base & 0xFFFF) << 46)
            | ((self.bias_base & 0x1FFF) << 33)
            | ((self.fifo_base & 0xFFF) << 21)
            | ((self.fifo_depth & 0xFFF) << 9)
        )
        return int(word)

    @classmethod
    def from_u128(cls, word: int) -> LayerDescriptor:
        """Unpack a 128-bit integer back into a LayerDescriptor."""
        return cls(
            valid=(word >> 127) & 0x1,
            is_depthwise=(word >> 126) & 0x1,
            has_fifo=(word >> 125) & 0x1,
            has_res=(word >> 124) & 0x1,
            relu=(word >> 123) & 0x1,
            is_head=(word >> 122) & 0x1,
            src_buf=(word >> 120) & 0x3,
            dst_buf=(word >> 118) & 0x3,
            res_buf=(word >> 116) & 0x3,
            in_slices=(word >> 111) & 0x1F,
            out_ch=(word >> 103) & 0xFF,
            kernel_size=(word >> 99) & 0xF,
            dilation=(word >> 90) & 0x1FF,
            shift=(word >> 84) & 0x3F,
            res_shift=(word >> 78) & 0x3F,
            res_mult=(word >> 62) & 0xFFFF,
            weight_base=(word >> 46) & 0xFFFF,
            bias_base=(word >> 33) & 0x1FFF,
            fifo_base=(word >> 21) & 0xFFF,
            fifo_depth=(word >> 9) & 0xFFF,
        )


@dataclass(frozen=True)
class PackedRomSummary:
    """Resource usage summary for generated DE10-Lite ROM/SDRAM/UFM tables."""

    rom_dir: Path
    channels: int
    num_blocks: int
    num_layers: int
    weight_words_64b: int
    bias_entries: int
    fifo_slots_used: int
    golden_frames_verified: int


def pack_8x_i8_to_u64(vals: Sequence[int]) -> int:
    """Pack 8 signed int8 values little-endian into an unsigned 64-bit word."""
    if len(vals) != LANE_WIDTH:
        raise ValueError(f"Expected {LANE_WIDTH} int8 values, got {len(vals)}")
    acc = 0
    for lane, v in enumerate(vals):
        acc |= (int(v) & 0xFF) << (8 * lane)
    return acc


def unpack_u64_to_8x_i8(word: int) -> list[int]:
    """Unpack an unsigned 64-bit word into 8 signed int8 integers."""
    out: list[int] = []
    for lane in range(LANE_WIDTH):
        byte = (word >> (8 * lane)) & 0xFF
        out.append(byte - 256 if byte >= 128 else byte)
    return out


def _pack_dense_weights(weight_i8: NDArray[np.int8]) -> list[int]:
    """Pack (C_out, C_in, K) dense/pointwise weights into 64-bit words."""
    c_out, c_in, k_sz = weight_i8.shape
    if c_in % LANE_WIDTH != 0:
        raise ValueError(f"Dense C_in ({c_in}) must be divisible by 8")
    in_slices = c_in // LANE_WIDTH
    words: list[int] = []
    for co in range(c_out):
        for wk in range(k_sz):
            for sl in range(in_slices):
                chunk = weight_i8[
                    co, sl * LANE_WIDTH : (sl + 1) * LANE_WIDTH, wk
                ]
                words.append(pack_8x_i8_to_u64(chunk.tolist()))
    return words


def _pack_depthwise_weights(weight_i8: NDArray[np.int8]) -> list[int]:
    """Pack (C, 1, K) depthwise weights into 8-channel 64-bit lane words."""
    ch, grp_in, k_sz = weight_i8.shape
    if grp_in != 1 or ch % LANE_WIDTH != 0:
        raise ValueError(
            f"Expected depthwise shape (8*N, 1, K), got {weight_i8.shape}"
        )
    slices = ch // LANE_WIDTH
    words: list[int] = []
    for sl in range(slices):
        for wk in range(k_sz):
            chunk = weight_i8[sl * LANE_WIDTH : (sl + 1) * LANE_WIDTH, 0, wk]
            words.append(pack_8x_i8_to_u64(chunk.tolist()))
    return words


@dataclass
class _RomAccumulator:
    """Mutable builder accumulating unified weight, bias, mult, and FIFOs."""

    weight_words: list[int]
    biases: list[int]
    mults: list[int]
    descriptors: list[LayerDescriptor]
    fifo_cursor: int = 0

    def add_layer(
        self,
        weight_i8: NDArray[np.int8],
        bias_i32: NDArray[np.int32],
        mult_i16: NDArray[np.int16],
        shift: int,
        dilation: int,
        is_depthwise: bool,
        src_buf: int,
        dst_buf: int,
        relu: bool,
        is_head: bool = False,
        has_res: bool = False,
        res_buf: int = 0,
        res_mult: int = 0,
        res_shift: int = 8,
    ) -> None:
        """Append one convolution layer to unified tables and descriptors."""
        w_base = len(self.weight_words)
        b_base = len(self.biases)

        if is_depthwise:
            packed_w = _pack_depthwise_weights(weight_i8)
            in_ch = int(weight_i8.shape[0])
        else:
            packed_w = _pack_dense_weights(weight_i8)
            in_ch = int(weight_i8.shape[1])

        out_ch = int(weight_i8.shape[0])
        k_sz = int(weight_i8.shape[2])
        pad_len = (k_sz - 1) * dilation
        has_fifo = 1 if pad_len > 0 else 0
        f_base = self.fifo_cursor if has_fifo else 0
        f_depth = pad_len if has_fifo else 0
        self.fifo_cursor += f_depth

        self.weight_words.extend(packed_w)
        self.biases.extend(int(v) for v in bias_i32.reshape(-1))
        self.mults.extend(int(v) for v in mult_i16.reshape(-1))

        self.descriptors.append(
            LayerDescriptor(
                valid=1,
                is_depthwise=int(is_depthwise),
                has_fifo=has_fifo,
                has_res=int(has_res),
                relu=int(relu),
                is_head=int(is_head),
                src_buf=src_buf,
                dst_buf=dst_buf,
                res_buf=res_buf,
                in_slices=in_ch // LANE_WIDTH,
                out_ch=out_ch,
                kernel_size=k_sz,
                dilation=dilation,
                shift=shift,
                res_shift=res_shift,
                res_mult=res_mult,
                weight_base=w_base,
                bias_base=b_base,
                fifo_base=f_base,
                fifo_depth=f_depth,
            )
        )


def _infer_dilations(
    npz_data: np.lib.npyio.NpzFile,
    explicit: Sequence[int] | None,
) -> tuple[int, ...]:
    """Determine block dilations from argument or block count powers of 2."""
    res_mults = npz_data["block_res_mult_i16"]
    n_blocks = int(res_mults.shape[0])
    if explicit is not None:
        if len(explicit) != n_blocks:
            raise ValueError(
                f"Expected {n_blocks} dilations, got {len(explicit)}"
            )
        return tuple(int(d) for d in explicit)
    if "dilations_i32" in npz_data:
        return tuple(int(d) for d in npz_data["dilations_i32"].reshape(-1))
    return tuple(1 << i for i in range(n_blocks))


def _write_fixed_hex(
    path: Path,
    values: Sequence[int],
    depth: int,
    hex_digits: int,
) -> None:
    """Write zero-padded fixed-depth hexadecimal ROM file for $readmemh."""
    if len(values) > depth:
        raise ValueError(
            f"{path.name} overflow: {len(values)} entries > capacity {depth}"
        )
    mask = (1 << (4 * hex_digits)) - 1
    lines = [f"{int(v) & mask:0{hex_digits}x}" for v in values]
    zero_line = "0" * hex_digits
    lines.extend([zero_line] * (depth - len(values)))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


UFM_MAGIC_U32: Final[int] = 0x43573132  # "CW12"
UFM_HASH_INIT_U32: Final[int] = 0x811C9DC5


def compute_ufm_hash_u32(payload_words_32b: Sequence[int]) -> int:
    """Compute 32-bit rotate-left-1 XOR checksum matching RTL loader."""
    acc = UFM_HASH_INIT_U32
    for raw in payload_words_32b:
        w32 = int(raw) & 0xFFFFFFFF
        acc = (((acc << 1) | (acc >> 31)) & 0xFFFFFFFF) ^ w32
    return acc


def _build_ufm_image_words(
    weight_words_64b: Sequence[int],
    biases_i32: Sequence[int],
    mults_i16: Sequence[int],
    desc_u128: Sequence[int],
) -> tuple[list[int], int]:
    """Assemble self-describing 32-bit UFM boot image and payload checksum.

    Layout (32-bit words):
      [0]                   UFM_MAGIC_U32 (0x43573132 = "CW12")
      [1]                   N_w64 (number of 64-bit weight words)
      [2]                   N_bm  (number of active bias/mult channels)
      [3]                   32-bit rotate-XOR hash over payload [4 .. end-1]
      [4 .. 4+2*N_w64-1]    SDRAM Bank 0 weights (lo32, hi32 per 64b word)
      [.. + N_bm]           M9K bias_rom entries (32-bit signed)
      [.. + N_bm]           M9K mult_rom entries (zero-extended 16-bit)
      [.. + 64*4]           All 64 x 128-bit M9K desc_rom slots (incl 0s)
    """
    payload: list[int] = []
    for w64 in weight_words_64b:
        val = int(w64) & 0xFFFFFFFFFFFFFFFF
        payload.append(val & 0xFFFFFFFF)
        payload.append((val >> 32) & 0xFFFFFFFF)

    for b32 in biases_i32:
        payload.append(int(b32) & 0xFFFFFFFF)

    for m16 in mults_i16:
        payload.append(int(m16) & 0xFFFF)

    padded_descs = list(desc_u128) + [0] * (DESC_ROM_DEPTH - len(desc_u128))
    for d128 in padded_descs[:DESC_ROM_DEPTH]:
        dval = int(d128)
        payload.append(dval & 0xFFFFFFFF)
        payload.append((dval >> 32) & 0xFFFFFFFF)
        payload.append((dval >> 64) & 0xFFFFFFFF)
        payload.append((dval >> 96) & 0xFFFFFFFF)

    digest = compute_ufm_hash_u32(payload)
    header = [
        UFM_MAGIC_U32,
        len(weight_words_64b),
        len(biases_i32),
        digest,
    ]
    return header + payload, digest


def _write_weight_images(
    out: Path,
    weight_words_64b: Sequence[int],
    biases_i32: Sequence[int],
    mults_i16: Sequence[int],
    desc_u128: Sequence[int],
) -> tuple[int, int]:
    """Emit 64b weights, 16b SDRAM image, and unified 32b UFM .mif/.hex."""
    n64 = len(weight_words_64b)
    _write_fixed_hex(out / "weights_64b.hex", weight_words_64b, n64, 16)

    halfwords_16b: list[int] = []
    for w64 in weight_words_64b:
        val = int(w64) & 0xFFFFFFFFFFFFFFFF
        halfwords_16b.append(val & 0xFFFF)
        halfwords_16b.append((val >> 16) & 0xFFFF)
        halfwords_16b.append((val >> 32) & 0xFFFF)
        halfwords_16b.append((val >> 48) & 0xFFFF)

    _write_fixed_hex(
        out / "weights_sdram_16b.hex",
        halfwords_16b,
        len(halfwords_16b),
        4,
    )

    ufm_words, digest = _build_ufm_image_words(
        weight_words_64b,
        biases_i32,
        mults_i16,
        desc_u128,
    )
    _write_fixed_hex(
        out / "weights_ufm_32b.hex",
        ufm_words,
        len(ufm_words),
        8,
    )

    mif_lines = [
        "WIDTH=32;",
        f"DEPTH={len(ufm_words)};",
        "ADDRESS_RADIX=HEX;",
        "DATA_RADIX=HEX;",
        "CONTENT BEGIN",
    ]
    for addr, w32 in enumerate(ufm_words):
        mif_lines.append(f"    {addr:05X} : {w32:08X};")
    mif_lines.append("END;")
    (out / "weights_ufm_32b.mif").write_text(
        "\n".join(mif_lines) + "\n",
        encoding="utf-8",
    )
    return len(ufm_words), digest


def _read_hex_ints(path: Path, signed_bits: int | None = None) -> list[int]:
    """Parse a hexadecimal .hex file back into Python integers."""
    raw = [
        int(ln.strip(), 16)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    if signed_bits is None:
        return raw
    half = 1 << (signed_bits - 1)
    full = 1 << signed_bits
    return [v - full if v >= half else v for v in raw]


def _requant_scalar(
    acc: int,
    mult: int,
    shift: int,
    relu: bool,
    is_head: bool,
) -> int:
    """Execute exact DSP48 dyadic multiply-round-shift and clamp."""
    req = (acc * mult + (1 << (shift - 1))) >> shift
    if relu and req < 0:
        req = 0
    if is_head:
        return min(max(req, -32768), 32767)
    lo = 0 if relu else -127
    return min(max(req, lo), 127)


def _get_tap_vector(
    wk: int,
    desc: LayerDescriptor,
    cur_in: list[int],
    arena: list[list[int]],
    wp: int,
) -> list[int]:
    """Fetch causal lag tap from current vector or circular FIFO arena."""
    lag = (desc.kernel_size - 1 - wk) * desc.dilation
    if lag == 0:
        return cur_in
    offset = (wp + desc.fifo_depth - lag) % desc.fifo_depth
    return arena[desc.fifo_base + offset]


def _exec_depthwise_step(
    desc: LayerDescriptor,
    cur_in: list[int],
    arena: list[list[int]],
    wp: int,
    weights_64b: Sequence[int],
    biases_i32: Sequence[int],
    mults_i16: Sequence[int],
) -> list[int]:
    """Execute 8-lane parallel depthwise convolution step."""
    next_dst = [0] * MAX_DE10_CHANNELS
    w_idx = desc.weight_base
    for sl in range(desc.in_slices):
        base_c = sl * LANE_WIDTH
        accs = [
            biases_i32[desc.bias_base + base_c + ln]
            for ln in range(LANE_WIDTH)
        ]
        for wk in range(desc.kernel_size):
            w_lanes = unpack_u64_to_8x_i8(weights_64b[w_idx])
            w_idx += 1
            x_vec = _get_tap_vector(wk, desc, cur_in, arena, wp)
            for ln in range(LANE_WIDTH):
                accs[ln] += w_lanes[ln] * x_vec[base_c + ln]
        for ln in range(LANE_WIDTH):
            ch = base_c + ln
            next_dst[ch] = _requant_scalar(
                accs[ln],
                mults_i16[desc.bias_base + ch],
                desc.shift,
                bool(desc.relu),
                False,
            )
    return next_dst


def _apply_residual_and_clamp(
    val: int,
    res_sample: int,
    desc: LayerDescriptor,
) -> int:
    """Add dyadically scaled residual skip sample and clamp to INT8."""
    r_bias = 1 << (desc.res_shift - 1)
    r_scaled = (res_sample * desc.res_mult + r_bias) >> desc.res_shift
    summed = val + r_scaled
    if desc.relu and summed < 0:
        summed = 0
    return min(max(summed, 0 if desc.relu else -127), 127)


def _exec_dense_step(
    desc: LayerDescriptor,
    cur_in: list[int],
    res_in: list[int],
    arena: list[list[int]],
    wp: int,
    weights_64b: Sequence[int],
    biases_i32: Sequence[int],
    mults_i16: Sequence[int],
) -> tuple[list[int], list[int]]:
    """Execute 8-lane dot-product dense/pointwise/head convolution step."""
    head_logits: list[int] = []
    next_dst = [0] * MAX_DE10_CHANNELS
    w_idx = desc.weight_base
    pre_relu = bool(desc.relu) and not bool(desc.has_res)

    for co in range(desc.out_ch):
        acc = biases_i32[desc.bias_base + co]
        for wk in range(desc.kernel_size):
            x_vec = _get_tap_vector(wk, desc, cur_in, arena, wp)
            for sl in range(desc.in_slices):
                w_lanes = unpack_u64_to_8x_i8(weights_64b[w_idx])
                w_idx += 1
                base_c = sl * LANE_WIDTH
                for ln in range(LANE_WIDTH):
                    acc += w_lanes[ln] * x_vec[base_c + ln]
        val = _requant_scalar(
            acc,
            mults_i16[desc.bias_base + co],
            desc.shift,
            pre_relu,
            bool(desc.is_head),
        )
        if desc.has_res:
            val = _apply_residual_and_clamp(val, res_in[co], desc)
        if desc.is_head:
            head_logits.append(val)
        else:
            next_dst[co] = val
    return next_dst, head_logits


def _exec_layer_step(
    desc: LayerDescriptor,
    vbufs: list[list[int]],
    arena: list[list[int]],
    wr_ptrs: dict[int, int],
    weights_64b: Sequence[int],
    biases_i32: Sequence[int],
    mults_i16: Sequence[int],
) -> list[int]:
    """Execute one 128-bit LayerDescriptor on the virtual DE10 datapath."""
    cur_in = list(vbufs[desc.src_buf])
    res_in = list(vbufs[desc.res_buf])
    wp = wr_ptrs.get(desc.fifo_base, 0)

    if desc.is_depthwise:
        next_dst = _exec_depthwise_step(
            desc, cur_in, arena, wp, weights_64b, biases_i32, mults_i16
        )
        head_logits: list[int] = []
    else:
        next_dst, head_logits = _exec_dense_step(
            desc,
            cur_in,
            res_in,
            arena,
            wp,
            weights_64b,
            biases_i32,
            mults_i16,
        )

    if desc.has_fifo:
        arena[desc.fifo_base + wp] = cur_in
        wr_ptrs[desc.fifo_base] = (wp + 1) % desc.fifo_depth

    if not desc.is_head:
        vbufs[desc.dst_buf] = next_dst
    return head_logits


def simulate_packed_roms(
    rom_dir: str | Path,
    stft_q_i8: NDArray[np.int8],
) -> NDArray[np.int16]:
    """Bit-simulate DE10-Lite RTL micro-sequencer using ONLY packed files."""
    rdir = Path(rom_dir)
    weights_64b = _read_hex_ints(rdir / "weights_64b.hex")
    biases_i32 = _read_hex_ints(rdir / "bias_i32.hex", signed_bits=32)
    mults_i16 = _read_hex_ints(rdir / "mult_i16.hex", signed_bits=16)
    desc_words = _read_hex_ints(rdir / "layer_desc.hex")
    descs = [
        LayerDescriptor.from_u128(w)
        for w in desc_words
        if ((w >> 127) & 0x1) == 1
    ]

    arena: list[list[int]] = [
        [0] * MAX_DE10_CHANNELS for _ in range(FIFO_ARENA_SLOTS)
    ]
    wr_ptrs: dict[int, int] = {}
    vbufs: list[list[int]] = [[0] * MAX_DE10_CHANNELS for _ in range(3)]

    num_frames = int(stft_q_i8.shape[0])
    in_bins = int(stft_q_i8.shape[1])
    out_logits: list[list[int]] = []

    for t in range(num_frames):
        frame_vec = [0] * MAX_DE10_CHANNELS
        for b in range(in_bins):
            frame_vec[b] = int(stft_q_i8[t, b])
        vbufs[0] = frame_vec

        head_out: list[int] = []
        for desc in descs:
            res = _exec_layer_step(
                desc,
                vbufs,
                arena,
                wr_ptrs,
                weights_64b,
                biases_i32,
                mults_i16,
            )
            if desc.is_head:
                head_out = res
        out_logits.append(head_out)

    return np.asarray(out_logits, dtype=np.int16)


def _export_golden_files(
    exp: Path,
    out: Path,
    verify_frames: int,
) -> tuple[int, str]:
    """Bit-verify packed ROMs against golden_vectors.npz and emit hex files."""
    golden_path = exp / "golden_vectors" / "golden_vectors.npz"
    if not golden_path.is_file() or verify_frames <= 0:
        return 0, ""

    with np.load(golden_path) as g_npz:
        stft_q = g_npz["stft_q_i8"][:verify_frames]
        ref_logits = g_npz["logits_i16"][:verify_frames]
        pcm_need = 128 + max(0, int(stft_q.shape[0]) - 1) * 64
        pcm16_slice = (
            g_npz["pcm16"][:pcm_need]
            if "pcm16" in g_npz
            else np.zeros(0, dtype=np.int16)
        )

    sim_logits = simulate_packed_roms(out, stft_q)
    if not np.array_equal(sim_logits, ref_logits):
        max_err = int(np.max(np.abs(sim_logits - ref_logits)))
        raise RuntimeError(
            f"ROM simulation mismatch against golden logits: max_err={max_err}"
        )

    verified_n = int(stft_q.shape[0])
    if pcm16_slice.size > 0:
        pcm_vals = [int(v) & 0xFFFF for v in pcm16_slice]
        _write_fixed_hex(out / "golden_pcm16.hex", pcm_vals, len(pcm_vals), 4)

    stft_words: list[int] = []
    for t in range(verified_n):
        row = [int(v) for v in stft_q[t]]
        stft_words.append(pack_8x_i8_to_u64(row[:8]))
        stft_words.append(pack_8x_i8_to_u64(row[8:16]))
    _write_fixed_hex(
        out / "golden_stft_64b.hex", stft_words, len(stft_words), 16
    )

    best_ids = np.argmax(ref_logits, axis=1).astype(int).tolist()
    _write_fixed_hex(out / "golden_argmax_u8.hex", best_ids, len(best_ids), 2)
    decoded_slice = CwTokenizer().decode_ctc_ids(best_ids)
    return verified_n, decoded_slice


def pack_export_for_de10(
    export_dir: str | Path = "fpga_export",
    rom_dir: str | Path = "de10/rom",
    dilations: Sequence[int] | None = None,
    verify_frames: int = 512,
) -> PackedRomSummary:
    """Pack exported weights_int8.npz into DE10 ROM/SDRAM/UFM files."""
    exp = Path(export_dir)
    out = Path(rom_dir)
    out.mkdir(parents=True, exist_ok=True)

    with np.load(exp / "weights_int8.npz") as w_npz:
        stem_w = w_npz["stem_weight_i8"]
        channels = int(stem_w.shape[0])
        if (
            channels < LANE_WIDTH
            or channels > MAX_DE10_CHANNELS
            or channels % LANE_WIDTH != 0
        ):
            raise ValueError(
                f"DE10 packer requires channels in {{8..{MAX_DE10_CHANNELS}}} "
                f"step 8, got {channels}"
            )
        dils = _infer_dilations(w_npz, dilations)
        acc = _RomAccumulator([], [], [], [])

        acc.add_layer(
            weight_i8=stem_w,
            bias_i32=w_npz["stem_bias_i32"],
            mult_i16=w_npz["stem_mult_i16"],
            shift=int(w_npz["stem_shift"][0]),
            dilation=1,
            is_depthwise=False,
            src_buf=0,
            dst_buf=2,
            relu=True,
        )

        res_mults = w_npz["block_res_mult_i16"]
        res_shifts = w_npz["block_res_shift_i32"]
        for idx, dil in enumerate(dils):
            acc.add_layer(
                weight_i8=w_npz[f"b{idx}_u1_dw_weight_i8"],
                bias_i32=w_npz[f"b{idx}_u1_dw_bias_i32"],
                mult_i16=w_npz[f"b{idx}_u1_dw_mult_i16"],
                shift=int(w_npz[f"b{idx}_u1_dw_shift"][0]),
                dilation=dil,
                is_depthwise=True,
                src_buf=2,
                dst_buf=0,
                relu=True,
            )
            acc.add_layer(
                weight_i8=w_npz[f"b{idx}_u1_pw_weight_i8"],
                bias_i32=w_npz[f"b{idx}_u1_pw_bias_i32"],
                mult_i16=w_npz[f"b{idx}_u1_pw_mult_i16"],
                shift=int(w_npz[f"b{idx}_u1_pw_shift"][0]),
                dilation=1,
                is_depthwise=False,
                src_buf=0,
                dst_buf=1,
                relu=True,
            )
            acc.add_layer(
                weight_i8=w_npz[f"b{idx}_u2_dw_weight_i8"],
                bias_i32=w_npz[f"b{idx}_u2_dw_bias_i32"],
                mult_i16=w_npz[f"b{idx}_u2_dw_mult_i16"],
                shift=int(w_npz[f"b{idx}_u2_dw_shift"][0]),
                dilation=dil,
                is_depthwise=True,
                src_buf=1,
                dst_buf=0,
                relu=True,
            )
            acc.add_layer(
                weight_i8=w_npz[f"b{idx}_u2_pw_weight_i8"],
                bias_i32=w_npz[f"b{idx}_u2_pw_bias_i32"],
                mult_i16=w_npz[f"b{idx}_u2_pw_mult_i16"],
                shift=int(w_npz[f"b{idx}_u2_pw_shift"][0]),
                dilation=1,
                is_depthwise=False,
                src_buf=0,
                dst_buf=2,
                relu=True,
                has_res=True,
                res_buf=2,
                res_mult=int(res_mults[idx]),
                res_shift=int(res_shifts[idx]),
            )

        acc.add_layer(
            weight_i8=w_npz["head_weight_i8"],
            bias_i32=w_npz["head_bias_i32"],
            mult_i16=w_npz["head_mult_i16"],
            shift=int(w_npz["head_shift"][0]),
            dilation=1,
            is_depthwise=False,
            src_buf=2,
            dst_buf=0,
            relu=False,
            is_head=True,
        )

    if len(acc.weight_words) > MAX_WEIGHT_WORDS:
        raise ValueError(
            f"Weight words {len(acc.weight_words)} > {MAX_WEIGHT_WORDS}"
        )
    if acc.fifo_cursor > FIFO_ARENA_SLOTS:
        raise ValueError(f"FIFO slots {acc.fifo_cursor} > {FIFO_ARENA_SLOTS}")
    if len(acc.descriptors) >= DESC_ROM_DEPTH:
        raise ValueError(
            f"Layers {len(acc.descriptors)} >= {DESC_ROM_DEPTH} "
            "(need >=1 zero sentinel slot)"
        )

    desc_u128 = [d.to_u128() for d in acc.descriptors]
    ufm_words_n, ufm_hash = _write_weight_images(
        out,
        acc.weight_words,
        acc.biases,
        acc.mults,
        desc_u128,
    )
    _write_fixed_hex(out / "bias_i32.hex", acc.biases, BIAS_MULT_DEPTH, 8)
    _write_fixed_hex(out / "mult_i16.hex", acc.mults, BIAS_MULT_DEPTH, 4)
    _write_fixed_hex(out / "layer_desc.hex", desc_u128, DESC_ROM_DEPTH, 32)

    verified_n, decoded_slice = _export_golden_files(exp, out, verify_frames)

    meta = {
        "channels": channels,
        "dilations": list(dils),
        "num_layers": len(acc.descriptors),
        "weight_words_64b": len(acc.weight_words),
        "weight_halfwords_16b": 4 * len(acc.weight_words),
        "ufm_total_words_32b": ufm_words_n,
        "ufm_model_hash_hex": f"{ufm_hash:08x}",
        "bias_entries": len(acc.biases),
        "fifo_slots_used": acc.fifo_cursor,
        "golden_frames_verified": verified_n,
        "golden_slice_decoded": decoded_slice,
    }
    (out / "rom_manifest.json").write_text(
        json.dumps(meta, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info(
        "Packed DE10 C=%d ROMs: %d layers, %d/%d weight words, "
        "%d/%d FIFO slots (%d golden frames bit-exact).",
        channels,
        len(acc.descriptors),
        len(acc.weight_words),
        MAX_WEIGHT_WORDS,
        acc.fifo_cursor,
        FIFO_ARENA_SLOTS,
        verified_n,
    )
    return PackedRomSummary(
        rom_dir=out,
        channels=channels,
        num_blocks=len(dils),
        num_layers=len(acc.descriptors),
        weight_words_64b=len(acc.weight_words),
        bias_entries=len(acc.biases),
        fifo_slots_used=acc.fifo_cursor,
        golden_frames_verified=verified_n,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for DE10-Lite ROM/SDRAM/UFM packing."""
    parser = argparse.ArgumentParser(
        description="Pack exported INT8 TCN weights into DE10-Lite ROMs."
    )
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=Path("fpga_export"),
        help="Input export_fpga directory (default: fpga_export).",
    )
    parser.add_argument(
        "--rom-dir",
        type=Path,
        default=Path("de10/rom"),
        help="Output .hex/.mif ROM directory (default: de10/rom).",
    )
    parser.add_argument(
        "--verify-frames",
        type=int,
        default=512,
        help="Golden frames to bit-verify in Python RTL simulator.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for DE10-Lite ROM/SDRAM/UFM generation."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    args = build_arg_parser().parse_args(argv)
    pack_export_for_de10(
        export_dir=args.export_dir,
        rom_dir=args.rom_dir,
        verify_frames=args.verify_frames,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
