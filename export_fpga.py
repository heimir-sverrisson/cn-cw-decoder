"""BN folding, INT8 W8A8 QAT/PTQ, ONNX export, and FPGA golden vectors."""

from __future__ import annotations

import argparse
import json
import logging
import math
import warnings
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, cast

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.utils.data import DataLoader

from cw_dataset_builder import SplitName, load_manifest
from cw_features import StreamingCwFrontend
from cw_model import (
    CausalConv1d,
    CausalCwTcn,
    CausalSepConvUnit,
    CausalTcnBlock,
    TcnConfig,
)
from cw_tokenizer import (
    BLANK_ID,
    CwTokenizer,
    StreamingCtcDecoder,
    accumulate_error_stats,
)
from cw_torch_dataset import (
    TRAILING_TAIL_SECONDS,
    CwBatch,
    CwWindowDataset,
    WindowDatasetConfig,
    collate_cw_batch,
)
from evaluate_decoder import EvaluationReport, build_stratified_report
from train_decoder import load_checkpoint, resolve_device
from wav_spectrogram import load_wav_mono

logger = logging.getLogger(__name__)

INPUT_QUANT_SCALE: Final[float] = 1.0 / 127.0
MAX_INT16_MULT: Final[int] = 32767
MIN_ACT_SCALE: Final[float] = 1e-6


def _fold_conv_bn_params(
    conv: nn.Conv1d,
    bn: nn.BatchNorm1d,
) -> tuple[Tensor, Tensor]:
    """Compute fused (weight, bias) folding BatchNorm1d into Conv1d."""
    w = conv.weight.detach().float()
    if conv.bias is not None:
        b = conv.bias.detach().float()
    else:
        b = torch.zeros(w.shape[0], dtype=torch.float32, device=w.device)

    gamma = bn.weight.detach().float()
    beta = bn.bias.detach().float()
    assert bn.running_mean is not None and bn.running_var is not None
    mean = bn.running_mean.detach().float()
    var = bn.running_var.detach().float()

    inv_std = gamma / torch.sqrt(var + bn.eps)
    w_fused = w * inv_std.view(-1, 1, 1)
    b_fused = (b - mean) * inv_std + beta
    return w_fused, b_fused


def _make_folded_causal_conv(
    src_causal: CausalConv1d,
    src_bn: nn.BatchNorm1d,
) -> CausalConv1d:
    """Create a bias-enabled CausalConv1d with BatchNorm1d folded in."""
    dst = CausalConv1d(
        in_channels=src_causal.in_channels,
        out_channels=src_causal.out_channels,
        kernel_size=src_causal.kernel_size,
        dilation=src_causal.dilation,
        groups=src_causal.conv.groups,
        bias=True,
    )
    w_f, b_f = _fold_conv_bn_params(src_causal.conv, src_bn)
    with torch.no_grad():
        dst.conv.weight.copy_(w_f)
        assert dst.conv.bias is not None
        dst.conv.bias.copy_(b_f)
    return dst


def _make_folded_pointwise(
    src_pw: nn.Conv1d,
    src_bn: nn.BatchNorm1d,
) -> nn.Conv1d:
    """Create a bias-enabled 1x1 Conv1d with BatchNorm1d folded in."""
    dst = nn.Conv1d(
        in_channels=src_pw.in_channels,
        out_channels=src_pw.out_channels,
        kernel_size=1,
        bias=True,
    )
    w_f, b_f = _fold_conv_bn_params(src_pw, src_bn)
    with torch.no_grad():
        dst.weight.copy_(w_f)
        assert dst.bias is not None
        dst.bias.copy_(b_f)
    return dst


class _SteRound(torch.autograd.Function):
    """Straight-Through Estimator rounding operator for QAT."""

    @staticmethod
    def forward(ctx: object, x: Tensor) -> Tensor:
        """Round to nearest integer in forward pass."""
        _ = ctx
        return torch.round(x)

    @staticmethod
    def backward(ctx: object, grad_output: Tensor) -> Tensor:
        """Pass gradient straight through unchanged."""
        _ = ctx
        return grad_output


def _fake_quant_weight_per_channel(w: Tensor) -> Tensor:
    """Apply STE symmetric [-127, 127] per-output-channel fake quant."""
    amax = w.detach().abs().amax(dim=(1, 2), keepdim=True).clamp(min=1e-8)
    scale = amax / 127.0
    q = torch.clamp(_SteRound.apply(w / scale), -127.0, 127.0)
    out: Tensor = q * scale
    return out


class ActObserverFakeQuant(nn.Module):
    """Activation amax observer with optional STE fake quantization."""

    def __init__(self, unsigned_relu: bool = True) -> None:
        super().__init__()
        self.unsigned_relu: bool = unsigned_relu
        self.observe_enabled: bool = False
        self.fake_quant_enabled: bool = False
        self.register_buffer(
            "amax",
            torch.tensor(1.0, dtype=torch.float32),
        )
        self.register_buffer(
            "initialized",
            torch.tensor(False, dtype=torch.bool),
        )

    @property
    def scale(self) -> float:
        """Current symmetric INT8 activation scale (amax / 127)."""
        amax_buf = cast(Tensor, self.amax)
        val = max(float(amax_buf.item()), MIN_ACT_SCALE * 127.0)
        return val / 127.0

    def forward(self, x: Tensor) -> Tensor:
        """Observe running amax and optionally apply STE fake quant."""
        if self.observe_enabled and x.numel() > 0:
            cur_max = x.detach().abs().max()
            init_buf = cast(Tensor, self.initialized)
            amax_buf = cast(Tensor, self.amax)
            if not bool(init_buf.item()):
                amax_buf.copy_(cur_max.clamp(min=1e-5))
                init_buf.fill_(True)
            else:
                updated = torch.maximum(
                    amax_buf * 0.95 + cur_max * 0.05,
                    cur_max,
                )
                amax_buf.copy_(updated)

        if not self.fake_quant_enabled:
            return x

        amax_buf = cast(Tensor, self.amax)
        sc = (amax_buf / 127.0).clamp(min=MIN_ACT_SCALE)
        lo = 0.0 if self.unsigned_relu else -127.0
        q = torch.clamp(_SteRound.apply(x / sc), lo, 127.0)
        out: Tensor = q * sc
        return out


class FoldedSepConvUnit(nn.Module):
    """BN-folded causal depthwise-separable unit with QAT observers."""

    def __init__(
        self,
        depthwise: CausalConv1d,
        pointwise: nn.Conv1d,
        final_relu: bool,
    ) -> None:
        super().__init__()
        self.depthwise: CausalConv1d = depthwise
        self.dw_relu: nn.ReLU = nn.ReLU(inplace=False)
        self.dw_obs: ActObserverFakeQuant = ActObserverFakeQuant(
            unsigned_relu=True
        )
        self.pointwise: nn.Conv1d = pointwise
        self.final_relu: nn.ReLU | None = (
            nn.ReLU(inplace=False) if final_relu else None
        )
        self.pw_obs: ActObserverFakeQuant = ActObserverFakeQuant(
            unsigned_relu=final_relu
        )
        self.qat_weights: bool = False

    def _conv_dw(self, x: Tensor) -> Tensor:
        if not self.qat_weights:
            out_dw: Tensor = self.depthwise(x)
            return out_dw
        pad = self.depthwise.pad_len
        xp = F.pad(x, (pad, 0)) if pad > 0 else x
        wq = _fake_quant_weight_per_channel(self.depthwise.conv.weight)
        return F.conv1d(
            xp,
            wq,
            self.depthwise.conv.bias,
            dilation=self.depthwise.dilation,
            groups=self.depthwise.conv.groups,
        )

    def _conv_pw(self, x: Tensor) -> Tensor:
        if not self.qat_weights:
            out_std: Tensor = self.pointwise(x)
            return out_std
        wq = _fake_quant_weight_per_channel(self.pointwise.weight)
        return F.conv1d(x, wq, self.pointwise.bias)

    def forward(self, x: Tensor) -> Tensor:
        """Run BN-folded causal unit on (B, C, T)."""
        y = self.dw_obs(self.dw_relu(self._conv_dw(x)))
        y = self._conv_pw(y)
        if self.final_relu is not None:
            y = self.final_relu(y)
        out: Tensor = self.pw_obs(y)
        return out

    def forward_stream(
        self,
        x_chunk: Tensor,
        buffer: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Run BN-folded streaming step on (B, C, T_chunk)."""
        y, next_buf = self.depthwise.forward_stream(x_chunk, buffer)
        y = self.dw_obs(self.dw_relu(y))
        y = self.pointwise(y)
        if self.final_relu is not None:
            y = self.final_relu(y)
        out_y: Tensor = self.pw_obs(y)
        return out_y, next_buf


class FoldedTcnBlock(nn.Module):
    """BN-folded residual causal TCN block."""

    def __init__(
        self,
        unit1: FoldedSepConvUnit,
        unit2: FoldedSepConvUnit,
    ) -> None:
        super().__init__()
        self.unit1: FoldedSepConvUnit = unit1
        self.unit2: FoldedSepConvUnit = unit2
        self.out_relu: nn.ReLU = nn.ReLU(inplace=False)
        self.out_obs: ActObserverFakeQuant = ActObserverFakeQuant(
            unsigned_relu=True
        )

    def forward(self, x: Tensor) -> Tensor:
        """Apply BN-folded residual block to (B, C, T)."""
        y = self.unit2(self.unit1(x))
        out: Tensor = self.out_obs(self.out_relu(y + x))
        return out

    def forward_stream(
        self,
        x_chunk: Tensor,
        buf1: Tensor,
        buf2: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Process streaming chunk with flat (buf1, buf2) tensors."""
        y, next_b1 = self.unit1.forward_stream(x_chunk, buf1)
        y, next_b2 = self.unit2.forward_stream(y, buf2)
        out: Tensor = self.out_obs(self.out_relu(y + x_chunk))
        return out, next_b1, next_b2


class FoldedCausalCwTcn(nn.Module):
    """BN-free CausalCwTcn ready for ONNX export, QAT, and INT8 packing."""

    def __init__(
        self,
        config: TcnConfig,
        stem_conv: CausalConv1d,
        blocks: Sequence[FoldedTcnBlock],
        head: nn.Conv1d,
    ) -> None:
        super().__init__()
        self.config: TcnConfig = config
        self.in_obs: ActObserverFakeQuant = ActObserverFakeQuant(
            unsigned_relu=True
        )
        with torch.no_grad():
            cast(Tensor, self.in_obs.amax).fill_(1.0)
            cast(Tensor, self.in_obs.initialized).fill_(True)

        self.stem_conv: CausalConv1d = stem_conv
        self.stem_relu: nn.ReLU = nn.ReLU(inplace=False)
        self.stem_obs: ActObserverFakeQuant = ActObserverFakeQuant(
            unsigned_relu=True
        )
        self.blocks: nn.ModuleList = nn.ModuleList(list(blocks))
        self.head: nn.Conv1d = head
        self.head_obs: ActObserverFakeQuant = ActObserverFakeQuant(
            unsigned_relu=False
        )
        self.qat_weights: bool = False

    def set_quant_mode(self, observe: bool, fake_quant: bool) -> None:
        """Toggle activation observers and STE fake quantization."""
        self.qat_weights = fake_quant
        for mod in self.modules():
            if isinstance(mod, FoldedSepConvUnit):
                mod.qat_weights = fake_quant
            elif isinstance(mod, ActObserverFakeQuant):
                if mod is self.in_obs:
                    mod.observe_enabled = False
                    mod.fake_quant_enabled = fake_quant
                else:
                    mod.observe_enabled = observe
                    mod.fake_quant_enabled = fake_quant

    def init_flat_buffers(
        self,
        batch_size: int = 1,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> tuple[Tensor, ...]:
        """Allocate flat tuple of causal delay buffers (1 + 2*num_blocks)."""
        dev = (
            next(self.parameters()).device if device is None else device
        )
        bufs: list[Tensor] = [
            self.stem_conv.init_buffer(batch_size, dev, dtype)
        ]
        for blk in self.blocks:
            assert isinstance(blk, FoldedTcnBlock)
            bufs.append(
                blk.unit1.depthwise.init_buffer(batch_size, dev, dtype)
            )
            bufs.append(
                blk.unit2.depthwise.init_buffer(batch_size, dev, dtype)
            )
        return tuple(bufs)

    def forward(self, features: Tensor) -> Tensor:
        """Compute (B, T, V) logits from (B, T, 16) features without BN."""
        x = self.in_obs(features).transpose(1, 2).contiguous()
        if self.qat_weights:
            xp = F.pad(x, (self.stem_conv.pad_len, 0))
            wq_s = _fake_quant_weight_per_channel(self.stem_conv.conv.weight)
            x = F.conv1d(xp, wq_s, self.stem_conv.conv.bias)
        else:
            x = self.stem_conv(x)
        x = self.stem_obs(self.stem_relu(x))

        for blk in self.blocks:
            x = blk(x)

        if self.qat_weights:
            wq_h = _fake_quant_weight_per_channel(self.head.weight)
            logits_bvt: Tensor = F.conv1d(x, wq_h, self.head.bias)
        else:
            logits_bvt = self.head(x)
        obs_logits: Tensor = self.head_obs(logits_bvt)
        return obs_logits.transpose(1, 2).contiguous()

    def forward_stream_flat(
        self,
        features_chunk: Tensor,
        buffers: Sequence[Tensor],
    ) -> tuple[Tensor, tuple[Tensor, ...]]:
        """Stateless-graph streaming forward taking flat buffer tensors."""
        x_in: Tensor = self.in_obs(features_chunk)
        x = x_in.transpose(1, 2).contiguous()
        x, next_stem = self.stem_conv.forward_stream(x, buffers[0])
        x = self.stem_obs(self.stem_relu(x))

        next_bufs: list[Tensor] = [next_stem]
        for idx, blk in enumerate(self.blocks):
            assert isinstance(blk, FoldedTcnBlock)
            b1 = buffers[1 + 2 * idx]
            b2 = buffers[2 + 2 * idx]
            x, nb1, nb2 = blk.forward_stream(x, b1, b2)
            next_bufs.extend((nb1, nb2))

        head_out: Tensor = self.head_obs(self.head(x))
        logits = head_out.transpose(1, 2).contiguous()
        return logits, tuple(next_bufs)


def fold_tcn_batchnorm(model: CausalCwTcn) -> FoldedCausalCwTcn:
    """Fold all Conv1d+BatchNorm1d pairs of an eval CausalCwTcn."""
    model.eval()
    stem = _make_folded_causal_conv(model.stem_conv, model.stem_bn)
    folded_blocks: list[FoldedTcnBlock] = []
    for raw_blk in model.blocks:
        assert isinstance(raw_blk, CausalTcnBlock)
        u1 = _fold_sep_unit(raw_blk.unit1, final_relu=True)
        u2 = _fold_sep_unit(raw_blk.unit2, final_relu=False)
        folded_blocks.append(FoldedTcnBlock(u1, u2))

    head_copy = nn.Conv1d(
        in_channels=model.head.in_channels,
        out_channels=model.head.out_channels,
        kernel_size=1,
        bias=True,
    )
    with torch.no_grad():
        head_copy.weight.copy_(model.head.weight.detach().float())
        assert head_copy.bias is not None and model.head.bias is not None
        head_copy.bias.copy_(model.head.bias.detach().float())

    folded = FoldedCausalCwTcn(model.config, stem, folded_blocks, head_copy)
    folded.eval()
    return folded


def _fold_sep_unit(
    unit: CausalSepConvUnit,
    final_relu: bool,
) -> FoldedSepConvUnit:
    """Fold depthwise and pointwise BN layers inside one CausalSepConvUnit."""
    dw = _make_folded_causal_conv(unit.depthwise, unit.dw_bn)
    pw = _make_folded_pointwise(unit.pointwise, unit.pw_bn)
    return FoldedSepConvUnit(dw, pw, final_relu=final_relu)


@dataclass(frozen=True)
class Int8ConvParams:
    """Bit-exact FPGA integer Conv1d parameters (DSP48 27x18 compatible)."""

    name: str
    weight_i8: NDArray[np.int8]
    bias_i32: NDArray[np.int32]
    mult_i16: NDArray[np.int16]
    shift: int
    dilation: int
    groups: int
    pad_len: int
    relu: bool
    out_min: int
    out_max: int
    out_scale: float


@dataclass(frozen=True)
class Int8BlockParams:
    """Integer parameters for one residual causal TCN block."""

    u1_dw: Int8ConvParams
    u1_pw: Int8ConvParams
    u2_dw: Int8ConvParams
    u2_pw: Int8ConvParams
    res_mult_i16: int
    res_shift: int
    out_scale: float


def _compute_dyadic_mult_shift(
    ratios: NDArray[np.float64],
) -> tuple[NDArray[np.int16], int]:
    """Represent positive ratios as (M_i16 * 2^-shift) with M <= 32767."""
    max_r = max(float(np.max(ratios)), 1e-12)
    # Choose largest shift in [8, 28] keeping max(ratios * 2^shift) <= 32767.
    raw_shift = int(math.floor(math.log2(MAX_INT16_MULT / max_r)))
    shift = min(max(raw_shift, 8), 28)
    scaled = np.round(ratios * float(1 << shift))
    clipped = np.clip(scaled, 1, MAX_INT16_MULT).astype(np.int16)
    return clipped, shift


def _quantize_conv_layer(
    name: str,
    conv: nn.Conv1d,
    in_scale: float,
    out_scale: float,
    pad_len: int,
    relu: bool,
    out_bits: Literal[8, 16] = 8,
) -> Int8ConvParams:
    """Pack a folded Conv1d into INT8 weights, INT32 bias, and INT16 mult."""
    w = conv.weight.detach().cpu().float().numpy().astype(np.float64)
    assert conv.bias is not None
    b = conv.bias.detach().cpu().float().numpy().astype(np.float64)

    amax_c = np.maximum(np.max(np.abs(w), axis=(1, 2)), 1e-8)
    w_scales = amax_c / 127.0
    w_q = np.clip(
        np.round(w / w_scales[:, np.newaxis, np.newaxis]),
        -127,
        127,
    ).astype(np.int8)

    acc_scales = in_scale * w_scales
    b_q = np.round(b / acc_scales).astype(np.int64)
    b_i32 = np.clip(b_q, -(1 << 30), (1 << 30) - 1).astype(np.int32)

    ratios = acc_scales / max(out_scale, MIN_ACT_SCALE)
    mult_i16, shift = _compute_dyadic_mult_shift(ratios)

    if out_bits == 16:
        out_min, out_max = -32768, 32767
    else:
        out_min = 0 if relu else -127
        out_max = 127

    return Int8ConvParams(
        name=name,
        weight_i8=w_q,
        bias_i32=b_i32,
        mult_i16=mult_i16,
        shift=shift,
        dilation=int(conv.dilation[0]),
        groups=int(conv.groups),
        pad_len=pad_len,
        relu=relu,
        out_min=out_min,
        out_max=out_max,
        out_scale=out_scale,
    )


@contextmanager
def _exact_ieee_fp32_matmul() -> Iterator[None]:
    """Disable CUDA TF32 truncation so <=24-bit integer MACs stay bit-exact."""
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cudnn


@dataclass(frozen=True)
class _CachedConvTensors:
    """Pre-converted device tensors for zero-copy exact integer conv1d."""

    weight_flt: Tensor
    bias_i64: Tensor
    mult_i64: Tensor
    compute_dtype: torch.dtype


def _prepare_conv_tensors(
    params: Int8ConvParams,
    device: torch.device,
) -> _CachedConvTensors:
    """Upload INT8 weights, INT32 bias, and INT16 mults to target device."""
    fan_in = int(params.weight_i8.shape[1]) * int(params.weight_i8.shape[2])
    max_dot = fan_in * 127 * 127
    # IEEE-754 float32 is 100% exact for all integers in [-2^24, 2^24].
    dt = torch.float32 if max_dot < (1 << 24) else torch.float64
    w_t = torch.from_numpy(params.weight_i8).to(device=device, dtype=dt)
    b_t = (
        torch.from_numpy(params.bias_i32)
        .to(device=device, dtype=torch.int64)
        .view(1, -1, 1)
    )
    m_t = (
        torch.from_numpy(params.mult_i16)
        .to(device=device, dtype=torch.int64)
        .view(1, -1, 1)
    )
    return _CachedConvTensors(
        weight_flt=w_t,
        bias_i64=b_t,
        mult_i64=m_t,
        compute_dtype=dt,
    )


def _run_int_conv1d_torch(
    x_q: Tensor,
    params: Int8ConvParams,
    cached: _CachedConvTensors,
    history: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Bit-exact integer Conv1d + INT32 bias + DSP48 dyadic shift on device."""
    t_len = int(x_q.shape[2])
    if params.pad_len > 0:
        if history is None:
            hist_i32 = torch.zeros(
                (x_q.shape[0], x_q.shape[1], params.pad_len),
                dtype=torch.int32,
                device=x_q.device,
            )
        else:
            hist_i32 = history.to(dtype=torch.int32)
        padded = torch.cat((hist_i32, x_q), dim=2)
        next_hist = torch.clamp(
            padded[:, :, -params.pad_len :], -128, 127
        ).to(torch.int8)
    else:
        padded = x_q
        next_hist = torch.zeros(
            (x_q.shape[0], x_q.shape[1], 0),
            dtype=torch.int8,
            device=x_q.device,
        )

    if t_len == 0:
        empty = torch.zeros(
            (x_q.shape[0], int(params.weight_i8.shape[0]), 0),
            dtype=torch.int32,
            device=x_q.device,
        )
        return empty, next_hist

    mac_flt = F.conv1d(
        padded.to(dtype=cached.compute_dtype),
        cached.weight_flt,
        bias=None,
        dilation=params.dilation,
        groups=params.groups,
    )
    acc_i64 = torch.round(mac_flt).to(torch.int64) + cached.bias_i64
    round_bias = 1 << (params.shift - 1)
    req = torch.bitwise_right_shift(
        acc_i64 * cached.mult_i64 + round_bias,
        params.shift,
    )
    if params.relu:
        req = torch.clamp_min(req, 0)
    clamped = torch.clamp(req, params.out_min, params.out_max).to(torch.int32)
    return clamped, next_hist


class Int8CausalCwTcn:
    """Bit-accurate integer-only W8A8 hardware model for FPGA verification."""

    def __init__(
        self,
        config: TcnConfig,
        stem: Int8ConvParams,
        blocks: Sequence[Int8BlockParams],
        head: Int8ConvParams,
    ) -> None:
        self.config: TcnConfig = config
        self.stem: Int8ConvParams = stem
        self.blocks: tuple[Int8BlockParams, ...] = tuple(blocks)
        self.head: Int8ConvParams = head
        self._cache_device: torch.device | None = None
        self._cached_layers: dict[str, _CachedConvTensors] = {}

    def _ensure_device_cache(self, device: torch.device) -> None:
        """Populate cached conv tensors on device once without re-uploading."""
        if self._cache_device == device and self._cached_layers:
            return
        cache: dict[str, _CachedConvTensors] = {
            self.stem.name: _prepare_conv_tensors(self.stem, device),
            self.head.name: _prepare_conv_tensors(self.head, device),
        }
        for blk in self.blocks:
            for lyr in (blk.u1_dw, blk.u1_pw, blk.u2_dw, blk.u2_pw):
                cache[lyr.name] = _prepare_conv_tensors(lyr, device)
        self._cached_layers = cache
        self._cache_device = device

    @staticmethod
    def quantize_input(features: NDArray[np.float32]) -> NDArray[np.int8]:
        """Quantize [0.0, 1.0] STFT features to [0, 127] int8."""
        return np.clip(np.round(features * 127.0), 0, 127).astype(np.int8)

    def init_stream_buffers(
        self,
        batch_size: int = 1,
    ) -> list[NDArray[np.int8]]:
        """Allocate zeroed INT8 causal delay-line buffers."""
        c = self.config.channels
        bufs: list[NDArray[np.int8]] = [
            np.zeros(
                (batch_size, self.config.input_bins, self.stem.pad_len),
                dtype=np.int8,
            )
        ]
        for blk in self.blocks:
            bufs.append(
                np.zeros((batch_size, c, blk.u1_dw.pad_len), dtype=np.int8)
            )
            bufs.append(
                np.zeros((batch_size, c, blk.u2_dw.pad_len), dtype=np.int8)
            )
        return bufs

    def forward_with_taps(
        self,
        features_q: NDArray[np.int8],
        buffers: list[NDArray[np.int8]] | None = None,
        device: torch.device | None = None,
        record_taps: bool = True,
    ) -> tuple[
        NDArray[np.int16],
        list[NDArray[np.int8]],
        dict[str, NDArray[np.int8]],
    ]:
        """Run integer inference returning INT16 logits, buffers, and taps."""
        dev = torch.device("cpu") if device is None else device
        self._ensure_device_cache(dev)
        cache = self._cached_layers

        state_np = (
            self.init_stream_buffers(features_q.shape[0])
            if buffers is None
            else buffers
        )
        state_t = [torch.from_numpy(b).to(device=dev) for b in state_np]
        next_state_t: list[Tensor] = []
        taps: dict[str, NDArray[np.int8]] = {}

        with torch.no_grad(), _exact_ieee_fp32_matmul():
            x_cur = (
                torch.from_numpy(features_q)
                .to(device=dev, dtype=torch.int32)
                .transpose(1, 2)
                .contiguous()
            )
            x_cur, nb_stem = _run_int_conv1d_torch(
                x_cur, self.stem, cache[self.stem.name], state_t[0]
            )
            next_state_t.append(nb_stem)
            if record_taps:
                taps["stem_out_q"] = (
                    x_cur.to(torch.int8).transpose(1, 2).cpu().numpy()
                )

            for idx, blk in enumerate(self.blocks):
                b1 = state_t[1 + 2 * idx]
                b2 = state_t[2 + 2 * idx]
                y1, nb1 = _run_int_conv1d_torch(
                    x_cur, blk.u1_dw, cache[blk.u1_dw.name], b1
                )
                y1, _ = _run_int_conv1d_torch(
                    y1, blk.u1_pw, cache[blk.u1_pw.name], None
                )
                y2, nb2 = _run_int_conv1d_torch(
                    y1, blk.u2_dw, cache[blk.u2_dw.name], b2
                )
                y2, _ = _run_int_conv1d_torch(
                    y2, blk.u2_pw, cache[blk.u2_pw.name], None
                )
                next_state_t.extend((nb1, nb2))

                res_bias = 1 << (blk.res_shift - 1)
                res_scaled = torch.bitwise_right_shift(
                    x_cur.to(torch.int64) * blk.res_mult_i16 + res_bias,
                    blk.res_shift,
                ).to(torch.int32)
                x_cur = torch.clamp(y2 + res_scaled, 0, 127)
                if record_taps:
                    taps[f"block_{idx}_out_q"] = (
                        x_cur.to(torch.int8).transpose(1, 2).cpu().numpy()
                    )

            logits_bvt, _ = _run_int_conv1d_torch(
                x_cur, self.head, cache[self.head.name], None
            )
            logits_btv = (
                logits_bvt.to(torch.int16).transpose(1, 2).cpu().numpy()
            )

        next_state_np = [b.cpu().numpy() for b in next_state_t]
        return logits_btv, next_state_np, taps

    def forward_float_features(
        self,
        features: NDArray[np.float32],
        device: torch.device | None = None,
    ) -> NDArray[np.int16]:
        """Quantize (B, T, 16) float features and return (B, T, 56) logits."""
        q_in = self.quantize_input(features)
        logits_i16, _, _ = self.forward_with_taps(
            q_in,
            buffers=None,
            device=device,
            record_taps=False,
        )
        return logits_i16

    def decode_features(
        self,
        features: NDArray[np.float32],
        device: torch.device | None = None,
    ) -> str:
        """Decode (T, 16) causal STFT features via bit-exact INT8 pass."""
        logits_i16 = self.forward_float_features(
            features[np.newaxis, :, :],
            device=device,
        )[0]
        return CwTokenizer().decode_ctc_logits(logits_i16.astype(np.float32))

    def decode_audio_streaming(
        self,
        samples: NDArray[np.float32],
        chunk_samples: int = 4000,
    ) -> str:
        """Stream 8 kHz PCM audio through causal STFT + INT8 TCN + argmax."""
        fe = StreamingCwFrontend()
        ctc = StreamingCtcDecoder(CwTokenizer())
        tail_n = int(round(TRAILING_TAIL_SECONDS * fe.config.sample_rate))
        padded = np.concatenate((samples, np.zeros(tail_n, dtype=np.float32)))

        state = self.init_stream_buffers(batch_size=1)
        total = int(padded.size)
        for start in range(0, total, chunk_samples):
            end = min(start + chunk_samples, total)
            feats = fe.process_chunk(
                padded[start:end],
                finalize=(end == total),
            )
            if feats.shape[0] == 0:
                continue
            q_in = self.quantize_input(feats[np.newaxis, :, :])
            logits_i16, state, _ = self.forward_with_taps(
                q_in,
                state,
                record_taps=False,
            )
            ctc.push_logits(logits_i16[0].astype(np.float32))
        return ctc.transcript(strip_spaces=True)


def build_int8_tcn(folded: FoldedCausalCwTcn) -> Int8CausalCwTcn:
    """Convert a calibrated or QAT-trained FoldedCausalCwTcn to INT8 W8A8."""
    in_sc = INPUT_QUANT_SCALE
    stem_sc = folded.stem_obs.scale
    stem_q = _quantize_conv_layer(
        name="stem",
        conv=folded.stem_conv.conv,
        in_scale=in_sc,
        out_scale=stem_sc,
        pad_len=folded.stem_conv.pad_len,
        relu=True,
        out_bits=8,
    )

    prev_sc = stem_sc
    int8_blocks: list[Int8BlockParams] = []
    for idx, mod in enumerate(folded.blocks):
        assert isinstance(mod, FoldedTcnBlock)
        blk_sc = mod.out_obs.scale

        u1_dw_sc = mod.unit1.dw_obs.scale
        u1_pw_sc = mod.unit1.pw_obs.scale
        u2_dw_sc = mod.unit2.dw_obs.scale

        u1_dw = _quantize_conv_layer(
            f"b{idx}_u1_dw",
            mod.unit1.depthwise.conv,
            prev_sc,
            u1_dw_sc,
            mod.unit1.depthwise.pad_len,
            relu=True,
        )
        u1_pw = _quantize_conv_layer(
            f"b{idx}_u1_pw",
            mod.unit1.pointwise,
            u1_dw_sc,
            u1_pw_sc,
            0,
            relu=True,
        )
        u2_dw = _quantize_conv_layer(
            f"b{idx}_u2_dw",
            mod.unit2.depthwise.conv,
            u1_pw_sc,
            u2_dw_sc,
            mod.unit2.depthwise.pad_len,
            relu=True,
        )
        # Requantize unit2_pw directly into block output scale blk_sc!
        u2_pw = _quantize_conv_layer(
            f"b{idx}_u2_pw",
            mod.unit2.pointwise,
            u2_dw_sc,
            blk_sc,
            0,
            relu=False,
        )
        res_mult_arr, res_shift = _compute_dyadic_mult_shift(
            np.array([prev_sc / max(blk_sc, MIN_ACT_SCALE)], dtype=np.float64)
        )
        int8_blocks.append(
            Int8BlockParams(
                u1_dw=u1_dw,
                u1_pw=u1_pw,
                u2_dw=u2_dw,
                u2_pw=u2_pw,
                res_mult_i16=int(res_mult_arr[0]),
                res_shift=res_shift,
                out_scale=blk_sc,
            )
        )
        prev_sc = blk_sc

    # Map head output so full amax maps into INT16 range (~4096 peak).
    head_amax = max(folded.head_obs.scale * 127.0, 1.0)
    head_sc = head_amax / 4096.0
    head_q = _quantize_conv_layer(
        name="head",
        conv=folded.head,
        in_scale=prev_sc,
        out_scale=head_sc,
        pad_len=0,
        relu=False,
        out_bits=16,
    )
    return Int8CausalCwTcn(folded.config, stem_q, int8_blocks, head_q)


def calibrate_folded_tcn(
    folded: FoldedCausalCwTcn,
    feature_batches: Iterable[Tensor],
    device: torch.device,
) -> None:
    """Run static activation range calibration across feature batches."""
    folded.to(device)
    folded.eval()
    folded.set_quant_mode(observe=True, fake_quant=False)
    with torch.no_grad():
        for feats in feature_batches:
            _ = folded(feats.to(device))
    folded.set_quant_mode(observe=False, fake_quant=False)


def qat_finetune_tcn(
    folded: FoldedCausalCwTcn,
    manifest_path: str | Path,
    device: torch.device,
    epochs: int = 2,
    batch_size: int = 16,
    learning_rate: float = 2e-4,
    num_workers: int = 0,
    seed: int = 20261212,
) -> FoldedCausalCwTcn:
    """Calibrate and run STE Quantization-Aware Training fine-tuning."""
    ds = CwWindowDataset(
        manifest_path=manifest_path,
        split="train",
        dataset_config=WindowDatasetConfig(
            min_window_s=3.0,
            max_window_s=12.0,
            windows_per_qso=1,
            random_windows=True,
            seed=seed,
        ),
    )
    eff_workers = 0 if len(ds) < 64 else num_workers
    loader = cast(
        Iterable[CwBatch],
        DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=eff_workers,
            collate_fn=collate_cw_batch,
        ),
    )

    # Step 1: Initialize activation scales on up to 8 calibration batches.
    cal_inputs: list[Tensor] = []
    for idx, batch in enumerate(loader):
        cal_inputs.append(batch.features)
        if idx >= 7:
            break
    calibrate_folded_tcn(folded, cal_inputs, device)

    if epochs <= 0:
        return folded

    # Step 2: STE QAT fine-tuning with weight + activation fake quantization.
    folded.to(device)
    folded.train()
    folded.set_quant_mode(observe=True, fake_quant=True)
    optimizer = torch.optim.AdamW(folded.parameters(), lr=learning_rate)
    criterion = nn.CTCLoss(blank=BLANK_ID, zero_infinity=True)

    for epoch in range(1, epochs + 1):
        ds.set_epoch(1000 + epoch)
        for batch in loader:
            feats = batch.features.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = folded(feats)
            log_probs = logits.float().log_softmax(dim=-1).transpose(0, 1)
            loss: Tensor = criterion(
                log_probs,
                batch.targets,
                batch.feature_lengths,
                batch.target_lengths,
            )
            torch.autograd.backward(loss)
            nn.utils.clip_grad_norm_(folded.parameters(), 3.0)
            optimizer.step()

    folded.eval()
    folded.set_quant_mode(observe=False, fake_quant=False)
    return folded


class _StreamingOnnxWrapper(nn.Module):
    """Wrap FoldedCausalCwTcn.forward_stream_flat with flat Tensor args."""

    def __init__(self, folded: FoldedCausalCwTcn) -> None:
        super().__init__()
        self.folded: FoldedCausalCwTcn = folded

    def forward(
        self,
        features_chunk: Tensor,
        *buffers: Tensor,
    ) -> tuple[Tensor, ...]:
        """Accept (features_chunk, buf_0..buf_K) and return flat outputs."""
        logits, next_bufs = self.folded.forward_stream_flat(
            features_chunk,
            buffers,
        )
        return (logits, *next_bufs)


def export_onnx_models(
    folded: FoldedCausalCwTcn,
    output_dir: str | Path,
    seq_frames: int = 128,
    stream_chunk_frames: int = 16,
) -> tuple[Path, Path]:
    """Export and validate BN-folded batch and streaming ONNX graphs."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cpu_model = folded.cpu().eval()
    cpu_model.set_quant_mode(observe=False, fake_quant=False)

    batch_onnx = out / "model_fp32_folded.onnx"
    dummy_seq = torch.zeros(
        (1, seq_frames, cpu_model.config.input_bins),
        dtype=torch.float32,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", Warning)
        torch.onnx.export(
            cpu_model,
            (dummy_seq,),
            str(batch_onnx),
            input_names=["features"],
            output_names=["logits"],
            dynamic_axes={
                "features": {1: "time_frames"},
                "logits": {1: "time_frames"},
            },
            opset_version=17,
            dynamo=False,
        )
    onnx.checker.check_model(onnx.load(str(batch_onnx)))

    stream_onnx = out / "model_streaming_step.onnx"
    wrapper = _StreamingOnnxWrapper(cpu_model).eval()
    dummy_chunk = torch.zeros(
        (1, stream_chunk_frames, cpu_model.config.input_bins),
        dtype=torch.float32,
    )
    init_bufs = cpu_model.init_flat_buffers(
        batch_size=1,
        device=torch.device("cpu"),
    )
    in_names = ["features_chunk"] + [
        f"in_buf_{i}" for i in range(len(init_bufs))
    ]
    out_names = ["logits_chunk"] + [
        f"out_buf_{i}" for i in range(len(init_bufs))
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", Warning)
        torch.onnx.export(
            wrapper,
            (dummy_chunk, *init_bufs),
            str(stream_onnx),
            input_names=in_names,
            output_names=out_names,
            opset_version=17,
            dynamo=False,
        )
    onnx.checker.check_model(onnx.load(str(stream_onnx)))
    return batch_onnx, stream_onnx


def _write_hex_mem(
    path: Path,
    flat_values: NDArray[np.integer],
    width_bits: int,
) -> None:
    """Write two's-complement hexadecimal .mem file for Verilog $readmemh."""
    mask = (1 << width_bits) - 1
    hex_chars = width_bits // 4
    lines = [
        f"{int(v) & mask:0{hex_chars}x}"
        for v in flat_values.reshape(-1)
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _format_c_array(
    ctype: str,
    name: str,
    values: NDArray[np.integer],
) -> str:
    """Format a 1D integer array as a 79-char-clean ANSI C const array."""
    flat = [str(int(v)) for v in values.reshape(-1)]
    rows: list[str] = [f"static const {ctype} {name}[{len(flat)}] = {{"]
    cur = "  "
    for idx, tok in enumerate(flat):
        suffix = "," if idx + 1 < len(flat) else ""
        piece = f"{tok}{suffix}"
        if len(cur) + len(piece) + 1 > 76:
            rows.append(cur.rstrip())
            cur = f"  {piece} "
        else:
            cur = f"{cur}{piece} "
    if cur.strip():
        rows.append(cur.rstrip())
    rows.append("};")
    return "\n".join(rows)


def export_rtl_weights(
    int8_model: Int8CausalCwTcn,
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Export INT8/INT32/INT16 parameters to .npz, .mem, and C header."""
    out = Path(output_dir)
    mem_dir = out / "mem"
    mem_dir.mkdir(parents=True, exist_ok=True)

    layers: list[Int8ConvParams] = [int8_model.stem]
    for blk in int8_model.blocks:
        layers.extend((blk.u1_dw, blk.u1_pw, blk.u2_dw, blk.u2_pw))
    layers.append(int8_model.head)

    npz_dict: dict[str, NDArray[np.generic]] = {}
    c_sections: list[str] = [
        "/* Auto-generated INT8 W8A8 FPGA parameters for CausalCwTcn */",
        "#ifndef CW_TCN_WEIGHTS_H_",
        "#define CW_TCN_WEIGHTS_H_",
        "",
        "#include <stdint.h>",
        "",
        f"#define CW_TCN_INPUT_BINS {int8_model.config.input_bins}",
        f"#define CW_TCN_CHANNELS {int8_model.config.channels}",
        f"#define CW_TCN_VOCAB_SIZE {int8_model.config.vocab_size}",
        f"#define CW_TCN_NUM_BLOCKS {len(int8_model.blocks)}",
        "",
    ]

    for lyr in layers:
        npz_dict[f"{lyr.name}_weight_i8"] = lyr.weight_i8
        npz_dict[f"{lyr.name}_bias_i32"] = lyr.bias_i32
        npz_dict[f"{lyr.name}_mult_i16"] = lyr.mult_i16
        npz_dict[f"{lyr.name}_shift"] = np.array([lyr.shift], dtype=np.int32)

        _write_hex_mem(mem_dir / f"{lyr.name}_w.mem", lyr.weight_i8, 8)
        _write_hex_mem(mem_dir / f"{lyr.name}_b.mem", lyr.bias_i32, 32)
        _write_hex_mem(mem_dir / f"{lyr.name}_m.mem", lyr.mult_i16, 16)

        upper = lyr.name.upper()
        c_sections.append(f"#define CW_{upper}_SHIFT {lyr.shift}")
        c_sections.append(
            _format_c_array("int8_t", f"cw_{lyr.name}_w", lyr.weight_i8)
        )
        c_sections.append(
            _format_c_array("int32_t", f"cw_{lyr.name}_b", lyr.bias_i32)
        )
        c_sections.append(
            _format_c_array("int16_t", f"cw_{lyr.name}_m", lyr.mult_i16)
        )
        c_sections.append("")

    res_mults = np.array(
        [b.res_mult_i16 for b in int8_model.blocks], dtype=np.int16
    )
    res_shifts = np.array(
        [b.res_shift for b in int8_model.blocks], dtype=np.int32
    )
    npz_dict["block_res_mult_i16"] = res_mults
    npz_dict["block_res_shift_i32"] = res_shifts
    npz_dict["dilations_i32"] = np.array(
        int8_model.config.dilations,
        dtype=np.int32,
    )
    c_sections.append(
        _format_c_array("int16_t", "cw_block_res_mult", res_mults)
    )
    c_sections.append(
        _format_c_array("int32_t", "cw_block_res_shift", res_shifts)
    )
    c_sections.append("\n#endif  /* CW_TCN_WEIGHTS_H_ */\n")

    npz_path = out / "weights_int8.npz"
    np.savez_compressed(npz_path, allow_pickle=False, **npz_dict)
    header_path = out / "cw_tcn_weights.h"
    header_path.write_text("\n".join(c_sections), encoding="utf-8")
    return npz_path, header_path


def export_golden_vectors(
    int8_model: Int8CausalCwTcn,
    pcm_samples: NDArray[np.float32],
    reference_text: str,
    output_dir: str | Path,
) -> Path:
    """Export bit-accurate PCM, STFT, per-block INT8 taps, and INT16 logits."""
    g_dir = Path(output_dir) / "golden_vectors"
    g_dir.mkdir(parents=True, exist_ok=True)

    fe = StreamingCwFrontend()
    tail_n = int(round(TRAILING_TAIL_SECONDS * fe.config.sample_rate))
    padded = np.concatenate(
        (pcm_samples, np.zeros(tail_n, dtype=np.float32))
    )
    pcm16 = np.round(np.clip(padded, -1.0, 1.0) * 32767.0).astype(np.int16)

    stft_f32 = fe.extract_features(padded, pad_end=True)
    stft_i8 = int8_model.quantize_input(stft_f32[np.newaxis, :, :])
    logits_i16, _, taps = int8_model.forward_with_taps(stft_i8)

    logits_2d = logits_i16[0]
    argmax_ids = np.argmax(logits_2d, axis=1).astype(np.int32)
    tok = CwTokenizer()
    decoded = tok.decode_ctc_ids(argmax_ids.tolist())

    npz_payload: dict[str, NDArray[np.generic]] = {
        "pcm16": pcm16,
        "stft_q_i8": stft_i8[0],
        "logits_i16": logits_2d,
        "argmax_ids_i32": argmax_ids,
        **{k: v[0] for k, v in taps.items()},
    }
    npz_path = g_dir / "golden_vectors.npz"
    np.savez_compressed(npz_path, allow_pickle=False, **npz_payload)

    _write_hex_mem(g_dir / "golden_pcm16.mem", pcm16, 16)
    _write_hex_mem(g_dir / "golden_stft_i8.mem", stft_i8[0], 8)
    _write_hex_mem(g_dir / "golden_logits_i16.mem", logits_2d, 16)

    summary = {
        "num_pcm_samples": int(pcm16.size),
        "num_stft_frames": int(stft_i8.shape[1]),
        "num_freq_bins": int(stft_i8.shape[2]),
        "vocab_size": int(logits_2d.shape[1]),
        "tap_names": sorted(taps.keys()),
        "reference_text": tok.normalize_text(reference_text),
        "decoded_int8_text": decoded,
    }
    (g_dir / "golden_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    return npz_path


def evaluate_int8_split(
    int8_model: Int8CausalCwTcn,
    manifest_path: str | Path,
    split: SplitName = "test",
    limit: int | None = None,
    chunk_samples: int | None = None,
    device: torch.device | None = None,
) -> EvaluationReport:
    """Evaluate bit-exact INT8 decoder across a manifest split."""
    m_path = Path(manifest_path)
    root = m_path.parent
    records = load_manifest(m_path, split=split)
    if limit is not None:
        records = records[:limit]
    if not records:
        raise ValueError(f"No records for split={split!r} in {m_path}")

    dev = resolve_device("auto") if device is None else device
    fe = StreamingCwFrontend()
    tail_n = int(round(TRAILING_TAIL_SECONDS * fe.config.sample_rate))

    hyps: list[str] = []
    for rec in records:
        rate, samples = load_wav_mono(root / rec.audio_path)
        if rate != 8000:
            raise ValueError(f"Expected 8000 Hz audio, got {rate} Hz")
        if chunk_samples is not None:
            hyps.append(
                int8_model.decode_audio_streaming(
                    samples=samples,
                    chunk_samples=chunk_samples,
                )
            )
        else:
            padded = np.concatenate(
                (samples, np.zeros(tail_n, dtype=np.float32))
            )
            feats = fe.extract_features(padded, pad_end=True)
            hyps.append(int8_model.decode_features(feats, device=dev))
    return build_stratified_report(records, hyps)


@dataclass(frozen=True)
class FpgaExportResult:
    """Summary of exported FPGA artifacts and FP32 vs INT8 accuracy parity."""

    batch_onnx: Path
    streaming_onnx: Path
    weights_npz: Path
    c_header: Path
    golden_npz: Path
    fp32_cer: float
    int8_cer: float
    cer_delta: float


def _load_and_extract_padded_features(
    audio_file: Path,
    tail_samples: int,
) -> NDArray[np.float32]:
    """Decompress .wav.gz and compute causal (T, 16) STFT features."""
    rate, audio = load_wav_mono(audio_file)
    if rate != 8000:
        raise ValueError(f"Expected 8000 Hz audio, got {rate} Hz")
    padded = np.concatenate((audio, np.zeros(tail_samples, dtype=np.float32)))
    return StreamingCwFrontend().extract_features(padded, pad_end=True)


def export_fpga_pipeline(
    checkpoint_path: str | Path,
    manifest_path: str | Path,
    output_dir: str | Path = "fpga_export",
    qat_epochs: int = 2,
    eval_split: SplitName = "test",
    eval_limit: int | None = None,
    device_spec: str = "auto",
    io_workers: int = 4,
) -> FpgaExportResult:
    """Fold BN, run QAT, quantize to INT8, benchmark, and write FPGA files."""
    dev = resolve_device(device_spec)
    raw_model, _ = load_checkpoint(checkpoint_path, map_location=dev)
    if not isinstance(raw_model, CausalCwTcn):
        raise TypeError("FPGA INT8 export requires a CausalCwTcn checkpoint")

    logger.info(
        "Folding BatchNorm layers and running %d QAT epochs...",
        qat_epochs,
    )
    folded = fold_tcn_batchnorm(raw_model)
    folded = qat_finetune_tcn(
        folded=folded,
        manifest_path=manifest_path,
        device=dev,
        epochs=qat_epochs,
        num_workers=max(0, min(io_workers, 4)),
    )
    int8_model = build_int8_tcn(folded)

    out_root = Path(output_dir)
    batch_onnx, stream_onnx = export_onnx_models(folded, out_root)
    weights_npz, c_header = export_rtl_weights(int8_model, out_root)

    m_path = Path(manifest_path)
    records = load_manifest(m_path, split=eval_split)
    if eval_limit is not None:
        records = records[:eval_limit]
    if not records:
        raise ValueError(f"No records found for split={eval_split!r}")

    # Write golden vectors immediately so all hardware artifacts exist upfront.
    _, first_audio = load_wav_mono(m_path.parent / records[0].audio_path)
    golden_npz = export_golden_vectors(
        int8_model=int8_model,
        pcm_samples=first_audio,
        reference_text=records[0].transcript,
        output_dir=out_root,
    )
    logger.info(
        "Exported ONNX, RTL weights, and golden vectors to %s",
        out_root,
    )

    # Compare FP32 folded vs bit-exact INT8 W8A8 via single-pass eval.
    folded.to(dev).eval()
    tok = CwTokenizer()
    fe_cfg = StreamingCwFrontend().config
    tail_n = int(round(TRAILING_TAIL_SECONDS * fe_cfg.sample_rate))
    fp32_pairs: list[tuple[str, str]] = []
    int8_hyps: list[str] = []

    audio_paths = [m_path.parent / rec.audio_path for rec in records]
    pool_workers = max(1, io_workers)
    with ThreadPoolExecutor(max_workers=pool_workers) as pool:
        feat_iter = pool.map(
            lambda p: _load_and_extract_padded_features(p, tail_n),
            audio_paths,
        )
        for idx, (rec, feats) in enumerate(
            zip(records, feat_iter, strict=True),
            start=1,
        ):
            with torch.no_grad():
                x = torch.from_numpy(feats).unsqueeze(0).to(dev)
                logits_fp = folded(x).squeeze(0).cpu().numpy()
            fp32_pairs.append(
                (rec.transcript, tok.decode_ctc_logits(logits_fp))
            )
            int8_hyps.append(int8_model.decode_features(feats, device=dev))
            if idx % 100 == 0 or idx == len(records):
                logger.info(
                    "Parity benchmark: %d / %d QSOs evaluated",
                    idx,
                    len(records),
                )

    fp32_stats = accumulate_error_stats(fp32_pairs)
    int8_report = build_stratified_report(records, int8_hyps)

    parity = {
        "fp32_cer": round(fp32_stats.cer, 5),
        "fp32_wer": round(fp32_stats.wer, 5),
        "int8_cer": round(int8_report.overall.cer, 5),
        "int8_wer": round(int8_report.overall.wer, 5),
        "cer_delta": round(abs(int8_report.overall.cer - fp32_stats.cer), 5),
        "qat_epochs": qat_epochs,
        "evaluated_qsos": len(records),
    }
    (out_root / "quantization_report.json").write_text(
        json.dumps(parity, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info(
        "FPGA export ready: FP32 CER=%.4f vs INT8 CER=%.4f (delta=%.4f)",
        fp32_stats.cer,
        int8_report.overall.cer,
        abs(int8_report.overall.cer - fp32_stats.cer),
    )

    return FpgaExportResult(
        batch_onnx=batch_onnx,
        streaming_onnx=stream_onnx,
        weights_npz=weights_npz,
        c_header=c_header,
        golden_npz=golden_npz,
        fp32_cer=fp32_stats.cer,
        int8_cer=int8_report.overall.cer,
        cer_delta=abs(int8_report.overall.cer - fp32_stats.cer),
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for INT8 QAT & FPGA artifact export."""
    parser = argparse.ArgumentParser(
        description="Export INT8 W8A8 CW TCN weights, ONNX, and FPGA vectors."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/best_model.pt"),
        help="Input CausalCwTcn checkpoint path.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("dataset/manifest.jsonl"),
        help="Dataset manifest.jsonl path for QAT and parity benchmark.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("fpga_export"),
        help="Output FPGA export directory (default: fpga_export).",
    )
    parser.add_argument(
        "--qat-epochs",
        type=int,
        default=2,
        help="QAT fine-tuning epochs (0 for PTQ calibration only).",
    )
    parser.add_argument(
        "--split",
        choices=("train", "val", "test"),
        default="test",
        help="Evaluation split for FP32 vs INT8 parity (default: test).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on evaluated QSOs.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device: auto, cuda, or cpu (default: auto).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for FPGA INT8 export and verification."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    args = build_arg_parser().parse_args(argv)
    export_fpga_pipeline(
        checkpoint_path=args.checkpoint,
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        qat_epochs=args.qat_epochs,
        eval_split=args.split,
        eval_limit=args.limit,
        device_spec=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
