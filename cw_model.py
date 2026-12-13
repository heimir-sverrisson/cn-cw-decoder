"""FPGA-ready causal dilated TCN and Conv-GRU CTC decoders for CW Morse."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from cw_features import FRONTEND_NUM_BINS
from cw_tokenizer import VOCAB_SIZE

TcnStreamState = tuple[Tensor, tuple[tuple[Tensor, Tensor], ...]]
GruStreamState = tuple[Tensor, Tensor, Tensor]


class CwDecoderProtocol(Protocol):
    """Common interface for causal batch and streaming CW CTC models."""

    @property
    def vocab_size(self) -> int:
        """Number of CTC output classes including <blank>."""

    @property
    def input_bins(self) -> int:
        """Number of input STFT frequency bins per frame."""

    def forward(self, features: Tensor) -> Tensor:
        """Map (B, T, F) causal STFT features to (B, T, V) CTC logits."""

    def count_parameters(self) -> int:
        """Return total number of trainable scalar parameters."""


@dataclass(frozen=True)
class TcnConfig:
    """Hyper-parameters for CausalCwTcn."""

    input_bins: int = FRONTEND_NUM_BINS
    vocab_size: int = VOCAB_SIZE
    channels: int = 128
    kernel_size: int = 5
    dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128)
    dropout: float = 0.1

    def __post_init__(self) -> None:
        """Validate positive dimensions and causal kernel settings."""
        if self.input_bins < 1 or self.vocab_size < 2:
            raise ValueError("input_bins >= 1 and vocab_size >= 2 required")
        if self.channels < 8 or self.kernel_size < 2:
            raise ValueError("channels >= 8 and kernel_size >= 2 required")
        if not self.dilations or any(d < 1 for d in self.dilations):
            raise ValueError("dilations must be a non-empty tuple of ints >=1")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")

    @property
    def receptive_field_frames(self) -> int:
        """Total causal receptive field in STFT frames (1 + stem + blocks)."""
        stem_span = 2
        block_span = 2 * (self.kernel_size - 1) * sum(self.dilations)
        return 1 + stem_span + block_span


@dataclass(frozen=True)
class ConvGruConfig:
    """Hyper-parameters for the CausalCwConvGru comparison baseline."""

    input_bins: int = FRONTEND_NUM_BINS
    vocab_size: int = VOCAB_SIZE
    conv_channels: int = 96
    gru_hidden: int = 128
    gru_layers: int = 2
    dropout: float = 0.1

    def __post_init__(self) -> None:
        """Validate dimensions for CausalCwConvGru."""
        if self.input_bins < 1 or self.vocab_size < 2:
            raise ValueError("input_bins >= 1 and vocab_size >= 2 required")
        if self.conv_channels < 8 or self.gru_hidden < 8:
            raise ValueError("conv_channels and gru_hidden must be >= 8")
        if self.gru_layers < 1:
            raise ValueError("gru_layers must be >= 1")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")


class CausalConv1d(nn.Module):
    """1D convolution with left-only causal padding and explicit line state."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels: int = in_channels
        self.out_channels: int = out_channels
        self.kernel_size: int = kernel_size
        self.dilation: int = dilation
        self.pad_len: int = (kernel_size - 1) * dilation
        self.conv: nn.Conv1d = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            groups=groups,
            padding=0,
            bias=bias,
        )

    def init_buffer(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        """Allocate a zeroed (B, C_in, pad_len) causal history buffer."""
        return torch.zeros(
            (batch_size, self.in_channels, self.pad_len),
            device=device,
            dtype=dtype,
        )

    def forward(self, x: Tensor) -> Tensor:
        """Apply left-padded causal 1D convolution to (B, C_in, T)."""
        if self.pad_len > 0:
            x = F.pad(x, (self.pad_len, 0))
        out: Tensor = self.conv(x)
        return out

    def forward_stream(
        self,
        x_chunk: Tensor,
        buffer: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Process (B, C_in, T_chunk) using causal line buffer state."""
        if x_chunk.shape[2] == 0:
            empty = torch.zeros(
                (x_chunk.shape[0], self.out_channels, 0),
                device=x_chunk.device,
                dtype=x_chunk.dtype,
            )
            return empty, buffer
        if self.pad_len == 0:
            out_no_pad: Tensor = self.conv(x_chunk)
            return out_no_pad, buffer
        padded = torch.cat((buffer, x_chunk), dim=2)
        next_buffer = padded[:, :, -self.pad_len :]
        out: Tensor = self.conv(padded)
        return out, next_buffer


class CausalSepConvUnit(nn.Module):
    """Single causal depthwise-separable Conv1d + BN + ReLU unit."""

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
        final_relu: bool = True,
    ) -> None:
        super().__init__()
        self.depthwise: CausalConv1d = CausalConv1d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=kernel_size,
            dilation=dilation,
            groups=channels,
            bias=False,
        )
        self.dw_bn: nn.BatchNorm1d = nn.BatchNorm1d(channels)
        self.dw_relu: nn.ReLU = nn.ReLU(inplace=False)
        self.pointwise: nn.Conv1d = nn.Conv1d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=1,
            bias=False,
        )
        self.pw_bn: nn.BatchNorm1d = nn.BatchNorm1d(channels)
        self.dropout: nn.Dropout = nn.Dropout(p=dropout)
        self.final_relu: nn.ReLU | None = (
            nn.ReLU(inplace=False) if final_relu else None
        )

    def forward(self, x: Tensor) -> Tensor:
        """Run causal depthwise-separable unit on (B, C, T)."""
        y = self.depthwise(x)
        y = self.dw_relu(self.dw_bn(y))
        y = self.pw_bn(self.pointwise(y))
        if self.final_relu is not None:
            y = self.final_relu(y)
        out: Tensor = self.dropout(y)
        return out

    def forward_stream(
        self,
        x_chunk: Tensor,
        buffer: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Run streaming step with explicit depthwise delay-line buffer."""
        y, next_buf = self.depthwise.forward_stream(x_chunk, buffer)
        if y.shape[2] == 0:
            return y, next_buf
        y = self.dw_relu(self.dw_bn(y))
        y = self.pw_bn(self.pointwise(y))
        if self.final_relu is not None:
            y = self.final_relu(y)
        out: Tensor = self.dropout(y)
        return out, next_buf


class CausalTcnBlock(nn.Module):
    """Residual block of two dilated causal depthwise-separable units."""

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.unit1: CausalSepConvUnit = CausalSepConvUnit(
            channels=channels,
            kernel_size=kernel_size,
            dilation=dilation,
            dropout=dropout,
            final_relu=True,
        )
        self.unit2: CausalSepConvUnit = CausalSepConvUnit(
            channels=channels,
            kernel_size=kernel_size,
            dilation=dilation,
            dropout=dropout,
            final_relu=False,
        )
        self.out_relu: nn.ReLU = nn.ReLU(inplace=False)

    def init_buffers(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor]:
        """Allocate causal history buffers for both depthwise conv units."""
        return (
            self.unit1.depthwise.init_buffer(batch_size, device, dtype),
            self.unit2.depthwise.init_buffer(batch_size, device, dtype),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Apply residual dilated causal block to (B, C, T)."""
        residual = x
        y = self.unit1(x)
        y = self.unit2(y)
        out: Tensor = self.out_relu(y + residual)
        return out

    def forward_stream(
        self,
        x_chunk: Tensor,
        buffers: tuple[Tensor, Tensor],
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """Process streaming chunk through residual block with line state."""
        buf1, buf2 = buffers
        y, next_buf1 = self.unit1.forward_stream(x_chunk, buf1)
        y, next_buf2 = self.unit2.forward_stream(y, buf2)
        if y.shape[2] == 0:
            return y, (next_buf1, next_buf2)
        out: Tensor = self.out_relu(y + x_chunk)
        return out, (next_buf1, next_buf2)


class CausalCwTcn(nn.Module):
    """FPGA-targeted Causal Dilated Depthwise-Separable TCN CTC decoder.

    Uses strictly causal 1D convolutions, BatchNorm1d (foldable into Conv1d
    prior to INT8 deployment), and ReLU activations so hardware inference
    requires zero transcendental activation LUTs and zero future lookahead.
    """

    def __init__(self, config: TcnConfig | None = None) -> None:
        super().__init__()
        self._cfg: TcnConfig = config if config is not None else TcnConfig()
        c = self._cfg.channels

        self.stem_conv: CausalConv1d = CausalConv1d(
            in_channels=self._cfg.input_bins,
            out_channels=c,
            kernel_size=3,
            dilation=1,
            bias=False,
        )
        self.stem_bn: nn.BatchNorm1d = nn.BatchNorm1d(c)
        self.stem_relu: nn.ReLU = nn.ReLU(inplace=False)

        self.blocks: nn.ModuleList = nn.ModuleList(
            [
                CausalTcnBlock(
                    channels=c,
                    kernel_size=self._cfg.kernel_size,
                    dilation=d,
                    dropout=self._cfg.dropout,
                )
                for d in self._cfg.dilations
            ]
        )
        self.head: nn.Conv1d = nn.Conv1d(
            in_channels=c,
            out_channels=self._cfg.vocab_size,
            kernel_size=1,
            bias=True,
        )
        assert self.head.bias is not None
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.head.bias[0] = 3.0

    @property
    def config(self) -> TcnConfig:
        """Model architectural configuration."""
        return self._cfg

    @property
    def vocab_size(self) -> int:
        """Number of CTC output classes (56)."""
        return self._cfg.vocab_size

    @property
    def input_bins(self) -> int:
        """Number of input STFT frequency bins (16)."""
        return self._cfg.input_bins

    def count_parameters(self) -> int:
        """Return total number of trainable scalar parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def init_stream_state(
        self,
        batch_size: int = 1,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> TcnStreamState:
        """Initialize zeroed causal line buffers for streaming inference."""
        param = next(self.parameters())
        dev = param.device if device is None else device
        dt = param.dtype if dtype is None else dtype
        stem_buf = self.stem_conv.init_buffer(batch_size, dev, dt)
        block_bufs: list[tuple[Tensor, Tensor]] = []
        for mod in self.blocks:
            assert isinstance(mod, CausalTcnBlock)
            block_bufs.append(mod.init_buffers(batch_size, dev, dt))
        return stem_buf, tuple(block_bufs)

    def forward(self, features: Tensor) -> Tensor:
        """Compute (B, T, V) CTC logits from (B, T, F) STFT features."""
        _validate_feature_shape(features, self._cfg.input_bins)
        if features.shape[1] == 0:
            return torch.zeros(
                (features.shape[0], 0, self._cfg.vocab_size),
                device=features.device,
                dtype=features.dtype,
            )
        x = features.transpose(1, 2).contiguous()
        x = self.stem_relu(self.stem_bn(self.stem_conv(x)))
        for block in self.blocks:
            x = block(x)
        logits_bvt: Tensor = self.head(x)
        return logits_bvt.transpose(1, 2).contiguous()

    def forward_stream(
        self,
        features_chunk: Tensor,
        state: TcnStreamState,
    ) -> tuple[Tensor, TcnStreamState]:
        """Compute (B, T_chunk, V) logits incrementally using ring buffers."""
        _validate_feature_shape(features_chunk, self._cfg.input_bins)
        stem_buf, block_bufs = state
        if features_chunk.shape[1] == 0:
            empty = torch.zeros(
                (features_chunk.shape[0], 0, self._cfg.vocab_size),
                device=features_chunk.device,
                dtype=features_chunk.dtype,
            )
            return empty, state

        x = features_chunk.transpose(1, 2).contiguous()
        x, next_stem = self.stem_conv.forward_stream(x, stem_buf)
        x = self.stem_relu(self.stem_bn(x))

        next_blocks: list[tuple[Tensor, Tensor]] = []
        for idx, mod in enumerate(self.blocks):
            assert isinstance(mod, CausalTcnBlock)
            x, next_pair = mod.forward_stream(x, block_bufs[idx])
            next_blocks.append(next_pair)

        logits_bvt: Tensor = self.head(x)
        return (
            logits_bvt.transpose(1, 2).contiguous(),
            (next_stem, tuple(next_blocks)),
        )


class CausalCwConvGru(nn.Module):
    """Unidirectional causal Conv1d + GRU comparison baseline decoder."""

    def __init__(self, config: ConvGruConfig | None = None) -> None:
        super().__init__()
        self._cfg: ConvGruConfig = (
            config if config is not None else ConvGruConfig()
        )
        c = self._cfg.conv_channels
        self.conv1: CausalConv1d = CausalConv1d(
            in_channels=self._cfg.input_bins,
            out_channels=c,
            kernel_size=3,
            dilation=1,
            bias=False,
        )
        self.bn1: nn.BatchNorm1d = nn.BatchNorm1d(c)
        self.relu1: nn.ReLU = nn.ReLU(inplace=False)

        self.conv2: CausalConv1d = CausalConv1d(
            in_channels=c,
            out_channels=c,
            kernel_size=3,
            dilation=2,
            bias=False,
        )
        self.bn2: nn.BatchNorm1d = nn.BatchNorm1d(c)
        self.relu2: nn.ReLU = nn.ReLU(inplace=False)

        gru_drop = self._cfg.dropout if self._cfg.gru_layers > 1 else 0.0
        self.gru: nn.GRU = nn.GRU(
            input_size=c,
            hidden_size=self._cfg.gru_hidden,
            num_layers=self._cfg.gru_layers,
            batch_first=True,
            bidirectional=False,
            dropout=gru_drop,
        )
        self.head: nn.Linear = nn.Linear(
            self._cfg.gru_hidden,
            self._cfg.vocab_size,
        )
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.head.bias[0] = 3.0

    @property
    def config(self) -> ConvGruConfig:
        """Model architectural configuration."""
        return self._cfg

    @property
    def vocab_size(self) -> int:
        """Number of CTC output classes (56)."""
        return self._cfg.vocab_size

    @property
    def input_bins(self) -> int:
        """Number of input STFT frequency bins (16)."""
        return self._cfg.input_bins

    def count_parameters(self) -> int:
        """Return total number of trainable scalar parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def init_stream_state(
        self,
        batch_size: int = 1,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> GruStreamState:
        """Initialize causal conv buffers and unidirectional GRU hidden."""
        param = next(self.parameters())
        dev = param.device if device is None else device
        dt = param.dtype if dtype is None else dtype
        b1 = self.conv1.init_buffer(batch_size, dev, dt)
        b2 = self.conv2.init_buffer(batch_size, dev, dt)
        h0 = torch.zeros(
            (self._cfg.gru_layers, batch_size, self._cfg.gru_hidden),
            device=dev,
            dtype=dt,
        )
        return b1, b2, h0

    def forward(self, features: Tensor) -> Tensor:
        """Compute (B, T, V) CTC logits from (B, T, F) STFT features."""
        _validate_feature_shape(features, self._cfg.input_bins)
        if features.shape[1] == 0:
            return torch.zeros(
                (features.shape[0], 0, self._cfg.vocab_size),
                device=features.device,
                dtype=features.dtype,
            )
        x = features.transpose(1, 2).contiguous()
        x = self.relu1(self.bn1(self.conv1(x)))
        x = self.relu2(self.bn2(self.conv2(x)))
        seq = x.transpose(1, 2).contiguous()
        gru_out, _ = self.gru(seq)
        logits: Tensor = self.head(gru_out)
        return logits

    def forward_stream(
        self,
        features_chunk: Tensor,
        state: GruStreamState,
    ) -> tuple[Tensor, GruStreamState]:
        """Compute (B, T_chunk, V) logits incrementally with conv+GRU state."""
        _validate_feature_shape(features_chunk, self._cfg.input_bins)
        b1, b2, h_prev = state
        if features_chunk.shape[1] == 0:
            empty = torch.zeros(
                (features_chunk.shape[0], 0, self._cfg.vocab_size),
                device=features_chunk.device,
                dtype=features_chunk.dtype,
            )
            return empty, state
        x = features_chunk.transpose(1, 2).contiguous()
        x, next_b1 = self.conv1.forward_stream(x, b1)
        x = self.relu1(self.bn1(x))
        x, next_b2 = self.conv2.forward_stream(x, b2)
        x = self.relu2(self.bn2(x))
        seq = x.transpose(1, 2).contiguous()
        gru_out, h_next = self.gru(seq, h_prev)
        logits: Tensor = self.head(gru_out)
        return logits, (next_b1, next_b2, h_next)


def _validate_feature_shape(features: Tensor, expected_bins: int) -> None:
    """Ensure input tensor has 3D shape (B, T, expected_bins)."""
    if features.ndim != 3 or features.shape[2] != expected_bins:
        raise ValueError(
            f"Expected 3D features (B, T, {expected_bins}), "
            f"got {tuple(features.shape)}"
        )
