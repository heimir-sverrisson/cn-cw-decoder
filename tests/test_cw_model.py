"""Unit tests for CausalCwTcn and CausalCwConvGru decoders."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from cw_features import StreamingCwFrontend
from cw_model import (
    CausalCwConvGru,
    CausalCwTcn,
    ConvGruConfig,
    TcnConfig,
)
from cw_tokenizer import VOCAB_SIZE, CwTokenizer
from morse_generator import MorseCodeGenerator


def test_tcn_and_conv_gru_parameter_budgets_and_receptive_field() -> None:
    """Verify parameter counts (<350k), output shapes, and receptive field."""
    tcn = CausalCwTcn()
    assert tcn.input_bins == 16
    assert tcn.vocab_size == VOCAB_SIZE == 60
    assert tcn.config.receptive_field_frames == 2043
    assert 100_000 < tcn.count_parameters() < 350_000

    gru = CausalCwConvGru()
    assert gru.input_bins == 16
    assert gru.vocab_size == VOCAB_SIZE == 60
    assert 100_000 < gru.count_parameters() < 350_000

    empty_in = torch.zeros((2, 0, 16), dtype=torch.float32)
    assert tcn(empty_in).shape == (2, 0, 60)
    assert gru(empty_in).shape == (2, 0, 60)

    with pytest.raises(ValueError, match="Expected 3D features"):
        tcn(torch.zeros((2, 10, 8), dtype=torch.float32))
    with pytest.raises(ValueError, match="channels"):
        TcnConfig(channels=4)
    with pytest.raises(ValueError, match="dilations"):
        TcnConfig(dilations=())
    with pytest.raises(ValueError, match="dropout"):
        ConvGruConfig(dropout=1.0)


def test_strict_causality_zero_future_leakage() -> None:
    """Verify outputs and gradients at frame t never depend on frames > t."""
    torch.manual_seed(1234)
    for model in (CausalCwTcn(), CausalCwConvGru()):
        model.train()
        _ = model(torch.randn((2, 64, 16)))
        model.eval()

        base = torch.randn((2, 400, 16))
        alt = base.clone()
        alt[:, 200:, :] = torch.randn((2, 200, 16)) * 50.0

        with torch.no_grad():
            y_base = model(base)
            y_alt = model(alt)
        assert torch.allclose(y_base[:, :200, :], y_alt[:, :200, :], atol=1e-5)

        probe = base.clone().requires_grad_(True)
        out = model(probe)
        loss = out[:, 150, :].sum()
        loss.backward()
        assert probe.grad is not None
        future_grad_max = float(probe.grad[:, 151:, :].abs().max().item())
        assert future_grad_max == 0.0


def test_chunked_streaming_matches_full_forward() -> None:
    """Verify ring-buffer streaming matches batch forward on mixed chunks."""
    torch.manual_seed(2026)
    chunk_sizes = [1, 7, 64, 0, 129, 215, 184]
    total_t = sum(chunk_sizes)
    x = torch.randn((2, total_t, 16), dtype=torch.float32)

    # 1. Test CausalCwTcn streaming equivalence.
    tcn = CausalCwTcn()
    tcn.train()
    _ = tcn(torch.randn((2, 128, 16)))
    tcn.eval()

    with torch.no_grad():
        tcn_full = tcn(x)
        tcn_state = tcn.init_stream_state(batch_size=2)
        tcn_parts: list[torch.Tensor] = []
        cursor = 0
        for step in chunk_sizes:
            part, tcn_state = tcn.forward_stream(
                x[:, cursor : cursor + step, :],
                tcn_state,
            )
            if part.shape[1] > 0:
                tcn_parts.append(part)
            cursor += step
        tcn_stream = torch.cat(tcn_parts, dim=1)
    assert tcn_stream.shape == tcn_full.shape
    assert torch.allclose(tcn_stream, tcn_full, atol=1e-5)

    # 2. Test CausalCwConvGru streaming equivalence.
    gru = CausalCwConvGru()
    gru.train()
    _ = gru(torch.randn((2, 128, 16)))
    gru.eval()

    with torch.no_grad():
        gru_full = gru(x)
        gru_state = gru.init_stream_state(batch_size=2)
        gru_parts: list[torch.Tensor] = []
        cursor = 0
        for step in chunk_sizes:
            part, gru_state = gru.forward_stream(
                x[:, cursor : cursor + step, :],
                gru_state,
            )
            if part.shape[1] > 0:
                gru_parts.append(part)
            cursor += step
        gru_stream = torch.cat(gru_parts, dim=1)
    assert gru_stream.shape == gru_full.shape
    assert torch.allclose(gru_stream, gru_full, atol=1e-5)


def test_end_to_end_ctc_loss_backward_with_real_cw_frontend() -> None:
    """Verify StreamingCwFrontend -> CausalCwTcn -> CTCLoss gradient flow."""
    torch.manual_seed(42)
    text = "CQ DE W1ANT <KN>"
    audio = MorseCodeGenerator(
        wpm=25.0,
        tone_hz=700.0,
        snr_db=15.0,
        sample_rate=8000,
        seed=9,
        speaker_enabled=False,
    ).synthesize_text(text)

    feats_np = StreamingCwFrontend().extract_features(audio)
    tok = CwTokenizer()
    targets_list = tok.encode(text)

    feats = torch.from_numpy(feats_np).unsqueeze(0)
    targets = torch.tensor(targets_list, dtype=torch.long)
    in_lengths = torch.tensor([feats.shape[1]], dtype=torch.long)
    tgt_lengths = torch.tensor([targets.numel()], dtype=torch.long)

    model = CausalCwTcn(
        TcnConfig(channels=32, dilations=(1, 2, 4, 8), dropout=0.0)
    )
    model.train()
    logits = model(feats)
    log_probs = logits.log_softmax(dim=-1).transpose(0, 1)

    ctc = nn.CTCLoss(blank=tok.blank_id, zero_infinity=True)
    loss = ctc(log_probs, targets, in_lengths, tgt_lengths)
    assert torch.isfinite(loss)
    loss.backward()

    stem_grad = model.stem_conv.conv.weight.grad
    head_grad = model.head.weight.grad
    assert stem_grad is not None and float(stem_grad.abs().sum().item()) > 0.0
    assert head_grad is not None and float(head_grad.abs().sum().item()) > 0.0
