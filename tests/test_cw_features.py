"""Unit tests for 60-class CTC tokenizer and causal 16-bin CW front-end."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cw_features import (
    FRONTEND_START_BIN,
    CwFrontendConfig,
    StreamingCwFrontend,
    extract_wav_features,
    sample_to_frame_index,
)
from cw_tokenizer import (
    BLANK_ID,
    PROSIGN_SYMBOLS,
    SPACE_ID,
    VOCAB_SIZE,
    CwTokenizer,
    StreamingCtcDecoder,
    accumulate_error_stats,
    compute_cer,
    compute_wer,
    edit_distance,
)
from morse_generator import (
    MORSE_CODE_TABLE,
    PROSIGN_CODE_TABLE,
    MorseCodeGenerator,
)


def test_tokenizer_bijection_and_normalization() -> None:
    """Verify 60-class vocabulary bijection, prosigns, & CW normalization."""
    tok = CwTokenizer()
    assert tok.vocab_size == VOCAB_SIZE == 60
    assert PROSIGN_SYMBOLS == ("<BK>", "<SK>", "<AS>", "<KN>")
    assert tok.blank_id == BLANK_ID == 0
    assert tok.space_id == SPACE_ID == 1
    assert tok.id_to_char(0) == ""
    assert tok.id_to_symbol(0) == ""

    all_symbols = " ".join((*MORSE_CODE_TABLE.keys(), *PROSIGN_CODE_TABLE))
    encoded = tok.encode(all_symbols)
    arr = tok.encode_array(all_symbols)
    assert arr.dtype == np.int32
    assert arr.tolist() == encoded
    assert all(1 <= tid < 60 for tid in encoded)
    assert tok.decode_ids(encoded) == all_symbols

    # Verify <PROSIGN> single-ID bijection vs two-letter Saskatchewan 'SK'.
    kn_ids = tok.encode("<kn>")
    sk_pro_ids = tok.encode("<SK>")
    sk_pair_ids = tok.encode("SK")
    assert len(kn_ids) == 1 and kn_ids[0] == 59
    assert len(sk_pro_ids) == 1 and sk_pro_ids[0] == 57
    assert len(sk_pair_ids) == 2 and sk_pair_ids != sk_pro_ids

    messy = "  cq # de\n\nw1ant <bad> e#e = rst 579? <kn> + <sk> \t"
    assert (
        tok.normalize_text(messy)
        == "CQ DE W1ANT BAD EE = RST 579? <KN> + <SK>"
    )
    assert tok.tokenize_symbols("DE <kn> <AS>") == [
        "D",
        "E",
        " ",
        "<KN>",
        " ",
        "<AS>",
    ]

    with pytest.raises(ValueError, match="single character"):
        tok.char_to_id("CQ")
    with pytest.raises(ValueError, match="Unsupported"):
        tok.char_to_id("#")
    with pytest.raises(ValueError, match="out of range"):
        tok.id_to_char(60)


def test_ctc_greedy_and_streaming_decoder_equivalence() -> None:
    """Verify CTC blank/repeat collapse and streaming prosign decoding."""
    tok = CwTokenizer()
    e_id = tok.char_to_id("E")
    t_id = tok.char_to_id("T")
    kn_id = tok.symbol_to_id("<KN>")
    sp_id = tok.space_id

    # Represents "EE T <KN>": repeated tokens, blank separator, space, prosign.
    frames = [
        0,
        sp_id,
        e_id,
        e_id,
        0,
        e_id,
        sp_id,
        sp_id,
        t_id,
        t_id,
        sp_id,
        kn_id,
        kn_id,
        0,
    ]
    assert tok.decode_ctc_ids(frames) == "EE T <KN>"

    logits = np.full((len(frames), tok.vocab_size), -5.0, dtype=np.float32)
    for frame_idx, cls_id in enumerate(frames):
        logits[frame_idx, cls_id] = 4.0
    assert tok.decode_ctc_logits(logits) == "EE T <KN>"
    assert tok.decode_ctc_logits(np.zeros((0, 60), dtype=np.float32)) == ""

    streamer = StreamingCtcDecoder(tok)
    for start in range(0, len(frames), 3):
        streamer.push_logits(logits[start : start + 3])
    assert streamer.transcript() == "EE T <KN>"

    streamer.reset()
    assert streamer.transcript() == ""

    with pytest.raises(ValueError, match="Expected logits shape"):
        tok.decode_ctc_logits(np.zeros((4, 10), dtype=np.float32))
    with pytest.raises(ValueError, match="out of range"):
        streamer.push_ids([99])


def test_edit_distance_cer_and_wer() -> None:
    """Verify symbol-level CER (prosign = 1 symbol), WER, & micro-averaging."""
    assert edit_distance("CQ", "CQ") == 0
    assert edit_distance("W1ANT", "W1AMT") == 1
    assert edit_distance("", "ABC") == 3

    assert compute_cer("", "") == 0.0
    assert compute_cer("", "E") == 1.0
    assert compute_cer("CQ DE W1ANT", "CQ DE W1ANT") == 0.0
    # "DE <KN>" is 4 symbols: ["D", "E", " ", "<KN>"]; <SK> vs <KN> = 1 edit.
    assert compute_cer("DE <KN>", "DE <SK>") == pytest.approx(0.25)
    # Two separate letters "KN" (5 symbols) vs single prosign "<KN>" = 2 edits.
    assert compute_cer("DE <KN>", "DE KN") == pytest.approx(0.50)
    assert compute_wer("CQ DE W1ANT <KN>", "CQ DE K7RMO <KN>") == (
        pytest.approx(0.25)
    )

    stats = accumulate_error_stats(
        [
            ("CQ DE W1ANT <KN>", "CQ DE W1ANT <KN>"),
            ("TU <SK>", "TU <BK>"),
        ]
    )
    assert stats.char_edits == 1
    assert stats.word_edits == 1
    assert stats.ref_words == 6
    assert stats.wer == pytest.approx(1.0 / 6.0)
    # "CQ DE W1ANT <KN>" = 13 symbols; "TU <SK>" = 4 symbols -> 17 total.
    assert stats.cer == pytest.approx(1.0 / 17.0)


def test_frontend_passband_and_tone_localization_500_to_850_hz() -> None:
    """Verify 16-bin passband (437.5-906.25 Hz) & 500-850 Hz localization."""
    frontend = StreamingCwFrontend()
    freqs = frontend.frequencies_hz
    assert FRONTEND_START_BIN == 14
    assert freqs.shape == (16,)
    assert float(freqs[0]) == pytest.approx(437.5)
    assert float(freqs[-1]) == pytest.approx(906.25)
    assert frontend.config.frame_rate_hz == pytest.approx(125.0)
    assert sample_to_frame_index(0) == 0
    assert sample_to_frame_index(130) == 2

    for target_hz in (500.0, 575.0, 700.0, 775.0, 850.0):
        gen = MorseCodeGenerator(
            wpm=35.0,
            tone_hz=target_hz,
            snr_db=10.0,
            sample_rate=8000,
            seed=42,
            speaker_enabled=False,
        )
        audio = gen.synthesize_text("CQ DE W1ANT <KN>")
        feats = frontend.extract_features(audio)
        assert feats.dtype == np.float32
        assert feats.shape[1] == 16
        assert float(np.min(feats)) >= 0.0
        assert float(np.max(feats)) <= 1.0

        peak_bin = int(np.argmax(np.percentile(feats, 95, axis=0)))
        assert abs(float(freqs[peak_bin]) - target_hz) <= 31.25

    # Verify 5 WPM long dahs ("0" = 4.56 s) do not droop under causal EMA.
    slow_gen = MorseCodeGenerator(
        wpm=5.0,
        tone_hz=718.75,
        snr_db=20.0,
        sample_rate=8000,
        seed=7,
        speaker_enabled=False,
    )
    slow_audio = slow_gen.synthesize_text("0")
    slow_feats = frontend.extract_features(slow_audio)
    bin_718 = int(np.argmin(np.abs(freqs - 718.75)))
    # Check 1st dah (~0.36 s -> frame 45) vs 5th dah (~4.2 s -> frame 525).
    assert float(slow_feats[45, bin_718]) > 0.75
    assert float(slow_feats[525, bin_718]) > 0.75

    # Verify weak -10 dB SNR still separates key-down tone from key-up gap.
    weak_gen = MorseCodeGenerator(
        wpm=10.0,
        tone_hz=718.75,
        snr_db=-10.0,
        sample_rate=8000,
        seed=101,
        speaker_enabled=False,
    )
    weak_audio = weak_gen.synthesize_text("T   T")
    weak_feats = frontend.extract_features(weak_audio)
    # First dah [0, 0.36 s] (frames 2..40); word gap [0.45, 1.1 s] (60..130).
    dah_mean = float(np.mean(weak_feats[4:38, bin_718]))
    gap_mean = float(np.mean(weak_feats[65:125, bin_718]))
    assert dah_mean > gap_mean + 0.08


def test_strict_zero_lookahead_causality_and_chunk_streaming() -> None:
    """Verify prefix causality (0 future leakage) and chunk equivalence."""
    gen_quiet = MorseCodeGenerator(
        wpm=20.0,
        tone_hz=700.0,
        snr_db=0.0,
        fading_db=8.0,
        fading_period=12.0,
        sample_rate=8000,
        seed=55,
        speaker_enabled=False,
    )
    part1 = gen_quiet.synthesize_text("CQ CQ DE W1ANT K ")
    # Append loud burst in future to prove future cannot alter past frames.
    part2 = np.full(16000, 0.95, dtype=np.float32)
    combined = np.concatenate((part1, part2))

    frontend = StreamingCwFrontend()
    feats_prefix = frontend.extract_features(part1, pad_end=False)
    feats_full = frontend.extract_features(combined, pad_end=False)
    n_pre = feats_prefix.shape[0]
    assert n_pre > 50
    assert np.allclose(feats_full[:n_pre], feats_prefix, atol=1e-6)

    # Stream in prime-sized 317-sample chunks and compare to batch extraction.
    batch_padded = frontend.extract_features(part1, pad_end=True)
    frontend.reset()
    pieces: list[np.ndarray[tuple[int, int], np.dtype[np.float32]]] = []
    for idx in range(0, part1.size, 317):
        out = frontend.process_chunk(part1[idx : idx + 317], finalize=False)
        if out.shape[0] > 0:
            pieces.append(out)
    tail = frontend.process_chunk(
        np.zeros(0, dtype=np.float32),
        finalize=True,
    )
    if tail.shape[0] > 0:
        pieces.append(tail)
    streamed = np.concatenate(pieces, axis=0)
    assert streamed.shape == batch_padded.shape
    assert np.allclose(streamed, batch_padded, atol=1e-6)


def test_extract_wav_features_and_config_validation(tmp_path: Path) -> None:
    """Verify .wav.gz helper and CwFrontendConfig validation checks."""
    gz_8k = tmp_path / "cw8k.wav.gz"
    MorseCodeGenerator(
        wpm=22.0,
        tone_hz=700.0,
        snr_db=18.0,
        sample_rate=8000,
        seed=11,
        speaker_enabled=False,
        output_file=gz_8k,
    ).transmit_text("TU 73")
    feats = extract_wav_features(gz_8k)
    assert feats.ndim == 2
    assert feats.shape[1] == 16

    gz_44k = tmp_path / "cw44k.wav.gz"
    MorseCodeGenerator(
        wpm=20.0,
        sample_rate=44100,
        speaker_enabled=False,
        output_file=gz_44k,
    ).transmit_text("E")
    with pytest.raises(ValueError, match="sample_rate=8000"):
        extract_wav_features(gz_44k)

    with pytest.raises(ValueError, match="sample_rate"):
        CwFrontendConfig(sample_rate=4000)
    with pytest.raises(ValueError, match="n_fft"):
        CwFrontendConfig(win_samples=128, n_fft=64)
    with pytest.raises(ValueError, match="exceed RFFT"):
        CwFrontendConfig(n_fft=256, start_bin=120, num_bins=16)
    with pytest.raises(ValueError, match="ema_shift"):
        CwFrontendConfig(ema_shift=0)
