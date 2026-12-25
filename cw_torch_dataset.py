"""Windowed .wav.gz PyTorch Dataset and CTC batch collator for CW training."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.utils.data import Dataset

from cw_dataset_builder import (
    ManifestRecord,
    ParameterSampler,
    SamplerConfig,
    SplitName,
    load_manifest,
)
from cw_features import CwFrontendConfig, StreamingCwFrontend
from cw_tokenizer import CwTokenizer
from morse_generator import AudioSpan, MorseCodeGenerator, PartyConfig
from wav_spectrogram import load_wav_mono

TRAILING_TAIL_SECONDS: Final[float] = 0.35
OTF_PROSIGN_INJECT_PROB: Final[float] = 0.65
OTF_PROSIGN_TURNS: Final[tuple[str, ...]] = (
    "PSE <AS>",
    "QRX <AS>",
    "QRX PSE <AS>",
    "<AS>",
    "R <AS>",
    "= <BK>",
    "= <BK> +",
    "<BK> GA <KN>",
)


@dataclass(frozen=True)
class WindowSample:
    """Single extracted causal feature sequence and tokenized CTC target."""

    features: Tensor
    targets: Tensor
    transcript: str
    qso_id: int
    wpm: float
    snr_db: float


@dataclass(frozen=True)
class CwBatch:
    """Padded mini-batch of CW STFT features and 1D packed CTC targets."""

    features: Tensor
    feature_lengths: Tensor
    targets: Tensor
    target_lengths: Tensor
    transcripts: tuple[str, ...]


@dataclass(frozen=True)
class WindowDatasetConfig:
    """Configuration for word-aligned .wav.gz window extraction."""

    min_window_s: float = 8.0
    max_window_s: float = 16.0
    windows_per_qso: int = 1
    random_windows: bool = True
    min_snr_db: float | None = None
    on_the_fly_prob: float = 0.0
    seed: int = 20261212

    def __post_init__(self) -> None:
        """Validate window durations, repeat counts, and augmentation prob."""
        if self.min_window_s <= 0.0 or self.max_window_s < self.min_window_s:
            raise ValueError(
                f"Invalid window range [{self.min_window_s}, "
                f"{self.max_window_s}]"
            )
        if self.windows_per_qso < 1:
            raise ValueError("windows_per_qso must be >= 1")
        if not (0.0 <= self.on_the_fly_prob <= 1.0):
            raise ValueError("on_the_fly_prob must be in [0.0, 1.0]")


def select_word_span_range(
    spans: Sequence[AudioSpan],
    sample_rate: int,
    min_window_s: float,
    max_window_s: float,
    rng: np.random.Generator | None,
) -> tuple[int, int]:
    """Choose inclusive (start_idx, end_idx) word indices fitting target_s."""
    n_words = len(spans)
    if n_words == 0:
        raise ValueError("Cannot select window from empty spans")

    if rng is None:
        start_idx = 0
        target_samples = int(round(max_window_s * sample_rate))
    else:
        start_idx = int(rng.integers(0, n_words))
        target_s = float(rng.uniform(min_window_s, max_window_s))
        target_samples = int(round(target_s * sample_rate))
        min_samples = int(round(min_window_s * sample_rate))
        # Walk start_idx backward if near end of QSO to fill min_window_s.
        while (
            start_idx > 0
            and (spans[-1].end_sample - spans[start_idx].start_sample)
            < min_samples
        ):
            start_idx -= 1

    end_idx = start_idx
    base_sample = spans[start_idx].start_sample
    while end_idx + 1 < n_words:
        cand_span = spans[end_idx + 1].end_sample - base_sample
        if cand_span > target_samples:
            break
        end_idx += 1
    return start_idx, end_idx


def slice_audio_for_spans(
    samples: NDArray[np.float32],
    spans: Sequence[AudioSpan],
    start_idx: int,
    end_idx: int,
    sample_rate: int,
    snr_db: float | None,
    rng: np.random.Generator | None = None,
) -> NDArray[np.float32]:
    """Slice PCM waveform for spans[start..end] with natural key-up margins."""
    first = spans[start_idx]
    last = spans[end_idx]

    if start_idx > 0:
        prev_end = spans[start_idx - 1].end_sample
        lead_pad = (first.start_sample - prev_end) // 2
        left = max(0, first.start_sample - lead_pad)
    else:
        left = 0

    tail_needed = int(round(TRAILING_TAIL_SECONDS * sample_rate))
    if end_idx + 1 < len(spans):
        next_start = spans[end_idx + 1].start_sample
        gap_after = next_start - last.end_sample
        trail_pad = max(gap_after // 2, min(gap_after, tail_needed))
        right = min(int(samples.size), last.end_sample + trail_pad)
        return samples[left:right].copy()

    core = samples[left : int(samples.size)]
    tail = _build_trailing_tail(tail_needed, snr_db, core, rng)
    return np.concatenate((core, tail))


def _build_trailing_tail(
    num_samples: int,
    snr_db: float | None,
    reference_audio: NDArray[np.float32],
    rng: np.random.Generator | None,
) -> NDArray[np.float32]:
    """Synthesize brief key-up tail so causal decoder sees end-of-char."""
    if num_samples <= 0:
        return np.zeros(0, dtype=np.float32)
    if snr_db is None or reference_audio.size == 0:
        return np.zeros(num_samples, dtype=np.float32)

    noise_per_amp = (1.0 / math.sqrt(2.0)) * math.pow(10.0, -snr_db / 20.0)
    amp = min(0.5, 0.90 / (1.0 + 4.0 * noise_per_amp))
    sigma = (amp / math.sqrt(2.0)) * math.pow(10.0, -snr_db / 20.0)
    gen = rng if rng is not None else np.random.default_rng(0)
    tail = gen.normal(0.0, sigma, size=num_samples)
    return np.clip(tail, -1.0, 1.0).astype(np.float32)


class CwWindowDataset(Dataset[WindowSample]):
    """PyTorch Dataset yielding causal (T, 16) windows from .wav.gz QSOs."""

    def __init__(
        self,
        manifest_path: str | Path,
        split: SplitName = "train",
        dataset_config: WindowDatasetConfig | None = None,
        frontend_config: CwFrontendConfig | None = None,
        sampler_config: SamplerConfig | None = None,
    ) -> None:
        self._manifest_path: Path = Path(manifest_path)
        self._dataset_root: Path = self._manifest_path.parent
        self._cfg: WindowDatasetConfig = (
            dataset_config
            if dataset_config is not None
            else WindowDatasetConfig()
        )
        self._fe_cfg: CwFrontendConfig = (
            frontend_config
            if frontend_config is not None
            else CwFrontendConfig()
        )
        self._tokenizer: CwTokenizer = CwTokenizer()
        self._sampler: ParameterSampler = ParameterSampler(
            base_seed=self._cfg.seed + 99991,
            config=sampler_config,
        )

        raw_records = load_manifest(self._manifest_path, split=split)
        if self._cfg.min_snr_db is not None:
            floor = self._cfg.min_snr_db
            raw_records = [r for r in raw_records if r.snr_db >= floor]
        if not raw_records:
            raise ValueError(
                f"No manifest records matched split={split!r}, "
                f"min_snr_db={self._cfg.min_snr_db}"
            )
        self._records: list[ManifestRecord] = raw_records
        self._epoch: int = 0

    @property
    def records(self) -> list[ManifestRecord]:
        """Filtered manifest records backing this dataset split."""
        return self._records

    @property
    def tokenizer(self) -> CwTokenizer:
        """Tokenizer instance used to encode transcripts."""
        return self._tokenizer

    def set_epoch(self, epoch: int) -> None:
        """Advance epoch seed so each epoch draws fresh random windows."""
        self._epoch = int(epoch)

    def __len__(self) -> int:
        """Total number of window samples per epoch."""
        return len(self._records) * self._cfg.windows_per_qso

    def __getitem__(self, index: int) -> WindowSample:
        """Extract or synthesize one word-aligned CW audio window."""
        if not (0 <= index < len(self)):
            raise IndexError(f"Index {index} out of range [0, {len(self)})")
        rec = self._records[index // self._cfg.windows_per_qso]
        rng: np.random.Generator | None = None
        if self._cfg.random_windows:
            seq = np.random.SeedSequence(
                [self._cfg.seed, self._epoch, index, rec.qso_id]
            )
            rng = np.random.default_rng(seq)

        start_idx, end_idx = select_word_span_range(
            spans=rec.spans,
            sample_rate=rec.sample_rate,
            min_window_s=self._cfg.min_window_s,
            max_window_s=self._cfg.max_window_s,
            rng=rng,
        )
        win_spans = rec.spans[start_idx : end_idx + 1]

        use_otf = (
            rng is not None
            and self._cfg.on_the_fly_prob > 0.0
            and float(rng.random()) < self._cfg.on_the_fly_prob
        )
        if use_otf and rng is not None:
            audio, transcript, wpm, snr_db = self._synthesize_on_the_fly(
                window_spans=win_spans,
                rec_wpm=rec.wpm,
                rng=rng,
            )
        else:
            transcript = " ".join(s.text for s in win_spans)
            wav_path = self._dataset_root / rec.audio_path
            rate, full_audio = load_wav_mono(wav_path)
            if rate != self._fe_cfg.sample_rate:
                raise ValueError(
                    f"Expected {self._fe_cfg.sample_rate} Hz, got {rate} Hz"
                )
            audio = slice_audio_for_spans(
                samples=full_audio,
                spans=rec.spans,
                start_idx=start_idx,
                end_idx=end_idx,
                sample_rate=rate,
                snr_db=rec.snr_db,
                rng=rng,
            )
            wpm = rec.wpm
            snr_db = rec.snr_db

        frontend = StreamingCwFrontend(self._fe_cfg)
        feats_np = frontend.extract_features(audio, pad_end=True)
        target_ids = self._tokenizer.encode(transcript)

        return WindowSample(
            features=torch.from_numpy(feats_np),
            targets=torch.tensor(target_ids, dtype=torch.long),
            transcript=transcript,
            qso_id=rec.qso_id,
            wpm=wpm,
            snr_db=snr_db,
        )

    def _synthesize_on_the_fly(
        self,
        window_spans: Sequence[AudioSpan],
        rec_wpm: float,
        rng: np.random.Generator,
    ) -> tuple[NDArray[np.float32], str, float, float]:
        """Synthesize bounded two-party CW window with <AS>/<BK> turns."""
        draw_id = int(rng.integers(0, 10_000_000))
        p = self._sampler.sample_for_qso(draw_id)
        snr = p.snr_db
        if self._cfg.min_snr_db is not None and snr < self._cfg.min_snr_db:
            snr = float(rng.uniform(self._cfg.min_snr_db, 25.0))

        speed_scale = min(1.0, p.wpm / max(rec_wpm, 1.0))
        keep_n = max(1, int(math.ceil(len(window_spans) * speed_scale)))
        src_spans = window_spans[-keep_n:]

        lines = _group_spans_into_lines(src_spans)
        if float(rng.random()) < OTF_PROSIGN_INJECT_PROB:
            extra_idx = int(rng.integers(0, len(OTF_PROSIGN_TURNS)))
            lines.append(OTF_PROSIGN_TURNS[extra_idx])

        parties = (
            PartyConfig(
                wpm=p.wpm_a,
                tone_hz=p.tone_hz_a,
                dah_ratio=p.dah_ratio_a,
                initial_fading_phase=p.initial_fading_phase,
            ),
            PartyConfig(
                wpm=p.wpm_b,
                tone_hz=p.tone_hz_b,
                dah_ratio=p.dah_ratio_b,
                initial_fading_phase=p.initial_fading_phase_b,
            ),
        )
        if src_spans and src_spans[0].party_index == 1:
            parties = (parties[1], parties[0])

        rate = self._fe_cfg.sample_rate
        gen = MorseCodeGenerator(
            wpm=parties[0].wpm,
            tone_hz=parties[0].tone_hz,
            dah_ratio=parties[0].dah_ratio,
            speaker_enabled=False,
            snr_db=snr,
            fading_db=p.fading_db,
            fading_period=p.fading_period,
            sample_rate=rate,
            seed=p.audio_seed,
            initial_fading_phase=parties[0].initial_fading_phase,
        )
        core, otf_spans = gen.synthesize_qso_with_spans(
            "\n".join(lines),
            parties=parties,
            normalize_prosigns=False,
        )
        max_samples = int(round(self._cfg.max_window_s * rate))
        first_k = _trim_leading_spans(otf_spans, max_samples)
        sliced = slice_audio_for_spans(
            samples=core,
            spans=otf_spans,
            start_idx=first_k,
            end_idx=len(otf_spans) - 1,
            sample_rate=rate,
            snr_db=snr,
            rng=rng,
        )
        transcript = " ".join(s.text for s in otf_spans[first_k:])
        return sliced, transcript, p.wpm, snr


def _trim_leading_spans(
    spans: Sequence[AudioSpan],
    max_samples: int,
) -> int:
    """Return earliest start index keeping span duration <= max_samples."""
    if len(spans) <= 1:
        return 0
    end_sample = spans[-1].end_sample
    first_k = 0
    while (
        first_k + 1 < len(spans)
        and (end_sample - spans[first_k].start_sample) > max_samples
    ):
        first_k += 1
    return first_k


def _group_spans_into_lines(spans: Sequence[AudioSpan]) -> list[str]:
    """Group contiguous AudioSpan items by line_index into turn lines."""
    lines: list[str] = []
    cur_words: list[str] = []
    cur_line: int | None = None
    for span in spans:
        if cur_line is not None and span.line_index != cur_line:
            if cur_words:
                lines.append(" ".join(cur_words))
            cur_words = []
        cur_words.append(span.text)
        cur_line = span.line_index
    if cur_words:
        lines.append(" ".join(cur_words))
    return lines


def collate_cw_batch(samples: Sequence[WindowSample]) -> CwBatch:
    """Pad variable-length (T, F) features and pack 1D CTC targets."""
    if not samples:
        raise ValueError("Cannot collate empty WindowSample list")

    batch_size = len(samples)
    num_bins = int(samples[0].features.shape[1])
    feat_lens = [int(s.features.shape[0]) for s in samples]
    max_t = max(feat_lens)

    padded_feats = torch.zeros(
        (batch_size, max_t, num_bins),
        dtype=torch.float32,
    )
    target_chunks: list[Tensor] = []
    tgt_lens: list[int] = []
    transcripts: list[str] = []

    for idx, item in enumerate(samples):
        t_len = feat_lens[idx]
        padded_feats[idx, :t_len, :] = item.features
        target_chunks.append(item.targets)
        tgt_lens.append(int(item.targets.numel()))
        transcripts.append(item.transcript)

    return CwBatch(
        features=padded_feats,
        feature_lengths=torch.tensor(feat_lens, dtype=torch.long),
        targets=torch.cat(target_chunks, dim=0),
        target_lengths=torch.tensor(tgt_lens, dtype=torch.long),
        transcripts=tuple(transcripts),
    )
