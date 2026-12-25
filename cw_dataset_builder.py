"""Parameter sampler and parallel .wav.gz dataset builder for CW QSOs."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, NotRequired, TypedDict

import numpy as np

from morse_generator import (
    AudioSpan,
    MorseCodeGenerator,
    PartyConfig,
    normalize_qso_prosigns,
    parse_qso_turns,
)

logger = logging.getLogger(__name__)

SplitName = Literal["train", "val", "test"]

DEFAULT_DATASET_SAMPLE_RATE: Final[int] = 8000
DEFAULT_BASE_SEED: Final[int] = 20261212
DEFAULT_GZIP_LEVEL: Final[int] = 5
QSO_FILENAME_RE: Final[re.Pattern[str]] = re.compile(r"^(\d+)_qso\.txt$")


RawSpanTuple = (
    tuple[int, int, int, str] | tuple[int, int, int, str, int]
)


class RawManifestDict(TypedDict):
    """Strict JSON schema for serialized manifest.jsonl lines."""

    qso_id: int
    split: SplitName
    text_path: str
    audio_path: str
    transcript: str
    sample_rate: int
    num_samples: int
    duration_s: float
    wpm: float
    tone_hz: float
    dah_ratio: float
    wpm_a: NotRequired[float]
    wpm_b: NotRequired[float]
    tone_hz_a: NotRequired[float]
    tone_hz_b: NotRequired[float]
    dah_ratio_a: NotRequired[float]
    dah_ratio_b: NotRequired[float]
    snr_db: float
    fading_db: float
    fading_period: float
    initial_fading_phase: float
    initial_fading_phase_b: NotRequired[float]
    turn_delays_s: NotRequired[list[float]]
    audio_seed: int
    spans: list[RawSpanTuple]


@dataclass(frozen=True)
class SamplerConfig:
    """Probability distribution hyper-parameters for CW synthesis."""

    min_wpm: float = 5.0
    max_wpm: float = 35.0
    center_wpm: float = 20.0
    wpm_std: float = 3.5
    wpm_gaussian_weight: float = 0.75

    min_tone_hz: float = 500.0
    max_tone_hz: float = 850.0
    tone_beta_a: float = 3.0
    tone_beta_b: float = 2.5
    tone_beta_weight: float = 0.80

    min_party_tone_diff_hz: float = 5.0
    max_party_tone_diff_hz: float = 100.0
    min_party_wpm_diff: float = 0.5
    max_party_wpm_diff: float = 5.0
    min_turn_delay_s: float = 0.5
    max_turn_delay_s: float = 1.0

    ratio_min: float = 2.35
    ratio_max: float = 3.65
    ratio_centers: tuple[float, float, float] = (3.0, 2.5, 3.5)
    ratio_stds: tuple[float, float, float] = (0.05, 0.08, 0.08)
    ratio_weights: tuple[float, float, float] = (0.80, 0.10, 0.10)

    snr_min_db: float = -10.0
    snr_high_threshold_db: float = 15.0
    snr_max_db: float = 25.0
    snr_high_weight: float = 0.70

    fading_prob: float = 0.85
    fading_min_db: float = 5.0
    fading_max_db: float = 10.0
    fading_min_period_s: float = 10.0
    fading_max_period_s: float = 20.0


@dataclass(frozen=True)
class SampleParams:
    """Sampled two-party physical signal parameters for one CW QSO."""

    qso_id: int
    wpm: float
    tone_hz: float
    dah_ratio: float
    snr_db: float
    fading_db: float
    fading_period: float
    initial_fading_phase: float
    audio_seed: int
    wpm_a: float = 20.0
    wpm_b: float = 20.0
    tone_hz_a: float = 700.0
    tone_hz_b: float = 700.0
    dah_ratio_a: float = 3.0
    dah_ratio_b: float = 3.0
    initial_fading_phase_b: float = 0.0


@dataclass(frozen=True)
class ManifestRecord:
    """Metadata and word-level audio alignment for one generated .wav.gz."""

    qso_id: int
    split: SplitName
    text_path: str
    audio_path: str
    transcript: str
    sample_rate: int
    num_samples: int
    duration_s: float
    wpm: float
    tone_hz: float
    dah_ratio: float
    snr_db: float
    fading_db: float
    fading_period: float
    initial_fading_phase: float
    audio_seed: int
    spans: tuple[AudioSpan, ...]
    wpm_a: float = 20.0
    wpm_b: float = 20.0
    tone_hz_a: float = 700.0
    tone_hz_b: float = 700.0
    dah_ratio_a: float = 3.0
    dah_ratio_b: float = 3.0
    initial_fading_phase_b: float = 0.0
    turn_delays_s: tuple[float, ...] = ()

    def to_dict(self) -> RawManifestDict:
        """Convert record into a JSON-serializable dictionary."""
        packed_spans: list[RawSpanTuple] = [
            (
                s.start_sample,
                s.end_sample,
                s.line_index,
                s.text,
                s.party_index,
            )
            for s in self.spans
        ]
        return {
            "qso_id": self.qso_id,
            "split": self.split,
            "text_path": self.text_path,
            "audio_path": self.audio_path,
            "transcript": self.transcript,
            "sample_rate": self.sample_rate,
            "num_samples": self.num_samples,
            "duration_s": self.duration_s,
            "wpm": self.wpm,
            "tone_hz": self.tone_hz,
            "dah_ratio": self.dah_ratio,
            "wpm_a": self.wpm_a,
            "wpm_b": self.wpm_b,
            "tone_hz_a": self.tone_hz_a,
            "tone_hz_b": self.tone_hz_b,
            "dah_ratio_a": self.dah_ratio_a,
            "dah_ratio_b": self.dah_ratio_b,
            "snr_db": self.snr_db,
            "fading_db": self.fading_db,
            "fading_period": self.fading_period,
            "initial_fading_phase": self.initial_fading_phase,
            "initial_fading_phase_b": self.initial_fading_phase_b,
            "turn_delays_s": list(self.turn_delays_s),
            "audio_seed": self.audio_seed,
            "spans": packed_spans,
        }

    def to_json_line(self) -> str:
        """Serialize record as a compact single-line JSON string."""
        return json.dumps(self.to_dict(), separators=(",", ":"))

    @classmethod
    def from_dict(cls, raw: RawManifestDict) -> ManifestRecord:
        """Reconstruct a typed ManifestRecord from a parsed JSON dict."""
        spans = tuple(
            AudioSpan(
                text=str(item[3]),
                start_sample=int(item[0]),
                end_sample=int(item[1]),
                line_index=int(item[2]),
                party_index=int(item[4]) if len(item) == 5 else 0,
            )
            for item in raw["spans"]
        )
        base_wpm = float(raw["wpm"])
        base_tone = float(raw["tone_hz"])
        base_ratio = float(raw["dah_ratio"])
        base_phase = float(raw["initial_fading_phase"])
        wpm_a = float(raw["wpm_a"]) if "wpm_a" in raw else base_wpm
        wpm_b = float(raw["wpm_b"]) if "wpm_b" in raw else base_wpm
        tone_a = float(raw["tone_hz_a"]) if "tone_hz_a" in raw else base_tone
        tone_b = float(raw["tone_hz_b"]) if "tone_hz_b" in raw else base_tone
        ratio_a = (
            float(raw["dah_ratio_a"]) if "dah_ratio_a" in raw else base_ratio
        )
        ratio_b = (
            float(raw["dah_ratio_b"]) if "dah_ratio_b" in raw else base_ratio
        )
        phase_b = (
            float(raw["initial_fading_phase_b"])
            if "initial_fading_phase_b" in raw
            else base_phase
        )
        delays = (
            tuple(float(d) for d in raw["turn_delays_s"])
            if "turn_delays_s" in raw
            else ()
        )
        return cls(
            qso_id=int(raw["qso_id"]),
            split=raw["split"],
            text_path=str(raw["text_path"]),
            audio_path=str(raw["audio_path"]),
            transcript=str(raw["transcript"]),
            sample_rate=int(raw["sample_rate"]),
            num_samples=int(raw["num_samples"]),
            duration_s=float(raw["duration_s"]),
            wpm=base_wpm,
            tone_hz=base_tone,
            dah_ratio=base_ratio,
            snr_db=float(raw["snr_db"]),
            fading_db=float(raw["fading_db"]),
            fading_period=float(raw["fading_period"]),
            initial_fading_phase=base_phase,
            audio_seed=int(raw["audio_seed"]),
            spans=spans,
            wpm_a=wpm_a,
            wpm_b=wpm_b,
            tone_hz_a=tone_a,
            tone_hz_b=tone_b,
            dah_ratio_a=ratio_a,
            dah_ratio_b=ratio_b,
            initial_fading_phase_b=phase_b,
            turn_delays_s=delays,
        )


@dataclass(frozen=True)
class _SynthesisJob:
    """Serializable worker task specification for one QSO file."""

    qso_id: int
    split: SplitName
    text_file: Path
    rel_text_path: str
    output_dir: Path
    rel_audio_path: str
    params: SampleParams
    sample_rate: int
    gzip_level: int
    base_seed: int
    sampler_config: SamplerConfig


def assign_split(qso_id: int) -> SplitName:
    """Deterministically partition QSO IDs into 80/10/10 train/val/test."""
    bucket = qso_id % 10
    if bucket == 8:
        return "val"
    if bucket == 9:
        return "test"
    return "train"


class ParameterSampler:
    """Deterministic per-QSO sampler matching target CW signal statistics."""

    def __init__(
        self,
        base_seed: int = DEFAULT_BASE_SEED,
        config: SamplerConfig | None = None,
    ) -> None:
        self._base_seed: int = int(base_seed)
        self._cfg: SamplerConfig = (
            config if config is not None else SamplerConfig()
        )

    @property
    def base_seed(self) -> int:
        """Master RNG seed from which per-QSO seeds are derived."""
        return self._base_seed

    @property
    def config(self) -> SamplerConfig:
        """Active distribution hyper-parameter configuration."""
        return self._cfg

    def sample_for_qso(self, qso_id: int) -> SampleParams:
        """Draw deterministic two-party signal parameters for qso_id."""
        if qso_id < 0:
            raise ValueError(f"qso_id must be >= 0, got {qso_id}")
        seq = np.random.SeedSequence([self._base_seed, qso_id])
        param_seq, audio_seq = seq.spawn(2)
        rng = np.random.default_rng(param_seq)
        audio_seed = int(audio_seq.generate_state(1, dtype=np.uint32)[0])

        cfg = self._cfg
        wpm_a = round(self._sample_wpm(rng), 3)
        wpm_b = round(
            self._sample_partner_value(
                rng=rng,
                val_a=wpm_a,
                lo_bound=cfg.min_wpm,
                hi_bound=cfg.max_wpm,
                min_diff=cfg.min_party_wpm_diff,
                max_diff=cfg.max_party_wpm_diff,
            ),
            3,
        )
        tone_a = round(self._sample_tone_hz(rng), 2)
        tone_b = round(
            self._sample_partner_value(
                rng=rng,
                val_a=tone_a,
                lo_bound=cfg.min_tone_hz,
                hi_bound=cfg.max_tone_hz,
                min_diff=cfg.min_party_tone_diff_hz,
                max_diff=cfg.max_party_tone_diff_hz,
            ),
            2,
        )
        ratio_a = round(self._sample_dah_ratio(rng), 3)
        ratio_b = round(self._sample_dah_ratio(rng), 3)
        snr_db = round(self._sample_snr_db(rng), 2)
        fading_db, fading_period, phase_a, phase_b = self._sample_fading(rng)
        mean_wpm = round(0.5 * (wpm_a + wpm_b), 3)

        return SampleParams(
            qso_id=qso_id,
            wpm=mean_wpm,
            tone_hz=tone_a,
            dah_ratio=ratio_a,
            snr_db=snr_db,
            fading_db=round(fading_db, 3),
            fading_period=round(fading_period, 3),
            initial_fading_phase=round(phase_a, 5),
            audio_seed=audio_seed,
            wpm_a=wpm_a,
            wpm_b=wpm_b,
            tone_hz_a=tone_a,
            tone_hz_b=tone_b,
            dah_ratio_a=ratio_a,
            dah_ratio_b=ratio_b,
            initial_fading_phase_b=round(phase_b, 5),
        )

    def sample_turn_delays(
        self,
        qso_id: int,
        num_switches: int,
    ) -> tuple[float, ...]:
        """Draw deterministic inter-party turn delays in [0.5, 1.0] s."""
        if qso_id < 0:
            raise ValueError(f"qso_id must be >= 0, got {qso_id}")
        if num_switches <= 0:
            return ()
        seq = np.random.SeedSequence([self._base_seed, qso_id, 1])
        rng = np.random.default_rng(seq)
        cfg = self._cfg
        raw = rng.uniform(
            cfg.min_turn_delay_s,
            cfg.max_turn_delay_s,
            size=num_switches,
        )
        return tuple(round(float(d), 4) for d in raw)

    @staticmethod
    def _sample_partner_value(
        rng: np.random.Generator,
        val_a: float,
        lo_bound: float,
        hi_bound: float,
        min_diff: float,
        max_diff: float,
    ) -> float:
        """Draw Party B parameter within [min_diff, max_diff] of Party A."""
        lo = max(lo_bound, val_a - max_diff)
        hi = min(hi_bound, val_a + max_diff)
        if hi <= lo:
            return lo
        eff_min = min(min_diff, 0.25 * (hi - lo))
        left_hi = max(lo, val_a - eff_min)
        right_lo = min(hi, val_a + eff_min)
        left_w = max(0.0, left_hi - lo)
        right_w = max(0.0, hi - right_lo)
        total_w = left_w + right_w
        if total_w <= 0.0:
            return float(rng.uniform(lo, hi))
        if float(rng.random()) * total_w < left_w:
            return float(rng.uniform(lo, left_hi))
        return float(rng.uniform(right_lo, hi))

    def _sample_wpm(self, rng: np.random.Generator) -> float:
        """Sample WPM mostly near 20 WPM with full [5, 35] WPM support."""
        cfg = self._cfg
        if float(rng.random()) < cfg.wpm_gaussian_weight:
            for _ in range(16):
                candidate = float(rng.normal(cfg.center_wpm, cfg.wpm_std))
                if cfg.min_wpm <= candidate <= cfg.max_wpm:
                    return candidate
        return float(rng.uniform(cfg.min_wpm, cfg.max_wpm))

    def _sample_tone_hz(self, rng: np.random.Generator) -> float:
        """Sample tone frequency in [500, 850] Hz with mode at 700 Hz."""
        cfg = self._cfg
        if float(rng.random()) < cfg.tone_beta_weight:
            unit = float(rng.beta(cfg.tone_beta_a, cfg.tone_beta_b))
            span = cfg.max_tone_hz - cfg.min_tone_hz
            return cfg.min_tone_hz + span * unit
        return float(rng.uniform(cfg.min_tone_hz, cfg.max_tone_hz))

    def _sample_dah_ratio(self, rng: np.random.Generator) -> float:
        """Sample dah-to-dot ratio centered at 3.0 with 2.5 and 3.5 modes."""
        cfg = self._cfg
        mode_idx = int(rng.choice(3, p=cfg.ratio_weights))
        raw = float(
            rng.normal(
                cfg.ratio_centers[mode_idx],
                cfg.ratio_stds[mode_idx],
            )
        )
        return float(min(max(raw, cfg.ratio_min), cfg.ratio_max))

    def _sample_snr_db(self, rng: np.random.Generator) -> float:
        """Sample SNR in [-10, 25] dB with most samples above 15 dB."""
        cfg = self._cfg
        if float(rng.random()) < cfg.snr_high_weight:
            return float(
                rng.uniform(cfg.snr_high_threshold_db, cfg.snr_max_db)
            )
        return float(rng.uniform(cfg.snr_min_db, cfg.snr_high_threshold_db))

    def _sample_fading(
        self,
        rng: np.random.Generator,
    ) -> tuple[float, float, float, float]:
        """Sample 85/15 QSB depth (5-10 dB), period (10-20 s), & 2 phases."""
        cfg = self._cfg
        if float(rng.random()) >= cfg.fading_prob:
            return 0.0, 0.0, 0.0, 0.0
        depth = float(rng.uniform(cfg.fading_min_db, cfg.fading_max_db))
        period = float(
            rng.uniform(cfg.fading_min_period_s, cfg.fading_max_period_s)
        )
        phase_a = float(rng.uniform(0.0, 2.0 * math.pi))
        phase_b = float(rng.uniform(0.0, 2.0 * math.pi))
        return depth, period, phase_a, phase_b


def discover_qso_files(
    samples_dir: str | Path,
    start_id: int = 0,
    end_id: int | None = None,
    limit: int | None = None,
) -> list[tuple[int, Path]]:
    """Discover and filter NNNN_qso.txt files sorted ascending by ID."""
    root = Path(samples_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Samples directory not found: {root}")
    if limit is not None and limit <= 0:
        raise ValueError(f"limit must be positive when set, got {limit}")

    matched: list[tuple[int, Path]] = []
    for entry in root.iterdir():
        if not entry.is_file():
            continue
        m = QSO_FILENAME_RE.match(entry.name)
        if m is None:
            continue
        qso_id = int(m.group(1))
        if qso_id < start_id:
            continue
        if end_id is not None and qso_id > end_id:
            continue
        matched.append((qso_id, entry))

    matched.sort(key=lambda pair: pair[0])
    if limit is not None:
        return matched[:limit]
    return matched


def load_manifest(
    manifest_path: str | Path,
    split: SplitName | None = None,
) -> list[ManifestRecord]:
    """Read ManifestRecord entries from a manifest.jsonl file."""
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {path}")

    records: list[ManifestRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            raw: RawManifestDict = json.loads(stripped)
            rec = ManifestRecord.from_dict(raw)
            if split is None or rec.split == split:
                records.append(rec)
    return records


def _execute_synthesis_job(job: _SynthesisJob) -> ManifestRecord:
    """Synthesize one two-party QSO into an atomic .wav.gz file."""
    final_audio = job.output_dir / job.rel_audio_path
    final_audio.parent.mkdir(parents=True, exist_ok=True)
    tmp_audio = final_audio.with_name(
        f".tmp.{os.getpid()}.{final_audio.name}"
    )

    raw_text = job.text_file.read_text(encoding="utf-8")
    prepared = normalize_qso_prosigns(raw_text)
    turns = parse_qso_turns(prepared)
    num_switches = sum(
        1
        for idx in range(1, len(turns))
        if turns[idx].party_index != turns[idx - 1].party_index
    )
    sampler = ParameterSampler(
        base_seed=job.base_seed,
        config=job.sampler_config,
    )
    turn_delays = sampler.sample_turn_delays(job.qso_id, num_switches)

    p = job.params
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
    gen = MorseCodeGenerator(
        wpm=p.wpm_a,
        tone_hz=p.tone_hz_a,
        dah_ratio=p.dah_ratio_a,
        speaker_enabled=False,
        snr_db=p.snr_db,
        fading_db=p.fading_db,
        fading_period=p.fading_period,
        sample_rate=job.sample_rate,
        seed=p.audio_seed,
        initial_fading_phase=p.initial_fading_phase,
        gzip_compresslevel=job.gzip_level,
    )
    try:
        spans = gen.transmit_qso_with_spans(
            prepared,
            parties=parties,
            output_file=tmp_audio,
            turn_delays_s=turn_delays,
            normalize_prosigns=False,
        )
        tmp_audio.replace(final_audio)
    except BaseException:
        tmp_audio.unlink(missing_ok=True)
        raise

    num_samples = spans[-1].end_sample if spans else 0
    duration_s = round(num_samples / float(job.sample_rate), 4)
    transcript = " ".join(s.text for s in spans)

    return ManifestRecord(
        qso_id=job.qso_id,
        split=job.split,
        text_path=job.rel_text_path,
        audio_path=job.rel_audio_path,
        transcript=transcript,
        sample_rate=job.sample_rate,
        num_samples=num_samples,
        duration_s=duration_s,
        wpm=p.wpm,
        tone_hz=p.tone_hz,
        dah_ratio=p.dah_ratio,
        snr_db=p.snr_db,
        fading_db=p.fading_db,
        fading_period=p.fading_period,
        initial_fading_phase=p.initial_fading_phase,
        audio_seed=p.audio_seed,
        spans=tuple(spans),
        wpm_a=p.wpm_a,
        wpm_b=p.wpm_b,
        tone_hz_a=p.tone_hz_a,
        tone_hz_b=p.tone_hz_b,
        dah_ratio_a=p.dah_ratio_a,
        dah_ratio_b=p.dah_ratio_b,
        initial_fading_phase_b=p.initial_fading_phase_b,
        turn_delays_s=turn_delays,
    )


def _load_reusable_records(
    manifest_path: Path,
    output_dir: Path,
) -> dict[int, ManifestRecord]:
    """Load previously completed manifest records whose .wav.gz exists."""
    if not manifest_path.is_file():
        return {}
    reusable: dict[int, ManifestRecord] = {}
    for rec in load_manifest(manifest_path):
        wav_gz = output_dir / rec.audio_path
        if wav_gz.is_file() and wav_gz.stat().st_size > 0:
            reusable[rec.qso_id] = rec
    return reusable


def _run_jobs(
    jobs: list[_SynthesisJob],
    workers: int,
) -> list[ManifestRecord]:
    """Execute synthesis jobs sequentially or across a process pool."""
    if not jobs:
        return []
    if workers == 1:
        done: list[ManifestRecord] = []
        for idx, job in enumerate(jobs, start=1):
            done.append(_execute_synthesis_job(job))
            if idx % 100 == 0 or idx == len(jobs):
                logger.info("Synthesized %d / %d QSOs", idx, len(jobs))
        return done

    results: list[ManifestRecord] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_execute_synthesis_job, j): j for j in jobs}
        for idx, fut in enumerate(as_completed(futures), start=1):
            results.append(fut.result())
            if idx % 200 == 0 or idx == len(jobs):
                logger.info("Synthesized %d / %d QSOs", idx, len(jobs))
    return results


def _write_manifest_atomic(
    manifest_path: Path,
    records: list[ManifestRecord],
) -> None:
    """Write records sorted by qso_id to manifest.jsonl atomically."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_manifest = manifest_path.with_name(f".{manifest_path.name}.tmp")
    ordered = sorted(records, key=lambda r: r.qso_id)
    try:
        with tmp_manifest.open("w", encoding="utf-8") as handle:
            for rec in ordered:
                handle.write(rec.to_json_line() + "\n")
        tmp_manifest.replace(manifest_path)
    except BaseException:
        tmp_manifest.unlink(missing_ok=True)
        raise


def build_dataset(
    samples_dir: str | Path = "samples",
    output_dir: str | Path = "dataset",
    sample_rate: int = DEFAULT_DATASET_SAMPLE_RATE,
    base_seed: int = DEFAULT_BASE_SEED,
    gzip_level: int = DEFAULT_GZIP_LEVEL,
    workers: int = 1,
    start_id: int = 0,
    end_id: int | None = None,
    limit: int | None = None,
    skip_existing: bool = False,
    sampler_config: SamplerConfig | None = None,
) -> list[ManifestRecord]:
    """Synthesize compressed .wav.gz files and manifest.jsonl for CW QSOs."""
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    if sample_rate < 8000:
        raise ValueError(f"sample_rate must be >= 8000, got {sample_rate}")
    if not (0 <= gzip_level <= 9):
        raise ValueError(f"gzip_level must be in 0..9, got {gzip_level}")

    in_root = Path(samples_dir)
    out_root = Path(output_dir)
    manifest_path = out_root / "manifest.jsonl"
    qso_files = discover_qso_files(
        in_root,
        start_id=start_id,
        end_id=end_id,
        limit=limit,
    )

    existing = (
        _load_reusable_records(manifest_path, out_root)
        if skip_existing
        else {}
    )
    sampler = ParameterSampler(base_seed=base_seed, config=sampler_config)

    kept_records: dict[int, ManifestRecord] = dict(existing)
    jobs: list[_SynthesisJob] = []
    for qso_id, txt_path in qso_files:
        if skip_existing and qso_id in existing:
            continue
        split = assign_split(qso_id)
        rel_audio = f"{split}/{qso_id:04d}_qso.wav.gz"
        jobs.append(
            _SynthesisJob(
                qso_id=qso_id,
                split=split,
                text_file=txt_path,
                rel_text_path=str(txt_path),
                output_dir=out_root,
                rel_audio_path=rel_audio,
                params=sampler.sample_for_qso(qso_id),
                sample_rate=sample_rate,
                gzip_level=gzip_level,
                base_seed=sampler.base_seed,
                sampler_config=sampler.config,
            )
        )

    for rec in _run_jobs(jobs, workers=workers):
        kept_records[rec.qso_id] = rec

    all_records = sorted(kept_records.values(), key=lambda r: r.qso_id)
    _write_manifest_atomic(manifest_path, all_records)

    requested_ids = {qid for qid, _ in qso_files}
    return [r for r in all_records if r.qso_id in requested_ids]


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for parallel .wav.gz dataset synthesis."""
    default_workers = max(1, (os.cpu_count() or 2) - 2)
    parser = argparse.ArgumentParser(
        description="Build 8 kHz .wav.gz CW training dataset and manifest."
    )
    parser.add_argument(
        "--samples-dir",
        type=Path,
        default=Path("samples"),
        help="Input directory of NNNN_qso.txt files (default: samples).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("dataset"),
        help="Output dataset directory (default: dataset).",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=DEFAULT_DATASET_SAMPLE_RATE,
        help="Audio sample rate in Hz (default: 8000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_BASE_SEED,
        help="Master deterministic RNG seed (default: 20261212).",
    )
    parser.add_argument(
        "--gzip-level",
        type=int,
        default=DEFAULT_GZIP_LEVEL,
        help="Gzip compression level 0..9 (default: 5).",
    )
    parser.add_argument(
        "-j",
        "--workers",
        type=int,
        default=default_workers,
        help=f"Parallel worker processes (default: {default_workers}).",
    )
    parser.add_argument(
        "--start-id",
        type=int,
        default=0,
        help="Minimum QSO integer ID to include (default: 0).",
    )
    parser.add_argument(
        "--end-id",
        type=int,
        default=None,
        help="Maximum QSO integer ID to include (default: all).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of QSOs to process.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Reuse already generated .wav.gz files present in manifest.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for building the compressed CW audio dataset."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    args = build_arg_parser().parse_args(argv)
    records = build_dataset(
        samples_dir=args.samples_dir,
        output_dir=args.output_dir,
        sample_rate=args.sample_rate,
        base_seed=args.seed,
        gzip_level=args.gzip_level,
        workers=args.workers,
        start_id=args.start_id,
        end_id=args.end_id,
        limit=args.limit,
        skip_existing=args.skip_existing,
    )
    logger.info("Dataset ready with %d requested QSO records.", len(records))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
