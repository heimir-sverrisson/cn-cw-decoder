"""Full-QSO chunked streaming evaluation with stratified CER/WER reports."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import torch
from numpy.typing import NDArray

from cw_dataset_builder import ManifestRecord, SplitName, load_manifest
from cw_features import CwFrontendConfig, StreamingCwFrontend
from cw_model import CausalCwConvGru, CausalCwTcn
from cw_tokenizer import (
    CwTokenizer,
    StreamingCtcDecoder,
    accumulate_error_stats,
)
from cw_torch_dataset import TRAILING_TAIL_SECONDS
from train_decoder import DecoderModel, load_checkpoint, resolve_device
from wav_spectrogram import load_wav_mono

logger = logging.getLogger(__name__)

DEFAULT_STREAM_CHUNK_SAMPLES: Final[int] = 4000


@dataclass(frozen=True)
class BucketMetrics:
    """Evaluated sample count, CER, and WER for a slice of the test set."""

    count: int
    cer: float
    wer: float
    ref_chars: int
    ref_words: int


@dataclass(frozen=True)
class EvaluationReport:
    """Overall and stratified streaming evaluation metrics."""

    overall: BucketMetrics
    by_wpm: dict[str, BucketMetrics]
    by_snr: dict[str, BucketMetrics]
    by_ratio: dict[str, BucketMetrics]
    by_fading: dict[str, BucketMetrics]
    by_tone_diff: dict[str, BucketMetrics]

    def to_dict(self) -> dict[str, object]:
        """Serialize report into a nested JSON-compatible dictionary."""

        def _pack(m: BucketMetrics) -> dict[str, object]:
            return {
                "count": m.count,
                "cer": round(m.cer, 5),
                "wer": round(m.wer, 5),
                "ref_chars": m.ref_chars,
                "ref_words": m.ref_words,
            }

        return {
            "overall": _pack(self.overall),
            "by_wpm": {k: _pack(v) for k, v in self.by_wpm.items()},
            "by_snr": {k: _pack(v) for k, v in self.by_snr.items()},
            "by_ratio": {k: _pack(v) for k, v in self.by_ratio.items()},
            "by_fading": {k: _pack(v) for k, v in self.by_fading.items()},
            "by_tone_diff": {
                k: _pack(v) for k, v in self.by_tone_diff.items()
            },
        }


def _wpm_bucket(rec: ManifestRecord) -> str:
    """Classify QSO speed into slow (5-12), mid (12-25), or fast (25-35)."""
    if rec.wpm < 12.0:
        return "5_12_wpm"
    if rec.wpm < 25.0:
        return "12_25_wpm"
    return "25_35_wpm"


def _snr_bucket(rec: ManifestRecord) -> str:
    """Classify QSO SNR into [-10,0), [0,10), [10,15), or [15,25] dB."""
    if rec.snr_db < 0.0:
        return "-10_0_db"
    if rec.snr_db < 10.0:
        return "0_10_db"
    if rec.snr_db < 15.0:
        return "10_15_db"
    return "15_25_db"


def _ratio_bucket(rec: ManifestRecord) -> str:
    """Classify QSO dah-to-dot ratio into light, standard, or heavy."""
    if rec.dah_ratio < 2.75:
        return "light_<2.75"
    if rec.dah_ratio <= 3.25:
        return "std_2.75_3.25"
    return "heavy_>3.25"


def _fading_bucket(rec: ManifestRecord) -> str:
    """Classify QSO fading into steady (0 dB) or faded (5-10 dB)."""
    return "steady_0db" if rec.fading_db <= 0.0 else "faded_5_10db"


def _tone_diff_bucket(rec: ManifestRecord) -> str:
    """Classify QSO two-party tone separation into <35, 35-70, or 70-100 Hz."""
    diff = abs(rec.tone_hz_b - rec.tone_hz_a)
    if diff < 35.0:
        return "<35_hz"
    if diff < 70.0:
        return "35_70_hz"
    return "70_100_hz"


def decode_audio_streaming(
    model: DecoderModel,
    samples: NDArray[np.float32],
    device: torch.device,
    chunk_samples: int = DEFAULT_STREAM_CHUNK_SAMPLES,
    frontend_config: CwFrontendConfig | None = None,
) -> str:
    """Decode an 8 kHz mono waveform via chunk-by-chunk causal streaming."""
    if chunk_samples < 64:
        raise ValueError(f"chunk_samples must be >= 64, got {chunk_samples}")

    fe = StreamingCwFrontend(frontend_config)
    ctc = StreamingCtcDecoder(CwTokenizer())
    tail_n = int(round(TRAILING_TAIL_SECONDS * fe.config.sample_rate))
    padded = np.concatenate((samples, np.zeros(tail_n, dtype=np.float32)))

    model.eval()
    total = int(padded.size)
    with torch.no_grad():
        if isinstance(model, CausalCwTcn):
            tcn_state = model.init_stream_state(batch_size=1, device=device)
            for start in range(0, total, chunk_samples):
                end = min(start + chunk_samples, total)
                is_last = end == total
                feats = fe.process_chunk(padded[start:end], finalize=is_last)
                if feats.shape[0] == 0:
                    continue
                x = torch.from_numpy(feats).unsqueeze(0).to(device)
                logits, tcn_state = model.forward_stream(x, tcn_state)
                ctc.push_logits(logits.squeeze(0).cpu().numpy())
        elif isinstance(model, CausalCwConvGru):
            gru_state = model.init_stream_state(batch_size=1, device=device)
            for start in range(0, total, chunk_samples):
                end = min(start + chunk_samples, total)
                is_last = end == total
                feats = fe.process_chunk(padded[start:end], finalize=is_last)
                if feats.shape[0] == 0:
                    continue
                x = torch.from_numpy(feats).unsqueeze(0).to(device)
                logits, gru_state = model.forward_stream(x, gru_state)
                ctc.push_logits(logits.squeeze(0).cpu().numpy())

    return ctc.transcript(strip_spaces=True)


def build_stratified_report(
    records: Sequence[ManifestRecord],
    hypotheses: Sequence[str],
) -> EvaluationReport:
    """Aggregate overall and bucketed CER/WER from (record, hyp) results."""
    if len(records) != len(hypotheses):
        raise ValueError("records and hypotheses must have equal length")

    all_pairs = [
        (r.transcript, h)
        for r, h in zip(records, hypotheses, strict=True)
    ]
    ov = accumulate_error_stats(all_pairs)
    overall = BucketMetrics(
        count=len(records),
        cer=ov.cer,
        wer=ov.wer,
        ref_chars=ov.ref_chars,
        ref_words=ov.ref_words,
    )

    def _group(
        keys: tuple[str, ...],
        key_fn: Callable[[ManifestRecord], str],
    ) -> dict[str, BucketMetrics]:
        grouped: dict[str, list[tuple[str, str]]] = {k: [] for k in keys}
        for rec, hyp in zip(records, hypotheses, strict=True):
            grouped[key_fn(rec)].append((rec.transcript, hyp))
        out: dict[str, BucketMetrics] = {}
        for k in keys:
            st = accumulate_error_stats(grouped[k])
            out[k] = BucketMetrics(
                count=len(grouped[k]),
                cer=st.cer,
                wer=st.wer,
                ref_chars=st.ref_chars,
                ref_words=st.ref_words,
            )
        return out

    return EvaluationReport(
        overall=overall,
        by_wpm=_group(("5_12_wpm", "12_25_wpm", "25_35_wpm"), _wpm_bucket),
        by_snr=_group(
            ("-10_0_db", "0_10_db", "10_15_db", "15_25_db"),
            _snr_bucket,
        ),
        by_ratio=_group(
            ("light_<2.75", "std_2.75_3.25", "heavy_>3.25"),
            _ratio_bucket,
        ),
        by_fading=_group(("steady_0db", "faded_5_10db"), _fading_bucket),
        by_tone_diff=_group(
            ("<35_hz", "35_70_hz", "70_100_hz"),
            _tone_diff_bucket,
        ),
    )


def evaluate_split(
    model: DecoderModel,
    manifest_path: str | Path,
    split: SplitName = "test",
    device: torch.device | None = None,
    limit: int | None = None,
    chunk_samples: int = DEFAULT_STREAM_CHUNK_SAMPLES,
) -> EvaluationReport:
    """Run chunked streaming inference across a manifest split."""
    m_path = Path(manifest_path)
    root = m_path.parent
    records = load_manifest(m_path, split=split)
    if limit is not None:
        records = records[:limit]
    if not records:
        raise ValueError(f"No records found for split={split!r} in {m_path}")

    dev = torch.device("cpu") if device is None else device
    model.to(dev)
    model.eval()

    hyps: list[str] = []
    for rec in records:
        rate, samples = load_wav_mono(root / rec.audio_path)
        if rate != 8000:
            raise ValueError(f"Expected 8000 Hz audio, got {rate} Hz")
        hyp = decode_audio_streaming(
            model=model,
            samples=samples,
            device=dev,
            chunk_samples=chunk_samples,
        )
        hyps.append(hyp)

    return build_stratified_report(records, hyps)


def format_report(report: EvaluationReport) -> str:
    """Format an EvaluationReport as a concise plain-text table."""
    lines: list[str] = [
        "=== CW Streaming Evaluation Report ===",
        (
            f"Overall ({report.overall.count} QSOs): "
            f"CER={report.overall.cer:.4f}  WER={report.overall.wer:.4f}"
        ),
    ]
    sections: tuple[tuple[str, dict[str, BucketMetrics]], ...] = (
        ("By WPM", report.by_wpm),
        ("By SNR", report.by_snr),
        ("By Dah Ratio", report.by_ratio),
        ("By Fading", report.by_fading),
        ("By Tone Diff", report.by_tone_diff),
    )
    for title, mapping in sections:
        lines.append(f"-- {title} --")
        for bucket, m in mapping.items():
            lines.append(
                f"  {bucket:<15} n={m.count:<4d} "
                f"CER={m.cer:.4f}  WER={m.wer:.4f}"
            )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for streaming CW evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate a CW CTC checkpoint via streaming inference."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/best_model.pt"),
        help="Path to trained model checkpoint.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("dataset/manifest.jsonl"),
        help="Path to dataset manifest.jsonl.",
    )
    parser.add_argument(
        "--split",
        choices=("train", "val", "test"),
        default="test",
        help="Dataset split to evaluate (default: test).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of QSOs evaluated.",
    )
    parser.add_argument(
        "--chunk-samples",
        type=int,
        default=DEFAULT_STREAM_CHUNK_SAMPLES,
        help="Streaming PCM chunk size in samples (default: 4000 = 0.5 s).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device: auto, cuda, or cpu (default: auto).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write JSON evaluation metrics.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for stratified streaming evaluation."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    args = build_arg_parser().parse_args(argv)
    dev = resolve_device(args.device)
    model, _ = load_checkpoint(args.checkpoint, map_location=dev)
    report = evaluate_split(
        model=model,
        manifest_path=args.manifest,
        split=args.split,
        device=dev,
        limit=args.limit,
        chunk_samples=args.chunk_samples,
    )
    print(format_report(report))
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(report.to_dict(), indent=2) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
