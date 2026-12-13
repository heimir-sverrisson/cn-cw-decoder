"""2-stage SNR curriculum CTC training loop and safe checkpoint I/O."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypedDict, cast

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from cw_model import (
    CausalCwConvGru,
    CausalCwTcn,
    ConvGruConfig,
    TcnConfig,
)
from cw_tokenizer import BLANK_ID, CwTokenizer, accumulate_error_stats
from cw_torch_dataset import (
    CwBatch,
    CwWindowDataset,
    WindowDatasetConfig,
    collate_cw_batch,
)

logger = logging.getLogger(__name__)

BackboneName = Literal["tcn", "conv_gru"]
DecoderModel = CausalCwTcn | CausalCwConvGru


class RawTcnConfigDict(TypedDict):
    """Serializable dictionary schema for TcnConfig."""

    input_bins: int
    vocab_size: int
    channels: int
    kernel_size: int
    dilations: list[int]
    dropout: float


class RawConvGruConfigDict(TypedDict):
    """Serializable dictionary schema for ConvGruConfig."""

    input_bins: int
    vocab_size: int
    conv_channels: int
    gru_hidden: int
    gru_layers: int
    dropout: float


class CheckpointPayload(TypedDict):
    """Safe weights_only=True checkpoint dictionary layout."""

    backbone: BackboneName
    tcn_config: RawTcnConfigDict | None
    conv_gru_config: RawConvGruConfigDict | None
    state_dict: dict[str, Tensor]
    epoch: int
    val_loss: float
    val_cer: float
    val_wer: float


@dataclass(frozen=True)
class EpochMetrics:
    """Training and validation summary metrics for a single epoch."""

    epoch: int
    stage: Literal["warmup", "full"]
    train_loss: float
    val_loss: float
    val_cer: float
    val_wer: float


@dataclass(frozen=True)
class TrainConfig:
    """Hyper-parameters for 2-stage SNR curriculum CTC training."""

    manifest_path: Path = Path("dataset/manifest.jsonl")
    output_dir: Path = Path("checkpoints")
    backbone: BackboneName = "tcn"
    batch_size: int = 32
    warmup_epochs: int = 3
    full_epochs: int = 12
    warmup_min_snr_db: float = 10.0
    learning_rate: float = 1.5e-3
    weight_decay: float = 1e-4
    grad_clip_norm: float = 5.0
    min_window_s: float = 8.0
    max_window_s: float = 16.0
    windows_per_qso: int = 1
    on_the_fly_prob: float = 0.0
    num_workers: int = 2
    use_amp: bool = True
    device: str = "auto"
    seed: int = 20261212


def resolve_device(device_spec: str) -> torch.device:
    """Resolve 'auto', 'cuda', or 'cpu' into a torch.device."""
    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_spec)


def build_decoder_model(
    backbone: BackboneName,
    tcn_config: TcnConfig | None = None,
    conv_gru_config: ConvGruConfig | None = None,
) -> DecoderModel:
    """Construct either CausalCwTcn or CausalCwConvGru."""
    if backbone == "tcn":
        return CausalCwTcn(tcn_config)
    if backbone == "conv_gru":
        return CausalCwConvGru(conv_gru_config)
    raise ValueError(f"Unsupported backbone: {backbone!r}")


def save_checkpoint(
    path: str | Path,
    model: DecoderModel,
    epoch: int,
    val_loss: float,
    val_cer: float,
    val_wer: float,
) -> None:
    """Save model weights, config, and validation metrics atomically."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".tmp.{target.name}")

    tcn_dict: RawTcnConfigDict | None = None
    gru_dict: RawConvGruConfigDict | None = None
    backbone: BackboneName
    if isinstance(model, CausalCwTcn):
        backbone = "tcn"
        c = model.config
        tcn_dict = {
            "input_bins": c.input_bins,
            "vocab_size": c.vocab_size,
            "channels": c.channels,
            "kernel_size": c.kernel_size,
            "dilations": list(c.dilations),
            "dropout": c.dropout,
        }
    else:
        backbone = "conv_gru"
        g = model.config
        gru_dict = {
            "input_bins": g.input_bins,
            "vocab_size": g.vocab_size,
            "conv_channels": g.conv_channels,
            "gru_hidden": g.gru_hidden,
            "gru_layers": g.gru_layers,
            "dropout": g.dropout,
        }

    cpu_state = {
        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
    }
    payload: CheckpointPayload = {
        "backbone": backbone,
        "tcn_config": tcn_dict,
        "conv_gru_config": gru_dict,
        "state_dict": cpu_state,
        "epoch": int(epoch),
        "val_loss": float(val_loss),
        "val_cer": float(val_cer),
        "val_wer": float(val_wer),
    }
    torch.save(payload, tmp_path)
    tmp_path.replace(target)


def load_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> tuple[DecoderModel, CheckpointPayload]:
    """Load a saved decoder model and metadata with weights_only=True."""
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    payload: CheckpointPayload = torch.load(
        ckpt_path,
        map_location=map_location,
        weights_only=True,
    )
    backbone = payload["backbone"]
    if backbone == "tcn":
        raw_t = payload["tcn_config"]
        assert raw_t is not None
        t_cfg = TcnConfig(
            input_bins=int(raw_t["input_bins"]),
            vocab_size=int(raw_t["vocab_size"]),
            channels=int(raw_t["channels"]),
            kernel_size=int(raw_t["kernel_size"]),
            dilations=tuple(int(d) for d in raw_t["dilations"]),
            dropout=float(raw_t["dropout"]),
        )
        model: DecoderModel = CausalCwTcn(t_cfg)
    else:
        raw_g = payload["conv_gru_config"]
        assert raw_g is not None
        g_cfg = ConvGruConfig(
            input_bins=int(raw_g["input_bins"]),
            vocab_size=int(raw_g["vocab_size"]),
            conv_channels=int(raw_g["conv_channels"]),
            gru_hidden=int(raw_g["gru_hidden"]),
            gru_layers=int(raw_g["gru_layers"]),
            dropout=float(raw_g["dropout"]),
        )
        model = CausalCwConvGru(g_cfg)

    model.load_state_dict(payload["state_dict"])
    model.to(map_location)
    return model, payload


def _compute_ctc_loss(
    logits: Tensor,
    batch: CwBatch,
    criterion: nn.CTCLoss,
) -> Tensor:
    """Compute float32 CTC loss from (B, T, V) logits and CwBatch."""
    log_probs = logits.float().log_softmax(dim=-1).transpose(0, 1)
    loss: Tensor = criterion(
        log_probs,
        batch.targets,
        batch.feature_lengths,
        batch.target_lengths,
    )
    return loss


def _run_train_epoch(
    model: DecoderModel,
    loader: Iterable[CwBatch],
    optimizer: torch.optim.Optimizer,
    criterion: nn.CTCLoss,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    amp_enabled: bool,
    grad_clip_norm: float,
) -> float:
    """Execute one training epoch and return mean batch CTC loss."""
    model.train()
    total_loss = 0.0
    num_batches = 0

    for batch in loader:
        feats = batch.features.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(
            device_type=device.type,
            enabled=amp_enabled,
        ):
            logits = model(feats)
        loss = _compute_ctc_loss(logits, batch, criterion)

        if amp_enabled:
            scaled_loss: Tensor = scaler.scale(loss)
            torch.autograd.backward(scaled_loss)
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.autograd.backward(loss)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

        total_loss += float(loss.item())
        num_batches += 1

    return total_loss / max(1, num_batches)


def _run_val_epoch(
    model: DecoderModel,
    loader: Iterable[CwBatch],
    criterion: nn.CTCLoss,
    tokenizer: CwTokenizer,
    device: torch.device,
) -> tuple[float, float, float]:
    """Evaluate validation loss, greedy CER, and WER over loader."""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    pairs: list[tuple[str, str]] = []

    with torch.no_grad():
        for batch in loader:
            feats = batch.features.to(device, non_blocking=True)
            logits = model(feats)
            loss = _compute_ctc_loss(logits, batch, criterion)
            total_loss += float(loss.item())
            num_batches += 1

            logits_np = logits.cpu().numpy()
            lengths = batch.feature_lengths.tolist()
            for idx, ref_txt in enumerate(batch.transcripts):
                valid_len = int(lengths[idx])
                hyp_txt = tokenizer.decode_ctc_logits(
                    logits_np[idx, :valid_len, :]
                )
                pairs.append((ref_txt, hyp_txt))

    stats = accumulate_error_stats(pairs)
    return total_loss / max(1, num_batches), stats.cer, stats.wer


def _build_stage_datasets(
    cfg: TrainConfig,
) -> tuple[CwWindowDataset | None, CwWindowDataset, CwWindowDataset]:
    """Construct Stage-A warmup, Stage-B full train, and val datasets."""
    full_ds = CwWindowDataset(
        manifest_path=cfg.manifest_path,
        split="train",
        dataset_config=WindowDatasetConfig(
            min_window_s=cfg.min_window_s,
            max_window_s=cfg.max_window_s,
            windows_per_qso=cfg.windows_per_qso,
            random_windows=True,
            min_snr_db=None,
            on_the_fly_prob=cfg.on_the_fly_prob,
            seed=cfg.seed,
        ),
    )
    warmup_ds: CwWindowDataset | None = None
    if cfg.warmup_epochs > 0:
        try:
            warmup_ds = CwWindowDataset(
                manifest_path=cfg.manifest_path,
                split="train",
                dataset_config=WindowDatasetConfig(
                    min_window_s=cfg.min_window_s,
                    max_window_s=cfg.max_window_s,
                    windows_per_qso=cfg.windows_per_qso,
                    random_windows=True,
                    min_snr_db=cfg.warmup_min_snr_db,
                    on_the_fly_prob=cfg.on_the_fly_prob,
                    seed=cfg.seed,
                ),
            )
        except ValueError:
            warmup_ds = full_ds

    val_ds = CwWindowDataset(
        manifest_path=cfg.manifest_path,
        split="val",
        dataset_config=WindowDatasetConfig(
            min_window_s=cfg.min_window_s,
            max_window_s=cfg.max_window_s,
            windows_per_qso=1,
            random_windows=False,
            min_snr_db=None,
            on_the_fly_prob=0.0,
            seed=cfg.seed,
        ),
    )
    return warmup_ds, full_ds, val_ds


def train_model(
    cfg: TrainConfig,
    tcn_config: TcnConfig | None = None,
    conv_gru_config: ConvGruConfig | None = None,
) -> list[EpochMetrics]:
    """Run 2-stage SNR curriculum CTC training and save best checkpoint."""
    total_epochs = cfg.warmup_epochs + cfg.full_epochs
    if total_epochs < 1:
        raise ValueError("Total epochs (warmup + full) must be >= 1")

    torch.manual_seed(cfg.seed)
    device = resolve_device(cfg.device)
    amp_enabled = bool(cfg.use_amp and device.type == "cuda")

    warmup_ds, full_ds, val_ds = _build_stage_datasets(cfg)
    val_loader = cast(
        Iterable[CwBatch],
        DataLoader(
            val_ds,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            collate_fn=collate_cw_batch,
            pin_memory=(device.type == "cuda"),
        ),
    )

    model = build_decoder_model(cfg.backbone, tcn_config, conv_gru_config)
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=total_epochs,
        eta_min=cfg.learning_rate * 0.05,
    )
    criterion = nn.CTCLoss(blank=BLANK_ID, zero_infinity=True)
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled)
    tokenizer = CwTokenizer()

    history: list[EpochMetrics] = []
    best_key = (float("inf"), float("inf"))
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, total_epochs + 1):
        is_warmup = epoch <= cfg.warmup_epochs and warmup_ds is not None
        stage_name: Literal["warmup", "full"] = (
            "warmup" if is_warmup else "full"
        )
        active_ds = warmup_ds if (is_warmup and warmup_ds) else full_ds
        active_ds.set_epoch(epoch)

        train_loader = cast(
            Iterable[CwBatch],
            DataLoader(
                active_ds,
                batch_size=cfg.batch_size,
                shuffle=True,
                num_workers=cfg.num_workers,
                collate_fn=collate_cw_batch,
                pin_memory=(device.type == "cuda"),
            ),
        )
        tr_loss = _run_train_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            scaler=scaler,
            device=device,
            amp_enabled=amp_enabled,
            grad_clip_norm=cfg.grad_clip_norm,
        )
        scheduler.step()

        v_loss, v_cer, v_wer = _run_val_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            tokenizer=tokenizer,
            device=device,
        )
        metrics = EpochMetrics(
            epoch=epoch,
            stage=stage_name,
            train_loss=round(tr_loss, 5),
            val_loss=round(v_loss, 5),
            val_cer=round(v_cer, 5),
            val_wer=round(v_wer, 5),
        )
        history.append(metrics)
        logger.info(
            "Epoch %02d/%02d [%s] train_loss=%.4f val_loss=%.4f "
            "CER=%.4f WER=%.4f",
            epoch,
            total_epochs,
            stage_name,
            tr_loss,
            v_loss,
            v_cer,
            v_wer,
        )

        save_checkpoint(
            cfg.output_dir / "last_model.pt",
            model,
            epoch,
            v_loss,
            v_cer,
            v_wer,
        )
        cand_key = (round(v_cer, 6), round(v_loss, 6))
        if cand_key <= best_key:
            best_key = cand_key
            save_checkpoint(
                cfg.output_dir / "best_model.pt",
                model,
                epoch,
                v_loss,
                v_cer,
                v_wer,
            )

    hist_out = [
        {
            "epoch": m.epoch,
            "stage": m.stage,
            "train_loss": m.train_loss,
            "val_loss": m.val_loss,
            "val_cer": m.val_cer,
            "val_wer": m.val_wer,
        }
        for m in history
    ]
    (cfg.output_dir / "history.json").write_text(
        json.dumps(hist_out, indent=2) + "\n",
        encoding="utf-8",
    )
    return history


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for 2-stage CW neural decoder training."""
    parser = argparse.ArgumentParser(
        description="Train FPGA-ready CW Morse CTC neural decoder."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("dataset/manifest.jsonl"),
        help="Path to dataset manifest.jsonl.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("checkpoints"),
        help="Checkpoint output directory (default: checkpoints).",
    )
    parser.add_argument(
        "--backbone",
        choices=("tcn", "conv_gru"),
        default="tcn",
        help="Model architecture (default: tcn).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Mini-batch size (default: 32).",
    )
    parser.add_argument(
        "--warmup-epochs",
        type=int,
        default=3,
        help="Stage A high-SNR (>=10 dB) warmup epochs (default: 3).",
    )
    parser.add_argument(
        "--full-epochs",
        type=int,
        default=12,
        help="Stage B full-distribution epochs (default: 12).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1.5e-3,
        help="Peak learning rate (default: 1.5e-3).",
    )
    parser.add_argument(
        "--windows-per-qso",
        type=int,
        default=1,
        help="Random windows drawn per QSO each epoch (default: 1).",
    )
    parser.add_argument(
        "--on-the-fly-prob",
        type=float,
        default=0.0,
        help="Probability of fresh on-the-fly CW synthesis (default: 0.0).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="DataLoader worker processes (default: 4).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device: auto, cuda, or cpu (default: auto).",
    )
    parser.add_argument(
        "--channels",
        type=int,
        default=128,
        help="TCN channel width (default: 128; use 64 for DE10-Lite M9K).",
    )
    parser.add_argument(
        "--dilations",
        type=str,
        default="1,2,4,8,16,32,64,128",
        help="Comma-separated TCN dilations (default: 1,2,4,8,16,32,64,128).",
    )
    return parser


def parse_dilations(spec: str) -> tuple[int, ...]:
    """Parse comma-separated positive integer dilations string."""
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if not parts:
        raise ValueError("Dilations string must not be empty")
    vals = tuple(int(p) for p in parts)
    if any(v < 1 for v in vals):
        raise ValueError(f"All dilations must be >= 1, got {vals}")
    return vals


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for CW neural decoder training."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    args = build_arg_parser().parse_args(argv)
    cfg = TrainConfig(
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        backbone=args.backbone,
        batch_size=args.batch_size,
        warmup_epochs=args.warmup_epochs,
        full_epochs=args.full_epochs,
        learning_rate=args.lr,
        windows_per_qso=args.windows_per_qso,
        on_the_fly_prob=args.on_the_fly_prob,
        num_workers=args.workers,
        device=args.device,
    )
    tcn_cfg = TcnConfig(
        channels=args.channels,
        dilations=parse_dilations(args.dilations),
    )
    train_model(cfg, tcn_config=tcn_cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
