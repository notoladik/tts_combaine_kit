#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_v2.py — Обучение и LoRA-файнтюн FrankensteinTTS v2 (OT-CFM + RoPE + Stochastic Duration).
Поддерживает выборочные аудио-профили (22k_80mel / 24k_100mel / 44k_128mel), AMP,
подсчёт эпох (MAX_EPOCHS), умный ReduceLROnPlateau / cosine LR decay, EMA-веса (0.999),
раздельные val-метрики (val/cfm, val/dur, val/prior, val/f0), контроль разрыва и early stopping.
"""

import argparse
from collections import Counter
import contextlib
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from museum_harness.train_utils import (
    ModelEMA,
    OverfitGuard,
    SmartLRScheduler,
    compute_batches_per_epoch,
    format_step_epoch,
    resolve_max_steps,
    step_to_epoch,
)

from .config_v2 import AUDIO_PROFILES, EMOTIONS_V2, FrankensteinV2Config
from .dataset_v2 import FrankensteinV2Dataset, collate_v2
from .model_v2 import FrankensteinTTSv2

try:
    from frankenstein_engine.vocoder_bridge import mel_to_wav_griffin_lim
except Exception:
    mel_to_wav_griffin_lim = None

try:
    from museum_harness.spec_plots import save_mel_attn_preview
except Exception:
    save_mel_attn_preview = None


def _track_validation(state, metrics, step):
    """Track full-validation minima. Auxiliary warnings never change LR or stop training."""
    import math
    scores = {k: float(metrics[k]) for k in ('cfm', 'loss', 'prior', 'dur', 'f0')}
    # Fixed heuristic: equal weight for CFM and the aggregate objective.
    scores['balanced'] = 0.5 * scores['cfm'] + 0.5 * scores['loss']
    if not all(math.isfinite(v) for v in scores.values()):
        raise FloatingPointError(f'Invalid validation at step {step}: {scores}')
    improved = []
    for key, value in scores.items():
        prev = state.get(key, {})
        best = prev.get('best', float('inf'))
        if value < best:
            state[key] = dict(best=value, step=step, streak=0)
            improved.append(key)
        elif key in ('prior', 'dur', 'f0'):
            worse = value - best > max(0.01, 0.1 * abs(best))
            prev['streak'] = prev.get('streak', 0) + 1 if worse else 0
    return scores, improved


def _atomic_save(payload: Dict, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.stem}_", suffix=".tmp", dir=str(target.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with tmp_path.open("wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(str(tmp_path), str(target))
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _milestone_sort_key(path: Path) -> Tuple[int, str]:
    stem = path.stem
    if stem.startswith("step_"):
        tail = stem[5:]
        if tail.isdigit():
            return (int(tail), path.name)
    return (-1, path.name)


def _rotate_milestone_checkpoints(ckpt_dir: Path, keep_last: int = 3) -> None:
    """Оставляет только последние `keep_last` вех step_*.pt, не трогая latest.pt и best_val.pt."""
    if keep_last <= 0:
        return
    miles = sorted(ckpt_dir.glob("step_*.pt"), key=_milestone_sort_key)
    for old in miles[:-keep_last]:
        old.unlink(missing_ok=True)


def _build_balanced_v2_sampler(
    rows: List[Dict],
    max_boost: float = 10.0,
) -> Tuple[Optional[WeightedRandomSampler], str]:
    """
    Балансирует мультиспикерную выборку при перекосе часов между дикторами.
    Ограничивает буст редкого спикера порогом `max_boost`, чтобы микро-спикер не переобучался.
    Для одного спикера возвращает (None, "").
    """
    if not rows:
        return None, ""
    counts = Counter(int(r.get("speaker_id", 0)) for r in rows)
    if len(counts) <= 1:
        return None, ""
    max_cnt = max(counts.values())
    cap = float(max_boost) if max_boost and float(max_boost) > 0.0 else float("inf")
    per_spk_w = {
        sid: min(cap, float(max_cnt) / float(max(1, cnt)))
        for sid, cnt in counts.items()
    }
    weights = [per_spk_w[int(r.get("speaker_id", 0))] for r in rows]
    total_rows = float(len(rows))
    total_w = sum(counts[sid] * per_spk_w[sid] for sid in counts)
    parts = [
        f"spk{sid}:{counts[sid]}({100.0 * counts[sid] / total_rows:.0f}%->{100.0 * counts[sid] * per_spk_w[sid] / max(total_w, 1e-9):.0f}%)"
        for sid in sorted(counts)
    ]
    sampler = WeightedRandomSampler(weights=weights, num_samples=len(rows), replacement=True)
    return sampler, ", ".join(parts)


@torch.no_grad()
def _evaluate(
    model: FrankensteinTTSv2,
    val_loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> Dict[str, float]:
    """Детерминированная оценка на валидации с раздельными метриками (cfm, dur, prior, f0, loss)."""
    model.eval()
    sums = {"loss": 0.0, "cfm": 0.0, "dur": 0.0, "prior": 0.0, "f0": 0.0, "style_grl": 0.0}
    n = 0
    fork_devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=fork_devices):
        torch.manual_seed(1234)
        for batch in val_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = model.forward_train(**batch, use_ref_style_prob=0.0, inpaint_prob=0.0)
            # Evaluate every speaker; weight the final partial batch by its size.
            batch_size = next(iter(batch.values())).shape[0]
            for k in sums:
                if k in out:
                    sums[k] += float(out[k].item()) * batch_size
            n += batch_size
    model.train()
    if not n:
        raise ValueError('Empty validation loader')
    denom = float(n)
    return {k: v / denom for k, v in sums.items()}


def _setup_lora_finetune(model: FrankensteinTTSv2, lora_r: int, target_spk: int, donor_spk: int) -> int:
    model.cfg.lora_rank = int(lora_r)
    return model.enable_lora_finetune(new_speaker_id=target_spk, donor_speaker_id=donor_spk)


def _load_state_with_vocab_expand(model: FrankensteinTTSv2, state_dict: Dict[str, torch.Tensor]) -> None:
    """Загружает чекпоинт; если новый словарь шире (например +ARPAbet), переносит старые эмбеддинги."""
    sd = dict(state_dict)
    emb_key = "encoder.emb.weight"
    if emb_key in sd and hasattr(model.encoder, "emb"):
        old_w = sd[emb_key]
        new_w = model.encoder.emb.weight
        if old_w.shape != new_w.shape and old_w.ndim == 2 and new_w.ndim == 2 and old_w.shape[1] == new_w.shape[1]:
            merged = new_w.detach().clone()
            n_copy = min(old_w.shape[0], new_w.shape[0])
            merged[:n_copy] = old_w[:n_copy].to(merged.device, dtype=merged.dtype)
            sd[emb_key] = merged
            print(f"[v2 vocab] Перенесены эмбеддинги {n_copy}/{new_w.shape[0]} токенов")
    model.load_state_dict(sd, strict=False)


def main() -> None:
    ap = argparse.ArgumentParser(description="Обучение / LoRA-файнтюн FrankensteinTTS v2")
    ap.add_argument("--data-root", required=True, help="Папка с train_manifest.jsonl и val_manifest.jsonl")
    ap.add_argument("--ckpt-dir", required=True, help="Папка для сохранения чекпоинтов")
    ap.add_argument("--audio-profile", default="22k_80mel", choices=list(AUDIO_PROFILES.keys()))
    ap.add_argument("--model-name", default="frankenstein_v2")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-steps", type=int, default=50000)
    ap.add_argument("--max-epochs", type=float, default=0.0, help="Целевое число эпох (>0 переопределяет --max-steps)")
    ap.add_argument("--warmup-steps", type=int, default=1000)
    ap.add_argument("--lr-scheduler", default="plateau", choices=["plateau", "cosine", "constant"])
    ap.add_argument("--lr-patience", type=int, default=2, help="Сколько валидаций без рекорда ждать до сброса LR (plateau)")
    ap.add_argument("--lr-factor", type=float, default=0.5, help="Во сколько раз резать LR при плато")
    ap.add_argument("--min-lr", type=float, default=0.0, help="Нижний предел LR (0 = авто 5%% от стартового)")
    ap.add_argument("--early-stop-patience", type=int, default=6, help="Автоостановка по val/cfm после N проверок без рекорда (0 = выкл)")
    ap.add_argument("--overfit-gap-pct", type=float, default=15.0, help="Порог предупреждения о росте val от рекорда (%%)")
    ap.add_argument("--ema-decay", type=float, default=0.999, help="Коэффициент EMA-весов (0 = выкл; 0.999 стандарт для OT-CFM)")
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--keep-milestones", type=int, default=3, help="Сколько последних вех step_*.pt хранить (0 = все)")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--start-from", default="latest", choices=["latest", "best_val", "fresh"])
    ap.add_argument("--base-ckpt", default="", help="Базовый чекпоинт v2 для LoRA-файнтюна")
    ap.add_argument("--finetune-lora", action="store_true", help="Включить LoRA-файнтюн с заморозкой энкодера")
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--target-speaker-id", type=int, default=5)
    ap.add_argument("--donor-speaker-id", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--use-en-arpabet", action="store_true", help="Опционально расширить словарь под английский ARPAbet")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda") and (not args.no_amp)

    data_root = Path(args.data_root)
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cfg = FrankensteinV2Config(audio_profile=args.audio_profile, use_en_arpabet=bool(args.use_en_arpabet))
    model = FrankensteinTTSv2(cfg).to(device)

    step = 0
    resume_opt_state: Optional[Dict] = None
    resume_sched_state: Optional[Dict] = None
    resume_guard_state: Optional[Dict] = None
    resume_ema_state: Optional[Dict] = None
    validation_records = {}
    legacy_best_val: Optional[float] = None

    if args.finetune_lora:
        base_p = Path(args.base_ckpt) if args.base_ckpt else (ckpt_dir / "best_val.pt")
        if not base_p.is_file() and (ckpt_dir / "latest.pt").is_file():
            base_p = ckpt_dir / "latest.pt"
        if base_p.is_file():
            ck = torch.load(str(base_p), map_location="cpu", weights_only=False)
            if isinstance(ck.get("config"), dict) and ck["config"].get("audio_profile"):
                ck_cfg = dict(ck["config"])
                if args.use_en_arpabet:
                    ck_cfg["use_en_arpabet"] = True
                    ck_cfg.pop("vocab_size", None)
                cfg = FrankensteinV2Config(**ck_cfg)
                model = FrankensteinTTSv2(cfg).to(device)
            _load_state_with_vocab_expand(model, ck["model"])
            print(f"[v2 LoRA] Загружена база: {base_p.name}")
        n_lora = _setup_lora_finetune(model, args.lora_r, args.target_speaker_id, args.donor_speaker_id)
        trainable_n = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_n = sum(p.numel() for p in model.parameters())
        print(f"[v2 LoRA] Обучаемых параметров (enable_lora_finetune={n_lora}): {trainable_n}/{total_n}")
    elif args.start_from != "fresh":
        cand = ckpt_dir / ("best_val.pt" if args.start_from == "best_val" else "latest.pt")
        if cand.is_file():
            ck = torch.load(str(cand), map_location="cpu", weights_only=False)
            if isinstance(ck.get("config"), dict) and ck["config"].get("audio_profile"):
                ck_cfg = dict(ck["config"])
                if args.use_en_arpabet:
                    ck_cfg["use_en_arpabet"] = True
                    ck_cfg.pop("vocab_size", None)
                cfg = FrankensteinV2Config(**ck_cfg)
                model = FrankensteinTTSv2(cfg).to(device)
            _load_state_with_vocab_expand(model, ck["model"])
            step = int(ck.get("step", 0))
            resume_opt_state = ck.get("optimizer")
            resume_sched_state = ck.get("lr_scheduler")
            resume_guard_state = ck.get("overfit_guard")
            validation_records = ck.get('validation_records_v1', {})
            resume_ema_state = ck.get("ema")
            if ck.get("best_val_metric") == "val/cfm" and "best_val" in ck:
                legacy_best_val = float(ck["best_val"])
            print(
                f"[v2 RESUME] Продолжаем с {cand.name} (step={step}, "
                f"metric={ck.get('best_val_metric', 'legacy')}, best_val={ck.get('best_val', float('inf')):.4f})"
            )

    train_ds = FrankensteinV2Dataset(data_root / "train_manifest.jsonl", data_root, cfg)
    val_mf = data_root / "val_manifest.jsonl"
    val_ds = FrankensteinV2Dataset(val_mf, data_root, cfg) if val_mf.is_file() else None

    if len(train_ds) == 0:
        raise RuntimeError(f"Пустой train_manifest.jsonl в {data_root}")

    if args.finetune_lora:
        for r in train_ds.rows:
            r["speaker_id"] = int(args.target_speaker_id)
        if val_ds is not None:
            for r in val_ds.rows:
                r["speaker_id"] = int(args.target_speaker_id)

    active_speakers = sorted({int(r.get("speaker_id", 0)) for r in train_ds.rows})
    emo_counts = Counter(int(r.get("emotion_id", 0)) for r in train_ds.rows)
    emotion_trained = any(k != 0 for k in emo_counts)
    if emotion_trained:
        emo_summary = ", ".join(
            f"{EMOTIONS_V2[k]}:{v}"
            for k, v in sorted(emo_counts.items())
            if k < len(EMOTIONS_V2)
        )
        print(f"[v2 EMOTIONS] {emo_summary}")
    train_sampler = None
    if not args.finetune_lora and len(active_speakers) > 1:
        train_sampler, bal_summary = _build_balanced_v2_sampler(train_ds.rows, max_boost=10.0)
        if train_sampler is not None:
            print(
                f"[v2 BALANCER] Сбалансированный сэмплер по {len(active_speakers)} спикерам "
                f"(max_boost=10x): {bal_summary}"
            )
    train_loader = DataLoader(
        train_ds,
        batch_size=min(args.batch_size, len(train_ds)),
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.num_workers,
        collate_fn=collate_v2,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )
    val_loader = (
        DataLoader(val_ds, batch_size=min(8, len(val_ds)), shuffle=False, num_workers=0, collate_fn=collate_v2)
        if val_ds is not None and len(val_ds) > 0
        else None
    )
    preview_val_indices: List[Tuple[int, int]] = []
    if val_ds is not None and len(val_ds) > 0:
        seen_val_spks = set()
        for vi_idx, r in enumerate(val_ds.rows):
            sid_v = int(r.get("speaker_id", 0))
            if sid_v not in seen_val_spks:
                seen_val_spks.add(sid_v)
                preview_val_indices.append((vi_idx, sid_v))
                if len(preview_val_indices) >= 2:
                    break

    batches_per_epoch = compute_batches_per_epoch(len(train_ds), args.batch_size, drop_last=False)
    max_steps, target_epochs = resolve_max_steps(args.max_steps, args.max_epochs, batches_per_epoch, label="v2")
    eff_warmup = min(args.warmup_steps, max(0, max_steps // 4)) if args.warmup_steps >= max_steps else max(0, args.warmup_steps)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, betas=(0.8, 0.99), weight_decay=0.01)
    if resume_opt_state is not None:
        try:
            optimizer.load_state_dict(resume_opt_state)
        except Exception:
            pass
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    lr_sched = SmartLRScheduler(
        base_lr=args.lr,
        mode=args.lr_scheduler,
        max_steps=max_steps,
        batches_per_epoch=batches_per_epoch,
        warmup_steps=eff_warmup,
        min_lr=args.min_lr,
        patience=args.lr_patience,
        factor=args.lr_factor,
    )
    lr_sched.load_state_dict(resume_sched_state)

    guard = OverfitGuard(
        metric_name="val/cfm",
        patience=args.early_stop_patience,
        gap_warn_pct=args.overfit_gap_pct,
    )
    if resume_guard_state is not None:
        guard.load_state_dict(resume_guard_state)
    elif legacy_best_val is not None:
        guard.best_val = legacy_best_val

    ema: Optional[ModelEMA] = (
        ModelEMA(model, decay=args.ema_decay, trainable_only=bool(args.finetune_lora))
        if float(args.ema_decay) > 0.0
        else None
    )
    if ema is not None and resume_ema_state is not None:
        ema.load_state_dict(resume_ema_state, model=model)

    tb = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        from datetime import datetime
        log_dir = ckpt_dir / 'tb_logs' / datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
        tb = SummaryWriter(log_dir=str(log_dir))
        print(f'[v2 TensorBoard] {log_dir}')
    except Exception:
        pass

    print(
        f"[v2 START] model={args.model_name} | profile={cfg.audio_profile} "
        f"({cfg.sample_rate} Гц, {cfg.n_mels} mel) | samples={len(train_ds)} "
        f"({batches_per_epoch} батч/эп, цель={max_steps} шаг / {target_epochs:.1f} эп) | "
        f"lr={args.lr:.2e} ({lr_sched.mode}, warmup={eff_warmup}) | "
        f"early_stop={guard.patience} | ema={args.ema_decay if ema else 0.0} | device={device.type}"
    )

    def _build_payload(include_opt: bool, is_ema_weights: bool = False) -> Dict:
        payload = {
            "version": 2,
            "engine": "frankenstein_v2_finetune" if args.finetune_lora else "frankenstein_v2",
            "model_name": args.model_name,
            "step": step,
            "epoch": round(step_to_epoch(step, batches_per_epoch), 3),
            "best_val": guard.best_val,
            "best_val_metric": "val/cfm",
            'validation_records_v1': validation_records,
            "is_ema": bool(is_ema_weights),
            "config": asdict(cfg),
            "active_speakers": active_speakers,
            "emotion_vocab": list(EMOTIONS_V2),
            "emotion_trained": bool(emotion_trained),
            "finetune_speaker_id": int(args.target_speaker_id) if args.finetune_lora else None,
            "is_lora": bool(args.finetune_lora),
            "lora_r": int(args.lora_r) if args.finetune_lora else 0,
            "model": model.state_dict(),
        }
        if include_opt:
            payload["optimizer"] = optimizer.state_dict()
            payload["lr_scheduler"] = lr_sched.state_dict()
            payload["overfit_guard"] = guard.state_dict()
            if ema is not None:
                payload["ema"] = ema.state_dict()
        return payload

    early_stopped = False
    last_saved_step = step
    model.train()
    try:
        while step < max_steps and not early_stopped:
            for batch in train_loader:
                if step >= max_steps or early_stopped:
                    break
                cur_lr = lr_sched.apply(optimizer, step)

                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    out = model.forward_train(**batch)
                    loss = out["loss"]

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, 2.0)
                scaler.step(optimizer)
                scaler.update()

                if ema is not None:
                    ema.update(model)

                cfm_val = float(out["cfm"].item())
                guard.record_train(cfm_val)
                step += 1

                if step % 50 == 0 or step == 1 or step == max_steps:
                    ep_f = step_to_epoch(step, batches_per_epoch)
                    pos_s = format_step_epoch(step, max_steps, batches_per_epoch, args.max_epochs)
                    print(
                        f"[v2 {args.model_name} | {pos_s}] "
                        f"loss={float(loss.item()):.4f} | cfm={cfm_val:.4f} | "
                        f"dur={float(out['dur'].item()):.4f} | lr={cur_lr:.2e}"
                    )
                    if tb is not None:
                        tb.add_scalar("train/loss", float(loss.item()), step)
                        tb.add_scalar("train/cfm", cfm_val, step)
                        tb.add_scalar("train/dur", float(out["dur"].item()), step)
                        tb.add_scalar("train/prior", float(out["prior"].item()), step)
                        tb.add_scalar("train/f0", float(out["f0"].item()), step)
                        tb.add_scalar("train/style_grl", float(out["style_grl"].item()), step)
                        tb.add_scalar("train/lr", cur_lr, step)
                        tb.add_scalar("train/epoch", ep_f, step)

                if val_loader is not None and (step % args.eval_every == 0 or step == max_steps):
                    ema_ctx = ema.apply_to(model) if ema is not None else contextlib.nullcontext()
                    with ema_ctx:
                        v_metrics = _evaluate(model, val_loader, device, use_amp)
                        scores, improved = _track_validation(validation_records, v_metrics, step)
                        val_cfm = v_metrics["cfm"]
                        res = guard.check_eval(val_cfm, step=step, min_step=eff_warmup)
                        reduced, old_lr, new_lr = lr_sched.step_plateau(val_cfm, step=step, min_step=eff_warmup)

                        for key, name in [('cfm', 'cfm'), ('loss', 'total'), ('balanced', 'balanced')]:
                            if key in improved:
                                snapshot = _build_payload(include_opt=False, is_ema_weights=(ema is not None))
                                snapshot.update(selection_metric=key, validation_scores=scores)
                                _atomic_save(snapshot, ckpt_dir / f'best_{name}.pt')
                        if tb is not None:
                            tb.add_scalar('val/balanced', scores['balanced'], step)
                        for key in ('prior', 'dur', 'f0'):
                            record = validation_records[key]
                            if tb is not None:
                                tb.add_scalar(f'watch/{key}_streak', record['streak'], step)
                            if record['streak'] >= 3:
                                print(f"[v2 WARN] val/{key}={scores[key]:.5f}, best={record['best']:.5f} "
                                      f"at {record['step']}, degraded for {record['streak']} evaluations")
                        tag = ""
                        if res["is_best"]:
                            _atomic_save(
                                _build_payload(include_opt=False, is_ema_weights=(ema is not None)),
                                ckpt_dir / "best_val.pt",
                            )
                            tag = " [NEW BEST -> best_val.pt]"

                        pos_s = format_step_epoch(step, max_steps, batches_per_epoch, args.max_epochs)
                        print(
                            f"[v2 VAL | {pos_s}] val_cfm={val_cfm:.4f} (best={guard.best_val:.4f}) | "
                            f"val_dur={v_metrics['dur']:.4f} | val_loss={v_metrics['loss']:.4f} | "
                            f"val_f0={v_metrics['f0']:.4f} | bad={res['bad_evals']}/{guard.patience or 'off'}{tag}"
                        )
                        if res["gap_warning"]:
                            print(res["gap_warning"])
                        if reduced:
                            print(
                                f"[v2 LR PLATEAU] val/cfm не улучшался -> снижаем lr: "
                                f"{old_lr:.2e} -> {new_lr:.2e}"
                            )

                        if tb is not None:
                            tb.add_scalar("val/loss", v_metrics["loss"], step)
                            tb.add_scalar("val/cfm", val_cfm, step)
                            tb.add_scalar("val/dur", v_metrics["dur"], step)
                            tb.add_scalar("val/prior", v_metrics["prior"], step)
                            tb.add_scalar("val/f0", v_metrics["f0"], step)
                            tb.add_scalar("val/style_grl", v_metrics["style_grl"], step)
                            tb.add_scalar("val/overfit_gap_pct", float(res["gap_pct"]), step)

                        try:
                            model.eval()
                            fork_devices = [device] if device.type == "cuda" else []
                            for p_rank, (vi_idx, _) in enumerate(preview_val_indices):
                                vb_i = collate_v2([val_ds[vi_idx]])
                                t_len_i = int(vb_i["mel_lengths"][0].item())
                                p_len_i = int(vb_i["text_lengths"][0].item())
                                sid_t = vb_i.get("speaker_id", vb_i.get("speaker_ids"))
                                sid_i = int(sid_t[0].item()) if sid_t is not None else 0
                                with torch.no_grad(), torch.random.fork_rng(devices=fork_devices):
                                    torch.manual_seed(1234 + p_rank)
                                    p_i = vb_i["phoneme_ids"][:1, :p_len_i].to(device)
                                    l_i = vb_i["lang_ids"][:1, :p_len_i].to(device)
                                    inf_i = model.infer(
                                        p_i,
                                        lang_ids=l_i,
                                        speaker_id=sid_i,
                                        ref_mel=None,
                                        n_timesteps=12,
                                    )
                                target_np = vb_i["target_mel"][0, :, :t_len_i].cpu().numpy()
                                pred_np = inf_i["mel"][0].cpu().numpy()
                                attn_np = inf_i["attn"][0].cpu().numpy()
                                is_primary = (p_rank == 0)
                                out_png = (
                                    ckpt_dir / "previews" / f"step_{step:06d}.png"
                                    if is_primary
                                    else ckpt_dir / "previews" / f"step_{step:06d}_spk{sid_i}.png"
                                )
                                tb_img_tag = "val/mel_and_attn" if is_primary else f"val/mel_and_attn_spk{sid_i}"
                                if save_mel_attn_preview is not None:
                                    save_mel_attn_preview(
                                        out_png,
                                        target_np,
                                        pred_np,
                                        attn_np,
                                        0,
                                        step,
                                        title_prefix=f"v2 spk{sid_i}",
                                        tb_writer=tb,
                                        tb_tag=tb_img_tag,
                                        save_latest=is_primary,
                                    )
                                if tb is not None:
                                    if is_primary and attn_np.ndim == 2:
                                        tb.add_image("val/attn", attn_np[None, :, :], step)
                                    if mel_to_wav_griffin_lim is not None:
                                        wav_p = mel_to_wav_griffin_lim(pred_np, cfg, n_iter=20)
                                        audio_tag = "val/sample_audio" if is_primary else f"val/sample_audio_spk{sid_i}"
                                        tb.add_audio(audio_tag, wav_p[None, :], step, sample_rate=cfg.sample_rate)
                        except Exception as exc:
                            print(f"[v2 VAL preview warn] {exc}")
                        finally:
                            model.train()
                            if tb is not None:
                                tb.flush()

                    if res["should_stop"]:
                        print(res["stop_reason"])
                        early_stopped = True

                if step % args.save_every == 0 or step == max_steps or early_stopped:
                    _atomic_save(_build_payload(include_opt=True, is_ema_weights=False), ckpt_dir / "latest.pt")
                    if step % args.save_every == 0 or step == max_steps:
                        ema_ctx = ema.apply_to(model) if ema is not None else contextlib.nullcontext()
                        with ema_ctx:
                            _atomic_save(
                                _build_payload(include_opt=False, is_ema_weights=(ema is not None)),
                                ckpt_dir / f"step_{step:06d}.pt",
                            )
                        _rotate_milestone_checkpoints(ckpt_dir, keep_last=args.keep_milestones)
                    last_saved_step = step
    except KeyboardInterrupt:
        print(f"\n[v2 ПАУЗА] Остановка пользователем на шаге {step}. Сохраняем latest.pt перед выходом...")
        if step != last_saved_step:
            _atomic_save(_build_payload(include_opt=True, is_ema_weights=False), ckpt_dir / "latest.pt")

    if tb is not None:
        tb.close()
    ep_final = step_to_epoch(step, batches_per_epoch)
    reason = " (early stopping)" if early_stopped else ""
    print(f"[v2 DONE] Обучение завершено на шаге {step} (эпоха {ep_final:.2f}){reason}. Чекпоинты в {ckpt_dir}")


if __name__ == "__main__":
    main()
