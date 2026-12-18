#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train.py — Основной цикл обучения мультиспикерного «Франкенштейна» в Google Colab (Tesla T4).

Особенности выживания:
- Автоподхват `latest.pt` с Google Диска при обрыве сессии или интернета;
- Авторотация чекпоинтов (хранит `latest.pt` + последние 3 вехи `step_*.pt`, не забивая Диск);
- Прогрев матрицы выравнивания MAS на чистой синтетике Николая первые `--nikolai-warmup-steps`;
- Подсчёт эпох (`--max-epochs`), умный `ReduceLROnPlateau` / `cosine` LR, раздельные `val/mel_l1` и `val/dur`,
  контроль разрыва и автоостановка (`--early-stop-patience`), опциональный EMA;
- Автоотрисовка сравнительной мел-спектрограммы и матрицы внимания в PNG каждые `--eval-every` шагов.
"""

import os
import math
import shutil
import tempfile
import argparse
import contextlib
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import AUDIO_PROFILES, FrankensteinConfig
from .dataset import (
    FrankensteinDataset,
    _feature_cache_paths,
    build_balanced_sampler,
    collate_tts_batch,
    precompute_features,
)
from .model import FrankensteinTTS
from .vocoder_bridge import mel_to_wav_griffin_lim, resolve_remote_or_local_file
from museum_harness.model_registry import register_active_run
from museum_harness.spec_plots import save_mel_attn_preview
from museum_harness.train_utils import (
    ModelEMA,
    OverfitGuard,
    SmartLRScheduler,
    compute_batches_per_epoch,
    format_step_epoch,
    resolve_auto_warmup_steps,
    resolve_lr_scheduler_mode,
    resolve_max_steps,
    step_to_epoch,
)


def _safe_copy_to_drive(stage_file: Path, dst_file: Path):
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(str(stage_file), str(dst_file))
    try:
        with open(dst_file, "rb+") as f:
            os.fsync(f.fileno())
    except OSError:
        pass


def save_checkpoint_rotated(ckpt_dir: Path, step: int, model: FrankensteinTTS,
                            optimizer: torch.optim.Optimizer, scaler,
                            keep_milestones: int = 3, is_best: bool = False,
                            best_val_loss: float = float("inf"),
                            model_name: str = "frankenstein_base",
                            active_speakers=None,
                            speaker_f0_hz=None,
                            extra_payload: Optional[Dict] = None,
                            ema: Optional[ModelEMA] = None):
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": step,
        "engine": "frankenstein",
        "model_name": model_name,
        "active_speakers": list(active_speakers) if active_speakers is not None else [],
        "speaker_f0_hz": dict(speaker_f0_hz) if speaker_f0_hz else {},
        "best_val_loss": best_val_loss,
        "best_val_metric": "val/mel_l1",
        "config": asdict(model.cfg),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
    }
    if extra_payload:
        payload.update(extra_payload)
    if ema is not None:
        payload["ema"] = ema.state_dict()

    # Пишем сначала на локальный SSD (/tmp), а затем копируем цельным файлом в Google Drive FUSE,
    # чтобы rename 233-мегабайтного .tmp не подвешивал фоновую выгрузку Drive!
    stage_dir = Path("/tmp") if Path("/tmp").exists() else Path(tempfile.gettempdir())
    stage_pt = stage_dir / "frankenstein_ckpt_stage.pt"
    torch.save(payload, str(stage_pt))

    _safe_copy_to_drive(stage_pt, ckpt_dir / "latest.pt")

    if is_best:
        if ema is not None:
            with ema.apply_to(model):
                best_payload = dict(payload)
                best_payload["model"] = model.state_dict()
                best_payload["is_ema"] = True
            stage_best = stage_dir / "frankenstein_best_stage.pt"
            torch.save(best_payload, str(stage_best))
            _safe_copy_to_drive(stage_best, ckpt_dir / "best_val.pt")
            stage_best.unlink(missing_ok=True)
        else:
            _safe_copy_to_drive(stage_pt, ckpt_dir / "best_val.pt")

    if step > 0 and step % 5000 == 0:
        mile = ckpt_dir / f"step_{step:07d}.pt"
        _safe_copy_to_drive(stage_pt, mile)
        miles = sorted(ckpt_dir.glob("step_*.pt"))
        for old in miles[:-keep_milestones]:
            old.unlink(missing_ok=True)
    stage_pt.unlink(missing_ok=True)
    primary = (ckpt_dir / "best_val.pt") if (ckpt_dir / "best_val.pt").exists() else (ckpt_dir / "latest.pt")
    register_active_run(
        drive_dir=ckpt_dir.parent,
        engine="frankenstein",
        model_name=model_name,
        run_dir=ckpt_dir,
        primary_ckpt=primary,
        speaker_id=0,
        extra={"step": step, "active_speakers": list(active_speakers) if active_speakers is not None else []},
    )


def save_preview_plot(out_png: Path, target_mel: np.ndarray, pred_mel: np.ndarray,
                      attn: np.ndarray, retro_bin: int, step: int,
                      title_prefix: str = "", tb_writer=None, tb_tag: str = "val/mel_and_attn"):
    save_mel_attn_preview(
        out_png=out_png,
        target_mel=target_mel,
        pred_mel=pred_mel,
        attn=attn,
        retro_bin=retro_bin,
        step=step,
        title_prefix=title_prefix,
        tb_writer=tb_writer,
        tb_tag=tb_tag,
    )


def compute_lr_for_step(base_lr: float, step: int, max_steps: int, use_decay: bool) -> float:
    if not use_decay or max_steps <= 1:
        return base_lr
    decay_start = int(0.4 * max_steps)
    if step <= decay_start:
        return base_lr
    progress = min(1.0, (step - decay_start) / max(1, max_steps - decay_start))
    min_lr = base_lr * 0.1
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def main():
    ap = argparse.ArgumentParser(description="Обучение мультиспикерной модели Франкенштейн (64 слота голосов)")
    ap.add_argument("--data-root", required=True, help="Папка распакованного датасета на SSD (/content/local_data/dataset)")
    ap.add_argument("--ckpt-dir", required=True, help="Папка чекпоинтов на Google Drive")
    ap.add_argument("--model-name", default="frankenstein_base", help="Человеческое имя модели для реестра и экспорта")
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--scale-lr-by-batch", action="store_true", help="Масштабировать lr * sqrt(batch_size / 24)")
    ap.add_argument("--lr-decay", action="store_true", help="Включить снижение lr (при --lr-scheduler=auto выбирает plateau)")
    ap.add_argument("--lr-scheduler", default="auto", choices=["auto", "plateau", "cosine", "constant"],
                    help="Режим снижения LR: plateau (умный по val/mel_l1), cosine, constant или auto")
    ap.add_argument("--lr-warmup-steps", type=int, default=-1,
                    help="Линейный разогрев LR в шагах (-1 = авто ~3%% от обучения, 0 = выкл)")
    ap.add_argument("--lr-patience", type=int, default=2, help="Сколько валидаций ждать до сброса LR (plateau)")
    ap.add_argument("--lr-factor", type=float, default=0.5, help="Множитель снижения LR на плато")
    ap.add_argument("--min-lr", type=float, default=0.0, help="Минимальный LR (0 = авто 5%% от стартового)")
    ap.add_argument("--lr-decay-horizon", type=int, default=80000,
                    help="Полный горизонт шагов для косинусного расписания lr (чтобы пауза на 20k не обрушивала lr)")
    ap.add_argument("--early-stop-patience", type=int, default=6,
                    help="Автоостановка по val/mel_l1 после N проверок без рекорда (0 = выкл)")
    ap.add_argument("--overfit-gap-pct", type=float, default=15.0,
                    help="Порог предупреждения о росте val от рекорда (%%)")
    ap.add_argument("--ema-decay", type=float, default=0.0,
                    help="Опциональный EMA-сглаживатель весов (0 = выкл, например 0.999)")
    ap.add_argument("--start-from", default="latest", choices=["latest", "best_val", "fresh"],
                    help="Откуда продолжать обучение: latest.pt, best_val.pt или с нуля")
    ap.add_argument("--warm-start-ckpt", default="",
                    help="Путь, URL или Google Drive ID претрейна для переноса весов при старте с шага 0")
    ap.add_argument("--max-steps", type=int, default=40000)
    ap.add_argument("--max-epochs", type=float, default=0.0,
                    help="Целевое число эпох (>0 переопределяет --max-steps)")
    ap.add_argument("--nikolai-warmup-steps", "--warmup-steps", dest="nikolai_warmup_steps", type=int, default=2000,
                    help="Первые N шагов греть внимание на одном ровном спикере (0 = сразу 50/50)")
    ap.add_argument("--warmup-speaker-id", type=int, default=1,
                    help="ID спикера для стартового прогрева MAS (по умолчанию 1, если есть в датасете)")
    ap.add_argument("--flow-start-step", type=int, default=3000,
                    help="На каком шаге включать Residual Flow поверх устоявшегося PostNet")
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--audio-profile", default="22k_80mel", choices=list(AUDIO_PROFILES.keys()),
                    help="Аудио-профиль: 22k_80mel (стандарт), 24k_100mel, 44k_128mel")
    ap.add_argument("--precompute", action="store_true", help="Предрассчитать .mel.npy и .f0.npy перед стартом")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    ckpt_dir = Path(args.ckpt_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda")

    resume_path = None
    if args.start_from == "best_val" and (ckpt_dir / "best_val.pt").exists():
        resume_path = ckpt_dir / "best_val.pt"
    elif args.start_from == "latest" and (ckpt_dir / "latest.pt").exists():
        resume_path = ckpt_dir / "latest.pt"

    preloaded_ckpt = None
    cfg = FrankensteinConfig(audio_profile=args.audio_profile)
    if resume_path is not None:
        preloaded_ckpt = torch.load(str(resume_path), map_location=device, weights_only=False)
        if isinstance(preloaded_ckpt.get("config"), dict):
            cfg = FrankensteinConfig(**preloaded_ckpt["config"])

    if args.precompute:
        precompute_features(data_root, cfg)

    train_ds = FrankensteinDataset(data_root / "train_manifest.jsonl", data_root, cfg)
    val_ds = FrankensteinDataset(data_root / "val_manifest.jsonl", data_root, cfg)
    active_speakers = sorted({int(r["speaker_id"]) for r in train_ds.rows})
    speaker_f0_hz = {}
    for sid in active_speakers:
        s_vals = []
        for r in [row for row in train_ds.rows if int(row["speaker_id"]) == sid][:35]:
            _, f0_p, _ = _feature_cache_paths(data_root / r["wav"], cfg)
            if f0_p.is_file():
                arr = np.load(str(f0_p))
                voiced = arr[arr > 55.0]
                if len(voiced) > 5:
                    s_vals.append(float(np.median(voiced)))
        if s_vals:
            speaker_f0_hz[int(sid)] = round(float(np.median(s_vals)), 1)

    base_lr = args.lr * ((args.batch_size / 24.0) ** 0.5) if args.scale_lr_by_batch else args.lr
    model = FrankensteinTTS(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, betas=(0.8, 0.99), weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    tb_writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        tb_writer = SummaryWriter(log_dir=str(ckpt_dir / "tb_logs"))
    except Exception:
        pass

    step = 0
    resume_sched_state: Optional[Dict] = None
    resume_guard_state: Optional[Dict] = None
    resume_ema_state: Optional[Dict] = None
    legacy_best_val: Optional[float] = None

    if preloaded_ckpt is not None:
        ckpt = preloaded_ckpt
        model.load_state_dict(ckpt["model"], strict=True)
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if ckpt.get("scaler") and use_amp:
            scaler.load_state_dict(ckpt["scaler"])
        step = int(ckpt.get("step", 0))
        resume_sched_state = ckpt.get("lr_scheduler")
        resume_guard_state = ckpt.get("overfit_guard")
        resume_ema_state = ckpt.get("ema")
        if ckpt.get("best_val_metric") == "val/mel_l1" and "best_val_loss" in ckpt:
            legacy_best_val = float(ckpt["best_val_loss"])
        print(
            f"[АВТОПОДХВАТ] Продолжаем с шага {step} из {resume_path} "
            f"(base_lr={base_lr:.6g}, metric={ckpt.get('best_val_metric', 'legacy')})"
        )
    elif args.warm_start_ckpt.strip():
        cache_dir = Path("/content/model_cache") if Path("/content").exists() else ckpt_dir
        ws_path = resolve_remote_or_local_file(args.warm_start_ckpt.strip(), cache_dir, "warm_start_base.pt", drive_dir=ckpt_dir.parent)
        ws_ckpt = torch.load(str(ws_path), map_location=device, weights_only=False)
        ws_state = ws_ckpt.get("model", ws_ckpt)
        cur_state = model.state_dict()
        compatible = {k: v for k, v in ws_state.items() if k in cur_state and v.shape == cur_state[k].shape}
        model.load_state_dict(compatible, strict=False)
        print(f"[WARM START] Перенесено {len(compatible)}/{len(cur_state)} слоёв из претрейна {ws_path.name} (шаг с 0)")
    else:
        print(f"[СТАРТ] Обучение с шага 0 (start_from={args.start_from}, base_lr={base_lr:.6g})")

    has_warmup_spk = any(r["speaker_id"] == args.warmup_speaker_id for r in train_ds.rows)
    drop_last = len(train_ds) >= args.batch_size
    batches_per_epoch = compute_batches_per_epoch(len(train_ds), args.batch_size, drop_last=drop_last)
    max_steps, target_epochs = resolve_max_steps(args.max_steps, args.max_epochs, batches_per_epoch, label="v1")

    sched_mode = resolve_lr_scheduler_mode(args.lr_scheduler, bool(args.lr_decay), default_when_decay="plateau")
    lr_warmup = resolve_auto_warmup_steps(args.lr_warmup_steps, max_steps, is_finetune=False)
    if lr_warmup >= max_steps:
        lr_warmup = max(0, max_steps // 4)
    decay_horizon = max(max_steps, args.lr_decay_horizon)

    lr_sched = SmartLRScheduler(
        base_lr=base_lr,
        mode=sched_mode,
        max_steps=max_steps,
        batches_per_epoch=batches_per_epoch,
        warmup_steps=lr_warmup,
        min_lr=args.min_lr,
        patience=args.lr_patience,
        factor=args.lr_factor,
        horizon_steps=decay_horizon,
    )
    lr_sched.load_state_dict(resume_sched_state)

    guard = OverfitGuard(
        metric_name="val/mel_l1",
        patience=args.early_stop_patience,
        gap_warn_pct=args.overfit_gap_pct,
    )
    if resume_guard_state is not None:
        guard.load_state_dict(resume_guard_state)
    elif legacy_best_val is not None:
        guard.best_val = legacy_best_val

    ema: Optional[ModelEMA] = ModelEMA(model, decay=args.ema_decay) if float(args.ema_decay) > 0.0 else None
    if ema is not None and resume_ema_state is not None:
        ema.load_state_dict(resume_ema_state, model=model)

    spk_warmup_guard = args.nikolai_warmup_steps if (has_warmup_spk and args.nikolai_warmup_steps < max_steps) else 0
    monitor_min_step = max(lr_warmup, spk_warmup_guard)

    print(
        f"[v1 CONFIG] samples={len(train_ds)} ({batches_per_epoch} батч/эп, цель={max_steps} шаг / {target_epochs:.1f} эп) | "
        f"lr={base_lr:.2e} ({lr_sched.mode}, lr_warmup={lr_warmup}) | "
        f"early_stop={guard.patience} | ema={args.ema_decay if ema else 0.0}"
    )

    def _extra_ckpt_state() -> Dict:
        return {
            "epoch": round(step_to_epoch(step, batches_per_epoch), 3),
            "lr_scheduler": lr_sched.state_dict(),
            "overfit_guard": guard.state_dict(),
        }

    early_stopped = False
    try:
        while step < max_steps and not early_stopped:
            in_warmup = has_warmup_spk and (step < args.nikolai_warmup_steps)
            sampler = build_balanced_sampler(train_ds, only_speaker=args.warmup_speaker_id if in_warmup else None)
            loader = DataLoader(
                train_ds,
                batch_size=args.batch_size,
                sampler=sampler,
                num_workers=2,
                pin_memory=use_amp,
                collate_fn=collate_tts_batch,
                drop_last=drop_last,
            )

            for batch in loader:
                if step >= max_steps or early_stopped:
                    break
                cur_lr = lr_sched.apply(optimizer, step)

                model.train()
                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    out = model.forward_train(
                        **batch,
                        use_flow=(step >= args.flow_start_step),
                    )
                    loss = out["loss"]

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                scaler.step(optimizer)
                scaler.update()

                if ema is not None:
                    ema.update(model)

                mel_post_val = float(out["mel_post"])
                guard.record_train(mel_post_val)
                step += 1

                if step % 50 == 0 or step == 1 or step == max_steps:
                    ep_f = step_to_epoch(step, batches_per_epoch)
                    pos_s = format_step_epoch(step, max_steps, batches_per_epoch, args.max_epochs)
                    print(
                        f"[{pos_s}] loss={float(loss):.4f} | mel={mel_post_val:.4f} "
                        f"| dur={float(out['dur']):.4f} | f0={float(out['f0']):.4f} | flow={float(out['flow']):.4f} | lr={cur_lr:.2e}"
                    )
                    if tb_writer is not None:
                        tb_writer.add_scalar("train/loss", float(loss), step)
                        tb_writer.add_scalar("train/mel_post", mel_post_val, step)
                        tb_writer.add_scalar("train/mel_coarse", float(out["mel_coarse"]), step)
                        tb_writer.add_scalar("train/prior", float(out["prior"]), step)
                        tb_writer.add_scalar("train/dur", float(out["dur"]), step)
                        tb_writer.add_scalar("train/f0", float(out["f0"]), step)
                        tb_writer.add_scalar("train/flow", float(out["flow"]), step)
                        tb_writer.add_scalar("train/lr", cur_lr, step)
                        tb_writer.add_scalar("train/epoch", ep_f, step)

                is_best = False
                if (step % args.eval_every == 0 or step == max_steps) and len(val_ds) > 0:
                    ema_ctx = ema.apply_to(model) if ema is not None else contextlib.nullcontext()
                    with ema_ctx:
                        model.eval()
                        val_losses, val_mels, val_coarse, val_durs, val_f0s, val_priors, val_flows = [], [], [], [], [], [], []
                        val_limit = min(len(val_ds), 16)
                        with torch.no_grad():
                            for vi in range(0, val_limit, min(args.batch_size, 8)):
                                vb = collate_tts_batch([val_ds[j] for j in range(vi, min(val_limit, vi + min(args.batch_size, 8)))])
                                vb = {k: v.to(device) for k, v in vb.items()}
                                vo = model.forward_train(**vb, use_flow=(step >= args.flow_start_step))
                                val_losses.append(float(vo["loss"]))
                                val_mels.append(float(vo["mel_post"]))
                                val_coarse.append(float(vo["mel_coarse"]))
                                val_durs.append(float(vo["dur"]))
                                val_f0s.append(float(vo["f0"]))
                                val_priors.append(float(vo["prior"]))
                                val_flows.append(float(vo["flow"]))
                            # Сохраняем превью И для первого голоса (Денис), И для второго (Николай),
                            # чтобы срыв внимания на любом из спикеров сразу было видно глазами!
                            seen_spks = {}
                            for vi_idx in range(len(val_ds)):
                                spk_i = int(val_ds.rows[vi_idx]["speaker_id"])
                                if spk_i not in seen_spks:
                                    seen_spks[spk_i] = vi_idx
                                if len(seen_spks) >= 2:
                                    break
                            sample = collate_tts_batch([val_ds[0]])
                            sample = {k: v.to(device) for k, v in sample.items()}
                            v_out = model.forward_train(**sample, use_flow=(step >= args.flow_start_step))

                        mean_val_loss = float(np.mean(val_losses))
                        mean_val_mel = float(np.mean(val_mels))
                        mean_val_dur = float(np.mean(val_durs))
                        mean_val_f0 = float(np.mean(val_f0s))
                        mean_val_prior = float(np.mean(val_priors))
                        mean_val_flow = float(np.mean(val_flows))

                        res = guard.check_eval(mean_val_mel, step=step, min_step=monitor_min_step)
                        reduced, old_lr, new_lr = lr_sched.step_plateau(mean_val_mel, step=step, min_step=monitor_min_step)
                        is_best = bool(res["is_best"])

                        pos_s = format_step_epoch(step, max_steps, batches_per_epoch, args.max_epochs)
                        tag = " [NEW BEST -> best_val.pt]" if is_best else ""
                        print(
                            f"[v1 VAL | {pos_s}] val_mel_l1={mean_val_mel:.4f} (best={guard.best_val:.4f}) | "
                            f"val_dur={mean_val_dur:.4f} | val_f0={mean_val_f0:.4f} | val_loss={mean_val_loss:.4f} | "
                            f"bad={res['bad_evals']}/{guard.patience or 'off'}{tag}"
                        )
                        if res["gap_warning"]:
                            print(res["gap_warning"])
                        if reduced:
                            print(
                                f"[v1 LR PLATEAU] val/mel_l1 не улучшался -> снижаем lr: "
                                f"{old_lr:.2e} -> {new_lr:.2e}"
                            )

                        pred_mel_np = v_out["pred_mel"][0].cpu().numpy()
                        attn_np = v_out["attn"][0].cpu().numpy()
                        preview_png = ckpt_dir / "previews" / f"preview_step_{step:06d}.png"
                        save_preview_plot(
                            preview_png,
                            sample["target_mel"][0].cpu().numpy(),
                            pred_mel_np,
                            attn_np,
                            model.retro_cutoff_bin,
                            step,
                            title_prefix="frankenstein",
                            tb_writer=tb_writer,
                            tb_tag="val/mel_and_attn",
                        )
                        for spk_i, vi_idx in seen_spks.items():
                            if vi_idx == 0:
                                continue
                            with torch.no_grad():
                                sb2 = {k: v.to(device) for k, v in collate_tts_batch([val_ds[vi_idx]]).items()}
                                vo2 = model.forward_train(**sb2, use_flow=(step >= args.flow_start_step))
                            save_preview_plot(
                                ckpt_dir / "previews" / f"preview_spk{spk_i}_step_{step:06d}.png",
                                sb2["target_mel"][0].cpu().numpy(),
                                vo2["pred_mel"][0].cpu().numpy(),
                                vo2["attn"][0].cpu().numpy(),
                                model.retro_cutoff_bin,
                                step,
                                title_prefix=f"spk{spk_i}",
                                tb_writer=tb_writer,
                                tb_tag=f"val/mel_and_attn_spk{spk_i}",
                            )
                        if tb_writer is not None:
                            tb_writer.add_scalar("val/loss", mean_val_loss, step)
                            tb_writer.add_scalar("val/mel_l1", mean_val_mel, step)
                            tb_writer.add_scalar("val/mel_post", mean_val_mel, step)
                            tb_writer.add_scalar("val/mel_coarse", float(np.mean(val_coarse)), step)
                            tb_writer.add_scalar("val/dur", mean_val_dur, step)
                            tb_writer.add_scalar("val/f0", mean_val_f0, step)
                            tb_writer.add_scalar("val/prior", mean_val_prior, step)
                            tb_writer.add_scalar("val/flow", mean_val_flow, step)
                            tb_writer.add_scalar("val/overfit_gap_pct", float(res["gap_pct"]), step)
                            try:
                                wav_preview = mel_to_wav_griffin_lim(pred_mel_np, cfg, n_iter=24)
                                tb_writer.add_audio("val/sample_audio", wav_preview[None, :], step, sample_rate=cfg.sample_rate)
                                tb_writer.add_image("val/attn", attn_np[None, :, :], step)
                            except Exception:
                                pass
                            tb_writer.flush()

                    if res["should_stop"]:
                        print(res["stop_reason"])
                        early_stopped = True

                if step % args.save_every == 0 or is_best:
                    save_checkpoint_rotated(
                        ckpt_dir, step, model, optimizer, scaler,
                        is_best=is_best, best_val_loss=guard.best_val,
                        model_name=args.model_name, active_speakers=active_speakers,
                        speaker_f0_hz=speaker_f0_hz, extra_payload=_extra_ckpt_state(), ema=ema,
                    )
    except KeyboardInterrupt:
        print(f"\n[ПАУЗА] Остановка пользователем на шаге {step}. Сохраняем latest.pt перед выходом...")

    save_checkpoint_rotated(
        ckpt_dir, step, model, optimizer, scaler, best_val_loss=guard.best_val,
        model_name=args.model_name, active_speakers=active_speakers,
        speaker_f0_hz=speaker_f0_hz, extra_payload=_extra_ckpt_state(), ema=ema,
    )
    if tb_writer is not None:
        tb_writer.close()
    ep_final = step_to_epoch(step, batches_per_epoch)
    reason = " (early stopping)" if early_stopped else ""
    print(f"[ГОТОВО] Чекпоинт шага {step} (эпоха {ep_final:.2f}){reason} сохранён в {ckpt_dir / 'latest.pt'}")


if __name__ == "__main__":
    main()
