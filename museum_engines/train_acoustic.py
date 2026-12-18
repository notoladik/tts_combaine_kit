#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_acoustic.py — Единый тренер для переписанных акустических моделей музея
(`dc_tts`, `tacotron2`, `mellotron`, `forward_tacotron`, `glow_tts`) поверх канонического датасета.
Поддерживает подсчёт эпох (`--max-epochs`), умный `ReduceLROnPlateau` / `cosine` LR,
раздельные val-метрики (`val/mel_l1`, `val/dur`, `val/stop`, `val/guided`, `val/mle`),
контроль разрыва, автоостановку (`--early-stop-patience`) и опциональный EMA.
"""

import argparse
import contextlib
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from frankenstein_engine.config import AUDIO_PROFILES, FrankensteinConfig
from frankenstein_engine.dataset import (
    FrankensteinDataset,
    _feature_cache_paths,
    build_balanced_sampler,
    collate_tts_batch,
)
from frankenstein_engine.train import save_preview_plot
from frankenstein_engine.vocoder_bridge import mel_to_wav_griffin_lim
from museum_engines.dc_tts import DCTTS
from museum_engines.tacotron2 import Tacotron2
from museum_engines.mellotron import Mellotron
from museum_engines.forward_tacotron import ForwardTacotron
from museum_engines.glow_tts import MuseumGlowTTS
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


def build_acoustic_model(arch: str, cfg: FrankensteinConfig) -> torch.nn.Module:
    arch = arch.lower()
    if arch == "dc_tts":
        return DCTTS(cfg)
    if arch == "tacotron2":
        return Tacotron2(cfg)
    if arch == "mellotron":
        return Mellotron(cfg)
    if arch == "forward_tacotron":
        return ForwardTacotron(cfg)
    if arch == "glow_tts":
        return MuseumGlowTTS(cfg)
    raise ValueError(f"Неизвестная архитектура: {arch}. Доступно: dc_tts, tacotron2, mellotron, forward_tacotron, glow_tts")


def main():
    ap = argparse.ArgumentParser(description="Обучение музейных акустических моделей на PyTorch 2.x")
    ap.add_argument("--arch", required=True, choices=["dc_tts", "tacotron2", "mellotron", "forward_tacotron", "glow_tts"])
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--model-name", default="")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--scale-lr-by-batch", action="store_true")
    ap.add_argument("--lr-decay", action="store_true")
    ap.add_argument("--lr-scheduler", default="auto", choices=["auto", "plateau", "cosine", "constant"])
    ap.add_argument("--lr-warmup-steps", type=int, default=-1, help="Разогрев LR в шагах (-1 = авто 3–5%%, 0 = выкл)")
    ap.add_argument("--lr-patience", type=int, default=2, help="Сколько валидаций ждать до сброса LR (plateau)")
    ap.add_argument("--lr-factor", type=float, default=0.5, help="Множитель снижения LR на плато")
    ap.add_argument("--min-lr", type=float, default=0.0, help="Нижний предел LR (0 = авто 5%% от стартового)")
    ap.add_argument("--early-stop-patience", type=int, default=6,
                    help="Автоостановка по val/mel_l1 после N проверок без рекорда (0 = выкл)")
    ap.add_argument("--overfit-gap-pct", type=float, default=15.0, help="Порог предупреждения о росте val от рекорда (%%)")
    ap.add_argument("--ema-decay", type=float, default=0.0, help="Опциональный EMA-сглаживатель весов (0 = выкл)")
    ap.add_argument("--start-from", default="latest", choices=["latest", "best_val", "fresh"])
    ap.add_argument("--max-steps", type=int, default=50000)
    ap.add_argument("--max-epochs", type=float, default=0.0, help="Целевое число эпох (>0 переопределяет --max-steps)")
    ap.add_argument("--warmup-steps", type=int, default=2000)
    ap.add_argument("--warmup-speaker-id", type=int, default=1)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--audio-profile", default="22k_80mel", choices=list(AUDIO_PROFILES.keys()),
                    help="Аудио-профиль: 22k_80mel (стандарт), 24k_100mel, 44k_128mel")
    ap.add_argument("--base-ckpt", default="", help="Локальный путь, имя, URL или Drive ID базовой модели")
    ap.add_argument("--finetune", action="store_true", help="Режим дообучения нового голоса поверх --base-ckpt")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda")

    resume_p = (ckpt_dir / "best_val.pt") if args.start_from == "best_val" else (ckpt_dir / "latest.pt")
    preloaded_ck: Optional[Dict] = None
    cfg = FrankensteinConfig(audio_profile=args.audio_profile)
    if args.start_from != "fresh" and resume_p.exists():
        preloaded_ck = torch.load(str(resume_p), map_location=device, weights_only=False)
        if isinstance(preloaded_ck.get("config"), dict):
            cfg = FrankensteinConfig(**preloaded_ck["config"])

    train_ds = FrankensteinDataset(data_root / "train_manifest.jsonl", data_root, cfg)
    val_ds = FrankensteinDataset(data_root / "val_manifest.jsonl", data_root, cfg)
    active_speakers = sorted({int(r["speaker_id"]) for r in train_ds.rows})
    m_name = args.model_name.strip() or ckpt_dir.name
    drive_guess = ckpt_dir.parents[1] if ckpt_dir.parent.name == "museum_runs" else ckpt_dir.parent

    speaker_f0_hz: dict[int, float] = {}
    for sid in active_speakers:
        vals = []
        for r in [x for x in train_ds.rows if int(x["speaker_id"]) == sid][:40]:
            _, f0_p, _ = _feature_cache_paths(data_root / r["wav"], cfg)
            if f0_p.is_file():
                f0 = np.load(str(f0_p))
                v = f0[f0 > 55.0]
                if len(v) > 5:
                    vals.append(float(np.median(v)))
        if vals:
            speaker_f0_hz[sid] = round(float(np.median(vals)), 1)

    base_lr = args.lr * ((args.batch_size / 16.0) ** 0.5) if args.scale_lr_by_batch else args.lr
    if args.finetune:
        base_lr = min(base_lr, 1.5e-4)
    model = build_acoustic_model(args.arch, cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, betas=(0.9, 0.999), weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    tb = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        tb = SummaryWriter(log_dir=str(ckpt_dir / "tb_logs"))
    except Exception:
        pass

    step = 0
    resume_sched_state: Optional[Dict] = None
    resume_guard_state: Optional[Dict] = None
    resume_ema_state: Optional[Dict] = None
    legacy_best_val: Optional[float] = None
    b_spks_prev: set[int] = set()
    b_f0_prev: dict[int, float] = {}
    if preloaded_ck is not None:
        ck = preloaded_ck
        try:
            model.load_state_dict(ck["model"])
        except RuntimeError as exc:
            raise RuntimeError(
                f"[{args.arch}] Чекпоинт {resume_p.name} от старой ревизии архитектуры несовместим с новой версией "
                f"(например, обновлённый dc_tts r=4+SSRN). Запусти обучение с `--start-from fresh`!"
            ) from exc
        if "optimizer" in ck:
            optimizer.load_state_dict(ck["optimizer"])
        step = int(ck.get("step", 0))
        resume_sched_state = ck.get("lr_scheduler")
        resume_guard_state = ck.get("overfit_guard")
        resume_ema_state = ck.get("ema")
        if ck.get("best_val_metric") == "val/mel_l1" and "best_val" in ck:
            legacy_best_val = float(ck["best_val"])
        b_spks_prev = set(int(x) for x in (ck.get("active_speakers") or []))
        b_f0_prev = {int(k): float(v) for k, v in (ck.get("speaker_f0_hz") or {}).items()}
        print(f"[{args.arch}] Продолжаем с шага {step} из {resume_p}")
    elif args.base_ckpt.strip():
        from frankenstein_engine.vocoder_bridge import resolve_remote_or_local_file
        cache_dir = Path("/content/model_cache") if Path("/content").exists() else ckpt_dir
        base_p = resolve_remote_or_local_file(args.base_ckpt.strip(), cache_dir, f"base_{args.arch}.pt", drive_dir=drive_guess)
        b_ck = torch.load(str(base_p), map_location=device, weights_only=False)
        b_state = b_ck.get("model", b_ck)
        cur_state = model.state_dict()
        loaded_k = 0
        for k, v in b_state.items():
            if k in cur_state and cur_state[k].shape == v.shape:
                cur_state[k] = v.to(device)
                loaded_k += 1
            elif (
                args.arch == "mellotron"
                and k == "attn_rnn.weight_ih"
                and k in cur_state
                and cur_state[k].dim() == 2
                and v.dim() == 2
                and cur_state[k].size(0) == v.size(0)
                and cur_state[k].size(1) > v.size(1)
            ):
                cur_state[k][:, :v.size(1)] = v.to(device)
                loaded_k += 1
                print(f"[mellotron WARM-START] Перенесён префикс {k} ({v.size(1)} -> {cur_state[k].size(1)}) из Tacotron2")
        model.load_state_dict(cur_state)
        b_spks_prev = set(int(x) for x in (b_ck.get("active_speakers") or []))
        b_f0_prev = {int(k): float(v) for k, v in (b_ck.get("speaker_f0_hz") or {}).items()}
        if args.finetune:
            for new_sid in active_speakers:
                if b_spks_prev and new_sid in b_spks_prev and not (len(active_speakers) == 1 and len(b_spks_prev) > 1):
                    continue
                new_f0 = speaker_f0_hz.get(new_sid, 0.0)
                if b_f0_prev and new_f0 > 0:
                    donor_sid = min(b_f0_prev.keys(), key=lambda d: abs(b_f0_prev[d] - new_f0))
                elif b_spks_prev:
                    donor_sid = sorted(b_spks_prev)[0]
                else:
                    donor_sid = 0
                if donor_sid != new_sid:
                    with torch.no_grad():
                        for emb_name in ("spk_emb.weight", "speaker_emb.weight", "prosody_emb.weight"):
                            for mk, mp in model.named_parameters():
                                if mk.endswith(emb_name) and new_sid < mp.size(0) and donor_sid < mp.size(0):
                                    mp[new_sid].copy_(mp[donor_sid])
                print(f"[{args.arch} FINETUNE] Слот {new_sid} (F0={new_f0:.0f} Гц) инициализирован от донора {donor_sid}")
        print(f"[{args.arch} WARM-START] Загружено {loaded_k}/{len(cur_state)} слоёв из {base_p} (lr={base_lr:.2e})")

    saved_speakers = sorted(b_spks_prev | set(active_speakers)) if args.finetune else active_speakers
    saved_f0 = {**b_f0_prev, **speaker_f0_hz} if args.finetune else speaker_f0_hz

    has_warmup_spk = any(r["speaker_id"] == args.warmup_speaker_id for r in train_ds.rows)
    drop_last = len(train_ds) >= args.batch_size
    batches_per_epoch = compute_batches_per_epoch(len(train_ds), args.batch_size, drop_last=drop_last)
    max_steps, target_epochs = resolve_max_steps(args.max_steps, args.max_epochs, batches_per_epoch, label=args.arch)

    sched_mode = resolve_lr_scheduler_mode(
        args.lr_scheduler, bool(args.lr_decay or args.finetune), default_when_decay="plateau"
    )
    lr_warmup = resolve_auto_warmup_steps(args.lr_warmup_steps, max_steps, is_finetune=bool(args.finetune))
    if lr_warmup >= max_steps:
        lr_warmup = max(0, max_steps // 4)

    lr_sched = SmartLRScheduler(
        base_lr=base_lr,
        mode=sched_mode,
        max_steps=max_steps,
        batches_per_epoch=batches_per_epoch,
        warmup_steps=lr_warmup,
        min_lr=args.min_lr,
        patience=args.lr_patience,
        factor=args.lr_factor,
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

    spk_warmup_guard = args.warmup_steps if (has_warmup_spk and args.warmup_steps < max_steps) else 0
    monitor_min_step = max(lr_warmup, spk_warmup_guard)

    print(
        f"[{args.arch} START] samples={len(train_ds)} ({batches_per_epoch} батч/эп, цель={max_steps} шаг / {target_epochs:.1f} эп) | "
        f"lr={base_lr:.2e} ({lr_sched.mode}, lr_warmup={lr_warmup}) | "
        f"early_stop={guard.patience} | ema={args.ema_decay if ema else 0.0}"
    )

    def _save_state(is_best_flag: bool = False, save_milestone: bool = False) -> None:
        payload = {
            "step": step,
            "epoch": round(step_to_epoch(step, batches_per_epoch), 3),
            "arch": args.arch,
            "engine": f"museum:{args.arch}",
            "model_name": m_name,
            "active_speakers": saved_speakers,
            "speaker_f0_hz": saved_f0,
            "finetune_speaker_id": active_speakers[0] if (args.finetune and active_speakers) else None,
            "best_val": guard.best_val,
            "best_val_metric": "val/mel_l1",
            "config": asdict(cfg),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "lr_scheduler": lr_sched.state_dict(),
            "overfit_guard": guard.state_dict(),
        }
        if ema is not None:
            payload["ema"] = ema.state_dict()
        tmp = ckpt_dir / "latest.pt.tmp"
        torch.save(payload, str(tmp))
        tmp.replace(ckpt_dir / "latest.pt")
        if is_best_flag:
            if ema is not None:
                with ema.apply_to(model):
                    best_payload = dict(payload)
                    best_payload["model"] = model.state_dict()
                    best_payload["is_ema"] = True
                torch.save(best_payload, str(ckpt_dir / "best_val.pt"))
            else:
                torch.save(payload, str(ckpt_dir / "best_val.pt"))
        if save_milestone and step > 0 and step % (args.save_every * 5) == 0:
            torch.save(payload, str(ckpt_dir / f"step_{step:07d}.pt"))
        try:
            from museum_harness.model_registry import register_active_run
            p_best = (ckpt_dir / "best_val.pt") if (ckpt_dir / "best_val.pt").exists() else (ckpt_dir / "latest.pt")
            register_active_run(
                drive_guess, f"museum:{args.arch}", m_name, ckpt_dir, p_best,
                speaker_id=active_speakers[0] if active_speakers else 0,
                extra={"step": step, "active_speakers": active_speakers},
            )
        except Exception:
            pass

    early_stopped = False
    last_saved_step = step
    try:
        while step < max_steps and not early_stopped:
            in_warmup = has_warmup_spk and (step < args.warmup_steps)
            sampler = build_balanced_sampler(train_ds, only_speaker=args.warmup_speaker_id if in_warmup else None)
            loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler,
                                num_workers=2, pin_memory=use_amp, collate_fn=collate_tts_batch,
                                drop_last=drop_last)

            for batch in loader:
                if step >= max_steps or early_stopped:
                    break
                cur_lr = lr_sched.apply(optimizer, step)

                model.train()
                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    out = model.forward_train(**batch)
                    loss = out["loss"]

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()

                if ema is not None:
                    ema.update(model)

                mel_val = float(out["mel_loss"])
                guard.record_train(mel_val)
                step += 1

                if step % 50 == 0 or step == 1 or step == max_steps:
                    ep_f = step_to_epoch(step, batches_per_epoch)
                    pos_s = format_step_epoch(step, max_steps, batches_per_epoch, args.max_epochs)
                    dur_t = out.get("dur", out.get("dur_loss"))
                    dur_str = f" | dur={float(dur_t):.4f}" if dur_t is not None else ""
                    print(f"[{args.arch} | {pos_s}] loss={float(loss):.4f} | mel={mel_val:.4f}{dur_str} | lr={cur_lr:.2e}")
                    if tb:
                        tb.add_scalar("train/loss", float(loss), step)
                        tb.add_scalar("train/mel_loss", mel_val, step)
                        tb.add_scalar("train/lr", cur_lr, step)
                        tb.add_scalar("train/epoch", ep_f, step)
                        if dur_t is not None:
                            tb.add_scalar("train/dur", float(dur_t), step)
                        if "stop_loss" in out:
                            tb.add_scalar("train/stop", float(out["stop_loss"]), step)

                is_best = False
                if (step % args.eval_every == 0 or step == max_steps) and len(val_ds) > 0:
                    ema_ctx = ema.apply_to(model) if ema is not None else contextlib.nullcontext()
                    with ema_ctx:
                        model.eval()
                        v_losses, v_mels, v_durs, v_stops, v_guided, v_mles = [], [], [], [], [], []
                        with torch.no_grad():
                            for vi in range(min(len(val_ds), 12)):
                                vb = collate_tts_batch([val_ds[vi]])
                                vb = {k: v.to(device) for k, v in vb.items()}
                                vo = model.forward_train(**vb)
                                v_losses.append(float(vo["loss"]))
                                v_mels.append(float(vo["mel_loss"]))
                                dur_v = vo.get("dur", vo.get("dur_loss"))
                                if dur_v is not None:
                                    v_durs.append(float(dur_v))
                                if "stop_loss" in vo:
                                    v_stops.append(float(vo["stop_loss"]))
                                if "guided" in vo:
                                    v_guided.append(float(vo["guided"]))
                                if "mle_loss" in vo:
                                    v_mles.append(float(vo["mle_loss"]))
                                if vi == 0:
                                    sample_b, sample_out = vb, vo
                        mean_v_loss = float(np.mean(v_losses))
                        mean_v_mel = float(np.mean(v_mels))
                        res = guard.check_eval(mean_v_mel, step=step, min_step=monitor_min_step)
                        reduced, old_lr, new_lr = lr_sched.step_plateau(mean_v_mel, step=step, min_step=monitor_min_step)
                        is_best = bool(res["is_best"])

                        pos_s = format_step_epoch(step, max_steps, batches_per_epoch, args.max_epochs)
                        dur_s = f" | val_dur={float(np.mean(v_durs)):.4f}" if v_durs else ""
                        tag = " [NEW BEST -> best_val.pt]" if is_best else ""
                        print(
                            f"[{args.arch} VAL | {pos_s}] val_mel_l1={mean_v_mel:.4f} (best={guard.best_val:.4f})"
                            f"{dur_s} | val_loss={mean_v_loss:.4f} | bad={res['bad_evals']}/{guard.patience or 'off'}{tag}"
                        )
                        if res["gap_warning"]:
                            print(res["gap_warning"])
                        if reduced:
                            print(
                                f"[{args.arch} LR PLATEAU] val/mel_l1 не улучшался -> снижаем lr: "
                                f"{old_lr:.2e} -> {new_lr:.2e}"
                            )

                        pred_np = sample_out["pred_mel"][0].cpu().numpy()
                        attn_np = sample_out["attn"][0].cpu().numpy()
                        save_preview_plot(
                            ckpt_dir / "previews" / f"preview_{step:06d}.png",
                            sample_b["target_mel"][0].cpu().numpy(),
                            pred_np, attn_np, model.retro_cutoff_bin, step,
                            title_prefix=args.arch, tb_writer=tb, tb_tag="val/mel_and_attn",
                        )
                        if tb:
                            tb.add_scalar("val/loss", mean_v_loss, step)
                            tb.add_scalar("val/mel_l1", mean_v_mel, step)
                            tb.add_scalar("val/overfit_gap_pct", float(res["gap_pct"]), step)
                            if v_durs:
                                tb.add_scalar("val/dur", float(np.mean(v_durs)), step)
                            if v_stops:
                                tb.add_scalar("val/stop", float(np.mean(v_stops)), step)
                            if v_guided:
                                tb.add_scalar("val/guided", float(np.mean(v_guided)), step)
                            if v_mles:
                                tb.add_scalar("val/mle", float(np.mean(v_mles)), step)
                            try:
                                wav_p = mel_to_wav_griffin_lim(pred_np, cfg, n_iter=24)
                                tb.add_audio("val/sample_audio", wav_p[None, :], step, sample_rate=cfg.sample_rate)
                                tb.add_image("val/attn", attn_np[None, :, :], step)
                            except Exception:
                                pass
                            tb.flush()

                    if res["should_stop"]:
                        print(res["stop_reason"])
                        early_stopped = True

                if step % args.save_every == 0 or is_best or step == max_steps or early_stopped:
                    _save_state(is_best_flag=is_best, save_milestone=(step % args.save_every == 0))
                    last_saved_step = step
    except KeyboardInterrupt:
        print(f"\n[{args.arch} ПАУЗА] Остановка пользователем на шаге {step}. Сохраняем latest.pt...")

    if step != last_saved_step:
        _save_state(is_best_flag=False, save_milestone=False)
    if tb:
        tb.close()
    ep_final = step_to_epoch(step, batches_per_epoch)
    reason = " (early stopping)" if early_stopped else ""
    print(f"[ГОТОВО] {args.arch} обучен до шага {step} (эпоха {ep_final:.2f}){reason}.")


if __name__ == "__main__":
    main()
