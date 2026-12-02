#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train.py — Основной цикл обучения мультиспикерного «Франкенштейна» в Google Colab (Tesla T4).

Особенности выживания:
- Автоподхват `latest.pt` с Google Диска при обрыве сессии или интернета;
- Авторотация чекпоинтов (хранит `latest.pt` + последние 3 вехи `step_*.pt`, не забивая Диск);
- Прогрев матрицы выравнивания MAS на чистой синтетике Николая первые `--nikolai-warmup-steps`;
- Автоотрисовка сравнительной мел-спектрограммы и матрицы внимания в PNG каждые `--eval-every` шагов.
"""

import os
import math
import shutil
import tempfile
import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import FrankensteinConfig
from .dataset import FrankensteinDataset, collate_tts_batch, build_balanced_sampler, precompute_features
from .model import FrankensteinTTS
from .vocoder_bridge import mel_to_wav_griffin_lim, resolve_remote_or_local_file
from museum_harness.model_registry import register_active_run
from museum_harness.spec_plots import save_mel_attn_preview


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
                            speaker_f0_hz=None):
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": step,
        "engine": "frankenstein",
        "model_name": model_name,
        "active_speakers": list(active_speakers) if active_speakers is not None else [],
        "speaker_f0_hz": dict(speaker_f0_hz) if speaker_f0_hz else {},
        "best_val_loss": best_val_loss,
        "config": asdict(model.cfg),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
    }
    # Пишем сначала на локальный SSD (/tmp), а затем копируем цельным файлом в Google Drive FUSE,
    # чтобы rename 233-мегабайтного .tmp не подвешивал фоновую выгрузку Drive!
    stage_dir = Path("/tmp") if Path("/tmp").exists() else Path(tempfile.gettempdir())
    stage_pt = stage_dir / "frankenstein_ckpt_stage.pt"
    torch.save(payload, str(stage_pt))

    _safe_copy_to_drive(stage_pt, ckpt_dir / "latest.pt")

    if is_best:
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
    ap.add_argument("--lr-decay", action="store_true", help="Плавное косинусное снижение lr во второй половине обучения")
    ap.add_argument("--lr-decay-horizon", type=int, default=80000,
                    help="Полный горизонт шагов для косинусного расписания lr (чтобы пауза на 20k не обрушивала lr)")
    ap.add_argument("--start-from", default="latest", choices=["latest", "best_val", "fresh"],
                    help="Откуда продолжать обучение: latest.pt, best_val.pt или с нуля")
    ap.add_argument("--warm-start-ckpt", default="",
                    help="Путь, URL или Google Drive ID претрейна для переноса весов при старте с шага 0")
    ap.add_argument("--max-steps", type=int, default=40000)
    ap.add_argument("--nikolai-warmup-steps", "--warmup-steps", dest="nikolai_warmup_steps", type=int, default=2000,
                    help="Первые N шагов греть внимание на одном ровном спикере (0 = сразу 50/50)")
    ap.add_argument("--warmup-speaker-id", type=int, default=1,
                    help="ID спикера для прогрева MAS (по умолчанию 1 = ровный синтетический слот, если есть в датасете)")
    ap.add_argument("--flow-start-step", type=int, default=3000,
                    help="На каком шаге включать Residual Flow поверх устоявшегося PostNet")
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--precompute", action="store_true", help="Предрассчитать .mel.npy и .f0.npy перед стартом")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    ckpt_dir = Path(args.ckpt_dir)
    cfg = FrankensteinConfig()

    if args.precompute:
        precompute_features(data_root, cfg)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda")

    train_ds = FrankensteinDataset(data_root / "train_manifest.jsonl", data_root, cfg)
    val_ds = FrankensteinDataset(data_root / "val_manifest.jsonl", data_root, cfg)
    active_speakers = sorted({int(r["speaker_id"]) for r in train_ds.rows})
    speaker_f0_hz = {}
    for sid in active_speakers:
        s_vals = []
        for r in [row for row in train_ds.rows if int(row["speaker_id"]) == sid][:35]:
            f0_p = data_root / Path(r["wav"]).with_suffix(".f0.npy")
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
    best_val_loss = float("inf")
    resume_path = None
    if args.start_from == "best_val" and (ckpt_dir / "best_val.pt").exists():
        resume_path = ckpt_dir / "best_val.pt"
    elif args.start_from == "latest" and (ckpt_dir / "latest.pt").exists():
        resume_path = ckpt_dir / "latest.pt"

    if resume_path is not None:
        ckpt = torch.load(str(resume_path), map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"], strict=True)
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if ckpt.get("scaler") and use_amp:
            scaler.load_state_dict(ckpt["scaler"])
        step = int(ckpt.get("step", 0))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        print(f"[АВТОПОДХВАТ] Продолжаем с шага {step} из {resume_path} (base_lr={base_lr:.6g}, best_val={best_val_loss:.4f})")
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

    decay_horizon = max(args.max_steps, args.lr_decay_horizon)
    try:
        while step < args.max_steps:
            in_warmup = has_warmup_spk and (step < args.nikolai_warmup_steps)
            sampler = build_balanced_sampler(train_ds, only_speaker=args.warmup_speaker_id if in_warmup else None)
            loader = DataLoader(
                train_ds,
                batch_size=args.batch_size,
                sampler=sampler,
                num_workers=2,
                pin_memory=use_amp,
                collate_fn=collate_tts_batch,
                drop_last=(len(train_ds) >= args.batch_size),
            )

            for batch in loader:
                if step >= args.max_steps:
                    break
                cur_lr = compute_lr_for_step(base_lr, step, decay_horizon, args.lr_decay)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr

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

                step += 1
                if step % 50 == 0:
                    print(
                        f"[шаг {step:06d}] loss={float(loss):.4f} | mel={float(out['mel_post']):.4f} "
                        f"| dur={float(out['dur']):.4f} | f0={float(out['f0']):.4f} | flow={float(out['flow']):.4f} | lr={cur_lr:.2e}"
                    )
                    if tb_writer is not None:
                        tb_writer.add_scalar("train/loss", float(loss), step)
                        tb_writer.add_scalar("train/mel_post", float(out["mel_post"]), step)
                        tb_writer.add_scalar("train/mel_coarse", float(out["mel_coarse"]), step)
                        tb_writer.add_scalar("train/prior", float(out["prior"]), step)
                        tb_writer.add_scalar("train/dur", float(out["dur"]), step)
                        tb_writer.add_scalar("train/f0", float(out["f0"]), step)
                        tb_writer.add_scalar("train/flow", float(out["flow"]), step)
                        tb_writer.add_scalar("train/lr", cur_lr, step)

                is_best = False
                if step % args.eval_every == 0 and len(val_ds) > 0:
                    model.eval()
                    val_losses, val_mels = [], []
                    val_limit = min(len(val_ds), 16)
                    with torch.no_grad():
                        for vi in range(0, val_limit, min(args.batch_size, 8)):
                            vb = collate_tts_batch([val_ds[j] for j in range(vi, min(val_limit, vi + min(args.batch_size, 8)))])
                            vb = {k: v.to(device) for k, v in vb.items()}
                            vo = model.forward_train(**vb, use_flow=(step >= args.flow_start_step))
                            val_losses.append(float(vo["loss"]))
                            val_mels.append(float(vo["mel_post"]))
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
                    is_best = mean_val_loss < best_val_loss
                    if is_best:
                        best_val_loss = mean_val_loss
                        print(f"[BEST VAL] Новый минимум val_loss={best_val_loss:.4f} на шаге {step} -> best_val.pt")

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
                        tb_writer.add_scalar("val/mel_post", float(np.mean(val_mels)), step)
                        try:
                            wav_preview = mel_to_wav_griffin_lim(pred_mel_np, cfg, n_iter=24)
                            tb_writer.add_audio("val/sample_audio", wav_preview[None, :], step, sample_rate=cfg.sample_rate)
                            tb_writer.add_image("val/attn", attn_np[None, :, :], step)
                        except Exception:
                            pass

                if step % args.save_every == 0 or is_best:
                    save_checkpoint_rotated(ckpt_dir, step, model, optimizer, scaler,
                                            is_best=is_best, best_val_loss=best_val_loss,
                                            model_name=args.model_name, active_speakers=active_speakers, speaker_f0_hz=speaker_f0_hz)
    except KeyboardInterrupt:
        print(f"\n[ПАУЗА] Остановка пользователем на шаге {step}. Сохраняем latest.pt перед выходом...")

    save_checkpoint_rotated(ckpt_dir, step, model, optimizer, scaler, best_val_loss=best_val_loss,
                            model_name=args.model_name, active_speakers=active_speakers, speaker_f0_hz=speaker_f0_hz)
    if tb_writer is not None:
        tb_writer.close()
    print(f"[ГОТОВО] Чекпоинт шага {step} сохранён в {ckpt_dir / 'latest.pt'}")


if __name__ == "__main__":
    main()
