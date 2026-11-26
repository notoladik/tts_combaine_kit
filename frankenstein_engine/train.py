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

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import FrankensteinConfig
from .dataset import FrankensteinDataset, collate_tts_batch, build_balanced_sampler, precompute_features
from .model import FrankensteinTTS


def save_checkpoint_rotated(ckpt_dir: Path, step: int, model: FrankensteinTTS,
                            optimizer: torch.optim.Optimizer, scaler, keep_milestones: int = 3):
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": step,
        "config": asdict(model.cfg),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
    }
    tmp_latest = ckpt_dir / "latest.pt.tmp"
    latest = ckpt_dir / "latest.pt"
    torch.save(payload, str(tmp_latest))
    tmp_latest.replace(latest)

    if step % 5000 == 0:
        mile = ckpt_dir / f"step_{step:07d}.pt"
        torch.save(payload, str(mile))
        miles = sorted(ckpt_dir.glob("step_*.pt"))
        for old in miles[:-keep_milestones]:
            old.unlink(missing_ok=True)


def save_preview_plot(out_png: Path, target_mel: np.ndarray, pred_mel: np.ndarray,
                      attn: np.ndarray, retro_bin: int, step: int):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), dpi=110)
    axes[0].imshow(target_mel, origin="lower", aspect="auto", cmap="magma", vmin=-11.5, vmax=2.0)
    axes[0].axhline(retro_bin, color="#00ffcc", linestyle="--", linewidth=0.9)
    axes[0].set_title(f"Оригинал (шаг {step})")

    axes[1].imshow(pred_mel, origin="lower", aspect="auto", cmap="magma", vmin=-11.5, vmax=2.0)
    axes[1].axhline(retro_bin, color="#00ffcc", linestyle="--", linewidth=0.9)
    axes[1].set_title("Предсказанный мел (пунктир = 7.2 кГц)")

    axes[2].imshow(attn, origin="lower", aspect="auto", cmap="viridis")
    axes[2].set_title("Диагональ MAS (фонемы × кадры)")

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Обучение мультиспикерного Франкенштейна (Денис + Николай)")
    ap.add_argument("--data-root", required=True, help="Папка распакованного датасета на SSD (/content/local_data/dataset)")
    ap.add_argument("--ckpt-dir", required=True, help="Папка чекпоинтов на Google Drive")
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-steps", type=int, default=80000)
    ap.add_argument("--nikolai-warmup-steps", "--warmup-steps", dest="nikolai_warmup_steps", type=int, default=2000,
                    help="Первые N шагов греть внимание на одном ровном спикере (0 = сразу 50/50)")
    ap.add_argument("--warmup-speaker-id", type=int, default=1,
                    help="ID спикера для прогрева MAS (по умолчанию 1 = Николай, если есть в датасете)")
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

    model = FrankensteinTTS(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    tb_writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        tb_writer = SummaryWriter(log_dir=str(ckpt_dir / "tb_logs"))
    except Exception:
        pass

    step = 0
    latest_path = ckpt_dir / "latest.pt"
    if latest_path.exists():
        ckpt = torch.load(str(latest_path), map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        if ckpt.get("scaler") and use_amp:
            scaler.load_state_dict(ckpt["scaler"])
        step = int(ckpt["step"])
        print(f"[АВТОПОДХВАТ] Продолжаем с шага {step} из {latest_path}")

    has_warmup_spk = any(r["speaker_id"] == args.warmup_speaker_id for r in train_ds.rows)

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
                    f"| dur={float(out['dur']):.4f} | f0={float(out['f0']):.4f} | flow={float(out['flow']):.4f}"
                )
                if tb_writer is not None:
                    tb_writer.add_scalar("train/loss", float(loss), step)
                    tb_writer.add_scalar("train/mel_post", float(out["mel_post"]), step)
                    tb_writer.add_scalar("train/mel_coarse", float(out["mel_coarse"]), step)
                    tb_writer.add_scalar("train/prior", float(out["prior"]), step)
                    tb_writer.add_scalar("train/dur", float(out["dur"]), step)
                    tb_writer.add_scalar("train/f0", float(out["f0"]), step)
                    tb_writer.add_scalar("train/flow", float(out["flow"]), step)

            if step % args.eval_every == 0 and len(val_ds) > 0:
                model.eval()
                sample = collate_tts_batch([val_ds[0]])
                sample = {k: v.to(device) for k, v in sample.items()}
                with torch.no_grad():
                    v_out = model.forward_train(**sample, use_flow=(step >= args.flow_start_step))
                save_preview_plot(
                    ckpt_dir / "previews" / f"preview_step_{step:06d}.png",
                    sample["target_mel"][0].cpu().numpy(),
                    v_out["pred_mel"][0].cpu().numpy(),
                    v_out["attn"][0].cpu().numpy(),
                    model.retro_cutoff_bin,
                    step,
                )

            if step % args.save_every == 0:
                save_checkpoint_rotated(ckpt_dir, step, model, optimizer, scaler)

    save_checkpoint_rotated(ckpt_dir, step, model, optimizer, scaler)
    if tb_writer is not None:
        tb_writer.close()
    print(f"[ГОТОВО] Обучение завершено на шаге {step}. Чекпоинт в {ckpt_dir / 'latest.pt'}")


if __name__ == "__main__":
    main()
