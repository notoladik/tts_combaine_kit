#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_acoustic.py — Единый тренер для переписанных акустических моделей музея
(`dc_tts`, `tacotron2`, `forward_tacotron`) поверх канонического датасета и маски >7.6 кГц.
"""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from frankenstein_engine.config import FrankensteinConfig
from frankenstein_engine.dataset import FrankensteinDataset, collate_tts_batch, build_balanced_sampler
from frankenstein_engine.train import save_preview_plot, compute_lr_for_step
from frankenstein_engine.vocoder_bridge import mel_to_wav_griffin_lim
from museum_engines.dc_tts import DCTTS
from museum_engines.tacotron2 import Tacotron2
from museum_engines.mellotron import Mellotron
from museum_engines.forward_tacotron import ForwardTacotron
from museum_engines.glow_tts import MuseumGlowTTS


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
    ap.add_argument("--start-from", default="latest", choices=["latest", "best_val", "fresh"])
    ap.add_argument("--max-steps", type=int, default=50000)
    ap.add_argument("--warmup-steps", type=int, default=2000)
    ap.add_argument("--warmup-speaker-id", type=int, default=1)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--base-ckpt", default="", help="Локальный путь, имя, URL или Drive ID базовой модели")
    ap.add_argument("--finetune", action="store_true", help="Режим дообучения нового голоса поверх --base-ckpt")
    args = ap.parse_args()

    cfg = FrankensteinConfig()
    data_root = Path(args.data_root)
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda")

    train_ds = FrankensteinDataset(data_root / "train_manifest.jsonl", data_root, cfg)
    val_ds = FrankensteinDataset(data_root / "val_manifest.jsonl", data_root, cfg)
    active_speakers = sorted({int(r["speaker_id"]) for r in train_ds.rows})
    m_name = args.model_name.strip() or ckpt_dir.name
    drive_guess = ckpt_dir.parents[1] if ckpt_dir.parent.name == "museum_runs" else ckpt_dir.parent

    speaker_f0_hz: dict[int, float] = {}
    for sid in active_speakers:
        vals = []
        for r in [x for x in train_ds.rows if int(x["speaker_id"]) == sid][:40]:
            f0_p = data_root / Path(r["wav"]).with_suffix(".f0.npy")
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
    best_val = float("inf")
    b_spks_prev: set[int] = set()
    b_f0_prev: dict[int, float] = {}
    resume_p = (ckpt_dir / "best_val.pt") if args.start_from == "best_val" else (ckpt_dir / "latest.pt")
    if args.start_from != "fresh" and resume_p.exists():
        ck = torch.load(str(resume_p), map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        if "optimizer" in ck:
            optimizer.load_state_dict(ck["optimizer"])
        step = int(ck.get("step", 0))
        best_val = float(ck.get("best_val", float("inf")))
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

    while step < args.max_steps:
        in_warmup = has_warmup_spk and (step < args.warmup_steps)
        sampler = build_balanced_sampler(train_ds, only_speaker=args.warmup_speaker_id if in_warmup else None)
        loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler,
                            num_workers=2, pin_memory=use_amp, collate_fn=collate_tts_batch,
                            drop_last=(len(train_ds) >= args.batch_size))

        for batch in loader:
            if step >= args.max_steps:
                break
            cur_lr = compute_lr_for_step(base_lr, step, args.max_steps, args.lr_decay)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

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

            step += 1
            if step % 50 == 0:
                print(f"[{args.arch} шаг {step:06d}] loss={float(loss):.4f} | mel={float(out['mel_loss']):.4f} | lr={cur_lr:.2e}")
                if tb:
                    tb.add_scalar("train/loss", float(loss), step)
                    tb.add_scalar("train/mel_loss", float(out["mel_loss"]), step)

            is_best = False
            if step % args.eval_every == 0 and len(val_ds) > 0:
                model.eval()
                v_losses = []
                with torch.no_grad():
                    for vi in range(min(len(val_ds), 8)):
                        vb = collate_tts_batch([val_ds[vi]])
                        vb = {k: v.to(device) for k, v in vb.items()}
                        vo = model.forward_train(**vb)
                        v_losses.append(float(vo["loss"]))
                        if vi == 0:
                            sample_b, sample_out = vb, vo
                mean_v = float(np.mean(v_losses))
                is_best = mean_v < best_val
                if is_best:
                    best_val = mean_v
                    print(f"[{args.arch} BEST VAL] val_loss={best_val:.4f} -> best_val.pt")

                pred_np = sample_out["pred_mel"][0].cpu().numpy()
                attn_np = sample_out["attn"][0].cpu().numpy()
                save_preview_plot(
                    ckpt_dir / "previews" / f"preview_{step:06d}.png",
                    sample_b["target_mel"][0].cpu().numpy(),
                    pred_np, attn_np, model.retro_cutoff_bin, step,
                    title_prefix=args.arch, tb_writer=tb, tb_tag="val/mel_and_attn",
                )
                if tb:
                    tb.add_scalar("val/loss", mean_v, step)
                    try:
                        wav_p = mel_to_wav_griffin_lim(pred_np, cfg, n_iter=24)
                        tb.add_audio("val/sample_audio", wav_p[None, :], step, sample_rate=cfg.sample_rate)
                        tb.add_image("val/attn", attn_np[None, :, :], step)
                    except Exception:
                        pass

            if step % args.save_every == 0 or is_best:
                payload = {
                    "step": step, "arch": args.arch, "engine": f"museum:{args.arch}",
                    "model_name": m_name, "active_speakers": saved_speakers,
                    "speaker_f0_hz": saved_f0,
                    "finetune_speaker_id": active_speakers[0] if (args.finetune and active_speakers) else None,
                    "best_val": best_val, "config": asdict(cfg), "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                }
                tmp = ckpt_dir / "latest.pt.tmp"
                torch.save(payload, str(tmp))
                tmp.replace(ckpt_dir / "latest.pt")
                if is_best:
                    torch.save(payload, str(ckpt_dir / "best_val.pt"))
                if step % (args.save_every * 5) == 0:
                    torch.save(payload, str(ckpt_dir / f"step_{step:07d}.pt"))
                try:
                    from museum_harness.model_registry import register_active_run
                    drive_guess = ckpt_dir.parents[1] if ckpt_dir.parent.name == "museum_runs" else ckpt_dir.parent
                    p_best = (ckpt_dir / "best_val.pt") if (ckpt_dir / "best_val.pt").exists() else (ckpt_dir / "latest.pt")
                    register_active_run(
                        drive_guess, f"museum:{args.arch}", m_name, ckpt_dir, p_best,
                        speaker_id=active_speakers[0] if active_speakers else 0,
                        extra={"step": step, "active_speakers": active_speakers},
                    )
                except Exception:
                    pass

    if tb:
        tb.close()
    print(f"[ГОТОВО] {args.arch} обучен до шага {step}.")


if __name__ == "__main__":
    main()
