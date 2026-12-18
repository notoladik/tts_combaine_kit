#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_vocoders.py — Единый тренер для своих PyTorch 2.x вокодеров
(`vocos`, `hifigan_v1`, `hifigan_v2`, `nsf_hifigan`, `melgan`, `pwg`, `istftnet`, `waveglow`)
на одном каноническом формате (22050 Гц, 80 мел) с автоподхватом,
подсчётом эпох (`--max-epochs`), плавным `ExponentialLR` (`0.999` на эпоху),
EMA-весами генератора (`0.999`), валидацией по `val/mel_l1` + `val/stft` (БЕЗ early stopping по GAN-лоссу),
TensorBoard-аудио и автоэкспортом EMA-генератора в `.onnx`!
"""

import argparse
import contextlib
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from frankenstein_engine.config import AUDIO_PROFILES, FrankensteinConfig, infer_audio_profile
from frankenstein_engine.mel_and_mask import CanonicalMelExtractor
from museum_harness.spec_plots import save_vocoder_mel_preview
from museum_harness.train_utils import (
    ModelEMA,
    SmartLRScheduler,
    compute_batches_per_epoch,
    format_step_epoch,
    resolve_max_steps,
    step_to_epoch,
)
from museum_engines.common_vocoder_losses import (
    WavMelSegmentDataset,
    MultiResolutionSTFTLoss,
    MultiPeriodDiscriminator,
    MultiScaleDiscriminator,
    discriminator_loss,
    generator_loss,
    feature_matching_loss,
)
from museum_engines.gan_vocoders import build_vocoder_generator


def export_vocoder_onnx(gen: torch.nn.Module, onnx_out: Path, n_mels: int = 80):
    gen_cpu = gen.cpu().eval()
    dummy_mel = torch.randn(1, n_mels, 64)
    onnx_out.parent.mkdir(parents=True, exist_ok=True)
    export_kw = dict(
        opset_version=17,
        input_names=["log_mel"],
        output_names=["wav"],
        dynamic_axes={"log_mel": {2: "t_frames"}, "wav": {2: "t_samples"}},
    )
    try:
        torch.onnx.export(gen_cpu, dummy_mel, str(onnx_out), dynamo=False, **export_kw)
    except TypeError:
        torch.onnx.export(gen_cpu, dummy_mel, str(onnx_out), **export_kw)
    print(f"[ONNX Вокодер] Экспортирован в {onnx_out}")


def main():
    ap = argparse.ArgumentParser(description="Обучение вокодеров музея (Vocos / HiFi-GAN / MelGAN / PWG / iSTFTNet / WaveGlow)")
    ap.add_argument("--arch", default="vocos", choices=["vocos", "hifigan_v1", "hifigan_v2", "nsf_hifigan", "melgan", "pwg", "istftnet", "waveglow"])
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--audio-profile", default="22k_80mel", choices=list(AUDIO_PROFILES.keys()),
                    help="Аудио-профиль: 22k_80mel (стандарт), 24k_100mel (hop=256), 44k_128mel (hop=512)")
    ap.add_argument("--onnx-out", default="", help="Куда экспортировать итоговый .onnx (по умолчанию <out-dir>/<arch>.onnx)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--segment-frames", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lr-scheduler", default="exp", choices=["exp", "cosine", "constant"],
                    help="Планировщик LR для вокодеров (exp = плавный ExponentialLR 0.999 на эпоху)")
    ap.add_argument("--lr-gamma", type=float, default=0.999, help="Коэффициент ExponentialLR на эпоху (по умолчанию 0.999)")
    ap.add_argument("--min-lr", type=float, default=1e-5, help="Нижний предел LR для вокодера")
    ap.add_argument("--ema-decay", type=float, default=0.999, help="Коэффициент EMA для генератора (0 = выкл; 0.999 стандарт)")
    ap.add_argument("--max-steps", type=int, default=50000)
    ap.add_argument("--max-epochs", type=float, default=0.0, help="Целевое число эпох (>0 переопределяет --max-steps)")
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--start-from", default="latest", choices=["latest", "best_val", "fresh"])
    ap.add_argument("--base-ckpt", default="", help="Локальный путь, имя, URL или Drive ID базового вокодера")
    ap.add_argument("--model-name", default="")
    ap.add_argument("--finetune", action="store_true")
    args = ap.parse_args()

    cfg = FrankensteinConfig(audio_profile=args.audio_profile)
    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m_name = args.model_name.strip() or out_dir.name
    drive_guess = out_dir.parents[1] if out_dir.parent.name == "museum_runs" else out_dir.parent

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    latest_p = out_dir / "latest.pt"
    resume_p = (out_dir / "best_val.pt") if args.start_from == "best_val" else latest_p
    preloaded_resume_ck: Optional[Dict] = None
    if args.start_from != "fresh" and resume_p.exists():
        preloaded_resume_ck = torch.load(str(resume_p), map_location=device, weights_only=False)
        ck_prof = preloaded_resume_ck.get("audio_profile")
        if not ck_prof and ("sample_rate" in preloaded_resume_ck or "n_mels" in preloaded_resume_ck):
            ck_prof = infer_audio_profile(
                int(preloaded_resume_ck.get("sample_rate", 22050)),
                int(preloaded_resume_ck.get("n_mels", 80)),
            )
        if ck_prof in AUDIO_PROFILES and ck_prof != cfg.audio_profile:
            print(f"[Вокодер {args.arch}] Автовосстановлен профиль из чекпоинта: {ck_prof}")
            cfg = FrankensteinConfig(audio_profile=ck_prof)

    prof_suffix = "22k" if cfg.audio_profile == "22k_80mel" else cfg.audio_profile
    onnx_out = Path(args.onnx_out) if args.onnx_out else (out_dir / f"{args.arch}_{prof_suffix}.onnx")

    train_ds = WavMelSegmentDataset(data_root / "train_manifest.jsonl", data_root, cfg, segment_frames=args.segment_frames, train=True)
    val_ds = WavMelSegmentDataset(data_root / "val_manifest.jsonl", data_root, cfg, segment_frames=args.segment_frames, train=False)

    eff_lr = min(args.lr, 1e-4) if args.finetune else args.lr
    gen = build_vocoder_generator(
        args.arch,
        n_mels=cfg.n_mels,
        sr=cfg.sample_rate,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
    ).to(device)
    mpd = MultiPeriodDiscriminator().to(device)
    msd = MultiScaleDiscriminator().to(device)
    stft_loss_fn = MultiResolutionSTFTLoss(sample_rate=cfg.sample_rate).to(device)
    mel_ext = CanonicalMelExtractor(cfg).to(device)

    opt_g = torch.optim.AdamW(gen.parameters(), lr=eff_lr, betas=(0.8, 0.99))
    opt_d = torch.optim.AdamW(list(mpd.parameters()) + list(msd.parameters()), lr=eff_lr, betas=(0.8, 0.99))

    tb = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        tb = SummaryWriter(log_dir=str(out_dir / "tb_logs"))
    except Exception:
        pass

    step = 0
    best_val = float("inf")
    resume_ema_state: Optional[Dict] = None
    resume_sched_state: Optional[Dict] = None
    if preloaded_resume_ck is not None:
        ck = preloaded_resume_ck
        gen.load_state_dict(ck["gen"])
        if "mpd" in ck:
            mpd.load_state_dict(ck["mpd"])
        if "msd" in ck:
            msd.load_state_dict(ck["msd"])
        if "opt_g" in ck:
            opt_g.load_state_dict(ck["opt_g"])
        if "opt_d" in ck:
            opt_d.load_state_dict(ck["opt_d"])
        step = int(ck.get("step", 0))
        if ck.get("best_val_metric") == "val/mel_l1" and "best_val" in ck:
            best_val = float(ck["best_val"])
        resume_ema_state = ck.get("ema")
        resume_sched_state = ck.get("lr_scheduler")
        print(f"[Вокодер {args.arch}] Продолжаем с шага {step} из {resume_p}")
    elif args.base_ckpt.strip():
        from frankenstein_engine.vocoder_bridge import resolve_remote_or_local_file
        cache_dir = Path("/content/model_cache") if Path("/content").exists() else out_dir
        base_p = resolve_remote_or_local_file(args.base_ckpt.strip(), cache_dir, f"base_{args.arch}.pt", drive_dir=drive_guess)
        b_ck = torch.load(str(base_p), map_location=device, weights_only=False)
        g_state = b_ck.get("gen", b_ck.get("generator", b_ck))
        cur_g = gen.state_dict()
        loaded_g = 0
        for k, v in g_state.items():
            if k in cur_g and cur_g[k].shape == v.shape:
                cur_g[k] = v.to(device)
                loaded_g += 1
        gen.load_state_dict(cur_g)
        for disc_name, disc_mod in (("mpd", mpd), ("msd", msd)):
            if disc_name in b_ck:
                try:
                    disc_mod.load_state_dict(b_ck[disc_name])
                except Exception:
                    pass
        print(f"[Вокодер {args.arch} WARM-START] Загружено {loaded_g}/{len(cur_g)} слоёв из {base_p} (lr={eff_lr:.2e})")

    drop_last = len(train_ds) >= args.batch_size
    batches_per_epoch = compute_batches_per_epoch(len(train_ds), args.batch_size, drop_last=drop_last)
    max_steps, target_epochs = resolve_max_steps(args.max_steps, args.max_epochs, batches_per_epoch, label=f"vocoder:{args.arch}")

    lr_sched = SmartLRScheduler(
        base_lr=eff_lr,
        mode=args.lr_scheduler,
        max_steps=max_steps,
        batches_per_epoch=batches_per_epoch,
        warmup_steps=0,
        min_lr=args.min_lr,
        gamma=args.lr_gamma,
    )
    lr_sched.load_state_dict(resume_sched_state)

    ema: Optional[ModelEMA] = ModelEMA(gen, decay=args.ema_decay) if float(args.ema_decay) > 0.0 else None
    if ema is not None and resume_ema_state is not None:
        ema.load_state_dict(resume_ema_state, model=gen)

    print(
        f"[Вокодер {args.arch} START | {cfg.audio_profile} {cfg.sample_rate}Hz/{cfg.n_mels}mel/hop={cfg.hop_length}] "
        f"samples={len(train_ds)} ({batches_per_epoch} батч/эп, цель={max_steps} шаг / {target_epochs:.1f} эп) | "
        f"lr={eff_lr:.2e} ({lr_sched.mode}, gamma={args.lr_gamma}) | ema={args.ema_decay if ema else 0.0} | "
        f"val=mel_l1+stft (без GAN early stopping)"
    )

    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, drop_last=drop_last)

    def _save_vocoder(is_best_flag: bool = False) -> None:
        state = {
            "step": step,
            "epoch": round(step_to_epoch(step, batches_per_epoch), 3),
            "arch": args.arch,
            "engine": f"vocoder:{args.arch}",
            "model_name": m_name,
            "audio_profile": cfg.audio_profile,
            "sample_rate": cfg.sample_rate,
            "n_mels": cfg.n_mels,
            "n_fft": cfg.n_fft,
            "hop_length": cfg.hop_length,
            "best_val": best_val,
            "best_val_metric": "val/mel_l1",
            "gen": gen.state_dict(),
            "mpd": mpd.state_dict(),
            "msd": msd.state_dict(),
            "opt_g": opt_g.state_dict(),
            "opt_d": opt_d.state_dict(),
            "lr_scheduler": lr_sched.state_dict(),
        }
        if ema is not None:
            state["ema"] = ema.state_dict()
        tmp = out_dir / "latest.pt.tmp"
        torch.save(state, str(tmp))
        tmp.replace(latest_p)
        if is_best_flag:
            if ema is not None:
                with ema.apply_to(gen):
                    best_state = dict(state)
                    best_state["gen"] = gen.state_dict()
                    best_state["is_ema"] = True
                torch.save(best_state, str(out_dir / "best_val.pt"))
            else:
                torch.save(state, str(out_dir / "best_val.pt"))

    last_saved_step = step
    try:
        while step < max_steps:
            for wav_real, mel_in in loader:
                if step >= max_steps:
                    break
                cur_lr = lr_sched.apply([opt_g, opt_d], step)

                wav_real = wav_real.to(device)
                mel_in = mel_in.to(device)

                # 1. Шаг дискриминаторов
                gen.train(); mpd.train(); msd.train()
                wav_fake = gen(mel_in)
                min_len = min(wav_real.size(-1), wav_fake.size(-1))
                wav_r = wav_real[..., :min_len]
                wav_f = wav_fake[..., :min_len]

                opt_d.zero_grad(set_to_none=True)
                y_dr, y_df, _, _ = mpd(wav_r, wav_f.detach())
                y_sr, y_sf, _, _ = msd(wav_r, wav_f.detach())
                loss_d = discriminator_loss(y_dr, y_df) + discriminator_loss(y_sr, y_sf)
                loss_d.backward()
                opt_d.step()

                # 2. Шаг генератора
                opt_g.zero_grad(set_to_none=True)
                y_dr, y_df, fm_pr, fm_pf = mpd(wav_r, wav_f)
                y_sr, y_sf, fm_sr, fm_sf = msd(wav_r, wav_f)

                loss_adv = generator_loss(y_df) + generator_loss(y_sf)
                loss_fm = feature_matching_loss(fm_pr, fm_pf) + feature_matching_loss(fm_sr, fm_sf)
                loss_stft = stft_loss_fn(wav_f, wav_r)
                loss_mel_raw = F.l1_loss(mel_ext(wav_f.squeeze(1)), mel_ext(wav_r.squeeze(1)))
                loss_mel = loss_mel_raw * 45.0
                loss_g = loss_adv + loss_fm + loss_stft * 5.0 + loss_mel
                loss_g.backward()
                torch.nn.utils.clip_grad_norm_(gen.parameters(), 10.0)
                opt_g.step()

                if ema is not None:
                    ema.update(gen)

                step += 1
                if step % 50 == 0 or step == 1 or step == max_steps:
                    ep_f = step_to_epoch(step, batches_per_epoch)
                    pos_s = format_step_epoch(step, max_steps, batches_per_epoch, args.max_epochs)
                    lg_v = float(loss_g.detach().item())
                    lm_v = float(loss_mel.detach().item())
                    lmr_v = float(loss_mel_raw.detach().item())
                    ls_v = float(loss_stft.detach().item())
                    ld_v = float(loss_d.detach().item())
                    print(
                        f"[{args.arch} | {pos_s}] loss_g={lg_v:.3f} | mel={lm_v:.3f} "
                        f"| stft={ls_v:.3f} | loss_d={ld_v:.3f} | lr={cur_lr:.3e}"
                    )
                    if tb:
                        tb.add_scalar("train/loss_g", lg_v, step)
                        tb.add_scalar("train/loss_mel", lm_v, step)
                        tb.add_scalar("train/mel_l1", lmr_v, step)
                        tb.add_scalar("train/loss_stft", ls_v, step)
                        tb.add_scalar("train/loss_d", ld_v, step)
                        tb.add_scalar("train/lr", cur_lr, step)
                        tb.add_scalar("train/epoch", ep_f, step)

                is_best = False
                if (step % args.eval_every == 0 or step == max_steps) and len(val_ds) > 0:
                    ema_ctx = ema.apply_to(gen) if ema is not None else contextlib.nullcontext()
                    with ema_ctx:
                        gen.eval()
                        val_stft, val_mel_l1 = [], []
                        with torch.no_grad():
                            for vi in range(min(len(val_ds), 8)):
                                vw, vm = val_ds[vi]
                                vw = vw.unsqueeze(0).to(device)
                                vm = vm.unsqueeze(0).to(device)
                                vf = gen(vm)
                                ml = min(vw.size(-1), vf.size(-1))
                                vw_s = vw[..., :ml]
                                vf_s = vf[..., :ml]
                                val_stft.append(float(stft_loss_fn(vf_s, vw_s)))
                                mel_f = mel_ext(vf_s.squeeze(1))
                                mel_r = mel_ext(vw_s.squeeze(1))
                                tm = min(mel_f.size(-1), mel_r.size(-1))
                                val_mel_l1.append(float(F.l1_loss(mel_f[..., :tm], mel_r[..., :tm]).item()))
                                if vi == 0:
                                    fake_mel_np = mel_f[0].cpu().numpy()
                                    save_vocoder_mel_preview(
                                        out_dir / "previews" / f"preview_{step:06d}.png",
                                        vm[0].cpu().numpy(),
                                        fake_mel_np,
                                        mel_ext.retro_cutoff_bin,
                                        step,
                                        arch=args.arch,
                                        tb_writer=tb,
                                    )
                                    if tb:
                                        tb.add_audio("val/gen", vf[0].cpu(), step, sample_rate=cfg.sample_rate)
                                        tb.add_audio("val/real", vw[0].cpu(), step, sample_rate=cfg.sample_rate)
                        mean_mel = float(np.mean(val_mel_l1))
                        mean_stft = float(np.mean(val_stft))
                        is_best = mean_mel < best_val
                        if is_best:
                            best_val = mean_mel
                        pos_s = format_step_epoch(step, max_steps, batches_per_epoch, args.max_epochs)
                        tag = " [NEW BEST -> best_val.pt]" if is_best else ""
                        print(
                            f"[{args.arch} VAL | {pos_s}] val_mel_l1={mean_mel:.4f} (best={best_val:.4f}) "
                            f"| val_stft={mean_stft:.4f}{tag}"
                        )
                        if tb:
                            tb.add_scalar("val/mel_l1", mean_mel, step)
                            tb.add_scalar("val/stft", mean_stft, step)
                            tb.flush()

                if step % args.save_every == 0 or is_best or step == max_steps:
                    _save_vocoder(is_best_flag=is_best)
                    last_saved_step = step
    except KeyboardInterrupt:
        print(f"\n[Вокодер {args.arch} ПАУЗА] Остановка на шаге {step}. Сохраняем latest.pt...")

    if step != last_saved_step:
        _save_vocoder(is_best_flag=False)

    # Экспортируем в ONNX сглаженные EMA-веса генератора (если EMA включён и установлен пакет onnx)
    ema_ctx = ema.apply_to(gen) if ema is not None else contextlib.nullcontext()
    with ema_ctx:
        try:
            export_vocoder_onnx(gen, onnx_out, cfg.n_mels)
        except Exception as exc:
            print(f"[ONNX Вокодер] Экспорт пропущен ({exc}); .pt чекпоинты сохранены в {out_dir}")
    if tb:
        tb.close()
    ep_final = step_to_epoch(step, batches_per_epoch)
    print(f"[ГОТОВО] Вокодер {args.arch} обучен до шага {step} (эпоха {ep_final:.2f}).")


if __name__ == "__main__":
    main()
