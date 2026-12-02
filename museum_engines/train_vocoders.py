#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_vocoders.py — Единый тренер для своих PyTorch 2.x вокодеров
(`vocos`, `hifigan_v1`, `hifigan_v2`, `melgan`, `pwg`) на одном каноническом формате (22050 Гц, 80 мел)
с автоподхватом, сохранением `best_val.pt`, TensorBoard-аудио и автоэкспортом в `.onnx`!
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from frankenstein_engine.config import FrankensteinConfig
from frankenstein_engine.mel_and_mask import CanonicalMelExtractor
from museum_harness.spec_plots import save_vocoder_mel_preview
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
    ap.add_argument("--onnx-out", default="", help="Куда экспортировать итоговый .onnx (по умолчанию <out-dir>/<arch>.onnx)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--segment-frames", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-steps", type=int, default=50000)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--start-from", default="latest", choices=["latest", "best_val", "fresh"])
    ap.add_argument("--base-ckpt", default="", help="Локальный путь, имя, URL или Drive ID базового вокодера")
    ap.add_argument("--model-name", default="")
    ap.add_argument("--finetune", action="store_true")
    args = ap.parse_args()

    cfg = FrankensteinConfig()
    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m_name = args.model_name.strip() or out_dir.name
    onnx_out = Path(args.onnx_out) if args.onnx_out else (out_dir / f"{args.arch}_22k.onnx")
    drive_guess = out_dir.parents[1] if out_dir.parent.name == "museum_runs" else out_dir.parent

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = WavMelSegmentDataset(data_root / "train_manifest.jsonl", data_root, cfg, segment_frames=args.segment_frames, train=True)
    val_ds = WavMelSegmentDataset(data_root / "val_manifest.jsonl", data_root, cfg, segment_frames=args.segment_frames, train=False)

    eff_lr = min(args.lr, 1e-4) if args.finetune else args.lr
    gen = build_vocoder_generator(args.arch, cfg.n_mels).to(device)
    mpd = MultiPeriodDiscriminator().to(device)
    msd = MultiScaleDiscriminator().to(device)
    stft_loss_fn = MultiResolutionSTFTLoss().to(device)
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
    latest_p = out_dir / "latest.pt"
    resume_p = (out_dir / "best_val.pt") if args.start_from == "best_val" else latest_p
    if args.start_from != "fresh" and resume_p.exists():
        ck = torch.load(str(resume_p), map_location=device, weights_only=False)
        gen.load_state_dict(ck["gen"])
        mpd.load_state_dict(ck["mpd"])
        msd.load_state_dict(ck["msd"])
        opt_g.load_state_dict(ck["opt_g"])
        opt_d.load_state_dict(ck["opt_d"])
        step = int(ck.get("step", 0))
        best_val = float(ck.get("best_val", float("inf")))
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

    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, drop_last=len(train_ds) >= args.batch_size)

    while step < args.max_steps:
        for wav_real, mel_in in loader:
            if step >= args.max_steps:
                break
            wav_real = wav_real.to(device)
            mel_in = mel_in.to(device)

            # 1. Шаг дискриминаторов (после 1000 шагов прогрева или сразу для GAN)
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
            loss_mel = F.l1_loss(mel_ext(wav_f.squeeze(1)), mel_ext(wav_r.squeeze(1))) * 45.0
            loss_g = loss_adv + loss_fm + loss_stft * 5.0 + loss_mel
            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(gen.parameters(), 10.0)
            opt_g.step()

            step += 1
            if step % 50 == 0:
                print(f"[{args.arch} шаг {step:06d}] loss_g={float(loss_g):.3f} | mel={float(loss_mel):.3f} | stft={float(loss_stft):.3f} | loss_d={float(loss_d):.3f}")
                if tb:
                    tb.add_scalar("train/loss_g", float(loss_g), step)
                    tb.add_scalar("train/loss_mel", float(loss_mel), step)
                    tb.add_scalar("train/loss_stft", float(loss_stft), step)
                    tb.add_scalar("train/loss_d", float(loss_d), step)

            is_best = False
            if step % args.eval_every == 0 and len(val_ds) > 0:
                gen.eval()
                val_stft = []
                with torch.no_grad():
                    for vi in range(min(len(val_ds), 8)):
                        vw, vm = val_ds[vi]
                        vw = vw.unsqueeze(0).to(device)
                        vm = vm.unsqueeze(0).to(device)
                        vf = gen(vm)
                        ml = min(vw.size(-1), vf.size(-1))
                        val_stft.append(float(stft_loss_fn(vf[..., :ml], vw[..., :ml])))
                        if vi == 0:
                            fake_mel_np = mel_ext(vf[..., :ml].squeeze(1))[0].cpu().numpy()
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
                mean_v = float(np.mean(val_stft))
                is_best = mean_v < best_val
                if is_best:
                    best_val = mean_v
                    print(f"[{args.arch} BEST VAL] val_stft={best_val:.4f} -> best_val.pt")
                if tb:
                    tb.add_scalar("val/stft", mean_v, step)

            if step % args.save_every == 0 or is_best:
                state = {"step": step, "arch": args.arch, "engine": f"vocoder:{args.arch}",
                         "model_name": m_name, "best_val": best_val,
                         "gen": gen.state_dict(), "mpd": mpd.state_dict(), "msd": msd.state_dict(),
                         "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict()}
                tmp = out_dir / "latest.pt.tmp"
                torch.save(state, str(tmp))
                tmp.replace(latest_p)
                if is_best:
                    torch.save(state, str(out_dir / "best_val.pt"))

    export_vocoder_onnx(gen, onnx_out, cfg.n_mels)
    if tb:
        tb.close()
    print(f"[ГОТОВО] Вокодер {args.arch} обучен до шага {step}.")


if __name__ == "__main__":
    main()
