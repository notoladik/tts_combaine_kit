#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
finetune_new_voice.py — Быстрое дообучение нового голоса (слоты 2..63+) поверх базового претрейна!

Как в Uberduck Tacotron 2 pipeline:
- Принимает локальный путь, Google Drive ID или URL базовой претренированной модели;
- Намертво замораживает `PhonemeEncoder` (чтобы сетка не забыла русскую дикцию даже на 15–30 мин аудио);
- Сохраняет чекпоинт каждые `--save-every` шагов (с автоподхватом при обрыве Colab) и пишет логи в TensorBoard.
"""

import argparse
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import FrankensteinConfig
from .dataset import FrankensteinDataset, collate_tts_batch, precompute_features
from .model import FrankensteinTTS
from .vocoder_bridge import mel_to_wav_griffin_lim, resolve_remote_or_local_file
from museum_harness.spec_plots import save_mel_attn_preview


def main():
    ap = argparse.ArgumentParser(description="Быстрое дообучение нового голоса поверх базового претрейна")
    ap.add_argument("--base-ckpt", required=True, help="Путь, URL или Google Drive ID базовой претренированной модели")
    ap.add_argument("--new-manifest", required=True, help="Путь к manifest.jsonl нового голоса")
    ap.add_argument("--out-ckpt", required=True, help="Куда сохранить дообученный чекпоинт")
    ap.add_argument("--target-speaker-id", type=int, default=2, help="В какой слот поселить голос (2..63 или выше)")
    ap.add_argument("--init-from", type=int, default=0, help="Чей тембр взять за основу: 0=живой человек, 1=ретро-TTS")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda")

    out_p = Path(args.out_ckpt)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    # Если out_ckpt уже есть, продолжаем прямо с него (защита от обрыва Colab!)
    if out_p.exists():
        ckpt_path = out_p
        resuming = True
        print(f"[АВТОПОДХВАТ] Продолжаем файнтюн из {out_p}")
    else:
        cache_dir = Path("/content/model_cache") if Path("/content").exists() else out_p.parent
        ckpt_path = resolve_remote_or_local_file(args.base_ckpt, cache_dir, "base_pretrained.pt")
        resuming = False
        print(f"[СТАРТ] Берём претрейн: {ckpt_path}")

    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    cfg = FrankensteinConfig(**ckpt.get("config", {}))
    model = FrankensteinTTS(cfg).to(device)
    model.load_state_dict(ckpt["model"], strict=True)

    if args.target_speaker_id >= model.cfg.n_speakers:
        model.expand_speaker_slots(args.target_speaker_id + 8)

    if not resuming:
        model.freeze_for_fast_voice_finetune(args.target_speaker_id, init_from_speaker_id=args.init_from)
        step = 0
    else:
        for p in model.encoder.parameters():
            p.requires_grad = False
        for p in model.grl_head.parameters():
            p.requires_grad = False
        step = int(ckpt.get("step", 0))

    manifest_p = Path(args.new_manifest)
    precompute_features(manifest_p.parent, model.cfg)
    ds = FrankensteinDataset(manifest_p, manifest_p.parent, model.cfg)
    for r in ds.rows:
        r["speaker_id"] = args.target_speaker_id
        r["prosody_id"] = args.target_speaker_id

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.8, 0.99), weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    if resuming and "optimizer" in ckpt:
        try:
            optimizer.load_state_dict(ckpt["optimizer"])
        except Exception:
            pass

    tb = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        tb = SummaryWriter(log_dir=str(out_p.parent / "tb_logs"))
    except Exception:
        pass

    def _save():
        import os, shutil, tempfile
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "step": step,
            "config": asdict(model.cfg),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        }
        fd, local_tmp = tempfile.mkstemp(suffix=".pt.tmp")
        os.close(fd)
        try:
            torch.save(payload, local_tmp)
            shutil.copyfile(local_tmp, str(out_p))
            with open(out_p, "rb+") as fh:
                os.fsync(fh.fileno())
        finally:
            Path(local_tmp).unlink(missing_ok=True)

    loader = DataLoader(ds, batch_size=min(args.batch_size, max(1, len(ds))), shuffle=True, collate_fn=collate_tts_batch)
    while step < args.steps:
        for batch in loader:
            if step >= args.steps:
                break
            model.train()
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = model.forward_train(**batch, use_flow=True)
                loss = out["loss"]
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 5.0)
            scaler.step(optimizer)
            scaler.update()
            step += 1

            if step % 50 == 0:
                print(f"[finetune spk={args.target_speaker_id} | шаг {step:05d}/{args.steps}] loss={float(loss):.4f}")
                if tb:
                    tb.add_scalar("finetune/loss", float(loss), step)
            if step % args.eval_every == 0:
                pred_mel_np = out["pred_mel"][0].detach().float().cpu().numpy()
                tgt_mel_np = batch["target_mel"][0].detach().float().cpu().numpy()
                attn_np = out["attn"][0].detach().float().cpu().numpy()
                save_mel_attn_preview(
                    out_p.parent / "previews" / f"finetune_spk{args.target_speaker_id}_step_{step:06d}.png",
                    tgt_mel_np,
                    pred_mel_np,
                    attn_np,
                    model.retro_cutoff_bin,
                    step,
                    title_prefix=f"finetune spk{args.target_speaker_id}",
                    tb_writer=tb,
                    tb_tag="finetune/mel_and_attn",
                )
                if tb:
                    try:
                        wav_p = mel_to_wav_griffin_lim(pred_mel_np, model.cfg, n_iter=24)
                        tb.add_audio("finetune/sample_audio", wav_p[None, :], step, sample_rate=model.cfg.sample_rate)
                    except Exception:
                        pass
            if step % args.save_every == 0:
                _save()

    _save()
    if tb:
        tb.close()
    print(f"[ГОТОВО] Новый голос записан в слот #{args.target_speaker_id} -> {out_p}")


if __name__ == "__main__":
    main()
