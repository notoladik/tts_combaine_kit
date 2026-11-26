#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
finetune_new_voice.py — Быстрый файнтюн нового голоса (слоты 2..63+) за 15–30 минут в Colab!

Намертво замораживает `PhonemeEncoder` (чтобы сетка не разучилась читать по-русски даже на
крошечном 10-минутном датасете) и дообучает новый слот тембра + FiLM + декодер.
"""

import argparse
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import FrankensteinConfig
from .dataset import FrankensteinDataset, collate_tts_batch, precompute_features
from .model import FrankensteinTTS


def main():
    ap = argparse.ArgumentParser(description="Быстрое дообучение нового голоса поверх базы Денис+Николай")
    ap.add_argument("--base-ckpt", required=True, help="Путь к базовому latest.pt")
    ap.add_argument("--new-manifest", required=True, help="Путь к manifest.jsonl нового голоса")
    ap.add_argument("--out-ckpt", required=True, help="Куда сохранить обновлённый чекпоинт")
    ap.add_argument("--target-speaker-id", type=int, default=2, help="В какой слот поселить голос (2..63 или выше)")
    ap.add_argument("--init-from", type=int, default=0, help="Чей тембр взять за основу: 0=человек, 1=ретро-TTS")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda")

    ckpt = torch.load(args.base_ckpt, map_location=device, weights_only=False)
    cfg = FrankensteinConfig(**ckpt.get("config", {}))
    model = FrankensteinTTS(cfg).to(device)
    model.load_state_dict(ckpt["model"], strict=True)

    if args.target_speaker_id >= model.cfg.n_speakers:
        model.expand_speaker_slots(args.target_speaker_id + 8)

    model.freeze_for_fast_voice_finetune(args.target_speaker_id, init_from_speaker_id=args.init_from)

    manifest_p = Path(args.new_manifest)
    precompute_features(manifest_p.parent, model.cfg)
    ds = FrankensteinDataset(manifest_p, manifest_p.parent, model.cfg)
    for r in ds.rows:
        r["speaker_id"] = args.target_speaker_id

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.8, 0.99), weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_tts_batch)
    step = 0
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
            if step % 100 == 0:
                print(f"[finetune spk={args.target_speaker_id} | шаг {step:05d}] loss={float(loss):.4f}")

    out_p = Path(args.out_ckpt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"step": step, "config": asdict(model.cfg), "model": model.state_dict()}, str(out_p))
    print(f"[ГОТОВО] Новый голос записан в слот #{args.target_speaker_id} -> {out_p}")


if __name__ == "__main__":
    main()
