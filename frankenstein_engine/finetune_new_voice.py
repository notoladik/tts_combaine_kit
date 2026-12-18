#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
finetune_new_voice.py — Автоматическое дообучение нового голоса (слоты 5..63+) поверх базового претрейна!

Поддерживает полный автомат (`auto` для всех полей):
- сам находит лучший базовый чекпоинт (`best_val.pt` / `frankenstein_finalized.pt` / `latest.pt`);
- сам берёт только свежезагруженный пользователем `.zip` (`latest_uploaded_manifest.jsonl`), не смешивая с базой;
- сам определяет пол/высоту нового голоса по медианному F0 (<165 Гц -> мужской донор 0, >=165 Гц -> женский донор 3);
- сам выбирает первый свободный слот (5, 6, 7...) или продолжает недоученный слот того же голоса при обрыве Colab;
- поддерживает подсчёт эпох (`--max-epochs`), умный `ReduceLROnPlateau` по `val/mel_l1`, раздельные `val/mel_l1` и `val/dur`,
  контроль разрыва и автоостановку (`--early-stop-patience`), опциональный EMA;
- сохраняет человеческое название модели (`finetune_<имя>_spk<N>.pt`) и регистрирует её в `last_active_run.json`.
"""

import argparse
import contextlib
import copy
import json
import os
import re
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import FrankensteinConfig
from .dataset import FrankensteinDataset, collate_tts_batch, precompute_features
from .model import FrankensteinTTS
from .vocoder_bridge import mel_to_wav_griffin_lim, resolve_remote_or_local_file
from museum_harness.model_registry import register_active_run, sanitize_model_name
from museum_harness.spec_plots import save_mel_attn_preview
from museum_harness.train_utils import (
    ModelEMA,
    OverfitGuard,
    SmartLRScheduler,
    compute_batches_per_epoch,
    format_step_epoch,
    resolve_auto_warmup_steps,
    resolve_max_steps,
    step_to_epoch,
)


def _is_auto(val: Optional[str]) -> bool:
    s = str(val or "").strip().lower()
    return (not s) or s.startswith("auto") or s == "-1"


def _resolve_base_ckpt(raw_base: str, ckpt_dir: Path, drive_dir: Path) -> Path:
    if not _is_auto(raw_base):
        cache_dir = Path("/content/model_cache") if Path("/content").exists() else ckpt_dir
        return resolve_remote_or_local_file(raw_base.strip(), cache_dir, "base_pretrained.pt", drive_dir=drive_dir)

    candidates = [
        ckpt_dir / "best_val.pt",
        drive_dir / "frankenstein_finalized.pt",
        ckpt_dir / "latest.pt",
    ]
    # Также проверим именованные базовые претрейны в подпапках checkpoints/<name>/best_val.pt
    if ckpt_dir.exists():
        sub_bests = sorted(ckpt_dir.glob("*/best_val.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
        sub_latests = sorted(ckpt_dir.glob("*/latest.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
        step_pts = sorted(ckpt_dir.glob("step_*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
        candidates.extend(sub_bests + sub_latests + step_pts)

    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(
        f"Не найден базовый претрейн в {ckpt_dir}! Сначала обучи базовую модель или укажи Drive ID/URL в BASE_PRETRAINED_CKPT."
    )


def _resolve_manifest_and_voice(raw_manifest: str, data_root: Path) -> Tuple[Path, str]:
    if not _is_auto(raw_manifest):
        mp = Path(raw_manifest.strip())
        if mp.is_file():
            rows = [json.loads(l) for l in mp.read_text(encoding="utf-8").splitlines() if l.strip()]
            vname = str(rows[0].get("speaker_name") or mp.stem) if rows else mp.stem
            return mp, sanitize_model_name(vname, default="custom_voice")

    latest_meta_p = data_root / "latest_uploaded_meta.json"
    latest_mf_p = data_root / "latest_uploaded_manifest.jsonl"
    if latest_mf_p.is_file():
        vname = "custom_voice"
        if latest_meta_p.is_file():
            try:
                vname = json.loads(latest_meta_p.read_text(encoding="utf-8")).get("speaker_name") or vname
            except Exception:
                pass
        return latest_mf_p, sanitize_model_name(vname, default="custom_voice")

    train_mf = data_root / "train_manifest.jsonl"
    if not train_mf.is_file():
        raise FileNotFoundError(f"Не найден манифест датасета в {data_root}! Сначала загрузи .zip с голосом на шаге 2.")

    rows = [json.loads(l) for l in train_mf.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        raise RuntimeError(f"Манифест {train_mf} пуст!")

    # Если в train_manifest лежат и базовые голоса (0..4), и новый голос (>=5), выделим только последний добавленный слот!
    spk_ids = sorted({int(r.get("speaker_id", 0)) for r in rows})
    custom_ids = [s for s in spk_ids if s >= 5]
    if custom_ids and len(spk_ids) > 1:
        top_sid = max(custom_ids)
        sub_rows = [r for r in rows if int(r.get("speaker_id", 0)) == top_sid]
        val_mf = data_root / "val_manifest.jsonl"
        if val_mf.is_file():
            v_rows = [json.loads(l) for l in val_mf.read_text(encoding="utf-8").splitlines() if l.strip()]
            sub_rows.extend([r for r in v_rows if int(r.get("speaker_id", 0)) == top_sid])
        auto_mf = data_root / f"auto_extracted_spk_{top_sid}.jsonl"
        auto_mf.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sub_rows) + "\n", encoding="utf-8")
        vname = str(sub_rows[0].get("speaker_name") or f"voice_{top_sid}")
        return auto_mf, sanitize_model_name(vname, default=f"voice_{top_sid}")

    vname = str(rows[0].get("speaker_name") or "custom_voice")
    return train_mf, sanitize_model_name(vname, default="custom_voice")


def _scan_existing_finetunes(ckpt_dir: Path) -> List[Tuple[Path, int, str, int]]:
    """Возвращает список (path, slot_id, voice_name, step) для всех finetune_*.pt в папке."""
    found: List[Tuple[Path, int, str, int]] = []
    if not ckpt_dir.exists():
        return found
    for pt in sorted(ckpt_dir.glob("finetune_*.pt"), key=lambda p: p.stat().st_mtime, reverse=True):
        if re.search(r"(_best_val|_step_\d+)$", pt.stem):
            continue
        slot_guess = None
        m = re.search(r"spk_?(\d+)", pt.stem)
        if m:
            slot_guess = int(m.group(1))
        try:
            ck = torch.load(str(pt), map_location="cpu", weights_only=False)
            sid = int(ck.get("finetune_speaker_id", slot_guess if slot_guess is not None else -1))
            vname = str(ck.get("model_name") or ck.get("finetune_voice_name") or "")
            st = int(ck.get("step", 0))
            if sid >= 0:
                found.append((pt, sid, vname, st))
        except Exception:
            if slot_guess is not None:
                found.append((pt, slot_guess, "", 0))
    return found


def _estimate_median_f0_hz(rows: list, data_root: Path, max_files: int = 40) -> float:
    voiced_vals = []
    for r in rows[:max_files]:
        wav_rel = Path(r["wav"])
        f0_p = data_root / wav_rel.with_suffix(".f0.npy")
        if f0_p.is_file():
            f0 = np.load(str(f0_p))
            v = f0[f0 > 55.0]
            if len(v) > 5:
                voiced_vals.append(float(np.median(v)))
    return float(np.median(voiced_vals)) if voiced_vals else 0.0


def main():
    ap = argparse.ArgumentParser(description="Автоматическое дообучение нового голоса поверх базового претрейна")
    ap.add_argument("--base-ckpt", default="auto", help="Путь, URL, Drive ID или 'auto'")
    ap.add_argument("--new-manifest", default="auto", help="Путь к manifest.jsonl или 'auto'")
    ap.add_argument("--out-ckpt", default="auto", help="Куда сохранить чекпоинт или 'auto'")
    ap.add_argument("--ckpt-dir", default="", help="Папка checkpoints на Google Drive")
    ap.add_argument("--data-root", default="", help="Папка распакованного датасета")
    ap.add_argument("--model-name", default="auto", help="Человеческое имя модели/голоса (или 'auto' из имени .zip)")
    ap.add_argument("--target-speaker-id", default="auto", help="Целевой слот (5..63) или 'auto'")
    ap.add_argument("--init-from", default="auto", help="Донор тембра (0..4) или 'auto' по высоте голоса")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--max-epochs", type=float, default=0.0, help="Целевое число эпох (>0 переопределяет --steps)")
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-scheduler", default="plateau", choices=["plateau", "cosine", "constant"])
    ap.add_argument("--lr-warmup-steps", type=int, default=-1, help="Разогрев LR в шагах (-1 = авто 5%%, 0 = выкл)")
    ap.add_argument("--lr-patience", type=int, default=2, help="Сколько валидаций ждать до сброса LR (plateau)")
    ap.add_argument("--lr-factor", type=float, default=0.5, help="Множитель снижения LR на плато")
    ap.add_argument("--min-lr", type=float, default=0.0, help="Нижний предел LR (0 = авто 5%% от стартового)")
    ap.add_argument("--early-stop-patience", type=int, default=5,
                    help="Автоостановка по val/mel_l1 после N проверок без рекорда (0 = выкл)")
    ap.add_argument("--overfit-gap-pct", type=float, default=15.0, help="Порог предупреждения о росте val от рекорда (%%)")
    ap.add_argument("--ema-decay", type=float, default=0.0, help="Опциональный EMA-сглаживатель весов (0 = выкл)")
    ap.add_argument("--start-from", default="latest", choices=["latest", "best_val", "fresh"])
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    # Определяем папки ckpt_dir, drive_dir и data_root
    if args.ckpt_dir:
        ckpt_dir = Path(args.ckpt_dir)
    elif not _is_auto(args.out_ckpt):
        ckpt_dir = Path(args.out_ckpt).parent
    else:
        ckpt_dir = Path("checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    drive_dir = ckpt_dir.parent

    if args.data_root:
        data_root = Path(args.data_root)
    elif not _is_auto(args.new_manifest):
        data_root = Path(args.new_manifest).parent
    else:
        data_root = Path("/content/local_data/dataset") if Path("/content/local_data/dataset").exists() else Path("local_data/dataset")

    manifest_p, detected_voice_name = _resolve_manifest_and_voice(args.new_manifest, data_root)
    model_name = sanitize_model_name(args.model_name, default=detected_voice_name)

    existing_ft = _scan_existing_finetunes(ckpt_dir)

    # 1. Проверяем, нет ли уже начатого файнтюна для этого же имени/слота (защита от обрыва Colab)
    resume_pt: Optional[Path] = None
    target_slot: Optional[int] = None

    if not _is_auto(args.target_speaker_id):
        target_slot = int(str(args.target_speaker_id).split()[0])

    if args.start_from != "fresh":
        if not _is_auto(args.out_ckpt) and Path(args.out_ckpt).is_file():
            resume_pt = Path(args.out_ckpt)
        elif target_slot is not None:
            for pt, sid, vname, st in existing_ft:
                if sid == target_slot and (not vname or vname == model_name) and (args.max_epochs > 0 or st < args.steps):
                    resume_pt = pt
                    break
        else:
            for pt, sid, vname, st in existing_ft:
                if vname == model_name and (args.max_epochs > 0 or st < args.steps):
                    resume_pt = pt
                    target_slot = sid
                    break

    if resume_pt is not None:
        best_resume_cand = resume_pt.with_name(f"{resume_pt.stem}_best_val.pt")
        if args.start_from == "best_val" and best_resume_cand.is_file():
            ckpt_path = best_resume_cand
        else:
            ckpt_path = resume_pt
        resuming = True
    else:
        ckpt_path = _resolve_base_ckpt(args.base_ckpt, ckpt_dir, drive_dir)
        resuming = False

    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    cfg = FrankensteinConfig(**ckpt.get("config", {}))
    base_active: Set[int] = set(ckpt.get("active_speakers") or [0, 1, 2, 3, 4])

    if target_slot is None:
        if resuming and "finetune_speaker_id" in ckpt:
            target_slot = int(ckpt["finetune_speaker_id"])
        else:
            occupied = set(base_active) | {sid for _, sid, _, _ in existing_ft}
            cand = max(5, (max(base_active) + 1) if base_active else 5)
            while cand in occupied:
                cand += 1
            target_slot = cand

    if _is_auto(args.out_ckpt):
        out_p = resume_pt if resume_pt is not None else (ckpt_dir / f"finetune_{model_name}_spk{target_slot}.pt")
    else:
        out_p = Path(args.out_ckpt)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    # Сначала посчитаем фичи (f0/mel/energy), чтобы автоподбор донора сразу увидел реальную высоту голоса!
    precompute_features(manifest_p.parent, cfg)
    ds = FrankensteinDataset(manifest_p, manifest_p.parent, cfg)
    median_f0 = _estimate_median_f0_hz(ds.rows, manifest_p.parent)

    if _is_auto(args.init_from):
        spk_f0_map = {int(k): float(v) for k, v in (ckpt.get("speaker_f0_hz") or {}).items() if int(k) in base_active and float(v) > 0}
        if median_f0 > 0 and spk_f0_map:
            # При близкой высоте слегка предпочитаем живые базовые слоты (0, 3), но работаем с любым набором спикеров
            donor_slot = min(
                spk_f0_map.keys(),
                key=lambda s: abs(spk_f0_map[s] - median_f0) - (8.0 if s in (0, 3) else 0.0),
            )
            gender_note = f"{median_f0:.1f} Гц -> ближайший по высоте базовый слот #{donor_slot} ({spk_f0_map[donor_slot]:.1f} Гц)"
        elif median_f0 >= 165.0 and (3 in base_active):
            donor_slot = 3
            gender_note = f"{median_f0:.1f} Гц -> базовый слот #3"
        else:
            donor_slot = min(base_active) if base_active else 0
            f0_txt = f"{median_f0:.1f} Гц" if median_f0 > 0 else "авто"
            gender_note = f"{f0_txt} -> базовый слот #{donor_slot}"
    else:
        donor_slot = int(str(args.init_from).split()[0])
        gender_note = f"задан вручную #{donor_slot}"

    print("=" * 76)
    print(f"[АВТОМАТИКА ФАЙНТЮНА] Имя модели: \"{model_name}\" | Фраз: {len(ds.rows)}")
    print(f"  • Базовый чекпоинт : {ckpt_path.name} ({'продолжение после паузы' if resuming else 'чистый старт'})")
    print(f"  • Манифест голоса  : {manifest_p.name}")
    print(f"  • Донор тембра     : {gender_note}")
    print(f"  • Целевой слот     : #{target_slot} -> {out_p.name}")
    print("=" * 76)

    model = FrankensteinTTS(cfg).to(device)
    model.load_state_dict(ckpt["model"], strict=True)

    if target_slot >= model.cfg.n_speakers:
        model.expand_speaker_slots(target_slot + 8)

    if not resuming:
        model.freeze_for_fast_voice_finetune(target_slot, init_from_speaker_id=donor_slot)
        step = 0
    else:
        for p in model.encoder.parameters():
            p.requires_grad = False
        for p in model.grl_head.parameters():
            p.requires_grad = False
        step = int(ckpt.get("step", 0))

    safe_prosody = target_slot if target_slot < cfg.n_prosodies else (donor_slot if donor_slot < cfg.n_prosodies else 0)
    for r in ds.rows:
        r["speaker_id"] = target_slot
        r["prosody_id"] = safe_prosody
        r["bw_id"] = 1

    # Детерминированное разбиение на train / val для честного отлова овертрена (*_best_val.pt)
    val_ds = None
    if len(ds.rows) >= 12:
        val_count = min(max(3, int(round(len(ds.rows) * 0.08))), 20)
        step_pick = max(2, len(ds.rows) // val_count)
        val_indices = set(range(step_pick - 1, len(ds.rows), step_pick)[:val_count])
        train_rows = [r for i, r in enumerate(ds.rows) if i not in val_indices]
        val_rows = [r for i, r in enumerate(ds.rows) if i in val_indices]
        if train_rows and val_rows:
            val_ds = copy.copy(ds)
            val_ds.rows = val_rows
            ds.rows = train_rows
            print(f"[VAL SPLIT] Для автоотлова перетрена отложено {len(val_rows)} фраз из {len(train_rows) + len(val_rows)}.")

    best_p = out_p.with_name(f"{out_p.stem}_best_val.pt")
    batches_per_epoch = compute_batches_per_epoch(len(ds), args.batch_size, drop_last=False)
    max_steps, target_epochs = resolve_max_steps(args.steps, args.max_epochs, batches_per_epoch, label="finetune")
    lr_warmup = resolve_auto_warmup_steps(args.lr_warmup_steps, max_steps, is_finetune=True)
    if lr_warmup >= max_steps:
        lr_warmup = max(0, max_steps // 4)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.8, 0.99), weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    if resuming and "optimizer" in ckpt:
        try:
            optimizer.load_state_dict(ckpt["optimizer"])
        except Exception:
            pass

    lr_sched = SmartLRScheduler(
        base_lr=args.lr,
        mode=args.lr_scheduler,
        max_steps=max_steps,
        batches_per_epoch=batches_per_epoch,
        warmup_steps=lr_warmup,
        min_lr=args.min_lr,
        patience=args.lr_patience,
        factor=args.lr_factor,
    )
    if resuming:
        lr_sched.load_state_dict(ckpt.get("lr_scheduler"))

    guard = OverfitGuard(
        metric_name="val/mel_l1",
        patience=args.early_stop_patience,
        gap_warn_pct=args.overfit_gap_pct,
    )
    if resuming:
        if ckpt.get("overfit_guard") is not None:
            guard.load_state_dict(ckpt.get("overfit_guard"))
        elif ckpt.get("best_val_metric") == "val/mel_l1" and "best_val_loss" in ckpt:
            guard.best_val = float(ckpt["best_val_loss"])

    ema: Optional[ModelEMA] = (
        ModelEMA(model, decay=args.ema_decay, trainable_only=True) if float(args.ema_decay) > 0.0 else None
    )
    if ema is not None and resuming and ckpt.get("ema") is not None:
        ema.load_state_dict(ckpt.get("ema"), model=model)

    print(
        f"[finetune CONFIG] train={len(ds)} ({batches_per_epoch} батч/эп, цель={max_steps} шаг / {target_epochs:.1f} эп) | "
        f"lr={args.lr:.2e} ({lr_sched.mode}, warmup={lr_warmup}) | "
        f"early_stop={guard.patience} | ema={args.ema_decay if ema else 0.0}"
    )

    tb = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        tb = SummaryWriter(log_dir=str(out_p.parent / "tb_logs" / f"finetune_{model_name}_spk{target_slot}"))
    except Exception:
        pass

    active_now = sorted(base_active | {target_slot})
    register_active_run(
        drive_dir=drive_dir,
        engine="frankenstein_finetune",
        model_name=model_name,
        run_dir=out_p.parent,
        primary_ckpt=out_p,
        speaker_id=target_slot,
        extra={"donor_speaker_id": donor_slot, "median_f0_hz": round(median_f0, 1)},
    )

    def _write_pt(dest_path: Path, include_optimizer: bool = True, is_ema_weights: bool = False):
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "step": step,
            "epoch": round(step_to_epoch(step, batches_per_epoch), 3),
            "engine": "frankenstein_finetune",
            "model_name": model_name,
            "finetune_voice_name": model_name,
            "finetune_speaker_id": target_slot,
            "donor_speaker_id": donor_slot,
            "active_speakers": active_now,
            "best_val_loss": guard.best_val,
            "best_val_metric": "val/mel_l1",
            "is_ema": bool(is_ema_weights),
            "config": asdict(model.cfg),
            "model": model.state_dict(),
        }
        if include_optimizer:
            payload["optimizer"] = optimizer.state_dict()
            payload["lr_scheduler"] = lr_sched.state_dict()
            payload["overfit_guard"] = guard.state_dict()
            if ema is not None:
                payload["ema"] = ema.state_dict()
        fd, local_tmp = tempfile.mkstemp(suffix=".pt.tmp")
        os.close(fd)
        try:
            torch.save(payload, local_tmp)
            shutil.copyfile(local_tmp, str(dest_path))
            with open(dest_path, "rb+") as fh:
                os.fsync(fh.fileno())
        finally:
            Path(local_tmp).unlink(missing_ok=True)

    def _save(save_step_copy: bool = True):
        _write_pt(out_p, include_optimizer=True, is_ema_weights=False)
        if save_step_copy and step > 0:
            step_p = out_p.with_name(f"{out_p.stem}_step_{step:06d}.pt")
            ema_ctx = ema.apply_to(model) if ema is not None else contextlib.nullcontext()
            with ema_ctx:
                _write_pt(step_p, include_optimizer=False, is_ema_weights=(ema is not None))
        primary_ref = best_p if best_p.is_file() else out_p
        register_active_run(
            drive_dir=drive_dir,
            engine="frankenstein_finetune",
            model_name=model_name,
            run_dir=out_p.parent,
            primary_ckpt=primary_ref,
            speaker_id=target_slot,
            extra={
                "step": step,
                "donor_speaker_id": donor_slot,
                "best_val_loss": None if guard.best_val == float("inf") else round(guard.best_val, 4),
            },
        )

    loader = DataLoader(ds, batch_size=min(args.batch_size, max(1, len(ds))), shuffle=True, collate_fn=collate_tts_batch)
    val_loader = (
        DataLoader(val_ds, batch_size=min(args.batch_size, max(1, len(val_ds))), shuffle=False, collate_fn=collate_tts_batch)
        if val_ds is not None
        else None
    )

    early_stopped = False
    try:
        while step < max_steps and not early_stopped:
            for batch in loader:
                if step >= max_steps or early_stopped:
                    break
                cur_lr = lr_sched.apply(optimizer, step)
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

                if ema is not None:
                    ema.update(model)

                mel_post_val = float(out["mel_post"])
                guard.record_train(mel_post_val)
                step += 1

                if step % 50 == 0 or step == 1 or step == max_steps:
                    ep_f = step_to_epoch(step, batches_per_epoch)
                    pos_s = format_step_epoch(step, max_steps, batches_per_epoch, args.max_epochs, width=5)
                    print(
                        f"[finetune \"{model_name}\" spk=#{target_slot} | {pos_s}] "
                        f"loss={float(loss):.4f} | mel={mel_post_val:.4f} | dur={float(out['dur']):.4f} | lr={cur_lr:.2e}"
                    )
                    if tb:
                        tb.add_scalar("finetune/loss", float(loss), step)
                        tb.add_scalar("finetune/mel_post", mel_post_val, step)
                        tb.add_scalar("finetune/dur", float(out["dur"]), step)
                        tb.add_scalar("finetune/lr", cur_lr, step)
                        tb.add_scalar("finetune/epoch", ep_f, step)
                        tb.add_scalar("train/lr", cur_lr, step)
                        tb.add_scalar("train/epoch", ep_f, step)

                if step % args.eval_every == 0 or step == max_steps:
                    pred_mel_np = out["pred_mel"][0].detach().float().cpu().numpy()
                    tgt_mel_np = batch["target_mel"][0].detach().float().cpu().numpy()
                    attn_np = out["attn"][0].detach().float().cpu().numpy()
                    save_mel_attn_preview(
                        out_p.parent / "previews" / f"finetune_{model_name}_spk{target_slot}_step_{step:06d}.png",
                        tgt_mel_np,
                        pred_mel_np,
                        attn_np,
                        model.retro_cutoff_bin,
                        step,
                        title_prefix=f"finetune {model_name} (#{target_slot})",
                        tb_writer=tb,
                        tb_tag="finetune/mel_and_attn",
                    )
                    if val_loader is not None:
                        ema_ctx = ema.apply_to(model) if ema is not None else contextlib.nullcontext()
                        with ema_ctx:
                            model.eval()
                            val_losses, val_mels, val_durs, val_f0s, val_flows = [], [], [], [], []
                            with torch.no_grad():
                                for vb in val_loader:
                                    vb = {k: v.to(device) for k, v in vb.items()}
                                    with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                                        v_out = model.forward_train(**vb, use_flow=True)
                                    val_losses.append(float(v_out["loss"]))
                                    val_mels.append(float(v_out["mel_post"]))
                                    val_durs.append(float(v_out["dur"]))
                                    val_f0s.append(float(v_out["f0"]))
                                    val_flows.append(float(v_out["flow"]))
                            model.train()
                            if val_mels:
                                cur_val_loss = float(np.mean(val_losses))
                                cur_val_mel = float(np.mean(val_mels))
                                cur_val_dur = float(np.mean(val_durs))
                                cur_val_f0 = float(np.mean(val_f0s))
                                cur_val_flow = float(np.mean(val_flows))

                                res = guard.check_eval(cur_val_mel, step=step, min_step=lr_warmup)
                                reduced, old_lr, new_lr = lr_sched.step_plateau(cur_val_mel, step=step, min_step=lr_warmup)
                                is_best = bool(res["is_best"])
                                if is_best:
                                    _write_pt(best_p, include_optimizer=False, is_ema_weights=(ema is not None))
                                    register_active_run(
                                        drive_dir=drive_dir,
                                        engine="frankenstein_finetune",
                                        model_name=model_name,
                                        run_dir=out_p.parent,
                                        primary_ckpt=best_p,
                                        speaker_id=target_slot,
                                        extra={"step": step, "donor_speaker_id": donor_slot, "best_val_loss": round(guard.best_val, 4)},
                                    )
                                pos_s = format_step_epoch(step, max_steps, batches_per_epoch, args.max_epochs, width=5)
                                mark = " [NEW BEST -> _best_val.pt]" if is_best else ""
                                print(
                                    f"[finetune VAL \"{model_name}\" spk=#{target_slot} | {pos_s}] "
                                    f"val_mel_l1={cur_val_mel:.4f} (best={guard.best_val:.4f}) | "
                                    f"val_dur={cur_val_dur:.4f} | val_loss={cur_val_loss:.4f} | "
                                    f"bad={res['bad_evals']}/{guard.patience or 'off'}{mark}"
                                )
                                if res["gap_warning"]:
                                    print(res["gap_warning"])
                                if reduced:
                                    print(
                                        f"[finetune LR PLATEAU] val/mel_l1 не улучшался -> снижаем lr: "
                                        f"{old_lr:.2e} -> {new_lr:.2e}"
                                    )
                                if tb:
                                    tb.add_scalar("finetune/val_loss", cur_val_loss, step)
                                    tb.add_scalar("val/loss", cur_val_loss, step)
                                    tb.add_scalar("val/mel_l1", cur_val_mel, step)
                                    tb.add_scalar("val/mel_post", cur_val_mel, step)
                                    tb.add_scalar("val/dur", cur_val_dur, step)
                                    tb.add_scalar("val/f0", cur_val_f0, step)
                                    tb.add_scalar("val/flow", cur_val_flow, step)
                                    tb.add_scalar("val/overfit_gap_pct", float(res["gap_pct"]), step)
                                if res["should_stop"]:
                                    print(res["stop_reason"])
                                    early_stopped = True
                    if tb:
                        try:
                            wav_p = mel_to_wav_griffin_lim(pred_mel_np, model.cfg, n_iter=24)
                            tb.add_audio("finetune/sample_audio", wav_p[None, :], step, sample_rate=model.cfg.sample_rate)
                        except Exception:
                            pass
                        tb.flush()
                if step % args.save_every == 0:
                    _save(save_step_copy=True)
    except KeyboardInterrupt:
        print(f"\n[finetune ПАУЗА] Остановка пользователем на шаге {step}. Сохраняем чекпоинт перед выходом...")

    _save(save_step_copy=False)
    if tb:
        tb.close()
    ep_final = step_to_epoch(step, batches_per_epoch)
    reason = " (early stopping)" if early_stopped else ""
    print(f"[ГОТОВО] Голос \"{model_name}\" записан в слот #{target_slot} на шаге {step} (эпоха {ep_final:.2f}){reason} -> {out_p}")


if __name__ == "__main__":
    main()
