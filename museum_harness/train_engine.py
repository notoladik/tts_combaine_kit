#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_engine.py — Единый диспетчер обучения для Colab и CLI.

Позволяет выбрать ЛЮБОЙ движок из списка:
  - frankenstein             (основная мультиспикерная модель в PyTorch 2.x)
  - frankenstein_finetune    (быстрый авто-файнтюн нового голоса в слот 5..63+)
  - coqui:<arch>             (tacotron2_ddc, glow_tts, fast_pitch, overflow, speedy_speech, vits)
  - legacy:<repo>            (glow_tts, vits_orig, tacotron2_nvidia, forward_tacotron, hifi_gan)
  - piper / matcha_tts       (отдельные современные легковесные пайплайны)

Каждый движок обучает СОБСТВЕННУЮ модель в своей папке на Google Drive (`museum_runs/<engine>`
или `checkpoints/` для Франкенштейна), но на одном и том же каноническом датасете!
"""

import os
import sys
import json
import subprocess
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from museum_harness.coqui_museum_runner import (
    MUSEUM_MODELS,
    MUSEUM_VOCODERS,
    build_coqui_config,
    build_coqui_vocoder_config,
)
from frankenstein_engine.config import AUDIO_PROFILES, VOCAB_SYMBOLS
from museum_harness.standalone_runners import (
    export_classic_filelists,
    export_piper_metadata,
    export_pwg_vocoder_config,
)
from museum_harness.autopatch_legacy_repos import LEGACY_REPOS, FORK_REPO_NAMES, patch_repo_dir


AVAILABLE_ENGINES = [
    "frankenstein",
    "frankenstein_finetune",
    "frankenstein_v2",
    "frankenstein_v2_finetune",
    "museum:dc_tts",
    "museum:tacotron2",
    "museum:mellotron",
    "museum:forward_tacotron",
    "museum:glow_tts",
    "museum:vits",
    "vocoder:vocos",
    "vocoder:istftnet",
    "vocoder:waveglow",
    "vocoder:hifigan_v1",
    "vocoder:hifigan_v2",
    "vocoder:nsf_hifigan",
    "vocoder:melgan",
    "vocoder:pwg",
    *[f"coqui:{k}" for k in MUSEUM_MODELS.keys()],
    *[f"coqui_vocoder:{k}" for k in MUSEUM_VOCODERS.keys()],
    "legacy:glow_tts",
    "legacy:vits_orig",
    "legacy:vits2",
    "legacy:tacotron1_keithito",
    "legacy:tacotron2_nvidia",
    "legacy:forward_tacotron",
    "legacy:fastspeech2_ming",
    "legacy:grad_tts",
    "legacy:styletts2",
    "legacy:dc_tts",
    "legacy:hifi_gan",
    "legacy:parallel_wavegan",
    "legacy:waveglow",
    "legacy:istftnet",
    "legacy:lpcnet",
    "piper",
    "matcha_tts",
]


def _run(cmd, cwd=None, env=None):
    print(f"[CMD] {' '.join(str(x) for x in cmd)}")
    subprocess.run([str(x) for x in cmd], cwd=str(cwd) if cwd else None, env=env, check=True)


def _pick_free_port() -> int:
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _dist_env() -> dict:
    env = dict(os.environ)
    env["MASTER_ADDR"] = "127.0.0.1"
    env["MASTER_PORT"] = str(_pick_free_port())
    return env


def _patch_repo_symbols(sym_file: Path, filelists: list[Path] | None = None) -> int:
    """Обновляет `symbols.py` внешнего репо под наш IPA/русский алфавит + все символы из filelists."""
    ordered: list[str] = ["_"]
    seen: set[str] = {"_"}

    def _add(ch: str):
        if len(ch) == 1 and ch not in seen and ch not in ("\r", "\n"):
            seen.add(ch)
            ordered.append(ch)

    for s in VOCAB_SYMBOLS:
        _add(s)
    _add(" ")
    for fl in (filelists or []):
        if fl and fl.is_file():
            for line in fl.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line.strip():
                    continue
                parts = line.split("|")
                txt = parts[-1] if len(parts) >= 2 else line
                for ch in txt:
                    _add(ch)

    space_idx = ordered.index(" ") if " " in ordered else 0
    if sym_file.parent.exists():
        sym_file.write_text(
            f"_pad = '_'\n"
            f"symbols = {ordered!r}\n"
            f"SPACE_ID = {space_idx}\n",
            encoding="utf-8",
        )
    return len(ordered)


def _sanitize_name(raw: str, default: str = "") -> str:
    import re as _re
    v = (raw or "").strip()
    if not v or v.lower().startswith("auto"):
        return default
    return _re.sub(r"[^\w\-]+", "_", v, flags=_re.UNICODE).strip("_") or default


def _guess_voice_name(ds_root: Path) -> str:
    meta_p = ds_root / "latest_uploaded_meta.json"
    if meta_p.is_file():
        try:
            vn = json.loads(meta_p.read_text(encoding="utf-8")).get("speaker_name") or ""
            if vn:
                return _sanitize_name(vn, "voice")
        except Exception:
            pass
    mf = ds_root / "train_manifest.jsonl"
    if mf.is_file():
        for line in mf.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    vn = json.loads(line).get("speaker_name") or ""
                    if vn:
                        return _sanitize_name(vn, "voice")
                except Exception:
                    pass
    return "finetune"


def _prepare_finetune_data_root(ds_root: Path, tag: str) -> Path:
    latest_mf = ds_root / "latest_uploaded_manifest.jsonl"
    train_mf = ds_root / "train_manifest.jsonl"
    if not latest_mf.is_file() or not train_mf.is_file():
        return ds_root
    up_rows = [json.loads(l) for l in latest_mf.read_text(encoding="utf-8").splitlines() if l.strip()]
    tr_rows = [json.loads(l) for l in train_mf.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not up_rows:
        return ds_root
    up_spks = {int(r.get("speaker_id", 0)) for r in up_rows}
    tr_spks = {int(r.get("speaker_id", 0)) for r in tr_rows}
    if tr_spks <= up_spks and len(tr_rows) <= len(up_rows) + 5:
        return ds_root

    ft_dir = ds_root.parent / f"ft_data_{_sanitize_name(tag, 'voice')}"
    ft_dir.mkdir(parents=True, exist_ok=True)
    wavs_link = ft_dir / "wavs"
    if not wavs_link.exists():
        try:
            os.symlink(str(ds_root / "wavs"), str(wavs_link))
        except Exception:
            import shutil
            shutil.copytree(str(ds_root / "wavs"), str(wavs_link), dirs_exist_ok=True)

    val_n = max(1, min(len(up_rows) // 10, 20)) if len(up_rows) > 4 else 1
    ft_val = up_rows[:val_n]
    ft_train = up_rows[val_n:] if len(up_rows) > val_n else up_rows
    (ft_dir / "train_manifest.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ft_train) + "\n", encoding="utf-8")
    (ft_dir / "val_manifest.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ft_val) + "\n", encoding="utf-8")
    coqui_lines = ["audio_file|text|speaker_name"]
    for r in ft_train + ft_val:
        txt_c = str(r.get("text", "")).replace("+", "").replace("|", " ").strip()
        spk_n = str(r.get("speaker_name", f"spk{r.get('speaker_id', 0)}")).replace("|", "_").strip()
        coqui_lines.append(f"{r['wav']}|{txt_c}|{spk_n}")
    (ft_dir / "metadata_coqui.csv").write_text("\n".join(coqui_lines) + "\n", encoding="utf-8")
    print(f"[FINETUNE DATA] Выделен только новый голос ({len(ft_train)} train / {len(ft_val)} val) -> {ft_dir}")
    return ft_dir


def _profiled_folder(base_folder: str, args) -> str:
    prof = str(getattr(args, "audio_profile", "22k_80mel") or "22k_80mel").strip()
    if prof and prof != "22k_80mel":
        return f"{base_folder}_{prof}"
    return base_folder


def _resolve_engine_run_dir(drive_dir: Path, base_folder: str, args) -> tuple[Path, str]:
    custom_m = _sanitize_name(getattr(args, "model_name", ""), "")
    is_ft = bool(getattr(args, "finetune", False))
    if custom_m:
        return drive_dir / "museum_runs" / f"{base_folder}__{custom_m}", custom_m
    if is_ft:
        vname = _guess_voice_name(Path(args.data_root))
        return drive_dir / "museum_runs" / f"{base_folder}__ft_{vname}", f"{base_folder}_ft_{vname}"
    return drive_dir / "museum_runs" / base_folder, base_folder


def _resolve_base_for_engine(drive_dir: Path, base_folder: str, args, exts: tuple[str, ...] = (".pt", ".pth", ".ckpt")) -> str:
    raw = str(getattr(args, "base_ckpt", "") or "").strip()
    if raw and not raw.lower().startswith("auto"):
        return raw
    if not getattr(args, "finetune", False):
        return ""
    base_dir = drive_dir / "museum_runs" / base_folder
    if base_dir.is_dir():
        for name in ("best_val.pt", "latest.pt", "best_model.pth"):
            if (base_dir / name).is_file():
                return str(base_dir / name)
        cands = sorted(
            [p for p in base_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts and not p.name.startswith("D_")],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if cands:
            return str(cands[0])
    raise FileNotFoundError(
        f"Для файнтюна '{base_folder}' не найдена базовая модель в {base_dir}! "
        f"Сначала обучи базовый претрейн или укажи путь / ссылку Google Drive / URL в BASE_MODEL_OR_URL."
    )


def _download_if_needed(src: str, drive_dir: Path, default_name: str) -> str:
    if not src or src.lower().startswith("auto"):
        return ""
    from frankenstein_engine.vocoder_bridge import resolve_remote_or_local_file
    cache_dir = Path("/content/model_cache") if Path("/content").exists() else (drive_dir / "_cache")
    return str(resolve_remote_or_local_file(src, cache_dir, default_name, drive_dir=drive_dir))


def _resolve_ema_decay(args, default_val: float) -> float:
    val = float(getattr(args, "ema_decay", -1.0))
    return val if val >= 0.0 else float(default_val)


def _resolve_acoustic_sched(args, default_val: str = "plateau") -> str:
    raw = str(getattr(args, "lr_scheduler", "auto") or "auto").strip().lower()
    if raw == "auto":
        return default_val
    if raw == "exp":
        return "plateau"
    return raw


def run_frankenstein(args):
    audio_prof = str(getattr(args, "audio_profile", "22k_80mel") or "22k_80mel").strip()
    custom_m = _sanitize_name(args.model_name, "")
    sub_dir = custom_m or (audio_prof if audio_prof != "22k_80mel" else "")
    m_name = custom_m or (f"frankenstein_{audio_prof}" if audio_prof != "22k_80mel" else "frankenstein_base")
    ckpt_dir = (Path(args.drive_dir) / "checkpoints" / sub_dir) if sub_dir else (Path(args.drive_dir) / "checkpoints")
    sched_arg = _resolve_acoustic_sched(args, "auto")
    cmd = [
        sys.executable, "-m", "frankenstein_engine.train",
        "--data-root", args.data_root,
        "--ckpt-dir", str(ckpt_dir),
        "--audio-profile", audio_prof,
        "--model-name", m_name,
        "--batch-size", str(args.batch_size),
        "--lr", str(args.lr),
        "--lr-scheduler", sched_arg,
        "--lr-warmup-steps", str(args.lr_warmup_steps),
        "--lr-patience", str(args.lr_patience),
        "--lr-factor", str(args.lr_factor),
        "--min-lr", str(args.min_lr),
        "--early-stop-patience", str(args.early_stop_patience),
        "--overfit-gap-pct", str(args.overfit_gap_pct),
        "--ema-decay", str(_resolve_ema_decay(args, 0.0)),
        "--start-from", args.start_from,
        "--max-steps", str(args.max_steps),
        "--max-epochs", str(args.max_epochs),
        "--nikolai-warmup-steps", str(args.warmup_steps),
        "--warmup-speaker-id", str(args.warmup_speaker_id),
        "--flow-start-step", str(args.flow_start_step),
        "--save-every", str(args.save_every),
        "--eval-every", str(args.eval_every),
    ]
    if args.base_ckpt.strip() and not args.base_ckpt.strip().lower().startswith("auto"):
        cmd.extend(["--warm-start-ckpt", args.base_ckpt.strip()])
    if args.scale_lr_by_batch:
        cmd.append("--scale-lr-by-batch")
    if args.lr_decay:
        cmd.extend(["--lr-decay", "--lr-decay-horizon", str(args.lr_decay_horizon)])
    _run(cmd)


def run_frankenstein_finetune(args):
    ckpt_dir = Path(args.drive_dir) / "checkpoints"
    base_ckpt = args.base_ckpt.strip() or "auto"
    new_manifest = args.new_manifest.strip() or "auto"
    target_sid = str(args.target_speaker_id).strip() or "auto"
    init_from = str(args.init_from).strip() or "auto"
    m_name = args.model_name.strip() or "auto"
    sched_arg = _resolve_acoustic_sched(args, "plateau")
    cmd = [
        sys.executable, "-m", "frankenstein_engine.finetune_new_voice",
        "--base-ckpt", base_ckpt,
        "--new-manifest", new_manifest,
        "--out-ckpt", "auto",
        "--ckpt-dir", str(ckpt_dir),
        "--data-root", str(args.data_root),
        "--model-name", m_name,
        "--target-speaker-id", target_sid,
        "--init-from", init_from,
        "--steps", str(args.max_steps),
        "--max-epochs", str(args.max_epochs),
        "--save-every", str(min(args.save_every, 500)),
        "--eval-every", str(min(args.eval_every, 500)),
        "--batch-size", str(min(args.batch_size, 16)),
        "--lr", str(min(args.lr, 1e-4)),
        "--lr-scheduler", sched_arg,
        "--lr-warmup-steps", str(args.lr_warmup_steps),
        "--lr-patience", str(args.lr_patience),
        "--lr-factor", str(args.lr_factor),
        "--min-lr", str(args.min_lr),
        "--early-stop-patience", str(args.early_stop_patience),
        "--overfit-gap-pct", str(args.overfit_gap_pct),
        "--ema-decay", str(_resolve_ema_decay(args, 0.0)),
        "--start-from", args.start_from,
    ]
    _run(cmd)


def run_frankenstein_v2(args, finetune: bool = False):
    drive_dir = Path(args.drive_dir)
    is_ft = bool(finetune or getattr(args, "finetune", False))
    ds_root = _prepare_finetune_data_root(Path(args.data_root), "frankenstein_v2") if is_ft else Path(args.data_root)
    args_for_dir = argparse.Namespace(**vars(args))
    args_for_dir.finetune = is_ft
    v2_folder = _profiled_folder("frankenstein_v2", args)
    run_out, m_name = _resolve_engine_run_dir(drive_dir, v2_folder, args_for_dir)
    base_src = ""
    target_sid = 5
    if is_ft:
        raw_base = _resolve_base_for_engine(drive_dir, v2_folder, args_for_dir, (".pt",))
        base_src = _download_if_needed(raw_base, drive_dir, "base_frankenstein_v2.pt")
        raw_tsid = str(getattr(args, "target_speaker_id", "auto") or "auto").strip()
        if raw_tsid.isdigit():
            target_sid = int(raw_tsid)
        elif base_src and Path(base_src).is_file():
            try:
                import torch
                ck = torch.load(base_src, map_location="cpu", weights_only=False)
                used = set(int(x) for x in (ck.get("active_speakers") or []))
                for cand in range(5, 128):
                    if cand not in used:
                        target_sid = cand
                        break
            except Exception:
                target_sid = 5

    sched_arg = _resolve_acoustic_sched(args, "plateau")
    v2_warmup = (
        int(args.lr_warmup_steps)
        if int(getattr(args, "lr_warmup_steps", -1)) >= 0
        else (min(args.warmup_steps, 500) if is_ft else min(args.warmup_steps, 1000))
    )
    cmd = [
        sys.executable, "-m", "frankenstein_v2.train_v2",
        "--data-root", str(ds_root),
        "--ckpt-dir", str(run_out),
        "--audio-profile", str(getattr(args, "audio_profile", "22k_80mel") or "22k_80mel"),
        "--model-name", m_name,
        "--batch-size", str(min(args.batch_size, 16)),
        "--lr", str(min(args.lr, 2e-4) if is_ft else args.lr),
        "--lr-scheduler", sched_arg,
        "--lr-patience", str(args.lr_patience),
        "--lr-factor", str(args.lr_factor),
        "--min-lr", str(args.min_lr),
        "--early-stop-patience", str(args.early_stop_patience),
        "--overfit-gap-pct", str(args.overfit_gap_pct),
        "--ema-decay", str(_resolve_ema_decay(args, 0.999)),
        "--start-from", args.start_from,
        "--max-steps", str(args.max_steps),
        "--max-epochs", str(args.max_epochs),
        "--warmup-steps", str(v2_warmup),
        "--save-every", str(min(args.save_every, 500) if is_ft else args.save_every),
        "--eval-every", str(min(args.eval_every, 500) if is_ft else args.eval_every),
    ]
    if getattr(args, "use_en_arpabet", False):
        cmd.append("--use-en-arpabet")
    if is_ft:
        cmd.extend([
            "--finetune-lora",
            "--lora-r", str(getattr(args, "lora_r", 8)),
            "--target-speaker-id", str(target_sid),
        ])
        raw_donor = str(getattr(args, "init_from", "auto") or "auto").strip()
        if raw_donor.isdigit():
            cmd.extend(["--donor-speaker-id", raw_donor])
        if base_src:
            cmd.extend(["--base-ckpt", base_src])
    _run(cmd)


def run_coqui(arch: str, args):
    if arch not in MUSEUM_MODELS:
        raise ValueError(f"Неизвестная архитектура Coqui: {arch}. Доступно: {list(MUSEUM_MODELS)}")
    try:
        import TTS  # noqa: F401
    except ImportError:
        print("[Coqui] Устанавливаем coqui-tts...")
        _run([sys.executable, "-m", "pip", "install", "-q", "coqui-tts"])

    drive_dir = Path(args.drive_dir)
    audio_prof = str(getattr(args, "audio_profile", "22k_80mel") or "22k_80mel").strip()
    ds_root = _prepare_finetune_data_root(Path(args.data_root), f"coqui_{arch}") if args.finetune else Path(args.data_root)
    base_folder = _profiled_folder(arch, args)
    arch_dir, m_name = _resolve_engine_run_dir(drive_dir, base_folder, args)
    arch_dir.mkdir(parents=True, exist_ok=True)
    base_src = _download_if_needed(_resolve_base_for_engine(drive_dir, base_folder, args, (".pth", ".pt")), drive_dir, f"base_coqui_{arch}.pth")

    cfg = build_coqui_config(arch, str(ds_root), str(arch_dir.parent), audio_profile=audio_prof)
    cfg["output_path"] = str(arch_dir)
    if arch == "overflow":
        cfg["mel_statistics_parameter_path"] = str(arch_dir / "mel_statistics.pt")
        cfg["force_generate_statistics"] = False
    if arch == "fast_pitch":
        import shutil
        for cache_key, stats_file in (("f0_cache_path", "pitch_stats.npy"), ("energy_cache_path", "energy_stats.npy")):
            cp = cfg.get(cache_key)
            if cp:
                p_dir = Path(cp)
                p_dir.parent.mkdir(parents=True, exist_ok=True)
                if p_dir.exists() and not (p_dir / stats_file).is_file():
                    shutil.rmtree(p_dir, ignore_errors=True)
    if args.finetune:
        cfg["lr"] = min(float(cfg.get("lr", args.lr)), 1e-4)
    cfg["batch_size"] = args.batch_size
    cfg["save_step"] = args.save_every
    cfg_path = arch_dir / "config_generated.json"
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    # Ищем незавершённую папку запуска для автоподхвата при обрыве Colab
    existing_runs = sorted(
        [p for p in arch_dir.iterdir() if p.is_dir() and (p / "config.json").exists()],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if args.start_from != "fresh" and existing_runs:
        print(f"[Coqui автоподхват] Продолжаем обучение из {existing_runs[0]}")
        _run([sys.executable, "-m", "TTS.bin.train_tts", "--continue_path", str(existing_runs[0])])
    else:
        cmd = [sys.executable, "-m", "TTS.bin.train_tts", "--config_path", str(cfg_path)]
        if base_src:
            print(f"[Coqui WARM-START/FINETUNE] Базовая модель: {base_src}")
            cmd.extend(["--restore_path", base_src])
        _run(cmd)


def run_coqui_vocoder(voc_key: str, args):
    if voc_key not in MUSEUM_VOCODERS:
        raise ValueError(f"Неизвестный вокодер Coqui: {voc_key}. Доступно: {list(MUSEUM_VOCODERS)}")
    try:
        import TTS  # noqa: F401
    except ImportError:
        print("[Coqui] Устанавливаем coqui-tts...")
        _run([sys.executable, "-m", "pip", "install", "-q", "coqui-tts"])

    drive_dir = Path(args.drive_dir)
    audio_prof = str(getattr(args, "audio_profile", "22k_80mel") or "22k_80mel").strip()
    ds_root = _prepare_finetune_data_root(Path(args.data_root), f"coqui_voc_{voc_key}") if args.finetune else Path(args.data_root)
    base_folder = _profiled_folder(f"vocoder_{voc_key}", args)
    voc_dir, _ = _resolve_engine_run_dir(drive_dir, base_folder, args)
    voc_dir.mkdir(parents=True, exist_ok=True)
    base_src = _download_if_needed(_resolve_base_for_engine(drive_dir, base_folder, args, (".pth", ".pt")), drive_dir, f"base_coqui_voc_{voc_key}.pth")

    cfg = build_coqui_vocoder_config(voc_key, str(ds_root), str(voc_dir.parent), audio_profile=audio_prof)
    cfg["output_path"] = str(voc_dir)
    cfg["batch_size"] = min(args.batch_size, 32)
    cfg["save_step"] = args.save_every
    cfg_path = voc_dir / "vocoder_config_generated.json"
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    existing_runs = sorted(
        [p for p in voc_dir.iterdir() if p.is_dir() and (p / "config.json").exists()],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if args.start_from != "fresh" and existing_runs:
        print(f"[Coqui Vocoder автоподхват] Продолжаем из {existing_runs[0]}")
        _run([sys.executable, "-m", "TTS.bin.train_vocoder", "--continue_path", str(existing_runs[0])])
    else:
        cmd = [sys.executable, "-m", "TTS.bin.train_vocoder", "--config_path", str(cfg_path)]
        if base_src:
            cmd.extend(["--restore_path", base_src])
        _run(cmd)


def _ensure_legacy_repo(repo_key: str, dest_root: Path, fork_owner: str = "") -> Path:
    dest = dest_root / repo_key
    if not dest.exists():
        url = LEGACY_REPOS[repo_key]
        if fork_owner and repo_key in FORK_REPO_NAMES:
            url = f"https://github.com/{fork_owner}/{FORK_REPO_NAMES[repo_key]}.git"
        _run(["git", "clone", "--depth", "1", url, str(dest)])
    patch_repo_dir(dest)
    return dest


def run_legacy(repo_key: str, args):
    drive_dir = Path(args.drive_dir)
    base_folder = f"legacy_{repo_key}"
    ds_root = _prepare_finetune_data_root(Path(args.data_root), base_folder) if args.finetune else Path(args.data_root)
    cfg_out = Path("/content/standalone_configs") if Path("/content").exists() else Path("standalone_configs")
    export_classic_filelists(ds_root, cfg_out)
    export_pwg_vocoder_config(cfg_out)

    legacy_root = Path("/content/legacy_repos") if Path("/content").exists() else Path("legacy_museum_repos")
    repo_dir = _ensure_legacy_repo(repo_key, legacy_root, args.fork_owner)

    run_out, _ = _resolve_engine_run_dir(drive_dir, base_folder, args)
    run_out.mkdir(parents=True, exist_ok=True)
    base_src = _download_if_needed(
        _resolve_base_for_engine(drive_dir, base_folder, args, (".pth", ".pt")),
        drive_dir,
        f"base_legacy_{repo_key}.pth",
    )
    if base_src and repo_key in ("vits_orig", "vits2", "glow_tts"):
        if not list(run_out.glob("G_*.pth")):
            import shutil as _shutil
            _shutil.copy2(base_src, run_out / "G_0.pth")
            print(f"[legacy:{repo_key} WARM-START] Подложен базовый чекпоинт {base_src} -> {run_out / 'G_0.pth'}")

    # Обновляем путь вывода в общем конфиге под Google Drive
    cfg_file = cfg_out / "vits_glow_canonical.json"
    cfg_data = json.loads(cfg_file.read_text(encoding="utf-8"))
    cfg_data["train"]["batch_size"] = min(args.batch_size, 16)
    local_cfg = run_out / "canonical_config.json"
    local_cfg.write_text(json.dumps(cfg_data, ensure_ascii=False, indent=2), encoding="utf-8")

    spk_map = {"0": "spk0", "1": "spk1", "spk0": "spk0", "spk1": "spk1", "denis": "spk0", "nikolai": "spk1"}
    spk_tag = spk_map.get(str(args.legacy_speaker).strip(), "spk0")
    multi_fls = [cfg_out / "train_multispeaker_ipa.txt", cfg_out / "val_multispeaker_ipa.txt"]
    if repo_key == "vits_orig":
        _ensure_pip_pkgs([("unidecode", "Unidecode"), ("inflect", "inflect")])
        _patch_repo_symbols(repo_dir / "text" / "symbols.py", multi_fls)
        _run([sys.executable, "train_ms.py", "-c", str(local_cfg), "-m", str(run_out)], cwd=repo_dir, env=_dist_env())
    elif repo_key == "glow_tts":
        _ensure_pip_pkgs([("unidecode", "Unidecode"), ("inflect", "inflect")])
        _patch_repo_symbols(repo_dir / "text" / "symbols.py", multi_fls)
        cfg_data["train"].setdefault("scheduler", "noam_dal")
        cfg_data["train"].setdefault("warmup_steps", 4000)
        cfg_data["train"].setdefault("ddi", True)
        cfg_data["train"].setdefault("grad_clip_thresh", 5.0)
        cfg_data["train"]["fp16_run"] = False
        cfg_data["train"].setdefault("betas", [0.9, 0.98])
        cfg_data["train"].setdefault("eps", 1e-9)
        cfg_data["data"]["training_files"] = str(cfg_out / f"train_single_{spk_tag}.txt")
        cfg_data["data"]["validation_files"] = str(cfg_out / f"val_single_{spk_tag}.txt")
        cfg_data["data"]["n_speakers"] = 1
        cfg_data["data"]["load_mel_from_disk"] = False
        cfg_data["data"].setdefault("add_noise", True)
        cfg_data["model"] = {
            "hidden_channels": 192,
            "filter_channels": 768,
            "filter_channels_dp": 256,
            "kernel_size": 3,
            "p_dropout": 0.1,
            "n_blocks_dec": 12,
            "kernel_size_dec": 5,
            "dilation_rate": 1,
            "n_block_layers": 4,
            "p_dropout_dec": 0.05,
            "n_speakers": 1,
            "gin_channels": 0,
            "n_split": 4,
            "n_sqz": 2,
            "sigmoid_scale": False,
            "window_size": 4,
            "block_length": None,
            "mean_only": True,
            "hidden_channels_enc": 192,
            "hidden_channels_dec": 192,
            "n_heads": 2,
            "n_layers_enc": 6,
        }
        local_cfg.write_text(json.dumps(cfg_data, ensure_ascii=False, indent=2), encoding="utf-8")
        _run([sys.executable, "train.py", "-c", str(local_cfg), "-m", str(run_out)], cwd=repo_dir, env=_dist_env())
    elif repo_key == "tacotron2_nvidia":
        try:
            import unidecode  # noqa: F401
            import inflect  # noqa: F401
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "Unidecode", "inflect"], check=False)
        # Патчим английский ARPAbet-словарь NVIDIA/tacotron2 под наш канонический IPA-алфавит
        _patch_repo_symbols(
            repo_dir / "text" / "symbols.py",
            [cfg_out / f"train_single_{spk_tag}.txt", cfg_out / f"val_single_{spk_tag}.txt"],
        )
        hparams = (
            f"training_files={cfg_out / f'train_single_{spk_tag}.txt'},"
            f"validation_files={cfg_out / f'val_single_{spk_tag}.txt'},"
            f"text_cleaners=['basic_cleaners'],"
            f"mel_fmax=11025.0,"
            f"batch_size={min(args.batch_size, 16)},iters_per_checkpoint={args.save_every}"
        )
        _run([
            sys.executable, "train.py",
            f"--output_directory={run_out}",
            f"--log_directory={run_out / 'logs'}",
            f"--hparams={hparams}",
        ], cwd=repo_dir)
    elif repo_key in ("hifi_gan", "istftnet"):
        # jik876/hifi-gan требует --config и имена файлов БЕЗ расширения .wav относительно --input_wavs_dir
        for split in ("train", "val"):
            raw_lines = (cfg_out / f"{split}_single_{spk_tag}.txt").read_text(encoding="utf-8").splitlines()
            stems = [f"{Path(l.split('|', 1)[0]).stem}|{l.split('|', 1)[1]}" for l in raw_lines if "|" in l]
            (run_out / f"hifigan_{split}.txt").write_text("\n".join(stems) + "\n", encoding="utf-8")
        cfg_cand = repo_dir / "config_v1.json"
        if not cfg_cand.exists():
            cands = sorted(repo_dir.glob("config*.json"))
            cfg_cand = cands[0] if cands else cfg_cand
        _run([
            sys.executable, "train.py",
            "--config", str(cfg_cand),
            "--input_wavs_dir", str(ds_root / "wavs"),
            "--input_training_file", str(run_out / "hifigan_train.txt"),
            "--input_validation_file", str(run_out / "hifigan_val.txt"),
            "--checkpoint_path", str(run_out),
            "--checkpoint_interval", str(args.save_every),
        ], cwd=repo_dir)
    elif repo_key == "parallel_wavegan":
        _ensure_pip_pkgs([("h5py", "h5py"), ("kaldiio", "kaldiio"), ("yaml", "PyYAML")])
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation", "--no-deps", "-e", str(repo_dir)],
            check=False,
        )
        pwg_env = {
            **os.environ,
            "PYTHONPATH": str(repo_dir) + os.pathsep + os.environ.get("PYTHONPATH", ""),
        }
        pwg_wavs_train = [line.split("|", 1)[0] for line in (cfg_out / "train_multispeaker_ipa.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
        pwg_wavs_val = [line.split("|", 1)[0] for line in (cfg_out / "val_multispeaker_ipa.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
        (run_out / "train_wavs.scp").write_text("\n".join(f"{Path(p).stem} {p}" for p in pwg_wavs_train) + "\n", encoding="utf-8")
        (run_out / "val_wavs.scp").write_text("\n".join(f"{Path(p).stem} {p}" for p in pwg_wavs_val) + "\n", encoding="utf-8")
        arch_yaml_candidates = sorted((repo_dir / "egs").rglob(f"*{args.vocoder_arch}*.yaml"))
        audio_prof_pwg = str(getattr(args, "audio_profile", "22k_80mel") or "22k_80mel").strip()
        prof_pwg = AUDIO_PROFILES.get(audio_prof_pwg, AUDIO_PROFILES["22k_80mel"])
        src_yaml = None
        if int(prof_pwg["sample_rate"]) == 22050:
            lj_cands = [p for p in arch_yaml_candidates if "ljspeech" in str(p).lower()]
            if lj_cands:
                src_yaml = lj_cands[0]
        if src_yaml is None:
            src_yaml = arch_yaml_candidates[0] if arch_yaml_candidates else (cfg_out / "pwg_canonical_audio.yaml")
        cfg_yaml = run_out / "pwg_config.yaml"
        import re as _re_pwg
        y_txt = src_yaml.read_text(encoding="utf-8")
        for yk, yv in (
            ("sampling_rate", int(prof_pwg["sample_rate"])),
            ("fft_size", int(prof_pwg["n_fft"])),
            ("hop_size", int(prof_pwg["hop_length"])),
            ("win_length", int(prof_pwg["win_length"])),
            ("num_mels", int(prof_pwg["n_mels"])),
            ("fmin", int(prof_pwg["fmin"])),
            ("fmax", int(prof_pwg["fmax"])),
        ):
            y_txt = _re_pwg.sub(rf"^({yk}\s*:\s*)[^\n#]+", rf"\g<1>{yv} ", y_txt, flags=_re_pwg.MULTILINE)
        cfg_yaml.write_text(y_txt, encoding="utf-8")
        dump_dir = Path("/content/pwg_dump") if Path("/content").exists() else (run_out / "dump")
        _run([
            sys.executable, "-m", "parallel_wavegan.bin.preprocess",
            "--config", str(cfg_yaml),
            "--scp", str(run_out / "train_wavs.scp"),
            "--dumpdir", str(dump_dir / "train"),
        ], env=pwg_env)
        _run([
            sys.executable, "-m", "parallel_wavegan.bin.preprocess",
            "--config", str(cfg_yaml),
            "--scp", str(run_out / "val_wavs.scp"),
            "--dumpdir", str(dump_dir / "val"),
        ], env=pwg_env)
        _run([
            sys.executable, "-m", "parallel_wavegan.bin.train",
            "--config", str(cfg_yaml),
            "--train-dumpdir", str(dump_dir / "train"),
            "--dev-dumpdir", str(dump_dir / "val"),
            "--outdir", str(run_out),
        ], env=pwg_env)
    elif repo_key == "dc_tts":
        rows = [l.split("|") for l in (cfg_out / f"train_single_{spk_tag}.txt").read_text(encoding="utf-8").splitlines() if "|" in l]
        transcript_lines = [f"{Path(w).name}|{txt}|{txt}" for w, txt in rows]
        (run_out / "transcript.csv").write_text("\n".join(transcript_lines) + "\n", encoding="utf-8")
        print(f"[DC-TTS] Репо пропатчено в {repo_dir}, transcript.csv готов в {run_out / 'transcript.csv'}.")
    elif repo_key == "vits2":
        _ensure_pip_pkgs([("unidecode", "Unidecode"), ("inflect", "inflect")])
        _patch_repo_symbols(repo_dir / "text" / "symbols.py", multi_fls)
        cfg_data["train"]["fp16_run"] = False
        cfg_data["data"]["use_mel_posterior_encoder"] = True
        cfg_data["model"]["use_mel_posterior_encoder"] = True
        cfg_data["model"]["use_transformer_flows"] = True
        cfg_data["model"]["transformer_flow_type"] = "pre_conv"
        cfg_data["model"]["use_spk_conditioned_encoder"] = True
        cfg_data["model"]["use_noise_scaled_mas"] = True
        cfg_data["model"]["use_duration_discriminator"] = True
        cfg_data["model"]["use_spectral_norm"] = False
        cfg_data["model"]["use_sdp"] = False
        local_cfg.write_text(json.dumps(cfg_data, ensure_ascii=False, indent=2), encoding="utf-8")
        _run([sys.executable, "train_ms.py", "-c", str(local_cfg), "-m", str(run_out)], cwd=repo_dir, env=_dist_env())
    elif repo_key == "grad_tts":
        grad_sub = (repo_dir / "Grad-TTS") if (repo_dir / "Grad-TTS").exists() else repo_dir
        tr_p = run_out / "train_grad.txt"
        va_p = run_out / "val_grad.txt"
        # Grad-TTS TextMelSpeakerDataset ожидает порядок колонок `filepath|text|speaker_id` (не `wav|sid|text`!)
        for src_name, dst_p in (("train_multispeaker_ipa.txt", tr_p), ("val_multispeaker_ipa.txt", va_p)):
            grad_lines = []
            for raw_l in (cfg_out / src_name).read_text(encoding="utf-8").splitlines():
                parts = raw_l.split("|")
                if len(parts) >= 3:
                    grad_lines.append(f"{parts[0]}|{parts[2]}|{parts[1]}")
            dst_p.write_text("\n".join(grad_lines) + "\n", encoding="utf-8")
        _patch_repo_symbols(grad_sub / "text" / "symbols.py", multi_fls)
        # Отключаем английский cmudict/english_cleaners в data.py, чтобы русские IPA-символы не резались unidecode
        data_py = grad_sub / "data.py"
        if data_py.exists():
            dtxt = data_py.read_text(encoding="utf-8", errors="ignore")
            if "dictionary=self.cmudict" in dtxt:
                dtxt = dtxt.replace(
                    "text_to_sequence(text, dictionary=self.cmudict)",
                    "text_to_sequence(text, cleaner_names=['basic_cleaners'], dictionary=None)",
                )
                data_py.write_text(dtxt, encoding="utf-8")
        params_py = grad_sub / "params.py"
        if params_py.exists():
            ptxt = params_py.read_text(encoding="utf-8", errors="ignore")
            import re as _re
            ptxt = _re.sub(r"train_filelist_path\s*=.*", f"train_filelist_path = r'{tr_p}'", ptxt)
            ptxt = _re.sub(r"valid_filelist_path\s*=.*", f"valid_filelist_path = r'{va_p}'", ptxt)
            ptxt = _re.sub(r"log_dir\s*=.*", f"log_dir = r'{run_out}'", ptxt)
            ptxt = _re.sub(r"batch_size\s*=.*", f"batch_size = {min(args.batch_size, 16)}", ptxt)
            ptxt = _re.sub(r"n_spks\s*=.*", "n_spks = 64", ptxt)
            ptxt = _re.sub(r"f_max\s*=.*", "f_max = 11025", ptxt)
            ptxt = _re.sub(r"out_size\s*=.*", "out_size = fix_len_compatibility(1*22050//256)", ptxt)
            n_val_grad = max(1, len([x for x in va_p.read_text(encoding="utf-8").splitlines() if x.strip()]))
            ptxt = _re.sub(r"test_size\s*=.*", f"test_size = {min(4, n_val_grad)}", ptxt)
            params_py.write_text(ptxt, encoding="utf-8")
        entry = "train_multi_speaker.py" if (grad_sub / "train_multi_speaker.py").exists() else "train.py"
        _run([sys.executable, entry], cwd=grad_sub)
    elif repo_key == "styletts2":
        _ensure_pip_pkgs([("yaml", "PyYAML"), ("munch", "munch"), ("einops", "einops"), ("einops_exts", "einops-exts"), ("phonemizer", "phonemizer")])
        st_cfg = {}
        st_tpl = repo_dir / "Configs" / "config.yml"
        if st_tpl.is_file():
            try:
                import yaml as _yaml
                loaded = _yaml.safe_load(st_tpl.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    st_cfg = loaded
            except Exception:
                st_cfg = {}
        st_epochs = max(10, args.max_steps // 200)
        st_cfg["log_dir"] = str(run_out)
        st_cfg["save_freq"] = max(1, args.save_every // 500)
        st_cfg["batch_size"] = min(args.batch_size, 8)
        st_cfg["epochs"] = st_epochs
        st_cfg["epochs_1st"] = st_epochs
        st_cfg["epochs_2nd"] = st_epochs
        st_cfg["preprocess_params"] = {
            **dict(st_cfg.get("preprocess_params") or {}),
            "sr": 22050,
            "spect_params": {"n_fft": 1024, "win_length": 1024, "hop_length": 256},
        }
        # StyleTTS2 meldataset.py ожидает порядок колонок `filepath|text|speaker_id` (не `filepath|speaker_id|text`!)
        st_train = cfg_out / "train_styletts2.txt"
        st_val = cfg_out / "val_styletts2.txt"
        for src_name, dst_p in (("train_multispeaker_ipa.txt", st_train), ("val_multispeaker_ipa.txt", st_val)):
            st_lines = []
            for raw_l in (cfg_out / src_name).read_text(encoding="utf-8").splitlines():
                parts = raw_l.split("|")
                if len(parts) >= 3:
                    st_lines.append(f"{parts[0]}|{parts[2]}|{parts[1]}")
            dst_p.write_text("\n".join(st_lines) + "\n", encoding="utf-8")
        st_data_params = dict(st_cfg.get("data_params") or {})
        st_data_params["train_data"] = str(st_train)
        st_data_params["val_data"] = str(st_val)
        st_data_params["root_path"] = str(ds_root)
        ood_path = st_data_params.get("OOD_data")
        if not ood_path or not (repo_dir / str(ood_path)).is_file():
            st_data_params["OOD_data"] = str(st_val)
        st_cfg["data_params"] = st_data_params
        # Сохраняем конфиг ВНЕ log_dir (run_out), иначе train_first.py падает с shutil.SameFileError
        st_yaml = cfg_out / "styletts2_config_ru.yml"
        try:
            import yaml as _yaml
            st_yaml.write_text(_yaml.safe_dump(st_cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        except Exception:
            st_yaml.write_text(json.dumps(st_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        _run([sys.executable, "train_first.py", "--config_path", str(st_yaml)], cwd=repo_dir)
    elif repo_key == "forward_tacotron":
        if (repo_dir / "preprocess.py").exists() and (repo_dir / "train_forward.py").exists():
            _ensure_espeak_ng()
            subprocess.run([
                sys.executable, "-m", "pip", "install", "-q",
                "PyYAML", "tabulate", "phonemizer", "Unidecode", "inflect", "resemblyzer", "pyworld",
            ], check=False)
            # Генерируем LJSpeech-совместимый metadata.csv в ds_root, если его ещё нет
            ft_meta = ds_root / "metadata.csv"
            m_lines = []
            for mf_n in ("train_manifest.jsonl", "val_manifest.jsonl"):
                mfp = ds_root / mf_n
                if mfp.is_file():
                    for ln in mfp.read_text(encoding="utf-8").splitlines():
                        if not ln.strip():
                            continue
                        r = json.loads(ln)
                        fid = Path(r["wav"]).stem
                        spk_n = str(r.get("speaker_name") or f"spk{r.get('speaker_id', 0)}").replace("|", "_")
                        txt_c = str(r.get("text", "")).replace("+", "").replace("|", " ").strip()
                        m_lines.append(f"{fid}|{spk_n}|{txt_c}")
            if not ft_meta.exists() and m_lines:
                ft_meta.write_text("\n".join(m_lines) + "\n", encoding="utf-8")
            # Готовим конфиг с путём вывода на Drive и отключённым VAD-триммингом (аудио уже нормализовано)
            cfg_tpl = repo_dir / "configs" / "singlespeaker.yaml"
            if not cfg_tpl.is_file():
                cands = sorted((repo_dir / "configs").glob("*.yaml")) if (repo_dir / "configs").is_dir() else []
                cfg_tpl = cands[0] if cands else cfg_tpl
            ft_cfg_p = run_out / "ft_config.yaml"
            if cfg_tpl.is_file():
                try:
                    import yaml
                    ydata = yaml.safe_load(cfg_tpl.read_text(encoding="utf-8"))
                    ydata["data_path"] = str(run_out / "ft_data")
                    if isinstance(ydata.get("dsp"), dict):
                        ydata["dsp"]["sample_rate"] = 22050
                        ydata["dsp"]["n_fft"] = 1024
                        ydata["dsp"]["hop_length"] = 256
                        ydata["dsp"]["win_length"] = 1024
                        ydata["dsp"]["num_mels"] = 80
                        ydata["dsp"]["fmin"] = 0
                        ydata["dsp"]["fmax"] = 11025
                        ydata["dsp"]["trim_long_silences"] = False
                        ydata["dsp"]["trim_start_end_silence"] = False
                    if isinstance(ydata.get("preprocessing"), dict):
                        ydata["preprocessing"]["metafile_format"] = "ljspeech"
                        ydata["preprocessing"]["language"] = "ru"
                        ydata["preprocessing"]["cleaner_name"] = "no_cleaners"
                        if m_lines:
                            ydata["preprocessing"]["n_val"] = min(50, max(2, len(m_lines) // 10))
                    ft_bs = max(2, min(int(args.batch_size), max(2, (len(m_lines) - ydata.get("preprocessing", {}).get("n_val", 2)) // 2))) if m_lines else min(int(args.batch_size), 16)
                    for sec_k in ("tacotron", "forward_tacotron"):
                        tr_sec = ydata.get(sec_k, {}).get("training") if isinstance(ydata.get(sec_k), dict) else None
                        if isinstance(tr_sec, dict) and isinstance(tr_sec.get("schedule"), list):
                            for i_s, row_s in enumerate(tr_sec["schedule"]):
                                if isinstance(row_s, list) and len(row_s) >= 4:
                                    row_s[3] = min(int(row_s[3]), ft_bs)
                                elif isinstance(row_s, str):
                                    parts_s = row_s.split(",")
                                    if len(parts_s) >= 4:
                                        try:
                                            cur_bs = int(parts_s[3].strip().replace("_", ""))
                                            parts_s[3] = f" {min(cur_bs, ft_bs)}"
                                            tr_sec["schedule"][i_s] = ",".join(parts_s)
                                        except ValueError:
                                            pass
                    ft_cfg_p.write_text(yaml.safe_dump(ydata, allow_unicode=True, sort_keys=False), encoding="utf-8")
                except Exception:
                    ft_cfg_p = cfg_tpl
            cfg_flags = ["--config", str(ft_cfg_p)] if ft_cfg_p.is_file() else []
            if not (run_out / "ft_data" / "train_dataset.pkl").is_file():
                _run([sys.executable, "preprocess.py", "--path", str(ds_root), *cfg_flags], cwd=repo_dir)
            alg_dir = run_out / "ft_data" / "alg"
            has_alg = alg_dir.is_dir() and any(alg_dir.iterdir())
            if not has_alg and (repo_dir / "train_tacotron.py").exists():
                print("[legacy:forward_tacotron] Шаг 1/2: обучаем Tacotron-выравниватель для извлечения длительностей (alg/)...")
                _run([sys.executable, "train_tacotron.py", *cfg_flags], cwd=repo_dir)
            _run([sys.executable, "train_forward.py", *cfg_flags], cwd=repo_dir)
        else:
            print(f"[INFO] Репо {repo_key} склонировано и пропатчено в {repo_dir}.")
    else:
        print(f"[LEGACY READY] Репозиторий {repo_key} склонирован и пропатчен в {repo_dir}.")
        print(f"Канонические списки IPA лежат в {cfg_out}, папка под веса на Диске: {run_out}")


def run_museum_acoustic(arch: str, args):
    drive_dir = Path(args.drive_dir)
    audio_prof = str(getattr(args, "audio_profile", "22k_80mel") or "22k_80mel").strip()
    base_folder = _profiled_folder(f"museum_{arch}", args)
    ds_root = _prepare_finetune_data_root(Path(args.data_root), base_folder) if args.finetune else Path(args.data_root)
    run_out, m_name = _resolve_engine_run_dir(drive_dir, base_folder, args)
    base_src = _resolve_base_for_engine(drive_dir, base_folder, args, (".pt",))
    if arch == "vits":
        vits_sched = str(getattr(args, "lr_scheduler", "auto") or "auto").strip().lower()
        if vits_sched == "auto":
            vits_sched = "plateau"
        cmd = [
            sys.executable, "-m", "museum_engines.vits_e2e",
            "--data-root", str(ds_root),
            "--ckpt-dir", str(run_out),
            "--audio-profile", audio_prof,
            "--model-name", m_name,
            "--batch-size", str(min(args.batch_size, 16)),
            "--lr", str(args.lr),
            "--lr-scheduler", vits_sched,
            "--lr-warmup-steps", str(args.lr_warmup_steps),
            "--lr-patience", str(args.lr_patience),
            "--lr-factor", str(args.lr_factor),
            "--lr-gamma", str(args.lr_gamma),
            "--min-lr", str(args.min_lr),
            "--early-stop-patience", str(args.early_stop_patience),
            "--overfit-gap-pct", str(args.overfit_gap_pct),
            "--ema-decay", str(_resolve_ema_decay(args, 0.0)),
            "--start-from", args.start_from,
            "--max-steps", str(args.max_steps),
            "--max-epochs", str(args.max_epochs),
            "--save-every", str(args.save_every),
            "--eval-every", str(args.eval_every),
        ]
        if base_src:
            cmd.extend(["--base-ckpt", base_src])
        if args.finetune:
            cmd.append("--finetune")
        _run(cmd)
        return
    sched_arg = _resolve_acoustic_sched(args, "auto")
    cmd = [
        sys.executable, "-m", "museum_engines.train_acoustic",
        "--arch", arch,
        "--data-root", str(ds_root),
        "--ckpt-dir", str(run_out),
        "--audio-profile", audio_prof,
        "--model-name", m_name,
        "--batch-size", str(min(args.batch_size, 16)),
        "--lr", str(args.lr),
        "--lr-scheduler", sched_arg,
        "--lr-warmup-steps", str(args.lr_warmup_steps),
        "--lr-patience", str(args.lr_patience),
        "--lr-factor", str(args.lr_factor),
        "--min-lr", str(args.min_lr),
        "--early-stop-patience", str(args.early_stop_patience),
        "--overfit-gap-pct", str(args.overfit_gap_pct),
        "--ema-decay", str(_resolve_ema_decay(args, 0.0)),
        "--start-from", args.start_from,
        "--max-steps", str(args.max_steps),
        "--max-epochs", str(args.max_epochs),
        "--warmup-steps", str(args.warmup_steps),
        "--warmup-speaker-id", str(args.warmup_speaker_id),
        "--save-every", str(args.save_every),
        "--eval-every", str(args.eval_every),
    ]
    if base_src:
        cmd.extend(["--base-ckpt", base_src])
    if args.finetune:
        cmd.append("--finetune")
    if args.scale_lr_by_batch:
        cmd.append("--scale-lr-by-batch")
    if args.lr_decay:
        cmd.append("--lr-decay")
    _run(cmd)


def run_vocoder_train(arch: str, args):
    drive_dir = Path(args.drive_dir)
    audio_prof = str(getattr(args, "audio_profile", "22k_80mel") or "22k_80mel").strip()
    base_folder = _profiled_folder(f"vocoder_{arch}", args)
    ds_root = _prepare_finetune_data_root(Path(args.data_root), base_folder) if args.finetune else Path(args.data_root)
    run_out, m_name = _resolve_engine_run_dir(drive_dir, base_folder, args)
    base_src = _resolve_base_for_engine(drive_dir, base_folder, args, (".pt",))
    prof_suffix = "22k" if audio_prof == "22k_80mel" else audio_prof
    onnx_name = f"{m_name}.onnx" if (m_name != base_folder) else f"{arch}_{prof_suffix}.onnx"
    onnx_out = drive_dir / "vocoders" / onnx_name
    raw_sched = str(getattr(args, "lr_scheduler", "auto") or "auto").strip().lower()
    voc_sched = raw_sched if raw_sched in ("exp", "cosine", "constant") else "exp"
    voc_min_lr = float(args.min_lr) if float(args.min_lr) > 0.0 else 1e-5
    cmd = [
        sys.executable, "-m", "museum_engines.train_vocoders",
        "--arch", arch,
        "--data-root", str(ds_root),
        "--out-dir", str(run_out),
        "--audio-profile", audio_prof,
        "--onnx-out", str(onnx_out),
        "--model-name", m_name,
        "--start-from", args.start_from,
        "--batch-size", str(min(args.batch_size, 16)),
        "--lr", str(args.lr),
        "--lr-scheduler", voc_sched,
        "--lr-gamma", str(args.lr_gamma),
        "--min-lr", str(voc_min_lr),
        "--ema-decay", str(_resolve_ema_decay(args, 0.999)),
        "--max-steps", str(args.max_steps),
        "--max-epochs", str(args.max_epochs),
        "--save-every", str(args.save_every),
        "--eval-every", str(args.eval_every),
    ]
    if base_src:
        cmd.extend(["--base-ckpt", base_src])
    if args.finetune:
        cmd.append("--finetune")
    _run(cmd)


def _ensure_pip_pkgs(specs):
    import importlib.util
    missing = [pip_name for mod_name, pip_name in specs if importlib.util.find_spec(mod_name) is None]
    if missing:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=False)


def _ensure_espeak_ng():
    import shutil
    if os.name == "posix" and shutil.which("espeak-ng") is None:
        subprocess.run(["apt-get", "-qq", "update"], check=False)
        subprocess.run(["apt-get", "-qq", "install", "-y", "espeak-ng"], check=False)


def run_modern_standalone(target: str, args):
    drive_dir = Path(args.drive_dir)
    ds_root = _prepare_finetune_data_root(Path(args.data_root), target) if args.finetune else Path(args.data_root)
    cfg_out = Path("/content/standalone_configs") if Path("/content").exists() else Path("standalone_configs")
    export_classic_filelists(ds_root, cfg_out)
    export_piper_metadata(ds_root, cfg_out)

    legacy_root = Path("/content/legacy_repos") if Path("/content").exists() else Path("legacy_museum_repos")
    repo_dir = _ensure_legacy_repo(target, legacy_root)
    target_folder = _profiled_folder(target, args) if target == "matcha_tts" else target
    run_out, m_name = _resolve_engine_run_dir(drive_dir, target_folder, args)
    run_out.mkdir(parents=True, exist_ok=True)
    base_src = _download_if_needed(_resolve_base_for_engine(drive_dir, target_folder, args, (".ckpt", ".pt")), drive_dir, f"base_{target}.ckpt")
    _ensure_espeak_ng()

    if target == "piper":
        if os.name == "posix" and not Path("/usr/include/espeak-ng/speak_lib.h").exists():
            subprocess.run(["apt-get", "-qq", "update"], check=False)
            subprocess.run(["apt-get", "-qq", "install", "-y", "libespeak-ng-dev"], check=False)
        _ensure_pip_pkgs([
            ("scikit_build_core", "scikit-build-core"),
            ("cmake", "cmake"),
            ("ninja", "ninja"),
            ("lightning", "lightning"),
            ("onnxruntime", "onnxruntime"),
            ("pysilero_vad", "pysilero-vad"),
            ("jsonargparse", "jsonargparse[signatures]>=4.27.7,<4.49"),
            ("pathvalidate", "pathvalidate"),
        ])
        try:
            import jsonargparse as _ja
            if not hasattr(_ja.ArgumentParser, "add_instantiator"):
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", "jsonargparse[signatures]>=4.27.7,<4.49"], check=False)
        except Exception:
            pass
        for pip_cmd in (
            [sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation", "-e", f"{repo_dir}[train]"],
            [sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation", "-e", str(repo_dir)],
            [sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation", "--no-deps", "-e", str(repo_dir)],
        ):
            r_pip = subprocess.run(pip_cmd, check=False)
            if r_pip.returncode == 0:
                break
        # Гарантируем наличие скомпилированного espeakbridge*.so внутри repo_dir/src/piper_tts/
        piper_pkg_dir = repo_dir / "src" / "piper_tts"
        if os.name == "posix" and piper_pkg_dir.is_dir() and not list(piper_pkg_dir.glob("espeakbridge*.so")):
            import shutil as _sh_p
            import site as _site_p
            so_cands = list(repo_dir.rglob("espeakbridge*.so"))
            if so_cands:
                _sh_p.copy2(so_cands[0], piper_pkg_dir / so_cands[0].name)
            else:
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "piper-tts==1.3.0"], check=False)
                site_so = []
                for sp in (_site_p.getsitepackages() if hasattr(_site_p, "getsitepackages") else []):
                    sp_p = Path(sp)
                    if sp_p.is_dir():
                        site_so.extend(sp_p.rglob("espeakbridge*.so"))
                if site_so:
                    _sh_p.copy2(site_so[0], piper_pkg_dir / site_so[0].name)
        piper_env = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join([str(repo_dir / "src"), str(repo_dir), os.environ.get("PYTHONPATH", "")]),
        }
        # Гарантируем наличие espeak-ng-data (phontab) для espeakbridge.so
        if os.name == "posix":
            import shutil as _sh_ed
            import site as _site_ed
            ed_target = piper_pkg_dir / "espeak-ng-data"
            ed_cands = [ed_target]
            for sp in (_site_ed.getsitepackages() if hasattr(_site_ed, "getsitepackages") else []):
                sp_p = Path(sp)
                if sp_p.is_dir():
                    for p_dir in sorted(sp_p.glob("piper*")):
                        ed_cands.append(p_dir / "espeak-ng-data")
            ed_cands.extend([
                Path("/usr/lib/x86_64-linux-gnu/espeak-ng-data"),
                Path("/usr/share/espeak-ng-data"),
            ])
            found_ed = next((c for c in ed_cands if (c / "phontab").is_file()), None)
            if found_ed is not None:
                if not (ed_target / "phontab").is_file() and found_ed != ed_target:
                    _sh_ed.copytree(found_ed, ed_target, dirs_exist_ok=True)
                piper_env["ESPEAK_DATA_PATH"] = str(ed_target if (ed_target / "phontab").is_file() else found_ed)
        build_sh = repo_dir / "build_monotonic_align.sh"
        if build_sh.exists() and os.name == "posix":
            subprocess.run(["bash", str(build_sh)], cwd=str(repo_dir), check=False)

        train_rows = [json.loads(l) for l in (ds_root / "train_manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        speakers = sorted({int(r["speaker_id"]) for r in train_rows})
        piper_csv = run_out / "piper_train.csv"
        csv_lines = []
        for r in train_rows:
            fname = Path(r["wav"]).name
            txt = r["text"].replace("+", "")
            if len(speakers) > 1 or args.finetune or base_src:
                csv_lines.append(f"{fname}|{r['speaker_id']}|{txt}")
            else:
                csv_lines.append(f"{fname}|{txt}")
        piper_csv.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

        cache_dir = Path("/content/piper_cache") if Path("/content").exists() else (run_out / "cache")
        cache_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, "-m", "piper.train", "fit",
            "--data.voice_name", m_name,
            "--data.csv_path", str(piper_csv),
            "--data.audio_dir", str(ds_root / "wavs"),
            "--model.sample_rate", "22050",
            "--data.espeak_voice", "ru",
            "--data.cache_dir", str(cache_dir),
            "--data.config_path", str(run_out / "piper_config.json"),
            "--data.batch_size", str(min(args.batch_size, 16)),
            "--trainer.default_root_dir", str(run_out),
            "--trainer.max_steps", str(args.max_steps),
        ]
        if len(train_rows) < 20:
            cmd.extend(["--data.validation_split", "0.0", "--data.num_test_examples", "0"])
        ckpts = sorted(run_out.rglob("*.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True)
        if args.start_from != "fresh" and ckpts:
            cmd.extend(["--ckpt_path", str(ckpts[0])])
        elif base_src:
            print(f"[Piper FINETUNE/WARM-START] Дообучение от чекпоинта: {base_src}")
            cmd.extend(["--ckpt_path", base_src])
        _run(cmd, cwd=repo_dir, env=piper_env)

    elif target == "matcha_tts":
        subprocess.run([
            sys.executable, "-m", "pip", "install", "-q",
            "cython", "hydra-core", "hydra-colorlog", "lightning", "torchmetrics",
            "conformer", "diffusers", "einops", "gdown", "wget", "rich", "seaborn",
            "tensorboard", "phonemizer", "Unidecode", "inflect", "rootutils",
        ], check=False)
        try:
            _run([sys.executable, "-m", "pip", "install", "--no-build-isolation", "-e", str(repo_dir)])
        except Exception:
            _run([sys.executable, "-m", "pip", "install", "--no-build-isolation", "--no-deps", "-e", str(repo_dir)])
        # Повторно проверяем monotonic_align (на случай, если Cython не собрался на Python 3.13)
        patch_repo_dir(repo_dir)
        matcha_fls = [cfg_out / "train_multispeaker_ipa.txt", cfg_out / "val_multispeaker_ipa.txt"]
        n_matcha_vocab = _patch_repo_symbols(repo_dir / "matcha" / "text" / "symbols.py", matcha_fls)

        audio_prof = str(getattr(args, "audio_profile", "22k_80mel") or "22k_80mel").strip()
        prof_d = AUDIO_PROFILES.get(audio_prof, AUDIO_PROFILES["22k_80mel"])
        mel_glob = "*.mel.npy" if audio_prof == "22k_80mel" else f"*.mel_{audio_prof}.npy"
        import numpy as np
        mel_files = list((ds_root / "wavs").glob(mel_glob))[:200]
        if mel_files:
            vals = [np.load(str(p)) for p in mel_files]
            mel_mean = float(np.mean([v.mean() for v in vals]))
            mel_std = float(np.mean([v.std() for v in vals]))
        else:
            mel_mean, mel_std = -5.5366, 2.1161

        data_yaml = repo_dir / "configs" / "data" / "frankenstein_ru.yaml"
        data_yaml.parent.mkdir(parents=True, exist_ok=True)
        yaml_cfg = {
            "_target_": "matcha.data.text_mel_datamodule.TextMelDataModule",
            "name": "frankenstein_ru",
            "train_filelist_path": str(cfg_out / "train_multispeaker_ipa.txt"),
            "valid_filelist_path": str(cfg_out / "val_multispeaker_ipa.txt"),
            "batch_size": min(args.batch_size, 16),
            "num_workers": 2,
            "pin_memory": True,
            "cleaners": [],
            "add_blank": True,
            "load_durations": False,
            "n_spks": 64,
            "n_fft": int(prof_d["n_fft"]),
            "n_feats": int(prof_d["n_mels"]),
            "sample_rate": int(prof_d["sample_rate"]),
            "hop_length": int(prof_d["hop_length"]),
            "win_length": int(prof_d["win_length"]),
            "f_min": float(prof_d["fmin"]),
            "f_max": float(prof_d["fmax"]),
            "data_statistics": {"mel_mean": round(mel_mean, 4), "mel_std": round(mel_std, 4)},
            "seed": 1234,
        }
        data_yaml.write_text(json.dumps(yaml_cfg, indent=2) + "\n", encoding="utf-8")
        cmd_m = [
            sys.executable, "matcha/train.py",
            "data=frankenstein_ru",
            f"run_name={m_name}",
            f"model.n_vocab={n_matcha_vocab + 1}",
            f"+trainer.max_steps={args.max_steps}",
            f"paths.output_dir={run_out}",
        ]
        m_ckpts = sorted(run_out.rglob("*.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True)
        if args.start_from != "fresh" and m_ckpts:
            cmd_m.append(f"ckpt_path={m_ckpts[0]}")
        elif base_src:
            print(f"[Matcha-TTS FINETUNE/WARM-START] Базовый чекпоинт: {base_src}")
            cmd_m.append(f"ckpt_path={base_src}")
        _run(cmd_m, cwd=repo_dir)


def main():
    ap = argparse.ArgumentParser(description="Единый лаунчер обучения любого выбранного движка TTS")
    ap.add_argument("--engine", default="frankenstein", choices=AVAILABLE_ENGINES)
    ap.add_argument("--drive-dir", default="/content/drive/MyDrive/tts_frankenstein")
    ap.add_argument("--data-root", default="/content/local_data/dataset")
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--scale-lr-by-batch", action="store_true")
    ap.add_argument("--lr-decay", action="store_true")
    ap.add_argument("--lr-decay-horizon", type=int, default=80000)
    ap.add_argument("--lr-scheduler", default="auto", choices=["auto", "plateau", "cosine", "exp", "constant"],
                    help="Планировщик LR: plateau (умный по val), cosine, exp (вокодеры), constant или auto")
    ap.add_argument("--lr-warmup-steps", type=int, default=-1, help="Разогрев LR в шагах (-1 = авто, 0 = выкл)")
    ap.add_argument("--lr-patience", type=int, default=2, help="Сколько валидаций без рекорда ждать до сброса LR")
    ap.add_argument("--lr-factor", type=float, default=0.5, help="Множитель снижения LR при плато")
    ap.add_argument("--lr-gamma", type=float, default=0.999, help="Коэффициент ExponentialLR на эпоху (для вокодеров)")
    ap.add_argument("--min-lr", type=float, default=0.0, help="Нижний предел LR (0 = авто)")
    ap.add_argument("--early-stop-patience", type=int, default=6,
                    help="Автоостановка по главному акустическому val-лоссу после N проверок без рекорда (0 = выкл)")
    ap.add_argument("--overfit-gap-pct", type=float, default=15.0, help="Порог предупреждения о росте val от рекорда (%%)")
    ap.add_argument("--ema-decay", type=float, default=-1.0,
                    help="EMA-веса (-1 = авто: 0.999 для v2 и вокодеров, 0 для остальных; 0 = выкл)")
    ap.add_argument("--start-from", default="latest", choices=["latest", "best_val", "fresh"])
    ap.add_argument("--prepare-only", action="store_true", help="Только подготовить конфиги/репозитории без старта обучения")
    ap.add_argument("--max-steps", type=int, default=80000)
    ap.add_argument("--max-epochs", type=float, default=0.0,
                    help="Целевое число эпох (>0 переопределяет --max-steps / --steps)")
    ap.add_argument("--warmup-steps", type=int, default=2000)
    ap.add_argument("--warmup-speaker-id", type=int, default=1)
    ap.add_argument("--flow-start-step", type=int, default=3000)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--fork-owner", default="", help="GitHub логин для клонирования своих форков (например, notoladik)")
    ap.add_argument("--legacy-speaker", default="spk0", choices=["spk0", "spk1", "0", "1", "denis", "nikolai"], help="Слот для однодикторных legacy-моделей")
    ap.add_argument("--vocoder-arch", default="parallel_wavegan.v1", help="Вариант архитектуры для ParallelWaveGAN")
    # Параметры быстрого авто-файнтюна нового голоса (понимают 'auto')
    ap.add_argument("--model-name", default="auto")
    ap.add_argument("--base-ckpt", default="auto")
    ap.add_argument("--new-manifest", default="auto")
    ap.add_argument("--target-speaker-id", default="auto")
    ap.add_argument("--init-from", default="auto")
    ap.add_argument("--audio-profile", default="22k_80mel", choices=["22k_80mel", "24k_100mel", "44k_128mel"])
    ap.add_argument("--lora-r", type=int, default=8, help="Ранг LoRA для файнтюна Frankenstein v2")
    ap.add_argument("--use-en-arpabet", action="store_true", help="Расширить словарь Frankenstein v2 под английский ARPAbet")
    ap.add_argument("--finetune", action="store_true", help="Режим дообучения нового голоса поверх базовой модели для любого движка")
    args = ap.parse_args()

    eng = args.engine
    if args.finetune and eng == "frankenstein":
        eng = "frankenstein_finetune"
    elif args.finetune and eng == "frankenstein_v2":
        eng = "frankenstein_v2_finetune"
    if args.prepare_only:
        ds_root = Path(args.data_root)
        cfg_out = Path("/content/standalone_configs") if Path("/content").exists() else Path("standalone_configs")
        export_classic_filelists(ds_root, cfg_out)
        export_piper_metadata(ds_root, cfg_out)
        export_pwg_vocoder_config(cfg_out)
        if eng.startswith("legacy:"):
            legacy_root = Path("/content/legacy_repos") if Path("/content").exists() else Path("legacy_museum_repos")
            _ensure_legacy_repo(eng.split(":", 1)[1], legacy_root, args.fork_owner)
        print(f"[PREPARE ONLY] Конфиги/репозитории для {eng} готовы в {cfg_out}.")
        return

    if eng == "frankenstein":
        run_frankenstein(args)
    elif eng == "frankenstein_finetune":
        run_frankenstein_finetune(args)
    elif eng in ("frankenstein_v2", "frankenstein_v2_finetune"):
        run_frankenstein_v2(args, finetune=(eng == "frankenstein_v2_finetune"))
    elif eng.startswith("museum:"):
        run_museum_acoustic(eng.split(":", 1)[1], args)
    elif eng.startswith("vocoder:"):
        run_vocoder_train(eng.split(":", 1)[1], args)
    elif eng.startswith("coqui:"):
        run_coqui(eng.split(":", 1)[1], args)
    elif eng.startswith("coqui_vocoder:"):
        run_coqui_vocoder(eng.split(":", 1)[1], args)
    elif eng.startswith("legacy:"):
        run_legacy(eng.split(":", 1)[1], args)
    elif eng in ("piper", "matcha_tts"):
        run_modern_standalone(eng, args)


if __name__ == "__main__":
    main()
