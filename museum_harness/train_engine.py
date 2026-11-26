#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_engine.py — Единый диспетчер обучения для Colab и CLI.

Позволяет выбрать ЛЮБОЙ движок из списка:
  - frankenstein             (основная мультиспикерная модель в PyTorch 2.x)
  - frankenstein_finetune    (быстрый файнтюн нового голоса в слот 2..63)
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
from museum_harness.coqui_museum_runner import MUSEUM_MODELS, build_coqui_config
from museum_harness.standalone_runners import (
    export_classic_filelists,
    export_piper_metadata,
    export_pwg_vocoder_config,
)
from museum_harness.autopatch_legacy_repos import LEGACY_REPOS, FORK_REPO_NAMES, patch_repo_dir


AVAILABLE_ENGINES = [
    "frankenstein",
    "frankenstein_finetune",
    *[f"coqui:{k}" for k in MUSEUM_MODELS.keys()],
    "legacy:glow_tts",
    "legacy:vits_orig",
    "legacy:tacotron2_nvidia",
    "legacy:forward_tacotron",
    "legacy:hifi_gan",
    "piper",
    "matcha_tts",
]


def _run(cmd, cwd=None):
    print(f"[CMD] {' '.join(str(x) for x in cmd)}")
    subprocess.run([str(x) for x in cmd], cwd=str(cwd) if cwd else None, check=True)


def run_frankenstein(args):
    cmd = [
        sys.executable, "-m", "frankenstein_engine.train",
        "--data-root", args.data_root,
        "--ckpt-dir", str(Path(args.drive_dir) / "checkpoints"),
        "--batch-size", str(args.batch_size),
        "--max-steps", str(args.max_steps),
        "--nikolai-warmup-steps", str(args.warmup_steps),
        "--warmup-speaker-id", str(args.warmup_speaker_id),
        "--flow-start-step", str(args.flow_start_step),
        "--save-every", str(args.save_every),
        "--eval-every", str(args.eval_every),
    ]
    _run(cmd)


def run_frankenstein_finetune(args):
    base_ckpt = args.base_ckpt or str(Path(args.drive_dir) / "checkpoints" / "latest.pt")
    new_manifest = args.new_manifest or str(Path(args.data_root) / "train_manifest.jsonl")
    out_ckpt = str(Path(args.drive_dir) / "checkpoints" / f"finetune_spk_{args.target_speaker_id}.pt")
    cmd = [
        sys.executable, "-m", "frankenstein_engine.finetune_new_voice",
        "--base-ckpt", base_ckpt,
        "--new-manifest", new_manifest,
        "--out-ckpt", out_ckpt,
        "--target-speaker-id", str(args.target_speaker_id),
        "--init-from", str(args.init_from),
        "--steps", str(args.max_steps),
        "--batch-size", str(args.batch_size),
    ]
    _run(cmd)


def run_coqui(arch: str, args):
    if arch not in MUSEUM_MODELS:
        raise ValueError(f"Неизвестная архитектура Coqui: {arch}. Доступно: {list(MUSEUM_MODELS)}")
    try:
        import TTS  # noqa: F401
    except ImportError:
        print("[Coqui] Устанавливаем coqui-tts...")
        _run([sys.executable, "-m", "pip", "install", "-q", "coqui-tts"])

    runs_root = Path(args.drive_dir) / "museum_runs"
    arch_dir = runs_root / arch
    arch_dir.mkdir(parents=True, exist_ok=True)

    cfg = build_coqui_config(arch, args.data_root, str(runs_root))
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
    if existing_runs:
        print(f"[Coqui автоподхват] Продолжаем обучение из {existing_runs[0]}")
        _run([sys.executable, "-m", "TTS.bin.train_tts", "--continue_path", str(existing_runs[0])])
    else:
        _run([sys.executable, "-m", "TTS.bin.train_tts", "--config_path", str(cfg_path)])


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
    ds_root = Path(args.data_root)
    cfg_out = Path("/content/standalone_configs") if Path("/content").exists() else Path("standalone_configs")
    export_classic_filelists(ds_root, cfg_out)
    export_pwg_vocoder_config(cfg_out)

    legacy_root = Path("/content/legacy_repos") if Path("/content").exists() else Path("legacy_museum_repos")
    repo_dir = _ensure_legacy_repo(repo_key, legacy_root, args.fork_owner)

    run_out = Path(args.drive_dir) / "museum_runs" / f"legacy_{repo_key}"
    run_out.mkdir(parents=True, exist_ok=True)

    # Обновляем путь вывода в общем конфиге под Google Drive
    cfg_file = cfg_out / "vits_glow_canonical.json"
    cfg_data = json.loads(cfg_file.read_text(encoding="utf-8"))
    cfg_data["train"]["batch_size"] = min(args.batch_size, 16)
    local_cfg = run_out / "canonical_config.json"
    local_cfg.write_text(json.dumps(cfg_data, ensure_ascii=False, indent=2), encoding="utf-8")

    if repo_key == "vits_orig":
        _run([sys.executable, "train_ms.py", "-c", str(local_cfg), "-m", str(run_out)], cwd=repo_dir)
    elif repo_key == "glow_tts":
        _run([sys.executable, "train.py", "-c", str(local_cfg), "-m", str(run_out)], cwd=repo_dir)
    elif repo_key == "tacotron2_nvidia":
        hparams = (
            f"training_files={cfg_out / 'train_single_denis.txt'},"
            f"validation_files={cfg_out / 'val_single_denis.txt'},"
            f"batch_size={min(args.batch_size, 16)},iters_per_checkpoint={args.save_every}"
        )
        _run([
            sys.executable, "train.py",
            f"--output_directory={run_out}",
            f"--log_directory={run_out / 'logs'}",
            f"--hparams={hparams}",
        ], cwd=repo_dir)
    elif repo_key == "hifi_gan":
        _run([
            sys.executable, "train.py",
            "--input_training_file", str(cfg_out / "train_single_denis.txt"),
            "--input_validation_file", str(cfg_out / "val_single_denis.txt"),
            "--checkpoint_path", str(run_out),
        ], cwd=repo_dir)
    elif repo_key == "forward_tacotron":
        print(f"[INFO] Репо {repo_key} склонировано и пропатчено в {repo_dir}.")
        print("Запусти препроцессинг и обучение внутри папки:")
        print(f"  cd {repo_dir} && python3 preprocess.py && python3 train_forward.py")


def run_modern_standalone(target: str, args):
    ds_root = Path(args.data_root)
    cfg_out = Path("/content/standalone_configs") if Path("/content").exists() else Path("standalone_configs")
    export_classic_filelists(ds_root, cfg_out)
    export_piper_metadata(ds_root, cfg_out)

    legacy_root = Path("/content/legacy_repos") if Path("/content").exists() else Path("legacy_museum_repos")
    repo_dir = _ensure_legacy_repo(target, legacy_root)
    run_out = Path(args.drive_dir) / "museum_runs" / target
    run_out.mkdir(parents=True, exist_ok=True)

    if target == "piper":
        print(f"[Piper] Метаданные готовы: {cfg_out / 'metadata_piper_multispeaker.csv'}")
        print("Устанавливаем piper1-gpl и запускаем обучение (для старта с чекпоинта передай --resume_from_checkpoint):")
        _run([sys.executable, "-m", "pip", "install", "-q", "-e", str(repo_dir)])
        print(f"[ГОТОВО] Окружение Piper собрано. Запускай python3 -m piper.train ... (папка выходов: {run_out})")
    elif target == "matcha_tts":
        _run([sys.executable, "-m", "pip", "install", "-q", "-e", str(repo_dir)])
        print(f"[Matcha-TTS] Списки готовы в {cfg_out / 'train_multispeaker_ipa.txt'}. Папка выходов: {run_out}")


def main():
    ap = argparse.ArgumentParser(description="Единый лаунчер обучения любого выбранного движка TTS")
    ap.add_argument("--engine", default="frankenstein", choices=AVAILABLE_ENGINES)
    ap.add_argument("--drive-dir", default="/content/drive/MyDrive/tts_frankenstein")
    ap.add_argument("--data-root", default="/content/local_data/dataset")
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--max-steps", type=int, default=80000)
    ap.add_argument("--warmup-steps", type=int, default=2000)
    ap.add_argument("--warmup-speaker-id", type=int, default=1)
    ap.add_argument("--flow-start-step", type=int, default=3000)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--fork-owner", default="", help="GitHub логин для клонирования своих форков (например, notoladik)")
    # Параметры быстрого файнтюна нового голоса
    ap.add_argument("--base-ckpt", default="")
    ap.add_argument("--new-manifest", default="")
    ap.add_argument("--target-speaker-id", type=int, default=2)
    ap.add_argument("--init-from", type=int, default=0)
    args = ap.parse_args()

    eng = args.engine
    if eng == "frankenstein":
        run_frankenstein(args)
    elif eng == "frankenstein_finetune":
        run_frankenstein_finetune(args)
    elif eng.startswith("coqui:"):
        run_coqui(eng.split(":", 1)[1], args)
    elif eng.startswith("legacy:"):
        run_legacy(eng.split(":", 1)[1], args)
    elif eng in ("piper", "matcha_tts"):
        run_modern_standalone(eng, args)


if __name__ == "__main__":
    main()
