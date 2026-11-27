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
from museum_harness.coqui_museum_runner import (
    MUSEUM_MODELS,
    MUSEUM_VOCODERS,
    build_coqui_config,
    build_coqui_vocoder_config,
)
from frankenstein_engine.config import VOCAB_SYMBOLS
from museum_harness.standalone_runners import (
    export_classic_filelists,
    export_piper_metadata,
    export_pwg_vocoder_config,
)
from museum_harness.autopatch_legacy_repos import LEGACY_REPOS, FORK_REPO_NAMES, patch_repo_dir


AVAILABLE_ENGINES = [
    "frankenstein",
    "frankenstein_finetune",
    "museum:dc_tts",
    "museum:tacotron2",
    "museum:forward_tacotron",
    "vocoder:vocos",
    "vocoder:hifigan_v1",
    "vocoder:hifigan_v2",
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


def _run(cmd, cwd=None):
    print(f"[CMD] {' '.join(str(x) for x in cmd)}")
    subprocess.run([str(x) for x in cmd], cwd=str(cwd) if cwd else None, check=True)


def run_frankenstein(args):
    cmd = [
        sys.executable, "-m", "frankenstein_engine.train",
        "--data-root", args.data_root,
        "--ckpt-dir", str(Path(args.drive_dir) / "checkpoints"),
        "--batch-size", str(args.batch_size),
        "--lr", str(args.lr),
        "--start-from", args.start_from,
        "--max-steps", str(args.max_steps),
        "--nikolai-warmup-steps", str(args.warmup_steps),
        "--warmup-speaker-id", str(args.warmup_speaker_id),
        "--flow-start-step", str(args.flow_start_step),
        "--save-every", str(args.save_every),
        "--eval-every", str(args.eval_every),
    ]
    if args.scale_lr_by_batch:
        cmd.append("--scale-lr-by-batch")
    if args.lr_decay:
        cmd.extend(["--lr-decay", "--lr-decay-horizon", str(args.lr_decay_horizon)])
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


def run_coqui_vocoder(voc_key: str, args):
    if voc_key not in MUSEUM_VOCODERS:
        raise ValueError(f"Неизвестный вокодер Coqui: {voc_key}. Доступно: {list(MUSEUM_VOCODERS)}")
    try:
        import TTS  # noqa: F401
    except ImportError:
        print("[Coqui] Устанавливаем coqui-tts...")
        _run([sys.executable, "-m", "pip", "install", "-q", "coqui-tts"])

    runs_root = Path(args.drive_dir) / "museum_runs"
    voc_dir = runs_root / f"vocoder_{voc_key}"
    voc_dir.mkdir(parents=True, exist_ok=True)

    cfg = build_coqui_vocoder_config(voc_key, args.data_root, str(runs_root))
    cfg["batch_size"] = min(args.batch_size, 32)
    cfg["save_step"] = args.save_every
    cfg_path = voc_dir / "vocoder_config_generated.json"
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    existing_runs = sorted(
        [p for p in voc_dir.iterdir() if p.is_dir() and (p / "config.json").exists()],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if existing_runs:
        print(f"[Coqui Vocoder автоподхват] Продолжаем из {existing_runs[0]}")
        _run([sys.executable, "-m", "TTS.bin.train_vocoder", "--continue_path", str(existing_runs[0])])
    else:
        _run([sys.executable, "-m", "TTS.bin.train_vocoder", "--config_path", str(cfg_path)])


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

    spk_tag = args.legacy_speaker if args.legacy_speaker in ("denis", "nikolai") else "denis"
    if repo_key == "vits_orig":
        _run([sys.executable, "train_ms.py", "-c", str(local_cfg), "-m", str(run_out)], cwd=repo_dir)
    elif repo_key == "glow_tts":
        _run([sys.executable, "train.py", "-c", str(local_cfg), "-m", str(run_out)], cwd=repo_dir)
    elif repo_key == "tacotron2_nvidia":
        # Патчим английский ARPAbet-словарь NVIDIA/tacotron2 под наш канонический IPA-алфавит (140 символов)
        sym_file = repo_dir / "text" / "symbols.py"
        if sym_file.exists():
            chars_only = [s for s in VOCAB_SYMBOLS if len(s) == 1]
            sym_file.write_text(
                f"symbols = {chars_only!r}\n",
                encoding="utf-8",
            )
        hparams = (
            f"training_files={cfg_out / f'train_single_{spk_tag}.txt'},"
            f"validation_files={cfg_out / f'val_single_{spk_tag}.txt'},"
            f"text_cleaners=['basic_cleaners'],"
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
        _run([sys.executable, "-m", "pip", "install", "-q", "-e", str(repo_dir)])
        pwg_wavs_train = [line.split("|", 1)[0] for line in (cfg_out / "train_multispeaker_ipa.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
        pwg_wavs_val = [line.split("|", 1)[0] for line in (cfg_out / "val_multispeaker_ipa.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
        (run_out / "train_wavs.scp").write_text("\n".join(f"{Path(p).stem} {p}" for p in pwg_wavs_train) + "\n", encoding="utf-8")
        (run_out / "val_wavs.scp").write_text("\n".join(f"{Path(p).stem} {p}" for p in pwg_wavs_val) + "\n", encoding="utf-8")
        arch_yaml_candidates = list((repo_dir / "egs").rglob(f"*{args.vocoder_arch}*.yaml"))
        cfg_yaml = arch_yaml_candidates[0] if arch_yaml_candidates else (cfg_out / "pwg_canonical_audio.yaml")
        dump_dir = Path("/content/pwg_dump") if Path("/content").exists() else (run_out / "dump")
        _run([
            "parallel-wavegan-preprocess",
            "--config", str(cfg_yaml),
            "--scp", str(run_out / "train_wavs.scp"),
            "--dumpdir", str(dump_dir / "train"),
        ])
        _run([
            "parallel-wavegan-preprocess",
            "--config", str(cfg_yaml),
            "--scp", str(run_out / "val_wavs.scp"),
            "--dumpdir", str(dump_dir / "val"),
        ])
        _run([
            "parallel-wavegan-train",
            "--config", str(cfg_yaml),
            "--train-dumpdir", str(dump_dir / "train"),
            "--dev-dumpdir", str(dump_dir / "val"),
            "--outdir", str(run_out),
        ])
    elif repo_key == "dc_tts":
        rows = [l.split("|") for l in (cfg_out / f"train_single_{spk_tag}.txt").read_text(encoding="utf-8").splitlines() if "|" in l]
        transcript_lines = [f"{Path(w).name}|{txt}|{txt}" for w, txt in rows]
        (run_out / "transcript.csv").write_text("\n".join(transcript_lines) + "\n", encoding="utf-8")
        print(f"[DC-TTS] Репо пропатчено в {repo_dir}, transcript.csv готов в {run_out / 'transcript.csv'}.")
    elif repo_key == "forward_tacotron":
        print(f"[INFO] Репо {repo_key} склонировано и пропатчено в {repo_dir}.")
        print("Запусти препроцессинг и обучение внутри папки:")
        print(f"  cd {repo_dir} && python3 preprocess.py && python3 train_forward.py")
    else:
        print(f"[LEGACY READY] Репозиторий {repo_key} склонирован и пропатчен в {repo_dir}.")
        print(f"Канонические списки IPA лежат в {cfg_out}, папка под веса на Диске: {run_out}")


def run_museum_acoustic(arch: str, args):
    run_out = Path(args.drive_dir) / "museum_runs" / f"museum_{arch}"
    cmd = [
        sys.executable, "-m", "museum_engines.train_acoustic",
        "--arch", arch,
        "--data-root", args.data_root,
        "--ckpt-dir", str(run_out),
        "--batch-size", str(min(args.batch_size, 16)),
        "--lr", str(args.lr),
        "--start-from", args.start_from,
        "--max-steps", str(args.max_steps),
        "--warmup-steps", str(args.warmup_steps),
        "--warmup-speaker-id", str(args.warmup_speaker_id),
        "--save-every", str(args.save_every),
        "--eval-every", str(args.eval_every),
    ]
    if args.scale_lr_by_batch:
        cmd.append("--scale-lr-by-batch")
    if args.lr_decay:
        cmd.append("--lr-decay")
    _run(cmd)


def run_vocoder_train(arch: str, args):
    run_out = Path(args.drive_dir) / "museum_runs" / f"vocoder_{arch}"
    onnx_out = Path(args.drive_dir) / "vocoders" / f"{arch}_22k.onnx"
    cmd = [
        sys.executable, "-m", "museum_engines.train_vocoders",
        "--arch", arch,
        "--data-root", args.data_root,
        "--out-dir", str(run_out),
        "--onnx-out", str(onnx_out),
        "--batch-size", str(min(args.batch_size, 16)),
        "--lr", str(args.lr),
        "--max-steps", str(args.max_steps),
        "--save-every", str(args.save_every),
        "--eval-every", str(args.eval_every),
    ]
    _run(cmd)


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
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--scale-lr-by-batch", action="store_true")
    ap.add_argument("--lr-decay", action="store_true")
    ap.add_argument("--lr-decay-horizon", type=int, default=80000)
    ap.add_argument("--start-from", default="latest", choices=["latest", "best_val", "fresh"])
    ap.add_argument("--prepare-only", action="store_true", help="Только подготовить конфиги/репозитории без старта обучения")
    ap.add_argument("--max-steps", type=int, default=80000)
    ap.add_argument("--warmup-steps", type=int, default=2000)
    ap.add_argument("--warmup-speaker-id", type=int, default=1)
    ap.add_argument("--flow-start-step", type=int, default=3000)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--fork-owner", default="", help="GitHub логин для клонирования своих форков (например, notoladik)")
    ap.add_argument("--legacy-speaker", default="denis", choices=["denis", "nikolai"], help="Диктор для однодикторных legacy-моделей")
    ap.add_argument("--vocoder-arch", default="parallel_wavegan.v1", help="Вариант архитектуры для ParallelWaveGAN")
    # Параметры быстрого файнтюна нового голоса
    ap.add_argument("--base-ckpt", default="")
    ap.add_argument("--new-manifest", default="")
    ap.add_argument("--target-speaker-id", type=int, default=2)
    ap.add_argument("--init-from", type=int, default=0)
    args = ap.parse_args()

    eng = args.engine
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
