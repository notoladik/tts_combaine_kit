#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
smoke_test_engines.py — Единый дымовой тест движков TTS и вокодеров комбайна.

Примеры:
  python -m museum_harness.smoke_test_engines --group builtin
  python -m museum_harness.smoke_test_engines --group coqui
  python -m museum_harness.smoke_test_engines --group legacy --timeout 300
  python -m museum_harness.smoke_test_engines --group all --report smoke_report.json
  python -m museum_harness.smoke_test_engines --engines frankenstein_v2,vocoder:vocos
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from frankenstein_engine.config import AUDIO_PROFILES
from frankenstein_engine.frontend_ru import text_to_phonemes_and_ids
from museum_harness.autopatch_legacy_repos import _patch_multiline_stft, patch_python_text
from museum_harness.coqui_museum_runner import (
    MUSEUM_MODELS,
    MUSEUM_VOCODERS,
    build_coqui_config,
    build_coqui_vocoder_config,
)
from museum_harness.train_engine import AVAILABLE_ENGINES

NATIVE_ENGINES = [
    "frankenstein",
    "frankenstein_finetune",
    "frankenstein_v2",
    "frankenstein_v2_finetune",
]
MUSEUM_ENGINES = [e for e in AVAILABLE_ENGINES if e.startswith("museum:")]
VOCODER_ENGINES = [e for e in AVAILABLE_ENGINES if e.startswith("vocoder:")]
COQUI_ENGINES = [e for e in AVAILABLE_ENGINES if e.startswith(("coqui:", "coqui_vocoder:"))]
LEGACY_ENGINES = [e for e in AVAILABLE_ENGINES if e.startswith("legacy:")]
MODERN_ENGINES = [e for e in AVAILABLE_ENGINES if e in ("matcha_tts", "piper")]

SAMPLE_TEXTS = [
    (0, 145.0, "neutral", "Привет, это первая тестовая фраза для проверки первого голоса."),
    (0, 160.0, "happy", "Сегодня хорошая погода и система работает ровно и чисто."),
    (0, 138.0, "sad", "Иногда проверка занимает чуть больше времени, но это нормально."),
    (0, 152.0, "neutral", "Четвёртая короткая проверочная строка для валидации диктора."),
    (1, 225.0, "happy", "Здравствуйте, второй диктор тоже готов к тестовому обучению."),
    (1, 240.0, "angry", "Ну сколько можно ждать, давай проверим этот движок прямо сейчас!"),
    (1, 215.0, "sad", "Аккуратная тестовая запись второго голоса для проверки качества."),
    (1, 232.0, "neutral", "Финальная проверочная фраза второго спикера в тестовом наборе."),
]


def _make_synthetic_dataset(ds_dir: Path, sr: int) -> None:
    wavs_dir = ds_dir / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)
    dur_sec = 1.5
    t = np.linspace(0.0, dur_sec, int(sr * dur_sec), endpoint=False, dtype=np.float32)

    all_rows: List[Dict] = []
    train_rows: List[Dict] = []
    val_rows: List[Dict] = []
    coqui_lines = ["audio_file|text|speaker_name"]

    for idx, (spk, f0_hz, emo, txt) in enumerate(SAMPLE_TEXTS):
        rel = f"wavs/utt_{idx:03d}.wav"
        # Чистая смесь основного тона и обертонов + плавный fade по краям
        sig = (
            0.18 * np.sin(2.0 * np.pi * f0_hz * t)
            + 0.08 * np.sin(2.0 * np.pi * (2.0 * f0_hz) * t)
            + 0.04 * np.sin(2.0 * np.pi * (3.0 * f0_hz) * t)
        ).astype(np.float32)
        fade = min(len(sig) // 10, int(0.03 * sr))
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        sig[:fade] *= ramp
        sig[-fade:] *= ramp[::-1]
        sf.write(str(ds_dir / rel), sig, sr, subtype="PCM_16")

        ph_str, pids, lids = text_to_phonemes_and_ids(txt)
        row = {
            "id": f"utt_{idx:03d}",
            "wav": rel,
            "text": txt,
            "raw_text": txt,
            "phonemes": ph_str,
            "phoneme_ids": pids,
            "lang_ids": lids,
            "speaker_id": spk,
            "speaker_name": f"spk{spk}",
            "prosody_id": spk,
            "bw_id": 1,
            "emotion": emo,
            "sr": sr,
            "duration": dur_sec,
        }
        all_rows.append(row)
        coqui_lines.append(f"{rel}|{txt.replace('|', ' ')}|spk{spk}")
        if idx in (3, 7):
            val_rows.append(row)
        else:
            train_rows.append(row)

    def _write_jsonl(path: Path, rows: List[Dict]) -> None:
        path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    _write_jsonl(ds_dir / "train_manifest.jsonl", train_rows)
    _write_jsonl(ds_dir / "val_manifest.jsonl", val_rows)
    _write_jsonl(ds_dir / "manifest.jsonl", all_rows)
    # Для файнтюн-движков (используют latest_uploaded_manifest.jsonl)
    _write_jsonl(ds_dir / "latest_uploaded_manifest.jsonl", [r for r in train_rows if r["speaker_id"] == 1][:2])
    (ds_dir / "metadata_coqui.csv").write_text("\n".join(coqui_lines) + "\n", encoding="utf-8")
    speakers = {
        "0": {"name": "spk0", "speaker_id": 0, "prosody_id": 0, "bw_id": 1},
        "1": {"name": "spk1", "speaker_id": 1, "prosody_id": 1, "bw_id": 1},
    }
    (ds_dir / "speakers.json").write_text(json.dumps(speakers, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


_CARET_LINE_RE = re.compile(r"^[~^ ]+$")


def _tail(text: str, lines: int = 8) -> str:
    raw = text or ""
    # Отрезаем внешний traceback от train_engine.py / CalledProcessError, чтобы показать реальную внутреннюю ошибку
    tb_marker = "Traceback (most recent call last):"
    tb_positions = [m.start() for m in re.finditer(re.escape(tb_marker), raw)]
    for pos in reversed(tb_positions):
        chunk = raw[pos:]
        if "train_engine.py" in chunk or "subprocess.CalledProcessError" in chunk:
            before = raw[:pos].strip()
            if before:
                raw = before
                break
    items = [
        ln.strip()
        for ln in raw.splitlines()
        if ln.strip() and not _CARET_LINE_RE.fullmatch(ln)
    ]
    return " | ".join(items[-lines:])[:500]


def _timeout_info_detail(exc: subprocess.TimeoutExpired, timeout: int) -> Tuple[str, str]:
    def _dec(val) -> str:
        if val is None:
            return ""
        if isinstance(val, bytes):
            return val.decode("utf-8", errors="replace")
        return str(val)

    out_s = _dec(exc.stdout)
    err_s = _dec(exc.stderr)
    snippet = _tail(out_s or err_s, lines=3)
    info = f"timeout {timeout}s" + (f" | {snippet}" if snippet else "")
    detail = (
        "--- TIMEOUT STDERR (tail) ---\n" + err_s[-2000:]
        + "\n--- TIMEOUT STDOUT (tail) ---\n" + out_s[-2000:]
    )
    return info, detail


def _run_coqui_cfg_check(ds_dir: Path, tmp_drive: Path, audio_profile: str) -> Tuple[str, float, str]:
    t0 = time.perf_counter()
    try:
        out_root = tmp_drive / "coqui_cfg_check"
        for arch in MUSEUM_MODELS:
            cfg = build_coqui_config(arch, str(ds_dir), str(out_root), audio_profile=audio_profile)
            json.dumps(cfg, ensure_ascii=False)
            ts = cfg.get("test_sentences")
            assert isinstance(ts, list) and len(ts) >= 1 and all(len(s) >= 20 for s in ts), f"{arch}: bad test_sentences={ts}"
            if arch == "fast_pitch":
                assert cfg.get("f0_cache_path"), "fast_pitch: f0_cache_path missing"
                assert cfg.get("energy_cache_path"), "fast_pitch: energy_cache_path missing"
            if arch == "overflow":
                assert cfg.get("mel_statistics_parameter_path"), "overflow: mel_statistics_parameter_path missing"
        for voc in MUSEUM_VOCODERS:
            vcfg = build_coqui_vocoder_config(voc, str(ds_dir), str(out_root), audio_profile=audio_profile)
            json.dumps(vcfg, ensure_ascii=False)
        n_total = len(MUSEUM_MODELS) + len(MUSEUM_VOCODERS)
        return "PASS", time.perf_counter() - t0, f"{n_total}/{n_total} configs valid"
    except Exception as exc:
        return "FAIL", time.perf_counter() - t0, str(exc)


def _run_patcher_check() -> Tuple[str, float, str]:
    t0 = time.perf_counter()
    try:
        # 1. Многострочный torch.stft с хвостовой запятой
        s1 = "spec = torch.stft(\n    y,\n    n_fft,\n    hop_length=256,\n    normalized=False,\n)\n"
        p1 = _patch_multiline_stft(s1)
        ast.parse(p1)
        assert "return_complex=True" in p1 and "torch.view_as_real(" in p1

        # 2. Автопочинка битой двойной запятой
        s2 = "spec = torch.view_as_real(torch.stft(\n    y,\n    n_fft,\n    normalized=False,\n, return_complex=True))\n"
        p2 = _patch_multiline_stft(s2)
        ast.parse(p2)
        assert ",\n, return_complex=True" not in p2

        # 3. Grad-TTS tostring_rgb + np.fromstring
        s3 = "data = np.fromstring(fig.canvas.tostring_rgb(), dtype=np.uint8, sep='')\n"
        p3 = patch_python_text(s3)
        ast.parse(p3)
        assert "tostring_rgb" not in p3 and "fromstring" not in p3

        # 4. np.float / np.int, librosa.filters.mel, MASTER_PORT
        s4 = (
            "x = np.float(1)\n"
            "y = np.int(2)\n"
            "m = librosa.filters.mel(22050, 1024, 80, 0, 8000)\n"
            "os.environ['MASTER_PORT'] = '80000'\n"
        )
        p4 = patch_python_text(s4)
        ast.parse(p4)
        assert "np.float64" in p4 and "sr=22050" in p4 and "29501" in p4

        return "PASS", time.perf_counter() - t0, "4/4 patcher checks OK"
    except Exception as exc:
        return "FAIL", time.perf_counter() - t0, str(exc)


def _run_coqui_engine(eng: str, ds_dir: Path, drive_dir: Path, audio_profile: str, batch_size: int, timeout: int) -> Tuple[str, float, str, str]:
    t0 = time.perf_counter()
    if importlib.util.find_spec("TTS") is None:
        return "SKIP", 0.0, "coqui-tts не установлен", ""
    kind, key = eng.split(":", 1)
    out_dir = drive_dir / "museum_runs" / eng.replace(":", "_")
    out_dir.mkdir(parents=True, exist_ok=True)
    if kind == "coqui":
        cfg = build_coqui_config(key, str(ds_dir), str(out_dir.parent), audio_profile=audio_profile)
        cfg["output_path"] = str(out_dir)
        cfg["epochs"] = 1
        cfg["batch_size"] = min(2, batch_size)
        cfg["save_step"] = 2
        cfg["eval_split_size"] = 0.25
        cfg["mixed_precision"] = False
        if isinstance(cfg.get("test_sentences"), list) and len(cfg["test_sentences"]) > 1:
            cfg["test_sentences"] = cfg["test_sentences"][:1]
        if "tacotron" in key:
            cfg["max_decoder_steps"] = 50
        if key == "fast_pitch":
            for ck, stats_file in (("f0_cache_path", "pitch_stats.npy"), ("energy_cache_path", "energy_stats.npy")):
                cp = cfg.get(ck)
                if cp:
                    p_dir = Path(cp)
                    p_dir.parent.mkdir(parents=True, exist_ok=True)
                    if p_dir.exists() and not (p_dir / stats_file).is_file():
                        shutil.rmtree(p_dir, ignore_errors=True)
        cfg_p = out_dir / "smoke_config.json"
        cfg_p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        cmd = [sys.executable, "-m", "TTS.bin.train_tts", "--config_path", str(cfg_p)]
    else:
        cfg = build_coqui_vocoder_config(key, str(ds_dir), str(out_dir.parent), audio_profile=audio_profile)
        cfg["output_path"] = str(out_dir)
        cfg["epochs"] = 1
        cfg["batch_size"] = min(2, batch_size)
        cfg["save_step"] = 2
        cfg["eval_split_size"] = 0.25
        cfg["mixed_precision"] = False
        cfg_p = out_dir / "smoke_vocoder_config.json"
        cfg_p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        cmd = [sys.executable, "-m", "TTS.bin.train_vocoder", "--config_path", str(cfg_p)]
    try:
        res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=timeout)
        if res.returncode != 0:
            detail = (
                "--- STDERR (tail) ---\n" + (res.stderr or "")[-2500:]
                + "\n--- STDOUT (tail) ---\n" + (res.stdout or "")[-1000:]
            )
            return "FAIL", time.perf_counter() - t0, _tail(res.stderr or res.stdout), detail
        return "PASS", time.perf_counter() - t0, "exit 0", ""
    except subprocess.TimeoutExpired as exc:
        info, detail = _timeout_info_detail(exc, timeout)
        return "FAIL", time.perf_counter() - t0, info, detail


def _cleanup_engine_artifacts(drive_dir: Path, keep_base_v1: bool, keep_base_v2: bool) -> None:
    """Удаляет тяжёлые чекпоинты завершённых тестов, чтобы не переполнить диск."""
    if not keep_base_v1:
        shutil.rmtree(drive_dir / "checkpoints", ignore_errors=True)
    m_runs = drive_dir / "museum_runs"
    if m_runs.is_dir():
        for sub in list(m_runs.iterdir()):
            if keep_base_v2 and sub.name == "frankenstein_v2":
                continue
            shutil.rmtree(sub, ignore_errors=True)
    shutil.rmtree(drive_dir / "vocoders", ignore_errors=True)


def _run_train_engine(
    eng: str,
    ds_dir: Path,
    drive_dir: Path,
    audio_profile: str,
    steps: int,
    batch_size: int,
    timeout: int,
) -> Tuple[str, float, str, str]:
    t0 = time.perf_counter()
    before_pts = set(drive_dir.rglob("*.pt"))
    is_ft = eng in ("frankenstein_finetune", "frankenstein_v2_finetune")
    cmd = [
        sys.executable, "-m", "museum_harness.train_engine",
        "--engine", eng,
        "--drive-dir", str(drive_dir),
        "--data-root", str(ds_dir),
        "--audio-profile", audio_profile,
        "--batch-size", str(batch_size),
        "--max-steps", str(steps),
        "--eval-every", str(steps),
        "--save-every", str(steps),
        "--warmup-steps", "0",
        "--lr-warmup-steps", "0",
        "--flow-start-step", "0",
        "--start-from", "fresh",
    ]
    if is_ft:
        cmd.extend(["--target-speaker-id", "5"])
    try:
        res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=timeout)
        dt = time.perf_counter() - t0
        if res.returncode != 0:
            detail = (
                "--- STDERR (tail) ---\n" + (res.stderr or "")[-2500:]
                + "\n--- STDOUT (tail) ---\n" + (res.stdout or "")[-1000:]
            )
            return "FAIL", dt, _tail(res.stderr or res.stdout), detail
        after_pts = set(drive_dir.rglob("*.pt"))
        new_pts = after_pts - before_pts
        if eng in NATIVE_ENGINES + MUSEUM_ENGINES + VOCODER_ENGINES and not new_pts:
            return "FAIL", dt, "no .pt checkpoint saved", ""
        info = f"{len(new_pts)} ckpt(s)" if new_pts else "exit 0"
        return "PASS", dt, info, ""
    except subprocess.TimeoutExpired as exc:
        info, detail = _timeout_info_detail(exc, timeout)
        return "FAIL", time.perf_counter() - t0, info, detail


def main() -> None:
    ap = argparse.ArgumentParser(description="Дымовые тесты движков TTS комбайна (ПК и Colab)")
    ap.add_argument(
        "--group",
        default="builtin",
        choices=["builtin", "native", "museum", "vocoder", "coqui", "legacy", "modern", "all"],
    )
    ap.add_argument("--engines", default="", help="Список движков через запятую (переопределяет --group)")
    ap.add_argument("--audio-profile", default="22k_80mel", choices=list(AUDIO_PROFILES.keys()))
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--report", default="", help="Путь для сохранения JSON-отчёта")
    args = ap.parse_args()

    sr = int(AUDIO_PROFILES[args.audio_profile]["sample_rate"])
    results: List[Dict] = []

    if args.engines.strip():
        targets = [x.strip() for x in args.engines.split(",") if x.strip()]
        run_cfg_check = False
        run_patcher = False
    elif args.group == "builtin":
        targets = list(NATIVE_ENGINES + MUSEUM_ENGINES + VOCODER_ENGINES)
        run_cfg_check = True
        run_patcher = True
    elif args.group == "native":
        targets = list(NATIVE_ENGINES)
        run_cfg_check = run_patcher = False
    elif args.group == "museum":
        targets = list(MUSEUM_ENGINES)
        run_cfg_check = run_patcher = False
    elif args.group == "vocoder":
        targets = list(VOCODER_ENGINES)
        run_cfg_check = run_patcher = False
    elif args.group == "coqui":
        targets = list(COQUI_ENGINES)
        run_cfg_check = True
        run_patcher = False
    elif args.group == "legacy":
        targets = list(LEGACY_ENGINES)
        run_cfg_check = False
        run_patcher = True
    elif args.group == "modern":
        targets = list(MODERN_ENGINES)
        run_cfg_check = run_patcher = False
    else:  # all
        targets = list(NATIVE_ENGINES + MUSEUM_ENGINES + VOCODER_ENGINES + COQUI_ENGINES + LEGACY_ENGINES + MODERN_ENGINES)
        run_cfg_check = True
        run_patcher = True

    # Гарантируем порядок: база раньше файнтюна
    if "frankenstein_finetune" in targets and "frankenstein" in targets:
        if targets.index("frankenstein_finetune") < targets.index("frankenstein"):
            targets.remove("frankenstein")
            targets.insert(targets.index("frankenstein_finetune"), "frankenstein")
    if "frankenstein_v2_finetune" in targets and "frankenstein_v2" in targets:
        if targets.index("frankenstein_v2_finetune") < targets.index("frankenstein_v2"):
            targets.remove("frankenstein_v2")
            targets.insert(targets.index("frankenstein_v2_finetune"), "frankenstein_v2")

    with tempfile.TemporaryDirectory(prefix="tts_smoke_") as td:
        root = Path(td)
        ds_dir = root / "dataset"
        drive_dir = root / "drive"
        drive_dir.mkdir(parents=True, exist_ok=True)
        print(f"[SMOKE] Создаём мини-датасет ({args.audio_profile}, {sr} Гц, 8 клипов)...", flush=True)
        _make_synthetic_dataset(ds_dir, sr)

        if run_patcher:
            st, dt, info = _run_patcher_check()
            results.append({"target": "check:legacy_patcher", "status": st, "sec": round(dt, 2), "info": info})
            print(f"  [{st}] check:legacy_patcher ({dt:.1f}s) {info}", flush=True)

        if run_cfg_check:
            st, dt, info = _run_coqui_cfg_check(ds_dir, drive_dir, args.audio_profile)
            results.append({"target": "check:coqui_configs", "status": st, "sec": round(dt, 2), "info": info})
            print(f"  [{st}] check:coqui_configs ({dt:.1f}s) {info}", flush=True)

        need_v1_base = "frankenstein_finetune" in targets
        need_v2_base = "frankenstein_v2_finetune" in targets
        for ti, eng in enumerate(targets):
            if eng.startswith(("coqui:", "coqui_vocoder:")):
                st, dt, info, detail = _run_coqui_engine(eng, ds_dir, drive_dir, args.audio_profile, args.batch_size, args.timeout)
            else:
                st, dt, info, detail = _run_train_engine(eng, ds_dir, drive_dir, args.audio_profile, args.steps, args.batch_size, args.timeout)
            entry = {"target": eng, "status": st, "sec": round(dt, 2), "info": info}
            if detail:
                entry["detail"] = detail
            results.append(entry)
            print(f"  [{st}] {eng} ({dt:.1f}s) {info}", flush=True)
            rem = targets[ti + 1 :]
            _cleanup_engine_artifacts(
                drive_dir,
                keep_base_v1=(need_v1_base and "frankenstein_finetune" in rem),
                keep_base_v2=(need_v2_base and "frankenstein_v2_finetune" in rem),
            )

    print("\n" + f"{'TARGET':32s} | {'STATUS':6s} | {'SEC':6s} | INFO")
    print("-" * 88)
    for r in results:
        print(f"{r['target']:32s} | {r['status']:6s} | {r['sec']:6.1f} | {r['info']}")

    n_pass = sum(1 for r in results if r["status"] == "PASS")
    n_fail = sum(1 for r in results if r["status"] == "FAIL")
    n_skip = sum(1 for r in results if r["status"] == "SKIP")
    print("-" * 88)
    print(f"TOTAL: PASS={n_pass}, FAIL={n_fail}, SKIP={n_skip}")

    if args.report:
        Path(args.report).write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    sys.exit(1 if n_fail > 0 else 0)


if __name__ == "__main__":
    main()
