#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
colab_dataset_loader.py — Простой универсальный загрузчик датасетов для Colab-ноутбуков
(в стиле Uberduck: поддерживает и готовый `dataset_pack.tar`, и обычные `.zip`/`.7z`/`.tar`
архивы с `wavs/ + list.txt`, и папку `/content/UPLOAD_HERE`, и ссылки Google Drive / URL).
"""

import csv
import glob
import json
import shutil
import subprocess
import argparse
from pathlib import Path
from typing import List, Optional

from frankenstein_engine.frontend_ru import text_to_phonemes_and_ids
from museum_harness.infer_custom_text import maybe_auto_stress


def _find_transcript_file(folder: Path) -> Optional[Path]:
    cands = sorted(list(folder.rglob("*.txt")) + list(folder.rglob("*.csv")) + list(folder.rglob("*.tsv")))
    for c in cands:
        if c.name.startswith(("audit_", "prompts_")) or c.name == "metadata_coqui.csv":
            continue
        return c
    return None


def _parse_transcript_rows(txt_file: Path, base_dir: Path):
    rows = []
    raw_lines = txt_file.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    if not raw_lines:
        return rows
    sample = "\n".join(raw_lines[:10])
    delim = "|" if "|" in sample else ("\t" if "\t" in sample else ",")
    for row in csv.reader(raw_lines, delimiter=delim):
        if len(row) < 2:
            continue
        rel = row[0].strip()
        if rel.lower() in ("id", "audio", "file", "filename", "path"):
            continue
        txt = row[-1].strip()
        if not txt:
            continue
        wav_name = Path(rel).name
        if not wav_name.lower().endswith(".wav"):
            wav_name += ".wav"
        wav_cand = next(base_dir.rglob(wav_name), None)
        if wav_cand and wav_cand.exists():
            rows.append((wav_cand, txt))
    return rows


def _download_or_unpack_source(src: str, work_dl: Path, target_dir: Path):
    work_dl.mkdir(parents=True, exist_ok=True)
    target_dir.mkdir(parents=True, exist_ok=True)
    src = src.strip()
    local_cand = Path(src)
    if src.startswith("http"):
        if "drive.google.com" in src:
            import gdown
            gdown.download(src, output=str(work_dl) + "/", fuzzy=True, quiet=False)
        else:
            subprocess.run(["wget", "-q", src, "-P", str(work_dl)], check=True)
    elif local_cand.exists():
        if local_cand.is_dir():
            shutil.copytree(local_cand, target_dir, dirs_exist_ok=True)
            return
        shutil.copy(local_cand, work_dl / local_cand.name)
    elif src.startswith("/") or src.startswith("\\"):
        raise FileNotFoundError(f"Локальный путь датасета не найден: {src}")
    else:
        import gdown
        gdown.download(id=src, output=str(work_dl) + "/", quiet=False)

    items = list(work_dl.iterdir())
    if not items:
        return
    arc = items[0]
    if arc.is_file():
        if shutil.which("7z"):
            subprocess.run(["7z", "x", str(arc), f"-o{target_dir}", "-y"], stdout=subprocess.DEVNULL, check=True)
        else:
            shutil.unpack_archive(str(arc), str(target_dir))
        # Если внутри архива одна корневая папка — поднимаем её содержимое вверх
        sub = [x for x in target_dir.iterdir() if x.name not in ("__MACOSX", ".ipynb_checkpoints")]
        if len(sub) == 1 and sub[0].is_dir() and not _parse_simple_check(target_dir):
            for ch in list(sub[0].iterdir()):
                shutil.move(str(ch), str(target_dir / ch.name))
            sub[0].rmdir()


def _parse_simple_check(d: Path) -> bool:
    return any(d.glob("*.txt")) or any(d.glob("*.csv")) or (d / "wavs").exists()


def prepare_colab_dataset(
    ds_dir: Path,
    tar_path: Optional[Path] = None,
    unpack_tar: bool = True,
    extra_datasets: str = "",
    upload_dir: Optional[Path] = None,
    autofix_audio: bool = False,
    auto_stress: bool = True,
):
    ds_dir.mkdir(parents=True, exist_ok=True)
    local_root = ds_dir.parent

    if unpack_tar and tar_path is not None:
        if not tar_path.exists():
            raise FileNotFoundError(f"Не найден {tar_path}! Отключи UNPACK_DATASET или положи архив на Google Drive.")
        print(f"[TAR] Распаковка {tar_path}...")
        subprocess.run(["tar", "-xf", str(tar_path), "-C", str(local_root)], check=True)

    sources: List[str] = []
    for item in [x.strip() for x in (extra_datasets or "").split(",") if x.strip()]:
        if item.startswith("/"):
            sources.extend(sorted(glob.glob(item)))
        else:
            sources.append(item)

    if upload_dir is not None and upload_dir.exists():
        for p in sorted(upload_dir.iterdir(), key=lambda x: x.name):
            if not p.name.startswith("."):
                sources.append(str(p))

    if sources:
        dl_tmp = local_root / "_extra_dl"
        unp_tmp = local_root / "_extra_unpacked"
        shutil.rmtree(dl_tmp, ignore_errors=True)
        shutil.rmtree(unp_tmp, ignore_errors=True)

        spk_file = ds_dir / "speakers.json"
        spk_map = json.loads(spk_file.read_text(encoding="utf-8")) if spk_file.exists() else {}
        next_sid = max([int(v["speaker_id"]) for v in spk_map.values() if isinstance(v, dict) and "speaker_id" in v] or [-1]) + 1

        train_p = ds_dir / "train_manifest.jsonl"
        val_p = ds_dir / "val_manifest.jsonl"
        train_rows = [json.loads(l) for l in train_p.read_text(encoding="utf-8").splitlines() if l.strip()] if train_p.exists() else []
        val_rows = [json.loads(l) for l in val_p.read_text(encoding="utf-8").splitlines() if l.strip()] if val_p.exists() else []

        for idx, src in enumerate(sources):
            sub_dl = dl_tmp / f"src_{idx}"
            sub_ex = unp_tmp / f"spk_{next_sid}"
            _download_or_unpack_source(src, sub_dl, sub_ex)
            txt_f = _find_transcript_file(sub_ex)
            if not txt_f:
                print(f"[SKIP] В {src} не найден файл транскрипции (.txt/.csv)")
                continue

            pairs = _parse_transcript_rows(txt_f, sub_ex)
            if not pairs:
                print(f"[SKIP] В {src} не найдены пары WAV+текст")
                continue

            sid = next_sid
            next_sid += 1
            raw_stem = Path(src).stem if src.startswith("/") else f"spk_{sid}"
            spk_name = "".join(c if c.isalnum() or c == "_" else "_" for c in raw_stem.lower()).strip("_") or f"spk_{sid}"
            if spk_name in spk_map:
                spk_name = f"{spk_name}_{sid}"
            spk_map[spk_name] = {"speaker_id": sid, "prosody_id": sid, "bw_id": 1}

            (ds_dir / "wavs").mkdir(parents=True, exist_ok=True)
            added = 0
            for j, (wav_src, raw_txt) in enumerate(pairs, 1):
                dst_rel = f"wavs/{spk_name}_{j:05d}.wav"
                shutil.copy2(wav_src, ds_dir / dst_rel)
                txt_clean = maybe_auto_stress(raw_txt) if auto_stress else raw_txt
                ph_str, pids, lids = text_to_phonemes_and_ids(txt_clean)
                row = {
                    "id": f"{spk_name}_{j:05d}",
                    "wav": dst_rel,
                    "text": txt_clean,
                    "phonemes": ph_str,
                    "phoneme_ids": pids,
                    "lang_ids": lids,
                    "speaker_id": sid,
                    "prosody_id": sid,
                    "bw_id": 1,
                    "speaker_name": spk_name,
                }
                if added < 10:
                    val_rows.append(row)
                else:
                    train_rows.append(row)
                added += 1
            print(f"[OK] Добавлен спикер '{spk_name}' (id={sid}): {added} фраз")

        train_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
        val_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n", encoding="utf-8")
        spk_file.write_text(json.dumps(spk_map, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (ds_dir / "metadata_coqui.csv").write_text(
            "\n".join(f"{r['wav']}|{r['phonemes']}|{r.get('speaker_name', 'spk')}" for r in train_rows + val_rows) + "\n",
            encoding="utf-8",
        )
        shutil.rmtree(dl_tmp, ignore_errors=True)
        shutil.rmtree(unp_tmp, ignore_errors=True)

    if autofix_audio and (ds_dir / "wavs").exists():
        print("[AUTOFIX] Приведение WAV к 22050 Гц, моно, PCM_16 через ffmpeg...")
        for wp in sorted((ds_dir / "wavs").glob("*.wav")):
            fixed = wp.with_suffix(".fixed.wav")
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(wp), "-ac", "1", "-ar", "22050", "-c:a", "pcm_s16le", "-loglevel", "error", str(fixed)],
                check=True,
            )
            fixed.replace(wp)


def main():
    ap = argparse.ArgumentParser(description="Универсальный загрузчик датасетов для Colab")
    ap.add_argument("--ds-dir", default="/content/local_data/dataset")
    ap.add_argument("--tar-path", default="")
    ap.add_argument("--unpack-tar", action="store_true")
    ap.add_argument("--extra-datasets", default="")
    ap.add_argument("--upload-dir", default="/content/UPLOAD_HERE")
    ap.add_argument("--autofix-audio", action="store_true")
    ap.add_argument("--no-auto-stress", action="store_true")
    args = ap.parse_args()
    prepare_colab_dataset(
        ds_dir=Path(args.ds_dir),
        tar_path=Path(args.tar_path) if args.tar_path else None,
        unpack_tar=args.unpack_tar,
        extra_datasets=args.extra_datasets,
        upload_dir=Path(args.upload_dir) if args.upload_dir else None,
        autofix_audio=args.autofix_audio,
        auto_stress=not args.no_auto_stress,
    )


if __name__ == "__main__":
    main()
