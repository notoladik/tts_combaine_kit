#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
colab_dataset_loader.py — Простой универсальный загрузчик датасетов для Colab-ноутбуков
(поддерживает готовый `dataset_pack.tar`, обычные `.zip`/`.7z`/`.tar` архивы с вырезками
44.1/48 кГц или микрофонными записями, папку `/content/UPLOAD_HERE` и ссылки Google Drive / URL).
Любое пользовательское аудио автоматически приводится к рабочему стандарту 22050 Гц, моно, PCM_16.
"""

import csv
import glob
import json
import math
import shutil
import subprocess
import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import soundfile as sf

from frankenstein_engine.frontend_ru import text_to_phonemes_and_ids
from museum_harness.infer_custom_text import maybe_auto_stress

AUDIO_EXTS = (".wav", ".flac", ".mp3", ".ogg", ".m4a", ".opus")
TARGET_SR = 22050
MIN_DUR_SEC = 0.50
MAX_DUR_SEC = 11.50


def _discover_audio_text_pairs(folder: Path) -> List[Tuple[Path, str]]:
    """
    Находит пары (аудиофайл, текст) в любом из трёх форматов:
    1) manifest.jsonl
    2) таблица metadata.csv / list.txt (с разделителем |, TAB или ,)
    3) попарные файлы 0001.wav (.mp3/.flac) + 0001.txt
    """
    # 1. Готовый manifest.jsonl
    for mf in sorted(folder.rglob("manifest.jsonl")):
        pairs = []
        for line in mf.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            rel = rec.get("wav", "")
            txt = str(rec.get("text", "")).strip()
            if not rel or not txt:
                continue
            cand = mf.parent / rel
            if not cand.exists():
                cand = next(folder.rglob(Path(rel).name), None)
            if cand and cand.exists():
                pairs.append((cand, txt))
        if pairs:
            return pairs

    # 2. Таблицы (.csv / .tsv / .txt с разделителем | или \t, либо metadata*.csv)
    audio_index = {}
    for ext in AUDIO_EXTS:
        for ap in folder.rglob(f"*{ext}"):
            audio_index.setdefault(ap.name.lower(), ap)
            audio_index.setdefault(ap.stem.lower(), ap)

    table_cands = sorted(
        list(folder.rglob("*.csv")) + list(folder.rglob("*.tsv")) + list(folder.rglob("*.txt"))
    )
    for tc in table_cands:
        if tc.name.startswith(("audit_", "prompts")) or tc.name == "metadata_coqui.csv":
            continue
        # Пропускаем одиночный 0001.txt, если рядом лежит одноимённый аудиофайл
        if tc.suffix.lower() == ".txt" and any(tc.with_suffix(ext).exists() for ext in AUDIO_EXTS):
            continue
        raw_lines = tc.read_text(encoding="utf-8-sig", errors="replace").splitlines()
        if not raw_lines:
            continue
        sample = "\n".join(raw_lines[:15])
        if "|" in sample:
            delim = "|"
        elif "\t" in sample:
            delim = "\t"
        elif tc.suffix.lower() == ".csv" and "," in sample:
            delim = ","
        else:
            continue

        pairs = []
        for row in csv.reader(raw_lines, delimiter=delim):
            if len(row) < 2:
                continue
            rel = row[0].strip()
            if rel.lower() in ("id", "audio", "file", "filename", "path"):
                continue
            # В 3-колоночном формате Uberduck (wav|text|speaker_id) текст лежит во 2-й колонке,
            # а в LJSpeech (id|raw_text|norm_text) — в последней нечисловой колонке.
            txt = row[1].strip() if (len(row) >= 3 and row[-1].strip().isdigit()) else row[-1].strip()
            if not txt:
                continue
            key_name = Path(rel).name.lower()
            key_stem = Path(rel).stem.lower()
            cand = audio_index.get(key_name) or audio_index.get(key_stem)
            if cand and cand.exists():
                pairs.append((cand, txt))
        if pairs:
            return pairs

    # 3. Попарные файлы 0001.wav + 0001.txt
    pairs = []
    for ext in AUDIO_EXTS:
        for ap in sorted(folder.rglob(f"*{ext}")):
            txt_p = ap.with_suffix(".txt")
            if txt_p.exists():
                txt = txt_p.read_text(encoding="utf-8-sig", errors="replace").strip()
                if txt:
                    pairs.append((ap, txt))
    return pairs


def _convert_and_clean_to_22k_wav(src_audio: Path, dst_wav: Path, target_sr: int = TARGET_SR) -> Optional[float]:
    """
    Принимает любой аудиофайл (44.1 / 48 / 24 / 16 кГц, стерео или моно, WAV/MP3/FLAC/OGG/M4A),
    аккуратно обрезает краевую тишину, нормализует громкость и сохраняет в target_sr (22050/24000/44100 Гц), моно, PCM_16.
    Возвращает итоговую длительность в секундах или None, если клип пустой / выходит за рамки длительности.
    """
    tmp_wav = dst_wav.with_suffix(".tmp_conv.wav")
    need_ffmpeg = src_audio.suffix.lower() != ".wav"
    if not need_ffmpeg:
        try:
            info = sf.info(str(src_audio))
            if info.samplerate != target_sr or info.channels != 1:
                need_ffmpeg = True
        except Exception:
            need_ffmpeg = True

    read_target = src_audio
    if need_ffmpeg:
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(src_audio),
                "-ac", "1", "-ar", str(target_sr), "-c:a", "pcm_s16le",
                "-loglevel", "error", str(tmp_wav),
            ],
            check=True,
        )
        read_target = tmp_wav

    try:
        audio, sr = sf.read(str(read_target), dtype="float32")
    finally:
        if tmp_wav.exists():
            tmp_wav.unlink()

    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if len(audio) < int(MIN_DUR_SEC * sr):
        return None

    # Мягкая подрезка пустых хвостов по краям (оставляем естественные вдохи + 100/150 мс полей)
    audio = audio - float(np.mean(audio))
    thr = 10.0 ** (-42.0 / 20.0)
    active = np.where(np.abs(audio) > thr)[0]
    if len(active) == 0:
        return None
    core = audio[int(active[0]) : int(active[-1]) + 1].copy()

    fade_len = min(int(0.008 * sr), len(core) // 4)
    if fade_len > 4:
        ramp = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        core[:fade_len] *= ramp
        core[-fade_len:] *= ramp[::-1]

    rms = math.sqrt(float(np.mean(core ** 2)) + 1e-12)
    core = core * (0.1 / rms)
    peak = float(np.max(np.abs(core)))
    if peak > 0.891:
        core = core * (0.891 / peak)

    lead = np.zeros(int(sr * 0.10), dtype=np.float32)
    trail = np.zeros(int(sr * 0.15), dtype=np.float32)
    cleaned = np.concatenate([lead, core, trail])

    dur = len(cleaned) / float(sr)
    if dur < MIN_DUR_SEC or dur > MAX_DUR_SEC:
        return None

    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst_wav), cleaned, target_sr, subtype="PCM_16")
    return dur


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
        sub = [x for x in target_dir.iterdir() if x.name not in ("__MACOSX", ".ipynb_checkpoints")]
        if len(sub) == 1 and sub[0].is_dir() and not _parse_simple_check(target_dir):
            for ch in list(sub[0].iterdir()):
                shutil.move(str(ch), str(target_dir / ch.name))
            sub[0].rmdir()


def _parse_simple_check(d: Path) -> bool:
    return any(d.glob("*.txt")) or any(d.glob("*.csv")) or any(d.glob("*.jsonl")) or (d / "wavs").exists()


def prepare_colab_dataset(
    ds_dir: Path,
    tar_path: Optional[Path] = None,
    unpack_tar: bool = True,
    extra_datasets: str = "",
    upload_dir: Optional[Path] = None,
    autofix_audio: bool = True,
    auto_stress: bool = True,
    reset_on_change: bool = True,
    target_sr: Optional[int] = None,
):
    ds_dir.mkdir(parents=True, exist_ok=True)
    local_root = ds_dir.parent

    sources: List[str] = []
    for item in [x.strip() for x in (extra_datasets or "").split(",") if x.strip()]:
        if item.startswith("/"):
            matched = sorted(glob.glob(item))
            sources.extend(matched if matched else [item])
        else:
            sources.append(item)

    if upload_dir is not None and upload_dir.exists():
        for p in sorted(upload_dir.iterdir(), key=lambda x: x.name):
            if not p.name.startswith("."):
                sources.append(str(p))

    state_sig = {
        "unpack_tar": bool(unpack_tar and tar_path is not None and tar_path.exists()),
        "tar_name": tar_path.name if (unpack_tar and tar_path is not None and tar_path.exists()) else "",
        "tar_mtime": int(tar_path.stat().st_mtime) if (unpack_tar and tar_path is not None and tar_path.exists()) else 0,
        "target_sr": int(target_sr) if target_sr else 0,
        "sources": [
            f"{s}:{int(Path(s).stat().st_mtime)}:{Path(s).stat().st_size}" if Path(s).exists() else s
            for s in sources
        ],
    }
    state_file = ds_dir / ".dataset_state.json"
    if reset_on_change and state_file.exists():
        try:
            prev_sig = json.loads(state_file.read_text(encoding="utf-8"))
        except Exception:
            prev_sig = None
        if prev_sig == state_sig and (ds_dir / "train_manifest.jsonl").exists():
            print("[CACHE] Состав датасетов не изменился — используем уже подготовленный набор.")
            return
        if prev_sig != state_sig:
            print("[RESET] Состав датасетов изменился — очищаем старые данные перед загрузкой нового набора...")
            shutil.rmtree(ds_dir, ignore_errors=True)
            ds_dir.mkdir(parents=True, exist_ok=True)
    elif reset_on_change and (ds_dir / "speakers.json").exists() and not state_file.exists():
        # Если в папке остались старые данные от предыдущего запуска без state-файла, очищаем при смене источников
        print("[RESET] Очищаем предыдущий датасет перед загрузкой нового...")
        shutil.rmtree(ds_dir, ignore_errors=True)
        ds_dir.mkdir(parents=True, exist_ok=True)

    if unpack_tar and tar_path is not None:
        if tar_path.exists():
            print(f"[TAR] Распаковка {tar_path}...")
            subprocess.run(["tar", "-xf", str(tar_path), "-C", str(local_root)], check=True)
        elif sources:
            print(f"[INFO] {tar_path.name} не найден — пропускаем и загружаем пользовательские архивы ({len(sources)} шт.)...")
        else:
            raise FileNotFoundError(
                f"Не найден {tar_path} и не переданы архивы в DATASETS / UPLOAD_HERE!"
            )

    eff_sr = int(target_sr) if (target_sr and int(target_sr) > 0) else 0
    if eff_sr <= 0 and (ds_dir / "dataset_info.json").is_file():
        try:
            _dinfo = json.loads((ds_dir / "dataset_info.json").read_text(encoding="utf-8"))
            eff_sr = int(_dinfo.get("sample_rate") or 0)
        except Exception:
            eff_sr = 0
    if eff_sr <= 0:
        eff_sr = TARGET_SR
    if eff_sr != TARGET_SR:
        print(f"[AUDIO SR] Обнаружен профиль датасета: {eff_sr} Гц (сохраняем родную частоту без даунсэмпла в 22050).")

    if sources:
        dl_tmp = local_root / "_extra_dl"
        unp_tmp = local_root / "_extra_unpacked"
        shutil.rmtree(dl_tmp, ignore_errors=True)
        shutil.rmtree(unp_tmp, ignore_errors=True)

        spk_file = ds_dir / "speakers.json"
        spk_map = json.loads(spk_file.read_text(encoding="utf-8")) if spk_file.exists() else {}
        existing_ids = []
        for k, v in spk_map.items():
            if isinstance(v, dict) and "speaker_id" in v:
                existing_ids.append(int(v["speaker_id"]))
            elif str(k).isdigit():
                existing_ids.append(int(k))
        # Если базовый dataset_pack.tar не распаковывался (пользователь загрузил только свой .zip под файнтюн),
        # начинаем нумерацию сразу со слота 5, чтобы не пересекаться с базовыми слотами 0..4 претрейна.
        next_sid = (max(existing_ids) + 1) if existing_ids else 5

        train_p = ds_dir / "train_manifest.jsonl"
        val_p = ds_dir / "val_manifest.jsonl"
        train_rows = [json.loads(l) for l in train_p.read_text(encoding="utf-8").splitlines() if l.strip()] if train_p.exists() else []
        val_rows = [json.loads(l) for l in val_p.read_text(encoding="utf-8").splitlines() if l.strip()] if val_p.exists() else []
        last_uploaded_rows = []
        last_uploaded_meta = None

        for idx, src in enumerate(sources):
            sub_dl = dl_tmp / f"src_{idx}"
            sub_ex = unp_tmp / f"spk_{next_sid}"
            _download_or_unpack_source(src, sub_dl, sub_ex)
            # Если пользователь положил в DATASETS уже готовый мультиспикерный пак
            # (с train_manifest.jsonl и wavs/ внутри) — переносим его напрямую без 1-часовой
            # переконвертации через ffmpeg и без слияния всех дикторов в один слот!
            ready_pack_root = None
            if (sub_ex / "dataset" / "train_manifest.jsonl").is_file():
                ready_pack_root = sub_ex / "dataset"
            elif (sub_ex / "train_manifest.jsonl").is_file():
                ready_pack_root = sub_ex
            if ready_pack_root is not None and not train_rows:
                print(
                    f"[PACK] '{Path(src).name}' распознан как готовый мультиспикерный датасет "
                    f"— подключаем напрямую без повторной конвертации!"
                )
                shutil.rmtree(ds_dir, ignore_errors=True)
                shutil.move(str(ready_pack_root), str(ds_dir))
                train_rows = [json.loads(l) for l in train_p.read_text(encoding="utf-8").splitlines() if l.strip()] if train_p.exists() else []
                val_rows = [json.loads(l) for l in val_p.read_text(encoding="utf-8").splitlines() if l.strip()] if val_p.exists() else []
                if spk_file.exists():
                    spk_map = json.loads(spk_file.read_text(encoding="utf-8"))
                    existing_ids = [
                        int(v["speaker_id"]) if isinstance(v, dict) and "speaker_id" in v else int(k)
                        for k, v in spk_map.items()
                        if (isinstance(v, dict) and "speaker_id" in v) or str(k).isdigit()
                    ]
                    if existing_ids:
                        next_sid = max(existing_ids) + 1
                if (ds_dir / "dataset_info.json").is_file():
                    try:
                        _dinfo2 = json.loads((ds_dir / "dataset_info.json").read_text(encoding="utf-8"))
                        if int(_dinfo2.get("sample_rate") or 0) > 0:
                            eff_sr = int(_dinfo2["sample_rate"])
                    except Exception:
                        pass
                continue
            pairs = _discover_audio_text_pairs(sub_ex)
            if not pairs:
                print(f"[SKIP] В '{src}' не найдены пары аудио + текст (.csv / .txt / .jsonl)")
                continue

            sid = next_sid
            next_sid += 1
            raw_stem = Path(src).stem if (src.startswith("/") or Path(src).exists()) else f"voice_{sid}"
            spk_name = "".join(c if c.isalnum() or c == "_" else "_" for c in raw_stem.lower()).strip("_") or f"voice_{sid}"
            if spk_name in spk_map:
                spk_name = f"{spk_name}_{sid}"
            spk_map[str(sid)] = {"name": spk_name, "speaker_id": sid, "prosody_id": sid, "bw_id": 1}

            (ds_dir / "wavs").mkdir(parents=True, exist_ok=True)
            added = 0
            skipped = 0
            total_sec = 0.0
            voice_all_rows = []
            for j, (wav_src, raw_txt) in enumerate(pairs, 1):
                dst_rel = f"wavs/{spk_name}_{j:05d}.wav"
                dur = _convert_and_clean_to_22k_wav(wav_src, ds_dir / dst_rel, target_sr=eff_sr)
                if dur is None:
                    skipped += 1
                    continue
                total_sec += dur
                txt_clean = maybe_auto_stress(raw_txt) if auto_stress else raw_txt
                ph_str, pids, lids = text_to_phonemes_and_ids(txt_clean)
                row = {
                    "id": f"{spk_name}_{j:05d}",
                    "wav": dst_rel,
                    "text": txt_clean,
                    "duration": round(dur, 3),
                    "phonemes": ph_str,
                    "phoneme_ids": pids,
                    "lang_ids": lids,
                    "speaker_id": sid,
                    "prosody_id": sid,
                    "bw_id": 1,
                    "speaker_name": spk_name,
                }
                if added < 10 and len(pairs) >= 30:
                    val_rows.append(row)
                else:
                    train_rows.append(row)
                voice_all_rows.append(row)
                added += 1
            if not val_rows and train_rows:
                val_rows.append(train_rows[0])
            if voice_all_rows:
                per_voice_p = ds_dir / f"finetune_voice_{sid}_{spk_name}.jsonl"
                per_voice_p.write_text(
                    "\n".join(json.dumps(r, ensure_ascii=False) for r in voice_all_rows) + "\n",
                    encoding="utf-8",
                )
                last_uploaded_rows = voice_all_rows
                last_uploaded_meta = {
                    "speaker_id": sid,
                    "speaker_name": spk_name,
                    "num_rows": len(voice_all_rows),
                    "duration_min": round(total_sec / 60.0, 2),
                    "manifest": str(per_voice_p),
                }
            print(
                f"[OK] Голос '{spk_name}' (слот {sid}): принято {added} фраз ({total_sec / 60.0:.1f} мин, "
                f"автоконвертация -> {eff_sr} Гц моно), отсеяно по длительности: {skipped}"
            )

        train_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
        val_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n", encoding="utf-8")
        spk_file.write_text(json.dumps(spk_map, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if last_uploaded_rows and last_uploaded_meta:
            latest_mf = ds_dir / "latest_uploaded_manifest.jsonl"
            latest_mf.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in last_uploaded_rows) + "\n",
                encoding="utf-8",
            )
            last_uploaded_meta["latest_manifest"] = str(latest_mf)
            (ds_dir / "latest_uploaded_meta.json").write_text(
                json.dumps(last_uploaded_meta, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        coqui_lines = ["audio_file|text|speaker_name"]
        for r in train_rows + val_rows:
            txt_clean = str(r.get("text", "")).replace("+", "").replace("|", " ").strip()
            spk_n = str(r.get("speaker_name", f"spk{r.get('speaker_id', 0)}")).replace("|", "_").strip()
            coqui_lines.append(f"{r['wav']}|{txt_clean}|{spk_n}")
        (ds_dir / "metadata_coqui.csv").write_text("\n".join(coqui_lines) + "\n", encoding="utf-8")
        shutil.rmtree(dl_tmp, ignore_errors=True)
        shutil.rmtree(unp_tmp, ignore_errors=True)

    # Быстрая страховка уже лежащих WAV (пропускает чистые eff_sr Гц моно PCM_16 без запуска ffmpeg!)
    if autofix_audio and (ds_dir / "wavs").exists():
        converted = 0
        for wp in sorted((ds_dir / "wavs").glob("*.wav")):
            try:
                info = sf.info(str(wp))
                if info.samplerate == eff_sr and info.channels == 1 and info.subtype == "PCM_16":
                    continue
            except Exception:
                pass
            fixed = wp.with_suffix(".fixed.wav")
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(wp), "-ac", "1", "-ar", str(eff_sr), "-c:a", "pcm_s16le", "-loglevel", "error", str(fixed)],
                check=True,
            )
            fixed.replace(wp)
            converted += 1
        if converted:
            print(f"[AUTOFIX] Автоматически приведено к {eff_sr} Гц моно: {converted} файлов.")
    if reset_on_change and (ds_dir / "train_manifest.jsonl").exists():
        state_file.write_text(json.dumps(state_sig, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Универсальный загрузчик датасетов для Colab")
    ap.add_argument("--ds-dir", default="/content/local_data/dataset")
    ap.add_argument("--tar-path", default="")
    ap.add_argument("--unpack-tar", action="store_true")
    ap.add_argument("--extra-datasets", default="")
    ap.add_argument("--upload-dir", default="/content/UPLOAD_HERE")
    ap.add_argument("--autofix-audio", action="store_true", default=True)
    ap.add_argument("--no-auto-stress", action="store_true")
    args = ap.parse_args()
    prepare_colab_dataset(
        ds_dir=Path(args.ds_dir),
        tar_path=Path(args.tar_path) if args.tar_path else None,
        unpack_tar=args.unpack_tar,
        extra_datasets=args.extra_datasets,
        upload_dir=Path(args.upload_dir) if args.upload_dir else None,
        autofix_audio=True,
        auto_stress=not args.no_auto_stress,
    )


if __name__ == "__main__":
    main()
