#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
03_pack_for_colab.py — Быстрая потоковая сборка единого пакета `dataset_pack.tar` для Google Colab
в один проход без создания тысяч мелких временных `.wav` файлов на HDD.
"""

import argparse
import io
import json
import math
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frankenstein_engine.frontend_ru import text_to_phonemes_and_ids

try:
    import soundfile as sf
    from scipy.signal import butter, resample_poly, sosfiltfilt
except ImportError:
    sf = None

TARGET_SR = 22050


def soft_dsp_exciter(audio: np.ndarray, sr: int = 22050, mix: float = 0.09) -> np.ndarray:
    sos_bp = butter(4, [3500.0, 6900.0], btype="bandpass", fs=sr, output="sos")
    band = sosfiltfilt(sos_bp, audio)
    harmonics = np.tanh(2.5 * band)
    sos_hp = butter(4, [7100.0, 10600.0], btype="bandpass", fs=sr, output="sos")
    upper = sosfiltfilt(sos_hp, harmonics).astype(np.float32)
    return np.clip(audio + mix * upper, -0.95, 0.95)


def normalize_slot_wav(audio: np.ndarray, sr: int, use_exciter: bool = False):
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != TARGET_SR:
        g = math.gcd(sr, TARGET_SR)
        audio = resample_poly(audio, TARGET_SR // g, sr // g).astype(np.float32)
    audio = audio - float(np.mean(audio))
    active = np.where(np.abs(audio) > 10 ** (-42.0 / 20.0))[0]
    if len(active) == 0:
        return None
    core = audio[int(active[0]) : int(active[-1]) + 1].copy()
    if use_exciter:
        core = soft_dsp_exciter(core, TARGET_SR)
    rms = math.sqrt(float(np.mean(core ** 2)) + 1e-12)
    core = core * (0.1 / rms)
    peak = float(np.max(np.abs(core)))
    if peak > 0.891:
        core *= 0.891 / peak
    lead = np.zeros(int(TARGET_SR * 0.10), dtype=np.float32)
    trail = np.zeros(int(TARGET_SR * 0.15), dtype=np.float32)
    return np.concatenate([lead, core, trail])


def add_bytes_to_tar(tar: tarfile.TarFile, arcname: str, data: bytes) -> None:
    ti = tarfile.TarInfo(name=arcname)
    ti.size = len(data)
    ti.mtime = int(time.time())
    tar.addfile(ti, io.BytesIO(data))


def wav_array_to_bytes(audio: np.ndarray) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, audio, TARGET_SR, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser(description="Упаковка 1..N голосов в единый архив dataset_pack.tar для Google Colab")
    parser.add_argument("--slot0", dest="slot0", default=None, help="Папка слота 0 с manifest.jsonl")
    parser.add_argument("--slot1", dest="slot1", default=None, help="Папка слота 1 с manifest.jsonl")
    parser.add_argument("--denis", "--dmitri", dest="slot0", help=argparse.SUPPRESS)
    parser.add_argument("--nikolai", dest="slot1", help=argparse.SUPPRESS)
    parser.add_argument(
        "--voice", action="append", default=[],
        help="Произвольный голос NAME:ID:DIR или NAME:ID:DIR:BW_ID",
    )
    parser.add_argument("--out-tar", default="dataset_pack.tar")
    parser.add_argument("--dsp-excite-slot1", "--dsp-excite-nikolai", dest="dsp_excite_slot1", action="store_true")
    parser.add_argument("--val-per-speaker", type=int, default=20)
    args = parser.parse_args()

    if sf is None:
        raise RuntimeError("Установи soundfile и scipy: pip install soundfile scipy")
    if not (args.slot0 or args.slot1 or args.voice):
        parser.error("Укажи один и более --voice NAME:ID:DIR (либо --slot0 / --slot1)")

    out_tar = Path(args.out_tar)
    part_tar = out_tar.with_suffix(".tar.part")
    combined = []
    speakers_meta = {}

    with tarfile.open(part_tar, "w") as tar:
        if args.slot0:
            d_dir = Path(args.slot0)
            spk_name = "slot_0_male_live"
            lines = (d_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
            print(f"[Pack] {spk_name}: чтение {len(lines)} записей...", flush=True)
            for line in lines:
                if not line.strip():
                    continue
                row = json.loads(line)
                src_wav = d_dir / row["wav"]
                if not src_wav.exists():
                    continue
                dst_rel = f"wavs/{row['id']}.wav"
                add_bytes_to_tar(tar, f"dataset/{dst_rel}", src_wav.read_bytes())
                phon_str, phon_ids, lang_ids = text_to_phonemes_and_ids(row["text"])
                row.update({
                    "wav": dst_rel, "bw_id": 1, "phonemes": phon_str,
                    "phoneme_ids": phon_ids, "lang_ids": lang_ids, "speaker_name": spk_name,
                })
                combined.append(row)
                speakers_meta[str(row["speaker_id"])] = {"name": spk_name, "bw_id": 1}

        if args.slot1:
            nk_dir = Path(args.slot1)
            spk_name = "slot_1_male_clear"
            lines = (nk_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
            print(f"[Pack] {spk_name}: нормализация {len(lines)} записей...", flush=True)
            for idx, line in enumerate(lines, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                src_wav = nk_dir / row["wav"]
                if not src_wav.exists():
                    continue
                audio, sr = sf.read(str(src_wav), dtype="float32")
                norm = normalize_slot_wav(audio, sr, use_exciter=args.dsp_excite_slot1)
                if norm is None or len(norm) / TARGET_SR > 11.5:
                    continue
                dst_rel = f"wavs/{row['id']}.wav"
                add_bytes_to_tar(tar, f"dataset/{dst_rel}", wav_array_to_bytes(norm))
                phon_str, phon_ids, lang_ids = text_to_phonemes_and_ids(row["text"])
                row.update({
                    "wav": dst_rel,
                    "duration": round(len(norm) / TARGET_SR, 3),
                    "bw_id": 1,
                    "phonemes": phon_str,
                    "phoneme_ids": phon_ids,
                    "lang_ids": lang_ids,
                    "speaker_name": spk_name,
                })
                combined.append(row)
                speakers_meta[str(row["speaker_id"])] = {"name": spk_name, "bw_id": 1}
                if idx % 500 == 0:
                    print(f"  [{spk_name}] {idx}/{len(lines)}", flush=True)

        for spec in args.voice:
            parts = spec.split(":")
            if len(parts) < 3:
                raise ValueError(f"Неверный формат --voice '{spec}'. Ожидается NAME:ID:DIR[:BW_ID]")
            v_name = parts[0].strip()
            v_id = int(parts[1])
            tail = ":".join(parts[2:])
            if len(parts) >= 4 and parts[-1].isdigit() and len(parts[-1]) == 1:
                v_bw = int(parts[-1])
                v_dir = Path(":".join(parts[2:-1]))
            else:
                v_bw = None
                v_dir = Path(tail)

            manifest_p = v_dir / "manifest.jsonl"
            if not manifest_p.exists():
                raise FileNotFoundError(f"Не найден {manifest_p}")

            lines = manifest_p.read_text(encoding="utf-8").splitlines()
            print(f"[Pack] {v_name} (id={v_id}): чтение {len(lines)} записей...", flush=True)
            for idx, line in enumerate(lines, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                src_wav = v_dir / row["wav"]
                if not src_wav.exists():
                    continue
                raw_bytes = src_wav.read_bytes()
                with sf.SoundFile(io.BytesIO(raw_bytes)) as sfile:
                    sr = sfile.samplerate
                    ch = sfile.channels
                    sub = sfile.subtype
                    dur_s = len(sfile) / float(sr)
                    if dur_s > 11.5 or dur_s < 0.35:
                        continue
                    if sr == TARGET_SR and ch == 1 and sub == "PCM_16":
                        out_bytes = raw_bytes
                    else:
                        audio = sfile.read(dtype="float32")
                        if audio.ndim > 1:
                            audio = audio.mean(axis=1)
                        if sr != TARGET_SR:
                            g = math.gcd(sr, TARGET_SR)
                            audio = resample_poly(audio, TARGET_SR // g, sr // g).astype(np.float32)
                        dur_s = len(audio) / float(TARGET_SR)
                        out_bytes = wav_array_to_bytes(audio)

                dst_rel = f"wavs/{v_name}_{row['id']}.wav"
                add_bytes_to_tar(tar, f"dataset/{dst_rel}", out_bytes)
                phon_str, phon_ids, lang_ids = text_to_phonemes_and_ids(row["text"])
                bw_val = v_bw if v_bw is not None else int(row.get("bw_id", 1))
                row.update({
                    "wav": dst_rel,
                    "speaker_id": v_id,
                    "speaker_name": v_name,
                    "prosody_id": int(row.get("prosody_id", v_id)),
                    "bw_id": bw_val,
                    "duration": round(dur_s, 3),
                    "phonemes": phon_str,
                    "phoneme_ids": phon_ids,
                    "lang_ids": lang_ids,
                })
                combined.append(row)
                speakers_meta[str(v_id)] = {"name": v_name, "bw_id": bw_val}
                if idx % 500 == 0:
                    print(f"  [{v_name}] {idx}/{len(lines)}", flush=True)

        by_spk = {}
        for r in combined:
            by_spk.setdefault(r["speaker_id"], []).append(r)

        train_rows, val_rows = [], []
        for spk_id, rows in sorted(by_spk.items()):
            n_val = min(args.val_per_speaker, max(1, len(rows) // 20))
            val_rows.extend(rows[:n_val])
            train_rows.extend(rows[n_val:])

        train_bytes = ("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n").encode("utf-8")
        val_bytes = ("\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n").encode("utf-8")
        coqui_lines = ["audio_file|text|speaker_name"]
        for r in train_rows + val_rows:
            txt_clean = str(r.get("text", "")).replace("+", "").replace("|", " ").strip()
            spk_n = str(r.get("speaker_name", f"spk{r.get('speaker_id', 0)}")).replace("|", "_").strip()
            coqui_lines.append(f"{r['wav']}|{txt_clean}|{spk_n}")
        coqui_bytes = ("\n".join(coqui_lines) + "\n").encode("utf-8")
        spk_bytes = json.dumps(speakers_meta, ensure_ascii=False, indent=2).encode("utf-8")

        add_bytes_to_tar(tar, "dataset/train_manifest.jsonl", train_bytes)
        add_bytes_to_tar(tar, "dataset/val_manifest.jsonl", val_bytes)
        add_bytes_to_tar(tar, "dataset/metadata_coqui.csv", coqui_bytes)
        add_bytes_to_tar(tar, "dataset/speakers.json", spk_bytes)

    if out_tar.exists():
        out_tar.unlink()
    part_tar.rename(out_tar)
    total_h = sum(float(r.get("duration", 0.0)) for r in combined) / 3600.0
    print(f"Готово: {out_tar} (train={len(train_rows)}, val={len(val_rows)}, speakers={len(by_spk)}, hours={total_h:.2f})", flush=True)


if __name__ == "__main__":
    main()
