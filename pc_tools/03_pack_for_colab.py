#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
03_pack_for_colab.py — Сборка единого пакета `dataset_pack.tar` для Google Colab.
"""

import sys
import math
import json
import tarfile
import argparse
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frankenstein_engine.frontend_ru import text_to_phonemes_and_ids

try:
    import soundfile as sf
    from scipy.signal import resample_poly, butter, sosfiltfilt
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


def normalize_nikolai_wav(audio: np.ndarray, sr: int, use_exciter: bool = False):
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


def main():
    parser = argparse.ArgumentParser(description="Упаковка Дениса + Николая в единый dataset_pack.tar")
    parser.add_argument("--denis", "--dmitri", dest="denis", required=True, help="Папка denis_clean с manifest.jsonl")
    parser.add_argument("--nikolai", required=True, help="Папка nikolai_raw с manifest.jsonl")
    parser.add_argument("--out-tar", default="dataset_pack.tar", help="Итоговый архив для Google Drive")
    parser.add_argument("--dsp-excite-nikolai", action="store_true", help="Подмешать мягкие гармоники >7.1 кГц")
    args = parser.parse_args()

    if sf is None:
        raise RuntimeError("Установи зависимости: pip install soundfile scipy numpy")

    staging = Path(args.out_tar).with_suffix(".staging")
    (staging / "wavs").mkdir(parents=True, exist_ok=True)

    combined = []
    dm_dir = Path(args.denis)
    for line in (dm_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        src_wav = dm_dir / row["wav"]
        dst_rel = f"wavs/{row['id']}.wav"
        if not (staging / dst_rel).exists():
            (staging / dst_rel).write_bytes(src_wav.read_bytes())
        phon_str, phon_ids, lang_ids = text_to_phonemes_and_ids(row["text"])
        row.update({
            "wav": dst_rel, "phonemes": phon_str,
            "phoneme_ids": phon_ids, "lang_ids": lang_ids, "speaker_name": "denis"
        })
        combined.append(row)

    nk_dir = Path(args.nikolai)
    for line in (nk_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        src_wav = nk_dir / row["wav"]
        audio, sr = sf.read(str(src_wav), dtype="float32")
        norm = normalize_nikolai_wav(audio, sr, use_exciter=args.dsp_excite_nikolai)
        if norm is None or len(norm) / TARGET_SR > 11.5:
            continue
        dst_rel = f"wavs/{row['id']}.wav"
        sf.write(str(staging / dst_rel), norm, TARGET_SR, subtype="PCM_16")
        phon_str, phon_ids, lang_ids = text_to_phonemes_and_ids(row["text"])
        row.update({
            "wav": dst_rel,
            "duration": round(len(norm) / TARGET_SR, 3),
            "bw_id": 1 if args.dsp_excite_nikolai else 0,
            "phonemes": phon_str,
            "phoneme_ids": phon_ids,
            "lang_ids": lang_ids,
            "speaker_name": "nikolai",
        })
        combined.append(row)

    val_rows, train_rows = [], []
    dm_val, nk_val = 0, 0
    for r in combined:
        if r["speaker_id"] == 0 and dm_val < 25:
            val_rows.append(r); dm_val += 1
        elif r["speaker_id"] == 1 and nk_val < 25:
            val_rows.append(r); nk_val += 1
        else:
            train_rows.append(r)

    (staging / "train_manifest.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8"
    )
    (staging / "val_manifest.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n", encoding="utf-8"
    )
    (staging / "metadata_coqui.csv").write_text(
        "\n".join(f"{r['wav']}|{r['phonemes']}|{r['speaker_name']}" for r in train_rows + val_rows) + "\n",
        encoding="utf-8"
    )

    with tarfile.open(args.out_tar, "w") as tar:
        tar.add(staging, arcname="dataset")
    print(f"[ГОТОВО] Собран {args.out_tar}: train={len(train_rows)}, val={len(val_rows)}")


if __name__ == "__main__":
    main()
