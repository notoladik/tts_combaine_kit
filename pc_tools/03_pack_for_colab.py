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
    parser = argparse.ArgumentParser(description="Упаковка 1..N голосов в единый архив dataset_pack.tar для Google Colab")
    parser.add_argument("--denis", "--dmitri", dest="denis", default=None, help="Папка denis_clean с manifest.jsonl")
    parser.add_argument("--nikolai", default=None, help="Папка nikolai_raw с manifest.jsonl")
    parser.add_argument(
        "--voice", action="append", default=[],
        help="Свой голос в формате NAME:SPEAKER_ID:DIR[:BW_ID], например anna:0:D:\\anna_clean:1 (можно повторять)",
    )
    parser.add_argument("--val-per-speaker", type=int, default=25, help="Сколько фраз каждого спикера отложить в val")
    parser.add_argument("--out-tar", default="dataset_pack.tar", help="Итоговый архив для Google Drive")
    parser.add_argument("--dsp-excite-nikolai", action="store_true", help="Подмешать мягкие гармоники >7.1 кГц")
    args = parser.parse_args()

    if sf is None:
        raise RuntimeError("Установи зависимости: pip install soundfile scipy numpy")
    if not args.denis and not args.nikolai and not args.voice:
        parser.error("Укажи один и более --voice NAME:ID:DIR (либо совместимые флаги --denis/--nikolai)")

    staging = Path(args.out_tar).with_suffix(".staging")
    (staging / "wavs").mkdir(parents=True, exist_ok=True)

    combined = []
    speakers_meta = {}

    if args.denis:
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
            spk_name = row.get("speaker_name", "denis")
            row.update({
                "wav": dst_rel, "phonemes": phon_str,
                "phoneme_ids": phon_ids, "lang_ids": lang_ids, "speaker_name": spk_name,
            })
            combined.append(row)
            speakers_meta[str(row["speaker_id"])] = {"name": spk_name, "bw_id": row.get("bw_id", 1)}

    if args.nikolai:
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
            bw = 1 if args.dsp_excite_nikolai else 0
            row.update({
                "wav": dst_rel,
                "duration": round(len(norm) / TARGET_SR, 3),
                "bw_id": bw,
                "phonemes": phon_str,
                "phoneme_ids": phon_ids,
                "lang_ids": lang_ids,
                "speaker_name": "nikolai",
            })
            combined.append(row)
            speakers_meta[str(row["speaker_id"])] = {"name": "nikolai", "bw_id": bw}

    for v_spec in args.voice:
        parts = v_spec.split(":")
        if len(parts) < 3:
            raise ValueError(f"Неверный формат --voice '{v_spec}', ожидается NAME:ID:DIR[:BW_ID]")
        v_name = parts[0]
        v_id = int(parts[1])
        v_dir = Path(":".join(parts[2:-1]) if len(parts) > 3 and parts[-1] in ("0", "1") else ":".join(parts[2:]))
        v_bw = int(parts[-1]) if len(parts) > 3 and parts[-1] in ("0", "1") else None
        for line in (v_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            src_wav = v_dir / row["wav"]
            audio, sr = sf.read(str(src_wav), dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if sr != TARGET_SR:
                g = math.gcd(sr, TARGET_SR)
                audio = resample_poly(audio, TARGET_SR // g, sr // g).astype(np.float32)
            if len(audio) / TARGET_SR > 11.5:
                continue
            dst_rel = f"wavs/{v_name}_{row['id']}.wav"
            sf.write(str(staging / dst_rel), audio, TARGET_SR, subtype="PCM_16")
            phon_str, phon_ids, lang_ids = text_to_phonemes_and_ids(row["text"])
            bw_val = v_bw if v_bw is not None else int(row.get("bw_id", 1))
            row.update({
                "wav": dst_rel,
                "speaker_id": v_id,
                "speaker_name": v_name,
                "prosody_id": int(row.get("prosody_id", v_id)),
                "bw_id": bw_val,
                "duration": round(len(audio) / TARGET_SR, 3),
                "phonemes": phon_str,
                "phoneme_ids": phon_ids,
                "lang_ids": lang_ids,
            })
            combined.append(row)
            speakers_meta[str(v_id)] = {"name": v_name, "bw_id": bw_val}

    val_rows, train_rows = [], []
    val_counts = {}
    for r in combined:
        sid = r["speaker_id"]
        if val_counts.get(sid, 0) < args.val_per_speaker:
            val_rows.append(r)
            val_counts[sid] = val_counts.get(sid, 0) + 1
        else:
            train_rows.append(r)

    (staging / "speakers.json").write_text(
        json.dumps(speakers_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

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
