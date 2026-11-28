#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
01_prepare_denis.py — Ревизия и подготовка локального датасета Дениса (на ПК).
"""

import os
import re
import csv
import json
import math
import argparse
from pathlib import Path
import numpy as np

try:
    import soundfile as sf
except ImportError:
    sf = None

try:
    from scipy.signal import resample_poly
except ImportError:
    resample_poly = None

TARGET_SR = 22050
LEAD_SIL_MS = 100
TRAIL_SIL_MS = 150
MAX_DUR_SEC = 11.2
MIN_DUR_SEC = 0.55

UNITS_RU = ["ноль", "один", "два", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять"]
TEENS_RU = ["десять", "одиннадцать", "двенадцать", "тринадцать", "четырнадцать",
            "пятнадцать", "шестнадцать", "семнадцать", "восемнадцать", "девятнадцать"]
TENS_RU = ["", "", "двадцать", "тридцать", "сорок", "пятьдесят",
           "шестьдесят", "семьдесят", "восемьдесят", "девяносто"]
HUNDS_RU = ["", "сто", "двести", "триста", "четыреста", "пятьсот",
            "шестьсот", "семьсот", "восемьсот", "девятьсот"]


def int_to_ru(n: int) -> str:
    try:
        from num2words import num2words
        return num2words(n, lang="ru")
    except Exception:
        pass
    if n < 0:
        return "минус " + int_to_ru(-n)
    if n < 10:
        return UNITS_RU[n]
    if n < 20:
        return TEENS_RU[n - 10]
    if n < 100:
        t, u = divmod(n, 10)
        return TENS_RU[t] + ("" if u == 0 else " " + UNITS_RU[u])
    if n < 1000:
        h, rem = divmod(n, 100)
        return HUNDS_RU[h] + ("" if rem == 0 else " " + int_to_ru(rem))
    if n < 1_000_000:
        th, rem = divmod(n, 1000)
        th_words = int_to_ru(th)
        if th % 10 == 1 and th % 100 != 11:
            th_words = re.sub(r"один$", "одна тысяча", th_words)
        elif th % 10 == 2 and th % 100 != 12:
            th_words = re.sub(r"два$", "две тысячи", th_words)
        elif th % 10 in (3, 4) and th % 100 not in (13, 14):
            th_words += " тысячи"
        else:
            th_words += " тысяч"
        return th_words + ("" if rem == 0 else " " + int_to_ru(rem))
    return str(n)


_LAT_TO_CYR = str.maketrans({
    "A": "А", "B": "В", "C": "С", "E": "Е", "H": "Н", "K": "К",
    "M": "М", "O": "О", "P": "Р", "T": "Т", "X": "Х",
    "a": "а", "c": "с", "e": "е", "o": "о", "p": "р", "x": "х",
})


def _fix_cyrillic_homoglyphs(text: str) -> str:
    """Заменяет латинские буквы-двойники (C, e, o, p, ...) внутри русских слов на кириллицу."""
    def _repl(m):
        word = m.group(0)
        if re.search(r"[а-яА-ЯёЁ]", word):
            return word.translate(_LAT_TO_CYR)
        return word
    return re.sub(r"[A-Za-zа-яА-ЯёЁ]+", _repl, text)


def normalize_ru_text(text: str, accentor=None) -> str:
    text = text.replace("\u00a0", " ").strip()
    text = _fix_cyrillic_homoglyphs(text)
    for q in ("«", "»", "„", "“", '"'):
        text = text.replace(q, "")
    text = text.replace("—", " - ").replace("–", " - ").replace("…", "...")
    text = re.sub(r"(\d+)\s*%", lambda m: f"{int_to_ru(int(m.group(1)))} процентов", text)
    text = re.sub(r"\b\d+\b", lambda m: int_to_ru(int(m.group(0))), text)
    text = re.sub(r"\s+", " ", text).strip()
    if accentor is not None:
        try:
            text = accentor(text)
        except Exception:
            pass
    return text


def load_silero_accentor():
    try:
        from silero_stress import load_accentor
        acc = load_accentor()
        print("[OK] Подключён silero-stress: возврат «ё» и авторазметка ударений активны.")
        return acc
    except Exception:
        print("[INFO] silero-stress не найден (pip install silero-stress). Идём без автоударений.")
        return None


def discover_entries(input_dir: Path):
    entries = []
    csv_candidates = (
        list(input_dir.glob("*.csv"))
        + list(input_dir.glob("*.tsv"))
        + list(input_dir.glob("*.txt"))
        + list(input_dir.glob("**/metadata*.csv"))
    )
    seen = set()
    for csv_path in csv_candidates:
        if csv_path in seen or csv_path.name.startswith(("audit_", "prompts_")):
            continue
        seen.add(csv_path)
        with open(csv_path, "r", encoding="utf-8-sig", errors="replace") as f:
            sample = f.read(4096)
            f.seek(0)
            if "|" not in sample and "\t" not in sample and "," not in sample:
                continue
            delim = "|" if "|" in sample else ("\t" if "\t" in sample else ",")
            reader = csv.reader(f, delimiter=delim)
            for row in reader:
                if len(row) < 2:
                    continue
                stem = row[0].strip()
                if stem.lower() in ("id", "audio", "file", "filename", "path"):
                    continue
                txt = row[-1].strip()
                stem_clean = stem[:-4] if stem.lower().endswith(".wav") else stem
                stem_base = Path(stem_clean).name
                for candidate in [
                    input_dir / f"{stem_clean}.wav",
                    input_dir / "wavs" / f"{stem_clean}.wav",
                    input_dir / "wav" / f"{stem_clean}.wav",
                    input_dir / "audio" / f"{stem_clean}.wav",
                    input_dir / "audio to wav" / f"{stem_base}.wav",
                    csv_path.parent / f"{stem_clean}.wav",
                    csv_path.parent / "wavs" / f"{stem_clean}.wav",
                    csv_path.parent / "audio to wav" / f"{stem_base}.wav",
                ]:
                    if candidate.exists():
                        entries.append((stem_clean.replace("/", "_").replace("\\", "_"), candidate, txt))
                        break
        if entries:
            return entries

    for wav_path in sorted(input_dir.rglob("*.wav")):
        txt_path = wav_path.with_suffix(".txt")
        if txt_path.exists():
            txt = txt_path.read_text(encoding="utf-8-sig", errors="replace").strip()
            entries.append((wav_path.stem, wav_path, txt))
    return entries


def estimate_rolloff_hz(audio: np.ndarray, sr: int, percentile: float = 0.99) -> float:
    n = min(len(audio), sr * 4)
    if n < 2048:
        return 0.0
    spec = np.abs(np.fft.rfft(audio[:n] * np.hanning(n))) ** 2
    csum = np.cumsum(spec)
    if csum[-1] <= 1e-12:
        return 0.0
    idx = int(np.searchsorted(csum, percentile * csum[-1]))
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    return float(freqs[min(idx, len(freqs) - 1)])


def trim_and_pad_audio(audio: np.ndarray, sr: int, thr_db: float = -42.0):
    audio = audio - float(np.mean(audio))
    thr = 10.0 ** (thr_db / 20.0)
    active = np.where(np.abs(audio) > thr)[0]
    if len(active) == 0:
        return None
    start, end = int(active[0]), int(active[-1]) + 1
    core = audio[start:end].copy()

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

    lead = np.zeros(int(sr * LEAD_SIL_MS / 1000.0), dtype=np.float32)
    trail = np.zeros(int(sr * TRAIL_SIL_MS / 1000.0), dtype=np.float32)
    return np.concatenate([lead, core, trail])


def detect_internal_pauses(audio: np.ndarray, sr: int, thr_db: float = -45.0):
    hop = int(0.010 * sr)
    thr = 10.0 ** (thr_db / 20.0)
    n_frames = len(audio) // hop
    if n_frames < 20:
        return []
    silent = []
    run = 0
    margin = 15
    for i in range(margin, n_frames - margin):
        frame = audio[i * hop : (i + 1) * hop]
        if float(np.max(np.abs(frame))) < thr:
            run += 1
        else:
            if run >= 8:
                silent.append(run * 10)
            run = 0
    return silent


def main():
    parser = argparse.ArgumentParser(description="Ревизия и очистка голосового датасета (22050 Гц, моно, ударения)")
    parser.add_argument("--input", required=True, help="Путь к исходной папке датасета")
    parser.add_argument("--output", required=True, help="Куда сложить очищенный датасет")
    parser.add_argument("--speaker-id", type=int, default=0, help="Числовой ID спикера (0..63)")
    parser.add_argument("--speaker-name", default="voice_0", help="Латинское имя спикера (например, voice_0, anna, ivan)")
    parser.add_argument("--prosody-id", type=int, default=None, help="ID стиля просодии (по умолчанию равен speaker-id)")
    parser.add_argument("--bw-id", type=int, default=-1, help="Полоса: 1=полный 22кГц, 0=узкий <=8кГц, -1=авто по спектру")
    parser.add_argument("--audit-only", action="store_true", help="Только отчёт без записи WAV")
    args = parser.parse_args()
    prosody_id = args.speaker_id if args.prosody_id is None else args.prosody_id
    spk_tag = re.sub(r"[^a-zA-Z0-9_]+", "_", args.speaker_name).strip("_") or "voice"

    if sf is None or resample_poly is None:
        raise RuntimeError("Установи зависимости: pip install soundfile scipy numpy")

    in_dir = Path(args.input)
    out_dir = Path(args.output)
    wav_out_dir = out_dir / "wavs"
    if not args.audit_only:
        wav_out_dir.mkdir(parents=True, exist_ok=True)

    entries = discover_entries(in_dir)
    if not entries:
        raise SystemExit(f"Не найдено пар WAV+текст в папке: {in_dir}")

    accentor = load_silero_accentor()
    manifest_rows = []
    prompts_for_nikolai = []
    rolloffs, durs = [], []
    had_digits, skipped_len, clipped = 0, 0, 0
    yo_before, yo_after = 0, 0

    for idx, (stem, wav_path, raw_txt) in enumerate(entries, 1):
        if re.search(r"\d", raw_txt):
            had_digits += 1
        if "ё" in raw_txt.lower():
            yo_before += 1

        audio, sr = sf.read(str(wav_path), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if float(np.max(np.abs(audio))) >= 0.998:
            clipped += 1
        if len(rolloffs) < 250:
            rolloffs.append(estimate_rolloff_hz(audio, sr))

        if sr != TARGET_SR:
            g = math.gcd(sr, TARGET_SR)
            audio = resample_poly(audio, TARGET_SR // g, sr // g).astype(np.float32)

        cleaned = trim_and_pad_audio(audio, TARGET_SR)
        if cleaned is None:
            skipped_len += 1
            continue

        dur = len(cleaned) / TARGET_SR
        if dur < MIN_DUR_SEC or dur > MAX_DUR_SEC:
            skipped_len += 1
            continue
        durs.append(dur)

        norm_txt = normalize_ru_text(raw_txt, accentor=accentor)
        if "ё" in norm_txt.lower():
            yo_after += 1

        pauses_ms = detect_internal_pauses(cleaned, TARGET_SR)
        out_name = f"{spk_tag}_{idx:05d}.wav"
        if not args.audit_only:
            sf.write(str(wav_out_dir / out_name), cleaned, TARGET_SR, subtype="PCM_16")

        auto_bw = 1 if (not rolloffs or np.median(rolloffs) >= 8500.0) else 0
        bw_val = auto_bw if args.bw_id < 0 else args.bw_id

        manifest_rows.append({
            "id": f"{spk_tag}_{idx:05d}",
            "wav": f"wavs/{out_name}",
            "raw_text": raw_txt,
            "text": norm_txt,
            "speaker_id": args.speaker_id,
            "speaker_name": spk_tag,
            "prosody_id": prosody_id,
            "bw_id": bw_val,
            "duration": round(dur, 3),
            "internal_pauses_ms": pauses_ms,
        })
        prompts_for_nikolai.append(f"{idx:05d}|{norm_txt}")

    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.audit_only:
        with open(out_dir / "manifest.jsonl", "w", encoding="utf-8") as f:
            for r in manifest_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        prompts_txt = "\n".join(prompts_for_nikolai) + "\n"
        (out_dir / "prompts.txt").write_text(prompts_txt, encoding="utf-8")
        (out_dir / "prompts_from_denis.txt").write_text(prompts_txt, encoding="utf-8")

    report = "\n".join([
        "=" * 64,
        "ОТЧЁТ РЕВИЗИИ И ПОДГОТОВКИ ГОЛОСОВОГО ДАТАСЕТА",
        "=" * 64,
        f"Всего исходных пар       : {len(entries)}",
        f"Принято чистых клипов    : {len(manifest_rows)}",
        f"Отсеяно по длине/тишине  : {skipped_len} (окно {MIN_DUR_SEC}..{MAX_DUR_SEC} с)",
        f"Итоговая длительность    : {sum(durs)/3600.0:.2f} ч (медиана {np.median(durs) if durs else 0:.2f} с)",
        f"Медианный верх спектра   : ~{np.median(rolloffs) if rolloffs else 0:.0f} Гц (99% энергии)",
        f"Исходный клиппинг        : {clipped}",
        f"Строк с цифрами/% (испр.): {had_digits}",
        f"Строк с «ё» до / после   : {yo_before} -> {yo_after}",
        "=" * 64,
    ])
    print(report)
    (out_dir / "audit_report.txt").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
