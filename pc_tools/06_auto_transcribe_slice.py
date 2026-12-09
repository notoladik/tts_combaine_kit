#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
06_auto_transcribe_slice.py — Автоматическая нарезка и разметка аудио в готовый датасет TTS
(Silero VAD + faster-whisper + нормализация чисел/гомоглифов + silero-stress + упаковка .zip под Frankenstein/Colab).

Работает и на домашнем ПК (CPU int8), и в Google Colab (CUDA float16).

Примеры запуска:
  python pc_tools/06_auto_transcribe_slice.py --input "D:\\raw_voice.mp3" --name my_voice --zip
  python pc_tools/06_auto_transcribe_slice.py --input "D:\\raw_folder" --name my_voice --model large-v3-turbo --device auto --zip
"""

import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import soundfile as sf
    from scipy.signal import resample_poly
except ImportError as exc:
    print(f"[ERROR] Нужны soundfile и scipy: pip install soundfile scipy ({exc})")
    sys.exit(1)

from pc_tools.prepare_helpers import normalize_ru_text_safe, load_accentor_safe  # fallback below


TARGET_SR = 22050
VAD_SR = 16000
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".opus", ".aac", ".wma", ".mp4", ".mkv", ".webm"}

# Встроенные регулярки для чистки и фильтрации мусора Whisper
HALLUCINATION_RE = re.compile(
    r"(субтитры\s+(сделал|создавал|подготовил|добавил)|подписывайтесь\s+на\s+канал|"
    r"продолжение\s+следует|спасибо\s+за\s+просмотр|редактор\s+субтитров|"
    r"корректор\s+[а-яё]+|dima\s+torzok|amara\.org)",
    re.IGNORECASE,
)


def decode_to_mono_f32(path: Path, target_sr: int) -> np.ndarray:
    """Декодирует любой аудио/видеофайл в моно float32 заданной частоты через ffmpeg (или soundfile)."""
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error",
        "-i", str(path),
        "-ac", "1", "-ar", str(target_sr),
        "-f", "f32le", "pipe:1",
    ]
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if res.returncode == 0 and len(res.stdout) >= 4:
            return np.frombuffer(res.stdout, dtype=np.float32).copy()
    except FileNotFoundError:
        pass

    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != target_sr:
        g = math.gcd(int(sr), int(target_sr))
        audio = resample_poly(audio, int(target_sr) // g, int(sr) // g).astype(np.float32)
    return audio


def normalize_rms_and_pad(
    audio: np.ndarray,
    sr: int = TARGET_SR,
    target_dbfs: float = -20.0,
    lead_ms: int = 100,
    trail_ms: int = 150,
) -> np.ndarray:
    """Обрезает лишнюю тишину по краям, приводит громкость к -20 dBFS и добавляет ровные поля."""
    if len(audio) == 0:
        return audio
    audio = audio - float(np.mean(audio))
    # Мягкий trim по краям
    thr = max(float(np.max(np.abs(audio))) * 0.015, 0.004)
    idx = np.where(np.abs(audio) > thr)[0]
    if len(idx) > 0:
        pad = int(sr * 0.03)
        s = max(0, int(idx[0]) - pad)
        e = min(len(audio), int(idx[-1]) + pad)
        audio = audio[s:e]

    rms = float(np.sqrt(np.mean(audio ** 2) + 1e-12))
    target_rms = 10.0 ** (target_dbfs / 20.0)
    gain = min(target_rms / rms, 10.0)
    audio = np.clip(audio * gain, -0.95, 0.95)

    # Короткий fade-in/out 8 мс против щелчков
    fade = min(int(sr * 0.008), len(audio) // 4)
    if fade > 1:
        audio[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        audio[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)

    lead = np.zeros(int(sr * lead_ms / 1000.0), dtype=np.float32)
    trail = np.zeros(int(sr * trail_ms / 1000.0), dtype=np.float32)
    return np.concatenate([lead, audio, trail])


def split_speech_segments_vad(
    wav_16k: np.ndarray,
    min_dur: float = 1.5,
    max_dur: float = 10.5,
    min_silence_ms: int = 350,
    vad_threshold: float = 0.45,
) -> List[Tuple[float, float]]:
    """
    Режет длинное аудио на сегменты речи по паузам через Silero VAD.
    Если silero-vad / torch не установлены — аккуратный fallback на энергетический VAD.
    """
    raw_spans: List[Tuple[float, float]] = []

    try:
        import torch
        try:
            from silero_vad import load_silero_vad, get_speech_timestamps
            vad_model = load_silero_vad()
        except ImportError:
            vad_model, utils = torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                trust_repo=True,
                verbose=False,
            )
            get_speech_timestamps = utils[0]

        tensor = torch.from_numpy(wav_16k)
        ts = get_speech_timestamps(
            tensor,
            vad_model,
            sampling_rate=VAD_SR,
            threshold=vad_threshold,
            min_speech_duration_ms=int(min_dur * 500),
            min_silence_duration_ms=min_silence_ms,
            speech_pad_ms=80,
            return_seconds=True,
        )
        raw_spans = [(float(x["start"]), float(x["end"])) for x in ts]
    except Exception as exc:
        print(f"[WARN] Silero VAD недоступен ({exc}), использую энергетическую нарезку по паузам.")
        frame_len = int(VAD_SR * 0.02)
        n_frames = len(wav_16k) // frame_len
        if n_frames == 0:
            return []
        frames = wav_16k[: n_frames * frame_len].reshape(n_frames, frame_len)
        rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
        thr = max(float(np.percentile(rms, 25)) * 2.5, 0.008)
        speech = rms > thr
        min_sil_frames = max(1, int(min_silence_ms / 20))
        in_sp = False
        s_f = 0
        sil_run = 0
        for i, flag in enumerate(speech):
            if flag:
                if not in_sp:
                    in_sp = True
                    s_f = max(0, i - 3)
                sil_run = 0
            elif in_sp:
                sil_run += 1
                if sil_run >= min_sil_frames:
                    e_f = min(n_frames, i - sil_run + 4)
                    raw_spans.append((s_f * 0.02, e_f * 0.02))
                    in_sp = False
                    sil_run = 0
        if in_sp:
            raw_spans.append((s_f * 0.02, n_frames * 0.02))

    # Склеиваем слишком короткие соседние куски и режем слишком длинные (> max_dur)
    merged: List[Tuple[float, float]] = []
    for s, e in raw_spans:
        if not merged:
            merged.append((s, e))
            continue
        ps, pe = merged[-1]
        gap = s - pe
        if (pe - ps) < min_dur and gap < 0.7 and (e - ps) <= max_dur:
            merged[-1] = (ps, e)
        elif gap < 0.25 and (e - ps) <= max_dur * 0.85:
            merged[-1] = (ps, e)
        else:
            merged.append((s, e))

    final_spans: List[Tuple[float, float]] = []
    for s, e in merged:
        dur = e - s
        if dur < min_dur:
            continue
        if dur <= max_dur:
            final_spans.append((s, e))
        else:
            # Ищем локальные минимумы энергии внутри длинного фрагмента
            cur = s
            while (e - cur) > max_dur:
                search_lo = int((cur + max_dur * 0.55) * VAD_SR)
                search_hi = int(min(e, cur + max_dur) * VAD_SR)
                chunk = wav_16k[search_lo:search_hi]
                win = int(VAD_SR * 0.1)
                if len(chunk) > win:
                    hop = int(VAD_SR * 0.02)
                    energies = [
                        float(np.mean(chunk[k : k + win] ** 2))
                        for k in range(0, len(chunk) - win, hop)
                    ]
                    best_k = int(np.argmin(energies)) * hop
                    split_t = (search_lo + best_k + win // 2) / VAD_SR
                else:
                    split_t = cur + max_dur
                if split_t - cur >= min_dur:
                    final_spans.append((cur, split_t))
                cur = split_t
            if (e - cur) >= min_dur:
                final_spans.append((cur, e))

    return final_spans


def load_whisper_model(model_size: str, device: str, compute_type: str):
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        print(
            "[ERROR] Не установлен faster-whisper!\n"
            "Установи командой:\n"
            "  pip install faster-whisper silero-vad silero-stress num2words"
        )
        sys.exit(1)

    if device == "auto":
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"

    if compute_type == "auto":
        compute_type = "float16" if device == "cuda" else "int8"

    print(f"[Whisper] Загрузка модели '{model_size}' на {device} ({compute_type})...")
    return WhisperModel(model_size, device=device, compute_type=compute_type)


def collect_input_files(input_path: Path) -> List[Path]:
    if input_path.is_file():
        return [input_path]
    files = [
        p for p in sorted(input_path.rglob("*"))
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS
    ]
    return files


def build_zip_archive(out_dir: Path, zip_path: Path):
    """Упаковывает wavs/ + metadata.csv + manifest.jsonl в zip, который понимает Шаг 2 Colab."""
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for fn in ("metadata.csv", "manifest.jsonl"):
            p = out_dir / fn
            if p.exists():
                zf.write(p, arcname=fn)
        wavs_dir = out_dir / "wavs"
        if wavs_dir.exists():
            for w in sorted(wavs_dir.glob("*.wav")):
                zf.write(w, arcname=f"wavs/{w.name}")


def main():
    parser = argparse.ArgumentParser(
        description="Автонарезка (Silero VAD) + авторазметка (faster-whisper) + ударения (silero-stress) для TTS"
    )
    parser.add_argument("--input", required=True, help="Путь к аудио/видеофайлу или папке с записями")
    parser.add_argument("--name", default="new_voice", help="Короткое латинское имя голоса (для папки и архива)")
    parser.add_argument("--output", default=None, help="Папка вывода (по умолчанию: local_data/<name>)")
    parser.add_argument("--model", default="large-v3-turbo", help="Модель faster-whisper (small, medium, large-v3-turbo, large-v3)")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Устройство инференса")
    parser.add_argument("--compute-type", default="auto", help="int8 / float16 / float32 / auto")
    parser.add_argument("--min-dur", type=float, default=1.5, help="Мин. длина фразы в сек (1.5)")
    parser.add_argument("--max-dur", type=float, default=10.5, help="Макс. длина фразы в сек (10.5)")
    parser.add_argument("--min-silence-ms", type=int, default=350, help="Пауза для разреза в мс (350)")
    parser.add_argument("--vad-threshold", type=float, default=0.45, help="Порог чувствительности VAD (0.45)")
    parser.add_argument("--no-vad", action="store_true", help="Не резать аудио через Silero VAD (если фразы уже нарезаны вручную)")
    parser.add_argument("--no-stress", action="store_true", help="Не запускать silero-stress")
    parser.add_argument("--zip", action="store_true", help="Сразу упаковать готовый <name>.zip под Colab finetune")
    parser.add_argument("--max-clips", type=int, default=0, help="Ограничить число фраз (0 = без лимита)")
    args = parser.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        print(f"[ERROR] Путь не найден: {in_path}")
        sys.exit(1)

    files = collect_input_files(in_path)
    if not files:
        print(f"[ERROR] В {in_path} не найдено аудиофайлов ({', '.join(sorted(AUDIO_EXTS))})")
        sys.exit(1)

    out_dir = Path(args.output) if args.output else Path("local_data") / args.name
    wavs_dir = out_dir / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)

    model = load_whisper_model(args.model, args.device, args.compute_type)
    accentor = None if args.no_stress else load_accentor_safe()

    manifest_path = out_dir / "manifest.jsonl"
    meta_path = out_dir / "metadata.csv"

    # Поддержка докачки: читаем уже готовые клипы
    records = []
    if manifest_path.exists():
        for ln in manifest_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.strip():
                try:
                    records.append(json.loads(ln))
                except Exception:
                    pass

    clip_idx = len(records)
    total_sec = sum(float(r.get("duration", 0.0)) for r in records)
    skipped_halluc = 0
    skipped_short = 0

    print(f"[INFO] Найдено исходных файлов: {len(files)} | Вывод: {out_dir}")

    for fi, src_file in enumerate(files, 1):
        print(f"\n[{fi}/{len(files)}] Обработка: {src_file.name}")
        wav_22k = decode_to_mono_f32(src_file, TARGET_SR)
        min_src_dur = 0.25 if args.no_vad else args.min_dur
        if len(wav_22k) < TARGET_SR * min_src_dur:
            print("  -> слишком короткий файл, пропуск")
            continue

        g = math.gcd(TARGET_SR, VAD_SR)
        wav_16k = resample_poly(wav_22k, VAD_SR // g, TARGET_SR // g).astype(np.float32)

        if args.no_vad:
            spans = [(0.0, len(wav_22k) / float(TARGET_SR))]
            print("  -> режим --no-vad: берём файл целиком без нарезки")
        else:
            spans = split_speech_segments_vad(
                wav_16k,
                min_dur=args.min_dur,
                max_dur=args.max_dur,
                min_silence_ms=args.min_silence_ms,
                vad_threshold=args.vad_threshold,
            )
            print(f"  -> VAD нашёл {len(spans)} речевых фрагментов")

        for s_t, e_t in spans:
            if args.max_clips > 0 and clip_idx >= args.max_clips:
                break

            s_16 = max(0, int(s_t * VAD_SR))
            e_16 = min(len(wav_16k), int(e_t * VAD_SR))
            seg_16k = wav_16k[s_16:e_16]

            # Распознаём фрагмент через faster-whisper
            segments, _ = model.transcribe(
                seg_16k,
                language="ru",
                beam_size=5,
                vad_filter=False,
                condition_on_previous_text=False,
                no_speech_threshold=0.65,
            )
            raw_text = " ".join(seg.text.strip() for seg in segments).strip()
            min_letters = 1 if args.no_vad else 3
            if not raw_text or len(re.findall(r"[А-Яа-яЁё]", raw_text)) < min_letters:
                skipped_short += 1
                continue
            if HALLUCINATION_RE.search(raw_text):
                skipped_halluc += 1
                continue

            # Добавляем финальную точку, если Whisper не поставил знак препинания
            if raw_text[-1] not in ".!?…":
                raw_text += "."

            clean_text = normalize_ru_text_safe(raw_text, accentor=accentor)

            s_22 = max(0, int(s_t * TARGET_SR))
            e_22 = min(len(wav_22k), int(e_t * TARGET_SR))
            seg_22k = normalize_rms_and_pad(wav_22k[s_22:e_22], sr=TARGET_SR)
            dur = len(seg_22k) / float(TARGET_SR)
            min_clip_dur = 0.25 if args.no_vad else 0.6
            max_clip_dur = 20.0 if args.no_vad else 12.5
            if dur < min_clip_dur or dur > max_clip_dur:
                skipped_short += 1
                continue

            clip_idx += 1
            wav_name = f"{args.name}_{clip_idx:05d}.wav"
            wav_path = wavs_dir / wav_name
            part_path = wavs_dir / (wav_name + ".part.wav")
            sf.write(str(part_path), seg_22k, TARGET_SR, subtype="PCM_16")
            part_path.replace(wav_path)

            rec = {
                "id": f"{args.name}_{clip_idx:05d}",
                "wav": f"wavs/{wav_name}",
                "text": raw_text,
                "text_clean": clean_text,
                "duration": round(dur, 3),
                "source": src_file.name,
                "bw_id": 1,
            }
            records.append(rec)
            total_sec += dur

            # Построчно сбрасываем, чтобы при отключении света ничего не пропало
            with manifest_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec, ensure_ascii=False) + "\n")

            if clip_idx % 25 == 0:
                print(f"  [прогресс] {clip_idx} фраз | {total_sec/60.0:.1f} мин | пример: {clean_text[:65]}")

    # Записываем стандартный LJSpeech metadata.csv (удобно глазами проверять в блокноте/Excel)
    with meta_path.open("w", encoding="utf-8") as cf:
        for r in records:
            stem = Path(r["wav"]).stem
            cf.write(f"{stem}|{r['text_clean']}\n")

    print(
        f"\n[DONE] Готово! Фраз: {len(records)} | Общая длительность: {total_sec/60.0:.2f} мин "
        f"| Отсеяно (короткие/пустые: {skipped_short}, галлюцинации: {skipped_halluc})"
    )
    print(f"  -> Проверь и при желании подправь текст в: {meta_path}")
    print(f"  -> Аудит орфографии и запятых: python pc_tools/07_audit_dataset_text.py --input \"{out_dir}\"")

    if args.zip:
        zip_path = out_dir.parent / f"{args.name}.zip"
        build_zip_archive(out_dir, zip_path)
        sz_mb = zip_path.stat().st_size / (1024 * 1024)
        print(f"  -> Архив для Colab finetune готов: {zip_path} ({sz_mb:.1f} МБ)")


if __name__ == "__main__":
    main()
