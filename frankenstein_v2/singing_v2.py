# -*- coding: utf-8 -*-
"""
singing_v2.py — Певческий режим для FrankensteinTTS v2 (.ust и .ustx).

Не меняет обычную речевую архитектуру: работает поверх опциональных
forced_durations и forced_f0_semi в FrankensteinTTSv2.infer().

Умеет:
- парсить классические UTAU .ust и OpenUtau .ustx (первая или выбранная дорожка);
- автоматически чистить CV/VCV/CCV-алиасы ('- ка', 'a ка', 'ka_C4' -> 'ка');
- переводить латинские слоги (romaji/англ.) в русские фонемы или разбирать кириллицу;
- точно распределять длительность ноты по фонемам слога (короткие согласные + тянущаяся гласная);
- разбивать длинную песню по паузам на фразы и склеивать с сохранением точного тайминга.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from frankenstein_engine.frontend_ru import latin_word_to_ru_cyrillic, ru_word_to_phonemes
from .config_v2 import FrankensteinV2Config, SYMBOL_TO_ID_V2
from .model_v2 import FrankensteinTTSv2

REST_LYRICS = {"", "r", "R", "-", "sil", "pau", "SP", "AP", "br", "rest"}
RU_VOWEL_BASES = set("аеёиоуыэюяАЕЁИОУЫЭЮЯ")


@dataclass
class UstNote:
    lyric: str
    length_ticks: int
    midi_note: int
    tempo: float
    is_rest: bool = False
    duration_ms: float = 0.0


def clean_utau_lyric(raw: str) -> str:
    """Убирает VCV-префиксы ('- ка', 'a ка'), скобки и суффиксы высоты ('ка_C4', '↑')."""
    s = (raw or "").strip()
    if s in REST_LYRICS:
        return ""
    # Убираем VCV/CCV префикс до пробела: "a ка" -> "ка", "- la" -> "la"
    if " " in s:
        parts = [p for p in s.split() if p]
        if parts:
            s = parts[-1]
    # Убираем служебные суффиксы нот/выразительности: _C4, _F#3, +1, ↑, ↓, ?
    s = re.sub(r"_[A-Ga-g][#b]?-?\d+$", "", s)
    s = s.strip("[](){}<>↑↓~*")
    if s in REST_LYRICS:
        return ""
    return s


def _read_text_auto_enc(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "cp1251", "cp932", "shift_jis", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def parse_ust(path: Path) -> List[UstNote]:
    """Парсит классический .ust файл (INI-блоки [#0000], [#SETTING], ...)."""
    text = _read_text_auto_enc(path)
    tempo = 120.0
    notes: List[UstNote] = []
    cur_section = ""
    cur: Dict[str, str] = {}

    def _flush():
        nonlocal tempo, cur, cur_section
        if not cur_section:
            return
        if cur_section.upper() == "#SETTING":
            if "Tempo" in cur:
                try:
                    tempo = float(cur["Tempo"].replace(",", "."))
                except ValueError:
                    pass
        elif re.match(r"^#\d+$", cur_section):
            if "Tempo" in cur:
                try:
                    tempo = float(cur["Tempo"].replace(",", "."))
                except ValueError:
                    pass
            length = int(float(cur.get("Length", "480").replace(",", ".")))
            midi = int(float(cur.get("NoteNum", "60").replace(",", ".")))
            raw_lyric = cur.get("Lyric", "")
            cleaned = clean_utau_lyric(raw_lyric)
            is_rest = (cleaned == "")
            dur_ms = (length / 480.0) * (60000.0 / max(tempo, 20.0))
            notes.append(
                UstNote(
                    lyric=cleaned,
                    length_ticks=length,
                    midi_note=midi,
                    tempo=tempo,
                    is_rest=is_rest,
                    duration_ms=dur_ms,
                )
            )
        cur = {}

    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            _flush()
            cur_section = line[1:-1].strip()
            continue
        if "=" in line:
            k, v = line.split("=", 1)
            cur[k.strip()] = v.strip()
    _flush()
    return notes


def parse_ustx(path: Path, part_index: int = 0) -> List[UstNote]:
    """Парсит OpenUtau .ustx (YAML или JSON)."""
    text = _read_text_auto_enc(path)
    data: Any = None
    try:
        import yaml  # type: ignore
        data = yaml.safe_load(text)
    except Exception:
        data = json.loads(text)

    if not isinstance(data, dict):
        raise ValueError(f"Некорректный формат .ustx: {path}")

    tempo = float(data.get("bpm") or 120.0)
    tempos = data.get("tempos") or []
    if tempos and isinstance(tempos, list) and isinstance(tempos[0], dict):
        tempo = float(tempos[0].get("bpm", tempo))

    parts = data.get("voice_parts") or []
    if not parts:
        return []
    part = parts[min(max(0, int(part_index)), len(parts) - 1)]
    raw_notes = sorted(part.get("notes") or [], key=lambda n: int(n.get("position", 0)))

    notes: List[UstNote] = []
    cursor = 0
    for n in raw_notes:
        pos = int(n.get("position", cursor))
        dur = max(1, int(n.get("duration", 480)))
        if pos > cursor:
            gap = pos - cursor
            notes.append(
                UstNote(
                    lyric="",
                    length_ticks=gap,
                    midi_note=60,
                    tempo=tempo,
                    is_rest=True,
                    duration_ms=(gap / 480.0) * (60000.0 / max(tempo, 20.0)),
                )
            )
        lyric = clean_utau_lyric(str(n.get("lyric", "")))
        midi = int(n.get("tone", 60))
        notes.append(
            UstNote(
                lyric=lyric,
                length_ticks=dur,
                midi_note=midi,
                tempo=tempo,
                is_rest=(lyric == ""),
                duration_ms=(dur / 480.0) * (60000.0 / max(tempo, 20.0)),
            )
        )
        cursor = pos + dur
    return notes


def load_notes_auto(path: Path, part_index: int = 0) -> List[UstNote]:
    suf = path.suffix.lower()
    if suf == ".ustx":
        return parse_ustx(path, part_index=part_index)
    return parse_ust(path)


def _is_vowel_phoneme(tok: str) -> bool:
    base = tok.lstrip("+")
    return any(ch in RU_VOWEL_BASES for ch in base)


def _syllable_to_phonemes(syllable: str) -> Tuple[List[str], int]:
    """Возвращает список фонем из словаря v2 и lang_id (0=RU, 1=EN->RU)."""
    if not syllable:
        return [], 0
    if re.search(r"[A-Za-z]", syllable):
        ru_approx = latin_word_to_ru_cyrillic(syllable)
        phons = [p for p in ru_word_to_phonemes(ru_approx) if p in SYMBOL_TO_ID_V2]
        return phons, 1
    phons = [p for p in ru_word_to_phonemes(syllable) if p in SYMBOL_TO_ID_V2]
    return phons, 0


def _allocate_note_frames(total_frames: int, phons: List[str], consonant_frames: int = 3) -> List[int]:
    """
    Распределяет кадры мела по фонемам слога:
    согласные получают короткую атаку, гласная (или последняя фонема) тянет остаток ноты.
    Сумма кадров строго равна total_frames.
    """
    n = len(phons)
    if n == 0:
        return []
    total_frames = max(n, int(total_frames))
    if n == 1:
        return [total_frames]

    vowel_indices = [i for i, p in enumerate(phons) if _is_vowel_phoneme(p)]
    target_idx = vowel_indices[-1] if vowel_indices else (n - 1)

    durs = [1] * n
    rem = total_frames - n
    # Раздаём согласным до consonant_frames (не забирая больше половины ноты)
    max_cons_budget = max(0, rem // 2)
    given = 0
    for i in range(n):
        if i == target_idx:
            continue
        add = min(max(0, consonant_frames - 1), max_cons_budget - given)
        if add > 0:
            durs[i] += add
            given += add
    durs[target_idx] += max(0, rem - given)
    return durs


def notes_to_v2_phrases(
    notes: List[UstNote],
    cfg: FrankensteinV2Config,
    base_midi: Optional[float] = None,
    max_phrase_sec: float = 12.0,
) -> Tuple[List[Dict[str, Any]], float]:
    """
    Разбивает ноты на фразы (по длинным паузам или лимиту длины) и строит
    готовые тензорные списки phoneme_ids, lang_ids, forced_durations, forced_f0_semi.
    """
    voiced_midis = [n.midi_note for n in notes if not n.is_rest]
    if base_midi is None:
        base_midi = float(np.median(voiced_midis)) if voiced_midis else 60.0

    frames_per_ms = float(cfg.sample_rate) / (1000.0 * float(cfg.hop_length))
    max_phrase_frames = int(round(max_phrase_sec * cfg.sample_rate / cfg.hop_length))

    # Группируем ноты во фразы, чтобы не перегружать память на длинных песнях
    chunks: List[List[UstNote]] = []
    cur_chunk: List[UstNote] = []
    cur_frames = 0
    for n in notes:
        nf = max(1, int(round(n.duration_ms * frames_per_ms)))
        if cur_chunk and (
            (n.is_rest and n.duration_ms >= 350.0 and cur_frames > int(2.0 * cfg.sample_rate / cfg.hop_length))
            or (cur_frames + nf > max_phrase_frames)
        ):
            chunks.append(cur_chunk)
            cur_chunk = []
            cur_frames = 0
            # Длинную паузу между фразами не тащим в конец предыдущей, а оставим как отдельную тишину
            if n.is_rest and n.duration_ms >= 350.0:
                chunks.append([n])
                continue
        cur_chunk.append(n)
        cur_frames += nf
    if cur_chunk:
        chunks.append(cur_chunk)

    phrases: List[Dict[str, Any]] = []
    for ch in chunks:
        # Чистая пауза между фразами -> рендерим тишиной нужной длины
        if len(ch) == 1 and ch[0].is_rest:
            nf = max(1, int(round(ch[0].duration_ms * frames_per_ms)))
            phrases.append({"is_silence": True, "frames": nf})
            continue

        toks = ["^"]
        langs = [0]
        durs = [1]
        f0s = [0.0]

        for n in ch:
            nf = max(1, int(round(n.duration_ms * frames_per_ms)))
            if n.is_rest:
                toks.append("<PAUSE>")
                langs.append(0)
                durs.append(nf)
                f0s.append(0.0)
                continue

            phons, lang = _syllable_to_phonemes(n.lyric)
            if not phons:
                toks.append("<PAUSE>")
                langs.append(0)
                durs.append(nf)
                f0s.append(0.0)
                continue

            note_durs = _allocate_note_frames(nf, phons)
            note_semi = float(n.midi_note) - float(base_midi)
            for p, d in zip(phons, note_durs):
                toks.append(p)
                langs.append(lang)
                durs.append(int(d))
                f0s.append(note_semi)

        toks.append("$")
        langs.append(0)
        durs.append(1)
        f0s.append(0.0)

        unk_id = SYMBOL_TO_ID_V2.get(" ", 1)
        pids = [SYMBOL_TO_ID_V2.get(t, unk_id) for t in toks]
        phrases.append({
            "is_silence": False,
            "phoneme_ids": pids,
            "lang_ids": langs,
            "forced_durations": durs,
            "forced_f0_semi": f0s,
            "total_frames": int(sum(durs)),
        })

    return phrases, float(base_midi)


def synthesize_ust(
    tts_v2: FrankensteinTTSv2,
    cfg: FrankensteinV2Config,
    ust_path: Path,
    speaker_id: int = 0,
    speaker_weights: Optional[Dict[int, float]] = None,
    active_speaker_ids: Optional[List[int]] = None,
    base_midi: Optional[float] = None,
    pitch_shift_semitones: float = 0.0,
    n_timesteps: Optional[int] = None,
    cfg_scale: Optional[float] = None,
    part_index: int = 0,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Генерирует сквозную мел-спектрограмму для всей партии .ust/.ustx."""
    dev = device or next(tts_v2.parameters()).device
    notes = load_notes_auto(ust_path, part_index=part_index)
    if not notes:
        raise ValueError(f"В файле {ust_path} не найдено ни одной ноты.")

    phrases, used_base_midi = notes_to_v2_phrases(notes, cfg, base_midi=base_midi)
    mel_parts: List[np.ndarray] = []

    for ph in phrases:
        if ph.get("is_silence"):
            mel_parts.append(np.full((cfg.n_mels, int(ph["frames"])), -11.512925, dtype=np.float32))
            continue

        pids = torch.tensor([ph["phoneme_ids"]], dtype=torch.long, device=dev)
        lids = torch.tensor([ph["lang_ids"]], dtype=torch.long, device=dev)
        fdur = torch.tensor([ph["forced_durations"]], dtype=torch.long, device=dev)
        ff0 = torch.tensor([ph["forced_f0_semi"]], dtype=torch.float32, device=dev)

        with torch.no_grad():
            out = tts_v2.infer(
                pids,
                lids,
                speaker_id=speaker_id,
                speaker_weights=speaker_weights,
                active_speaker_ids=active_speaker_ids,
                pitch_shift_semitones=pitch_shift_semitones,
                n_timesteps=n_timesteps,
                cfg_scale=cfg_scale,
                forced_durations=fdur,
                forced_f0_semi=ff0,
            )
        mel_parts.append(out["mel"][0].detach().cpu().numpy().astype(np.float32))

    full_mel = np.concatenate(mel_parts, axis=1)
    return {
        "mel": full_mel,
        "notes_count": len(notes),
        "phrases_count": len(phrases),
        "base_midi": used_base_midi,
    }


def main():
    ap = argparse.ArgumentParser(description="Синтез пения FrankensteinTTS v2 по файлу .ust или .ustx")
    ap.add_argument("--ust", required=True, help="Путь к .ust или .ustx")
    ap.add_argument("--ckpt", required=True, help="Путь к .pt чекпоинту frankenstein_v2")
    ap.add_argument("--out", default="eval_outputs/singing_v2.wav", help="Выходной WAV")
    ap.add_argument("--speaker-id", type=int, default=0)
    ap.add_argument("--part-index", type=int, default=0, help="Индекс дорожки в .ustx")
    ap.add_argument("--base-midi", type=float, default=None, help="Базовая нота (по умолчанию медиана партии)")
    ap.add_argument("--pitch-shift", type=float, default=0.0, help="Сдвиг тона в полутонах")
    ap.add_argument("--vocoder-mode", default="bigvgan_pt")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    import soundfile as sf
    from frankenstein_engine.vocoder_bridge import ModularVocoderBridge

    dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
    cfg = FrankensteinV2Config(**ck.get("config", {}))
    tts = FrankensteinTTSv2(cfg).to(dev).eval()
    sd = ck.get("model", {})
    has_lora_keys = any(".lora_a." in k or ".lora_b." in k for k in sd.keys())
    if has_lora_keys:
        tts.enable_lora_finetune(new_speaker_id=int(ck.get("finetune_speaker_id") or 5), donor_speaker_id=0)
    tts.load_state_dict(sd, strict=False)
    if has_lora_keys:
        tts.merge_lora_weights()

    res = synthesize_ust(
        tts,
        cfg,
        Path(args.ust),
        speaker_id=args.speaker_id,
        base_midi=args.base_midi,
        pitch_shift_semitones=args.pitch_shift,
        part_index=args.part_index,
        device=dev,
    )
    bridge = ModularVocoderBridge(cfg=cfg, mode=args.vocoder_mode, device=str(dev))
    wav = bridge.mel_to_wav(res["mel"])
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_p), wav, cfg.sample_rate, subtype="PCM_16")
    print(f"[OK] Спето нот: {res['notes_count']} | base_midi={res['base_midi']:.1f} -> {out_p}")


if __name__ == "__main__":
    main()
