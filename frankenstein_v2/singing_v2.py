# -*- coding: utf-8 -*-
"""
singing_v2.py — Певческий режим для FrankensteinTTS v2 (.ust и .ustx).

Не меняет обычную речевую архитектуру и работает на уже обученных чекпоинтах v2:
поверх forced_durations, покадрового forced_f0_frame, energy_delta_frame и breath_flags.

Умеет:
- парсить классические UTAU .ust (включая Mode2 PBS/PBW/PBY/PBM, Mode1 PitchBend, VBR, Intensity)
  и OpenUtau .ustx (включая смены темпа, pitch points, vibrato, свободные кривые pitd/dyn);
- автоматически чистить CV/VCV/CCV-алиасы ('- ка', 'a ка', 'ka_C4' -> 'ка');
- корректно распознавать IPA-гласные и распределять кадры ноты (короткие согласные + тянущаяся гласная);
- строить плавную покадровую кривую F0: питчбенды из партитуры + авто-портаменто (глайд) + авто-вибрато;
- опционально добавлять живые вдохи (<BREATH>) и динамическую огибающую энергии;
- опционально доводить интонацию готового WAV через формантно-сберегающий WORLD-тюнер (pyworld).
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from frankenstein_engine.frontend_ru import latin_word_to_ru_cyrillic, ru_word_to_phonemes
from .config_v2 import FrankensteinV2Config, SYMBOL_TO_ID_V2
from .model_v2 import FrankensteinTTSv2

BREATH_LYRICS = {"br", "BR", "ap", "AP", "breath", "вдох"}
REST_LYRICS = {"", "r", "R", "-", "sil", "pau", "SP", "rest"} | BREATH_LYRICS

# Истинный набор IPA-гласных и служебных/глухих фонем из VOCAB_V2_SYMBOLS
IPA_VOWELS = {"a", "ɐ", "ə", "e", "ɛ", "i", "ɨ", "o", "u", "ʉ", "æ", "ʌ", "ʊ", "ɔ"}
RU_VOWEL_BASES = set("аеёиоуыэюяАЕЁИОУЫЭЮЯ")
MODIFIER_PHONEMES = {"ˈ", "ˌ", "ʲ", "ː"}
UNVOICED_PHONEMES = {"p", "t", "k", "f", "s", "ʃ", "ɕ", "x", "h", "ts", "tʃ", "tɕ", "θ", "ʔ"}


@dataclass
class PitchPoint:
    x_ms: float            # смещение от начала ноты в мс (может быть < 0)
    y_semi: float          # отклонение в полутонах от базовой высоты ноты
    shape: str = "io"      # "io" (S-кривая), "l" (прямая), "i" (ease-in), "o" (ease-out)


@dataclass
class VibratoSpec:
    length_pct: float = 0.0     # % длительности ноты с конца (0..100)
    period_ms: float = 180.0    # период вибрато в мс
    depth_cents: float = 0.0    # полуамплитуда в центах
    fadein_pct: float = 20.0    # % участка вибрато на нарастание
    fadeout_pct: float = 20.0   # % участка вибрато на затухание
    phase_pct: float = 0.0      # начальная фаза (0..100 -> 0..2*pi)
    shift_pct: float = 0.0      # вертикальный сдвиг (-100..100)


@dataclass
class UstNote:
    lyric: str
    length_ticks: int
    midi_note: int
    tempo: float
    is_rest: bool = False
    is_breath: bool = False
    duration_ms: float = 0.0
    start_tick: int = 0
    start_ms: float = 0.0
    intensity: float = 100.0
    pitch_points: Optional[List[PitchPoint]] = None
    snap_first: bool = False
    vibrato: Optional[VibratoSpec] = None
    mode1_pitch_cents: Optional[List[float]] = None
    mode1_pb_start_ms: float = 0.0
    pitd_curve_ms: Optional[List[Tuple[float, float]]] = None   # [(t_rel_ms, cents), ...]
    dyn_curve_ms: Optional[List[Tuple[float, float]]] = None    # [(t_rel_ms, dyn_val), ...]


def _safe_float(s: str, default: float = 0.0) -> float:
    try:
        t = (s or "").strip().replace(",", ".")
        return float(t) if t else default
    except ValueError:
        return default


def _is_explicit_breath(raw: str) -> bool:
    s = (raw or "").strip()
    if s in BREATH_LYRICS:
        return True
    if " " in s:
        parts = [p for p in s.split() if p]
        if parts and parts[-1] in BREATH_LYRICS:
            return True
    return False


def clean_utau_lyric(raw: str) -> str:
    """Убирает VCV-префиксы ('- ка', 'a ка'), скобки и суффиксы высоты ('ка_C4', '↑')."""
    s = (raw or "").strip()
    if s in REST_LYRICS:
        return ""
    if " " in s:
        parts = [p for p in s.split() if p]
        if parts:
            s = parts[-1]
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


def _parse_ust_mode2(cur: Dict[str, str]) -> Optional[List[PitchPoint]]:
    """Парсит UTAU Mode2 параметры PBS / PBW / PBY / PBM в список PitchPoint."""
    pbs_raw = (cur.get("PBS") or "").strip()
    pbw_raw = (cur.get("PBW") or "").strip()
    if not pbs_raw and not pbw_raw:
        return None

    # PBS: "start_ms;start_y" или "start_ms,start_y" или "start_ms"
    if ";" in pbs_raw:
        pbs_parts = pbs_raw.split(";", 1)
    elif "," in pbs_raw:
        pbs_parts = pbs_raw.split(",", 1)
    else:
        pbs_parts = [pbs_raw, "0"]

    x_cur = _safe_float(pbs_parts[0], 0.0)
    y0_tenth = _safe_float(pbs_parts[1] if len(pbs_parts) > 1 else "0", 0.0)

    pbw_vals = [_safe_float(tok, 0.0) for tok in pbw_raw.split(",") if tok.strip() != ""] if pbw_raw else []
    pby_raw = cur.get("PBY", "")
    pby_vals = [_safe_float(tok, 0.0) for tok in pby_raw.split(",")] if pby_raw else []
    pbm_raw = cur.get("PBM", "")
    pbm_vals = [tok.strip().lower() for tok in pbm_raw.split(",")] if pbm_raw else []

    shape_map = {"": "io", "io": "io", "s": "l", "l": "l", "r": "o", "o": "o", "j": "i", "i": "i"}
    pts: List[PitchPoint] = [
        PitchPoint(
            x_ms=x_cur,
            y_semi=y0_tenth * 0.1,
            shape=shape_map.get(pbm_vals[0] if pbm_vals else "", "io"),
        )
    ]
    for idx, w in enumerate(pbw_vals):
        x_cur += max(0.0, w)
        y_tenth = pby_vals[idx] if idx < len(pby_vals) else 0.0
        sh = shape_map.get(pbm_vals[idx + 1] if (idx + 1) < len(pbm_vals) else "", "io")
        pts.append(PitchPoint(x_ms=x_cur, y_semi=y_tenth * 0.1, shape=sh))

    return pts if len(pts) >= 2 else None


def _parse_ust_vbr(vbr_raw: str) -> Optional[VibratoSpec]:
    """Парсит UTAU VBR=length,period,depth,fadein,fadeout,phase,shift."""
    s = (vbr_raw or "").strip()
    if not s:
        return None
    parts = s.split(",")
    if len(parts) < 3:
        return None
    length_pct = _safe_float(parts[0], 0.0)
    period_ms = _safe_float(parts[1], 180.0)
    depth_cents = _safe_float(parts[2], 0.0)
    if length_pct <= 0.0 or period_ms <= 10.0 or abs(depth_cents) < 1e-3:
        return None
    return VibratoSpec(
        length_pct=min(100.0, max(0.0, length_pct)),
        period_ms=max(20.0, period_ms),
        depth_cents=depth_cents,
        fadein_pct=min(100.0, max(0.0, _safe_float(parts[3], 20.0) if len(parts) > 3 else 20.0)),
        fadeout_pct=min(100.0, max(0.0, _safe_float(parts[4], 20.0) if len(parts) > 4 else 20.0)),
        phase_pct=_safe_float(parts[5], 0.0) if len(parts) > 5 else 0.0,
        shift_pct=_safe_float(parts[6], 0.0) if len(parts) > 6 else 0.0,
    )


def parse_ust(path: Path) -> List[UstNote]:
    """Парсит классический .ust файл (INI-блоки [#0000], [#SETTING], Mode2/Mode1, VBR, Intensity)."""
    text = _read_text_auto_enc(path)
    tempo = 120.0
    notes: List[UstNote] = []
    cur_section = ""
    cur: Dict[str, str] = {}
    cursor_tick = 0
    cursor_ms = 0.0

    def _flush():
        nonlocal tempo, cur, cur_section, cursor_tick, cursor_ms
        if not cur_section:
            return
        if cur_section.upper() == "#SETTING":
            if "Tempo" in cur:
                tempo = max(20.0, _safe_float(cur["Tempo"], tempo))
        elif re.match(r"^#\d+$", cur_section):
            if "Tempo" in cur:
                tempo = max(20.0, _safe_float(cur["Tempo"], tempo))
            length = max(1, int(round(_safe_float(cur.get("Length", "480"), 480.0))))
            midi = int(round(_safe_float(cur.get("NoteNum", "60"), 60.0)))
            raw_lyric = cur.get("Lyric", "")
            is_br = _is_explicit_breath(raw_lyric)
            cleaned = clean_utau_lyric(raw_lyric)
            is_rest = (cleaned == "")
            dur_ms = (length / 480.0) * (60000.0 / max(tempo, 20.0))
            intensity = max(0.0, min(200.0, _safe_float(cur.get("Intensity", "100"), 100.0)))
            pitch_pts = _parse_ust_mode2(cur)
            vbr = _parse_ust_vbr(cur.get("VBR", ""))

            mode1_cents: Optional[List[float]] = None
            mode1_start = _safe_float(cur.get("PBStart", "0"), 0.0)
            pb_legacy = (cur.get("PitchBend") or "").strip()
            if pb_legacy and not pitch_pts:
                vals = [_safe_float(x, 0.0) for x in pb_legacy.split(",")]
                if any(abs(v) > 1e-3 for v in vals):
                    mode1_cents = vals

            notes.append(
                UstNote(
                    lyric=cleaned,
                    length_ticks=length,
                    midi_note=midi,
                    tempo=tempo,
                    is_rest=is_rest,
                    is_breath=is_br,
                    duration_ms=dur_ms,
                    start_tick=cursor_tick,
                    start_ms=cursor_ms,
                    intensity=intensity,
                    pitch_points=pitch_pts,
                    vibrato=vbr,
                    mode1_pitch_cents=mode1_cents,
                    mode1_pb_start_ms=mode1_start,
                )
            )
            cursor_tick += length
            cursor_ms += dur_ms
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


class _TempoMap:
    """Точный перевод тиков (480 тиков = четверть) в миллисекунды с учётом смен темпа .ustx."""

    def __init__(self, tempos: List[Tuple[int, float]]):
        cleaned = sorted(((max(0, int(p)), max(20.0, float(b))) for p, b in tempos), key=lambda x: x[0])
        if not cleaned or cleaned[0][0] > 0:
            cleaned.insert(0, (0, cleaned[0][1] if cleaned else 120.0))
        # Дедупликация одинаковых позиций (берём последнее значение)
        dedup: List[Tuple[int, float]] = []
        for pos, bpm in cleaned:
            if dedup and dedup[-1][0] == pos:
                dedup[-1] = (pos, bpm)
            else:
                dedup.append((pos, bpm))
        self.points: List[Tuple[int, float, float]] = []  # (tick, bpm, start_ms)
        acc_ms = 0.0
        for idx, (pos, bpm) in enumerate(dedup):
            if idx > 0:
                prev_pos, prev_bpm, _ = self.points[-1]
                acc_ms += ((pos - prev_pos) / 480.0) * (60000.0 / prev_bpm)
            self.points.append((pos, bpm, acc_ms))

    def tick_to_ms(self, tick: float) -> float:
        cur_pos, cur_bpm, cur_ms = self.points[0]
        for pos, bpm, start_ms in self.points:
            if pos <= tick:
                cur_pos, cur_bpm, cur_ms = pos, bpm, start_ms
            else:
                break
        return cur_ms + ((float(tick) - cur_pos) / 480.0) * (60000.0 / cur_bpm)

    def bpm_at(self, tick: int) -> float:
        bpm_out = self.points[0][1]
        for pos, bpm, _ in self.points:
            if pos <= tick:
                bpm_out = bpm
            else:
                break
        return bpm_out


def _slice_curve_for_span(
    xs_ms: np.ndarray,
    ys_val: np.ndarray,
    t0_ms: float,
    t1_ms: float,
) -> Optional[List[Tuple[float, float]]]:
    """Извлекает участок партитурной кривой OpenUtau (pitd/dyn) для ноты [t0_ms, t1_ms]."""
    if xs_ms.size == 0 or t1_ms <= t0_ms:
        return None
    # Берём точки внутри ноты + ближайших соседей для корректной интерполяции краёв
    i0 = max(0, int(np.searchsorted(xs_ms, t0_ms, side="left")) - 1)
    i1 = min(int(xs_ms.size), int(np.searchsorted(xs_ms, t1_ms, side="right")) + 1)
    sub_x = xs_ms[i0:i1]
    sub_y = ys_val[i0:i1]
    if sub_x.size == 0 or not np.any(np.abs(sub_y) > 1e-3):
        return None
    return [(float(x - t0_ms), float(y)) for x, y in zip(sub_x, sub_y)]


def parse_ustx(path: Path, part_index: int = 0) -> List[UstNote]:
    """Парсит OpenUtau .ustx (YAML/JSON): ноты, смены темпа, pitch points, vibrato, кривые pitd/dyn."""
    text = _read_text_auto_enc(path)
    data: Any = None
    try:
        import yaml  # type: ignore
        data = yaml.safe_load(text)
    except Exception:
        data = json.loads(text)

    if not isinstance(data, dict):
        raise ValueError(f"Некорректный формат .ustx: {path}")

    default_bpm = float(data.get("bpm") or 120.0)
    raw_tempos = data.get("tempos") or []
    tempo_list: List[Tuple[int, float]] = []
    if isinstance(raw_tempos, list):
        for item in raw_tempos:
            if isinstance(item, dict):
                tempo_list.append((int(item.get("position", 0)), float(item.get("bpm", default_bpm))))
    if not tempo_list:
        tempo_list.append((0, default_bpm))
    tmap = _TempoMap(tempo_list)

    parts = data.get("voice_parts") or []
    if not parts:
        return []
    part = parts[min(max(0, int(part_index)), len(parts) - 1)]
    part_offset_tick = int(part.get("position", 0) or 0)
    raw_notes = sorted(part.get("notes") or [], key=lambda n: int(n.get("position", 0)))

    # Свободные кривые OpenUtau (pitd — ручная кривая питча в центах, dyn — динамика)
    pitd_x_ms = np.zeros(0, dtype=np.float64)
    pitd_y = np.zeros(0, dtype=np.float64)
    dyn_x_ms = np.zeros(0, dtype=np.float64)
    dyn_y = np.zeros(0, dtype=np.float64)
    for curve in (part.get("curves") or []):
        if not isinstance(curve, dict):
            continue
        abbr = str(curve.get("abbr", "")).strip().lower()
        cxs = curve.get("xs") or []
        cys = curve.get("ys") or []
        if not cxs or len(cxs) != len(cys):
            continue
        x_ms = np.array([tmap.tick_to_ms(part_offset_tick + float(x)) for x in cxs], dtype=np.float64)
        y_v = np.array([float(y) for y in cys], dtype=np.float64)
        order = np.argsort(x_ms)
        if abbr == "pitd":
            pitd_x_ms, pitd_y = x_ms[order], y_v[order]
        elif abbr == "dyn":
            dyn_x_ms, dyn_y = x_ms[order], y_v[order]

    notes: List[UstNote] = []
    cursor = 0
    for n in raw_notes:
        pos = int(n.get("position", cursor))
        dur = max(1, int(n.get("duration", 480)))
        if pos > cursor:
            gap = pos - cursor
            g_t0 = tmap.tick_to_ms(part_offset_tick + cursor)
            g_t1 = tmap.tick_to_ms(part_offset_tick + pos)
            notes.append(
                UstNote(
                    lyric="",
                    length_ticks=gap,
                    midi_note=60,
                    tempo=tmap.bpm_at(part_offset_tick + cursor),
                    is_rest=True,
                    duration_ms=max(1.0, g_t1 - g_t0),
                    start_tick=cursor,
                    start_ms=g_t0,
                )
            )

        raw_lyric = str(n.get("lyric", ""))
        is_br = _is_explicit_breath(raw_lyric)
        lyric = clean_utau_lyric(raw_lyric)
        midi = int(n.get("tone", 60))
        n_t0 = tmap.tick_to_ms(part_offset_tick + pos)
        n_t1 = tmap.tick_to_ms(part_offset_tick + pos + dur)
        dur_ms = max(1.0, n_t1 - n_t0)

        # Парсим питч-точки OpenUtau
        pitch_pts: Optional[List[PitchPoint]] = None
        snap_first = False
        p_obj = n.get("pitch")
        if isinstance(p_obj, dict):
            snap_first = bool(p_obj.get("snap_first", False))
            p_data = p_obj.get("data") or []
            parsed_pts: List[PitchPoint] = []
            for pt in p_data:
                if isinstance(pt, dict):
                    sh = str(pt.get("shape", "io") or "io").strip().lower()
                    if sh not in ("io", "l", "i", "o"):
                        sh = "io"
                    parsed_pts.append(
                        PitchPoint(
                            x_ms=float(pt.get("x", 0.0)),
                            y_semi=float(pt.get("y", 0.0)) * 0.1,
                            shape=sh,
                        )
                    )
            if len(parsed_pts) >= 2:
                pitch_pts = parsed_pts

        # Парсим вибрато OpenUtau
        vbr_spec: Optional[VibratoSpec] = None
        v_obj = n.get("vibrato")
        if isinstance(v_obj, dict):
            v_len = float(v_obj.get("length", 0.0) or 0.0)
            v_per = float(v_obj.get("period", 175.0) or 175.0)
            v_dep = float(v_obj.get("depth", 0.0) or 0.0)
            if v_len > 0.0 and v_per > 10.0 and abs(v_dep) > 1e-3:
                vbr_spec = VibratoSpec(
                    length_pct=min(100.0, max(0.0, v_len)),
                    period_ms=max(20.0, v_per),
                    depth_cents=v_dep,
                    fadein_pct=min(100.0, max(0.0, float(v_obj.get("in", 20.0) or 20.0))),
                    fadeout_pct=min(100.0, max(0.0, float(v_obj.get("out", 20.0) or 20.0))),
                    phase_pct=float(v_obj.get("shift", 0.0) or 0.0),
                    shift_pct=float(v_obj.get("drift", 0.0) or 0.0),
                )

        # Интенсивность / громкость ноты из note_expressions (если есть vol/dyn)
        intensity = 100.0
        for expr in (n.get("note_expressions") or []):
            if isinstance(expr, dict) and str(expr.get("abbr", "")).lower() in ("vol", "dyn"):
                try:
                    intensity = max(0.0, min(200.0, float(expr.get("value", 100.0))))
                except (TypeError, ValueError):
                    pass

        notes.append(
            UstNote(
                lyric=lyric,
                length_ticks=dur,
                midi_note=midi,
                tempo=tmap.bpm_at(part_offset_tick + pos),
                is_rest=(lyric == ""),
                is_breath=is_br,
                duration_ms=dur_ms,
                start_tick=pos,
                start_ms=n_t0,
                intensity=intensity,
                pitch_points=pitch_pts,
                snap_first=snap_first,
                vibrato=vbr_spec,
                pitd_curve_ms=_slice_curve_for_span(pitd_x_ms, pitd_y, n_t0, n_t1),
                dyn_curve_ms=_slice_curve_for_span(dyn_x_ms, dyn_y, n_t0, n_t1),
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
    if base in IPA_VOWELS:
        return True
    if base.startswith("<en:") and len(base) >= 7:
        # Английские гласные ARPAbet (AA, AE, AH, AO, AW, AY, EH, ER, EY, IH, IY, OW, OY, UH, UW)
        code = base[4:-1]
        return code in {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}
    return any(ch in RU_VOWEL_BASES for ch in base)


def _is_modifier_phoneme(tok: str) -> bool:
    return tok in MODIFIER_PHONEMES


def _is_unvoiced_phoneme(tok: str) -> bool:
    if tok in UNVOICED_PHONEMES:
        return True
    if tok.startswith("<en:"):
        return tok[4:-1] in {"P", "T", "K", "F", "S", "SH", "HH", "CH", "TH"}
    return False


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


def _pick_sustain_vowel_idx(phons: List[str]) -> int:
    """Выбирает индекс гласной, на которой тянется нота (приоритет ударной после 'ˈ', иначе последняя гласная)."""
    vowel_indices = [i for i, p in enumerate(phons) if _is_vowel_phoneme(p)]
    if vowel_indices:
        for vi in vowel_indices:
            if vi > 0 and phons[vi - 1] == "ˈ":
                return vi
        return vowel_indices[-1]
    non_mod = [i for i, p in enumerate(phons) if not _is_modifier_phoneme(p)]
    return non_mod[-1] if non_mod else (len(phons) - 1)


def _allocate_note_frames(total_frames: int, phons: List[str], consonant_frames: int = 3) -> Tuple[List[int], int]:
    """
    Распределяет кадры мела по фонемам слога:
    модификаторы ('ˈ', 'ʲ') получают ровно 1 кадр, согласные — короткую атаку,
    основная гласная тянет весь остаток ноты. Возвращает (durs, sustain_idx).
    """
    n = len(phons)
    if n == 0:
        return [], -1
    total_frames = max(n, int(total_frames))
    target_idx = _pick_sustain_vowel_idx(phons)
    if n == 1:
        return [total_frames], 0

    durs = [1] * n
    rem = total_frames - n
    max_cons_budget = max(0, int(rem * 0.45))
    given = 0
    for i, p in enumerate(phons):
        if i == target_idx or _is_modifier_phoneme(p):
            continue
        add = min(max(0, consonant_frames - 1), max_cons_budget - given)
        if add > 0:
            durs[i] += add
            given += add
    durs[target_idx] += max(0, rem - given)
    return durs, target_idx


def _interp_shape(u: float, shape: str) -> float:
    u = min(1.0, max(0.0, float(u)))
    if shape == "l":
        return u
    if shape == "i":
        return 1.0 - math.cos(0.5 * math.pi * u)
    if shape == "o":
        return math.sin(0.5 * math.pi * u)
    # "io" — классическая S-кривая UTAU / OpenUtau
    return 0.5 * (1.0 - math.cos(math.pi * u))


def _eval_pitch_points(pts: List[PitchPoint], t_rel_ms: float) -> Optional[float]:
    """Вычисляет смещение питча (в полутонах) в момент t_rel_ms, если он попадает в диапазон pts."""
    if len(pts) < 2:
        return None
    if t_rel_ms < pts[0].x_ms or t_rel_ms > pts[-1].x_ms:
        return None
    for idx in range(len(pts) - 1):
        p0, p1 = pts[idx], pts[idx + 1]
        if p0.x_ms <= t_rel_ms <= p1.x_ms:
            span = p1.x_ms - p0.x_ms
            if span <= 1e-6:
                return p1.y_semi
            u = (t_rel_ms - p0.x_ms) / span
            w = _interp_shape(u, p0.shape)
            return p0.y_semi + (p1.y_semi - p0.y_semi) * w
    return pts[-1].y_semi


def _eval_vibrato_semi(vbr: VibratoSpec, t_in_note_ms: float, note_dur_ms: float) -> float:
    """Вычисляет отклонение питча (в полутонах) для спецификации VBR / OpenUtau vibrato."""
    if vbr.length_pct <= 0.0 or note_dur_ms <= 20.0 or abs(vbr.depth_cents) < 1e-3:
        return 0.0
    v_dur = note_dur_ms * (vbr.length_pct / 100.0)
    v_start = note_dur_ms - v_dur
    if t_in_note_ms < v_start or v_dur <= 1e-3:
        return 0.0
    pos = t_in_note_ms - v_start
    u = pos / v_dur  # 0..1

    env = 1.0
    fi = max(0.0, vbr.fadein_pct / 100.0)
    fo = max(0.0, vbr.fadeout_pct / 100.0)
    if fi > 1e-4 and u < fi:
        env *= u / fi
    if fo > 1e-4 and (1.0 - u) < fo:
        env *= (1.0 - u) / fo

    phase = 2.0 * math.pi * (pos / max(20.0, vbr.period_ms) + vbr.phase_pct / 100.0)
    amp_semi = (vbr.depth_cents / 100.0) * env
    shift_semi = amp_semi * (vbr.shift_pct / 100.0)
    return amp_semi * math.sin(phase) + shift_semi


def notes_to_v2_phrases(
    notes: List[UstNote],
    cfg: FrankensteinV2Config,
    base_midi: Optional[float] = None,
    max_phrase_sec: float = 12.0,
    use_ust_pitch: bool = True,
    glide_ms: float = 50.0,
    vibrato_depth: float = 0.25,
    vibrato_rate_hz: float = 5.3,
    vibrato_delay_ms: float = 220.0,
    auto_breath: bool = False,
    dynamic_energy: bool = False,
) -> Tuple[List[Dict[str, Any]], float]:
    """
    Разбивает ноты на фразы и строит готовые тензоры:
    phoneme_ids, lang_ids, forced_durations, forced_f0_semi, forced_f0_frame,
    breath_flags, energy_delta_frame, target_midi_frame и voiced_mask.
    """
    voiced_midis = [n.midi_note for n in notes if not n.is_rest]
    if base_midi is None:
        base_midi = float(np.median(voiced_midis)) if voiced_midis else 60.0

    frames_per_ms = float(cfg.sample_rate) / (1000.0 * float(cfg.hop_length))
    ms_per_frame = 1.0 / frames_per_ms
    max_phrase_frames = int(round(max_phrase_sec * cfg.sample_rate / cfg.hop_length))

    # 1. Группируем ноты во фразы, чтобы не перегружать память на длинных песнях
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
            if n.is_rest and n.duration_ms >= 350.0:
                chunks.append([n])
                continue
        cur_chunk.append(n)
        cur_frames += nf
    if cur_chunk:
        chunks.append(cur_chunk)

    # Если включены авто-вдохи, определяем какие межфразовые паузы 250..900 мс (или явный br/AP)
    # должны «отдать» свои последние ~140 мс под <BREATH> в начале следующей певческой фразы
    # (суммарная длительность трека при этом сохраняется с точностью до кадра!).
    chunk_is_pure_rest = [len(ch) == 1 and ch[0].is_rest for ch in chunks]
    chunk_has_voiced = [any(not x.is_rest for x in ch) for ch in chunks]
    prepend_breath_frames: List[int] = [0] * len(chunks)
    trim_silence_frames: List[int] = [0] * len(chunks)

    if auto_breath:
        for ci in range(len(chunks) - 1):
            if chunk_is_pure_rest[ci] and chunk_has_voiced[ci + 1]:
                rest_n = chunks[ci][0]
                if rest_n.is_breath or (250.0 <= rest_n.duration_ms <= 950.0):
                    nf_rest = max(1, int(round(rest_n.duration_ms * frames_per_ms)))
                    br_ms = min(155.0, max(100.0, rest_n.duration_ms * 0.35))
                    br_f = min(nf_rest, max(6, int(round(br_ms * frames_per_ms))))
                    if br_f >= 4:
                        prepend_breath_frames[ci + 1] = br_f
                        trim_silence_frames[ci] = br_f

    phrases: List[Dict[str, Any]] = []
    eos_tok = "~" if "~" in SYMBOL_TO_ID_V2 else " "
    unk_id = SYMBOL_TO_ID_V2.get(" ", 1)
    breath_tok = "<BREATH>" if "<BREATH>" in SYMBOL_TO_ID_V2 else "<PAUSE>"
    pause_tok = "<PAUSE>" if "<PAUSE>" in SYMBOL_TO_ID_V2 else " "

    for ci, ch in enumerate(chunks):
        if chunk_is_pure_rest[ci]:
            nf = max(0, int(round(ch[0].duration_ms * frames_per_ms)) - trim_silence_frames[ci])
            if nf > 0:
                phrases.append({"is_silence": True, "frames": nf})
            continue

        # 2. Собираем последовательность фонем и метаданные по нотам внутри фразы
        toks: List[str] = ["^"]
        langs: List[int] = [0]
        durs: List[int] = [1]
        f0s_ph: List[float] = [0.0]
        bflags: List[float] = [0.0]
        ph_voiced: List[bool] = [False]
        ph_is_bos_eos: List[bool] = [True]

        note_spans: List[Dict[str, Any]] = []
        breaths_in_phrase = 0
        frame_cursor = 1  # после BOS '^'

        if prepend_breath_frames[ci] > 0:
            bf_len = prepend_breath_frames[ci]
            toks.append(breath_tok)
            langs.append(0)
            durs.append(bf_len)
            f0s_ph.append(0.0)
            bflags.append(1.0)
            ph_voiced.append(False)
            ph_is_bos_eos.append(False)
            frame_cursor += bf_len
            breaths_in_phrase += 1

        for ni, n in enumerate(ch):
            nf = max(1, int(round(n.duration_ms * frames_per_ms)))
            next_is_voiced = any(not x.is_rest for x in ch[ni + 1 : ni + 2])

            if n.is_rest:
                if auto_breath and (n.is_breath or (250.0 <= n.duration_ms <= 950.0 and next_is_voiced)):
                    br_ms = min(155.0, max(100.0, n.duration_ms * 0.45 if not n.is_breath else n.duration_ms * 0.85))
                    br_f = min(nf, max(4, int(round(br_ms * frames_per_ms))))
                    sil_f = nf - br_f
                    if sil_f > 0:
                        toks.append(pause_tok)
                        langs.append(0)
                        durs.append(sil_f)
                        f0s_ph.append(0.0)
                        bflags.append(0.0)
                        ph_voiced.append(False)
                        ph_is_bos_eos.append(False)
                        frame_cursor += sil_f
                    toks.append(breath_tok)
                    langs.append(0)
                    durs.append(br_f)
                    f0s_ph.append(0.0)
                    bflags.append(1.0)
                    ph_voiced.append(False)
                    ph_is_bos_eos.append(False)
                    frame_cursor += br_f
                    breaths_in_phrase += 1
                else:
                    toks.append(pause_tok)
                    langs.append(0)
                    durs.append(nf)
                    f0s_ph.append(0.0)
                    bflags.append(0.0)
                    ph_voiced.append(False)
                    ph_is_bos_eos.append(False)
                    frame_cursor += nf
                continue

            phons, lang = _syllable_to_phonemes(n.lyric)
            if not phons:
                toks.append(pause_tok)
                langs.append(0)
                durs.append(nf)
                f0s_ph.append(0.0)
                bflags.append(0.0)
                ph_voiced.append(False)
                ph_is_bos_eos.append(False)
                frame_cursor += nf
                continue

            note_durs, sustain_idx = _allocate_note_frames(nf, phons)
            note_semi = float(n.midi_note) - float(base_midi)
            n_start_f = frame_cursor
            vow_start_f = n_start_f
            vow_end_f = n_start_f + sum(note_durs)

            for pi, (p, d) in enumerate(zip(phons, note_durs)):
                if pi == sustain_idx:
                    vow_start_f = frame_cursor
                    vow_end_f = frame_cursor + int(d)
                toks.append(p)
                langs.append(lang)
                durs.append(int(d))
                f0s_ph.append(note_semi)
                bflags.append(0.0)
                # Глухие согласные не помечаем как озвонченные для тюнера!
                ph_voiced.append(not _is_unvoiced_phoneme(p) and not _is_modifier_phoneme(p))
                ph_is_bos_eos.append(False)
                frame_cursor += int(d)

            note_spans.append({
                "note": n,
                "start_f": n_start_f,
                "end_f": frame_cursor,
                "vow_start_f": vow_start_f,
                "vow_end_f": vow_end_f,
                "has_explicit_bend": False,
                "has_explicit_vbr": False,
            })

        toks.append(eos_tok)
        langs.append(0)
        durs.append(1)
        f0s_ph.append(0.0)
        bflags.append(0.0)
        ph_voiced.append(False)
        ph_is_bos_eos.append(True)

        total_frames = int(sum(durs))

        # 3. Строим покадровую кривую высоты тона (абсолютный MIDI) и маску озвонченности
        f0_abs_midi = np.full(total_frames, float(base_midi), dtype=np.float32)
        target_midi_frame = np.full(total_frames, np.nan, dtype=np.float32)
        voiced_mask = np.zeros(total_frames, dtype=bool)
        is_note_frame = np.zeros(total_frames, dtype=bool)

        # Заполняем маску voiced_mask пофонемно
        fc = 0
        for d, is_v in zip(durs, ph_voiced):
            if is_v:
                voiced_mask[fc : fc + d] = True
            fc += d

        # Заполняем базовую ступенчатую высоту каждой ноты (и плавно держим высоту на паузах/BOS/EOS)
        if note_spans:
            f0_abs_midi[: note_spans[0]["start_f"]] = float(note_spans[0]["note"].midi_note)
            for idx_ns, sp in enumerate(note_spans):
                s_f, e_f = sp["start_f"], sp["end_f"]
                m_val = float(sp["note"].midi_note)
                f0_abs_midi[s_f:e_f] = m_val
                is_note_frame[s_f:e_f] = True
                if idx_ns + 1 < len(note_spans):
                    next_s = note_spans[idx_ns + 1]["start_f"]
                    if next_s > e_f:
                        # Мягкий мостик на коротких паузах, чтобы pitch_emb не прыгал в 0
                        next_m = float(note_spans[idx_ns + 1]["note"].midi_note)
                        f0_abs_midi[e_f:next_s] = np.linspace(m_val, next_m, next_s - e_f, dtype=np.float32)
            f0_abs_midi[note_spans[-1]["end_f"] :] = float(note_spans[-1]["note"].midi_note)

        # 4. Применяем питч-кривые из .ust / .ustx (Mode2, Mode1, pitd, VBR)
        pitch_curves_used = 0
        if use_ust_pitch and note_spans:
            for idx_ns, sp in enumerate(note_spans):
                note: UstNote = sp["note"]
                s_f, e_f = sp["start_f"], sp["end_f"]
                n_dur_ms = max(1.0, (e_f - s_f) * ms_per_frame)

                # 4a. Mode2 / OpenUtau pitch points (учитываем отрицательный x_ms до начала ноты!)
                if note.pitch_points and len(note.pitch_points) >= 2:
                    pts = [PitchPoint(p.x_ms, p.y_semi, p.shape) for p in note.pitch_points]
                    if note.snap_first and idx_ns > 0:
                        prev_sp = note_spans[idx_ns - 1]
                        if prev_sp["end_f"] == s_f:
                            pts[0].y_semi = float(prev_sp["note"].midi_note - note.midi_note)
                    # Вычисляем диапазон кадров, которые затрагивают эти pitch points
                    f_lo = max(0, s_f + int(math.floor(pts[0].x_ms * frames_per_ms)))
                    f_hi = min(total_frames, s_f + int(math.ceil(pts[-1].x_ms * frames_per_ms)) + 1)
                    applied_any = False
                    for fi in range(f_lo, f_hi):
                        t_rel = (fi - s_f) * ms_per_frame
                        y_off = _eval_pitch_points(pts, t_rel)
                        if y_off is not None:
                            f0_abs_midi[fi] = float(note.midi_note) + float(y_off)
                            applied_any = True
                    if applied_any:
                        sp["has_explicit_bend"] = True
                        pitch_curves_used += 1

                # 4b. Legacy Mode1 PitchBend (шаг 5 мс, центы)
                elif note.mode1_pitch_cents:
                    pb_arr = np.asarray(note.mode1_pitch_cents, dtype=np.float32) / 100.0
                    pb_t0 = float(note.mode1_pb_start_ms)
                    pb_xs = pb_t0 + np.arange(pb_arr.size, dtype=np.float32) * 5.0
                    f_lo = max(0, s_f + int(math.floor(pb_xs[0] * frames_per_ms)))
                    f_hi = min(total_frames, s_f + int(math.ceil(pb_xs[-1] * frames_per_ms)) + 1)
                    if f_hi > f_lo:
                        t_rels = (np.arange(f_lo, f_hi, dtype=np.float32) - s_f) * ms_per_frame
                        f0_abs_midi[f_lo:f_hi] = float(note.midi_note) + np.interp(t_rels, pb_xs, pb_arr)
                        sp["has_explicit_bend"] = True
                        pitch_curves_used += 1

                # 4c. Свободная кривая pitd из OpenUtau (аддитивна в центах)
                if note.pitd_curve_ms:
                    px = np.array([p[0] for p in note.pitd_curve_ms], dtype=np.float32)
                    py = np.array([p[1] for p in note.pitd_curve_ms], dtype=np.float32) / 100.0
                    t_rels = (np.arange(s_f, e_f, dtype=np.float32) - s_f) * ms_per_frame
                    f0_abs_midi[s_f:e_f] += np.interp(t_rels, px, py, left=0.0, right=0.0)
                    sp["has_explicit_bend"] = True
                    pitch_curves_used += 1

                # 4d. Явное вибрато VBR / OpenUtau vibrato
                if note.vibrato is not None:
                    for fi in range(s_f, e_f):
                        t_in = (fi - s_f) * ms_per_frame
                        f0_abs_midi[fi] += float(_eval_vibrato_semi(note.vibrato, t_in, n_dur_ms))
                    sp["has_explicit_vbr"] = True
                    pitch_curves_used += 1

        # 5. Авто-портаменто (плавный S-образный глайд между соседними нотами без явного питчбенда)
        if glide_ms > 1.0 and len(note_spans) >= 2:
            for idx_ns in range(1, len(note_spans)):
                prev_sp = note_spans[idx_ns - 1]
                cur_sp = note_spans[idx_ns]
                if cur_sp["has_explicit_bend"]:
                    continue
                # Смежные ноты (без длинной паузы между ними) с разной высотой
                if cur_sp["start_f"] != prev_sp["end_f"]:
                    continue
                m0 = float(prev_sp["note"].midi_note)
                m1 = float(cur_sp["note"].midi_note)
                if abs(m1 - m0) < 1e-3:
                    continue
                prev_len = prev_sp["end_f"] - prev_sp["start_f"]
                cur_len = cur_sp["end_f"] - cur_sp["start_f"]
                half_f = int(round(min(0.5 * glide_ms * frames_per_ms, 0.35 * prev_len, 0.35 * cur_len)))
                if half_f < 1:
                    continue
                bnd = cur_sp["start_f"]
                g0 = max(prev_sp["start_f"], bnd - half_f)
                g1 = min(cur_sp["end_f"], bnd + half_f)
                span_g = g1 - g0
                if span_g >= 2:
                    u = np.linspace(0.0, 1.0, span_g, dtype=np.float32)
                    w = 0.5 * (1.0 - np.cos(math.pi * u))
                    f0_abs_midi[g0:g1] = m0 + (m1 - m0) * w

        # 6. Авто-вибрато на тянущихся гласных (> vibrato_delay_ms + 80 мс) без явного VBR
        if vibrato_depth > 1e-3 and vibrato_rate_hz > 0.5 and note_spans:
            for sp in note_spans:
                if sp["has_explicit_vbr"]:
                    continue
                vs, ve = sp["vow_start_f"], sp["vow_end_f"]
                v_dur_ms = (ve - vs) * ms_per_frame
                if v_dur_ms < vibrato_delay_ms + 80.0:
                    continue
                t_ms = (np.arange(vs, ve, dtype=np.float32) - vs) * ms_per_frame
                active = t_ms >= vibrato_delay_ms
                if not np.any(active):
                    continue
                t_act = t_ms[active] - vibrato_delay_ms
                rem_ms = v_dur_ms - t_ms[active]
                ramp_in = np.clip(t_act / 180.0, 0.0, 1.0)
                ramp_out = np.clip(rem_ms / 60.0, 0.0, 1.0)
                env = ramp_in * ramp_out
                vib = float(vibrato_depth) * env * np.sin(2.0 * math.pi * float(vibrato_rate_hz) * (t_act / 1000.0))
                f0_abs_midi[vs:ve][active] += vib.astype(np.float32)

        # Заполняем целевую MIDI-кривую для тюнера (только на нотных кадрах)
        target_midi_frame[is_note_frame] = f0_abs_midi[is_note_frame]
        forced_f0_frame = (f0_abs_midi - float(base_midi)).astype(np.float32)

        # 7. Опциональная динамика энергии (атака/наполнение/затухание + Intensity / dyn)
        energy_delta_frame: Optional[List[float]] = None
        if dynamic_energy and note_spans:
            en_delta = np.zeros(total_frames, dtype=np.float32)
            for idx_ns, sp in enumerate(note_spans):
                note = sp["note"]
                s_f, e_f = sp["start_f"], sp["end_f"]
                n_len = e_f - s_f
                if n_len <= 0:
                    continue
                # Сдвиг громкости из UTAU Intensity (100 = 0.0, 0..200 -> -2.0..+1.5)
                if abs(note.intensity - 100.0) > 1.0:
                    base_e = (note.intensity - 100.0) / 65.0
                    en_delta[s_f:e_f] += float(np.clip(base_e, -2.0, 1.5))

                # Кривая dyn из OpenUtau (обычно -240..+120, 0 = нейтрально)
                if note.dyn_curve_ms:
                    dx = np.array([p[0] for p in note.dyn_curve_ms], dtype=np.float32)
                    dy = np.array([p[1] for p in note.dyn_curve_ms], dtype=np.float32) / 100.0
                    t_rels = (np.arange(s_f, e_f, dtype=np.float32) - s_f) * ms_per_frame
                    en_delta[s_f:e_f] += np.clip(np.interp(t_rels, dx, dy, left=0.0, right=0.0), -2.0, 1.5)

                # Мягкая атака в начале фразы / после паузы (~35 мс)
                after_gap = (idx_ns == 0) or (note_spans[idx_ns - 1]["end_f"] < s_f)
                if after_gap:
                    att_f = min(n_len // 2, max(1, int(round(35.0 * frames_per_ms))))
                    if att_f >= 2:
                        en_delta[s_f : s_f + att_f] += np.linspace(-0.75, 0.0, att_f, dtype=np.float32)

                # Плавное наполнение в середине длинной ноты (> 350 мс)
                n_dur_ms = n_len * ms_per_frame
                if n_dur_ms > 350.0:
                    u = np.linspace(0.0, 1.0, n_len, dtype=np.float32)
                    en_delta[s_f:e_f] += 0.30 * np.sin(math.pi * u)

                # Мягкое затухание перед паузой или концом фразы (~80 мс)
                before_gap = (idx_ns + 1 == len(note_spans)) or (note_spans[idx_ns + 1]["start_f"] > e_f)
                if before_gap:
                    rel_f = min(n_len // 2, max(2, int(round(85.0 * frames_per_ms))))
                    if rel_f >= 2:
                        en_delta[e_f - rel_f : e_f] += np.linspace(0.0, -0.95, rel_f, dtype=np.float32)
            energy_delta_frame = en_delta.tolist()

        pids = [SYMBOL_TO_ID_V2.get(t, unk_id) for t in toks]
        phrases.append({
            "is_silence": False,
            "phoneme_ids": pids,
            "lang_ids": langs,
            "forced_durations": durs,
            "forced_f0_semi": f0s_ph,
            "forced_f0_frame": forced_f0_frame.tolist(),
            "breath_flags": bflags if any(b > 0.0 for b in bflags) else None,
            "energy_delta_frame": energy_delta_frame,
            "target_midi_frame": target_midi_frame.tolist(),
            "voiced_mask": voiced_mask.tolist(),
            "total_frames": total_frames,
            "breaths_inserted": breaths_in_phrase,
            "pitch_curves_used": pitch_curves_used,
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
    solver: str = "midpoint",
    sway_coef: float = -1.0,
    part_index: int = 0,
    use_ust_pitch: bool = True,
    glide_ms: float = 50.0,
    vibrato_depth: float = 0.25,
    vibrato_rate_hz: float = 5.3,
    vibrato_delay_ms: float = 220.0,
    auto_breath: bool = False,
    dynamic_energy: bool = False,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Генерирует сквозную мел-спектрограмму и целевую F0-кривую для всей партии .ust/.ustx."""
    dev = device or next(tts_v2.parameters()).device
    notes = load_notes_auto(ust_path, part_index=part_index)
    if not notes:
        raise ValueError(f"В файле {ust_path} не найдено ни одной ноты.")

    phrases, used_base_midi = notes_to_v2_phrases(
        notes,
        cfg,
        base_midi=base_midi,
        use_ust_pitch=use_ust_pitch,
        glide_ms=glide_ms,
        vibrato_depth=vibrato_depth,
        vibrato_rate_hz=vibrato_rate_hz,
        vibrato_delay_ms=vibrato_delay_ms,
        auto_breath=auto_breath,
        dynamic_energy=dynamic_energy,
    )
    mel_parts: List[np.ndarray] = []
    midi_parts: List[np.ndarray] = []
    voiced_parts: List[np.ndarray] = []
    total_breaths = 0
    total_pitch_curves = 0

    for ph in phrases:
        if ph.get("is_silence"):
            nf = int(ph["frames"])
            mel_parts.append(np.full((cfg.n_mels, nf), -11.512925, dtype=np.float32))
            midi_parts.append(np.full(nf, np.nan, dtype=np.float32))
            voiced_parts.append(np.zeros(nf, dtype=bool))
            continue

        pids = torch.tensor([ph["phoneme_ids"]], dtype=torch.long, device=dev)
        lids = torch.tensor([ph["lang_ids"]], dtype=torch.long, device=dev)
        fdur = torch.tensor([ph["forced_durations"]], dtype=torch.long, device=dev)
        ff0_ph = torch.tensor([ph["forced_f0_semi"]], dtype=torch.float32, device=dev)
        ff0_fr = torch.tensor([ph["forced_f0_frame"]], dtype=torch.float32, device=dev)
        bflags_t = (
            torch.tensor([ph["breath_flags"]], dtype=torch.float32, device=dev)
            if ph.get("breath_flags") is not None
            else None
        )
        en_fr_t = (
            torch.tensor([ph["energy_delta_frame"]], dtype=torch.float32, device=dev)
            if ph.get("energy_delta_frame") is not None
            else None
        )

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
                solver=solver,
                sway_coef=sway_coef,
                breath_flags=bflags_t,
                forced_durations=fdur,
                forced_f0_semi=ff0_ph,
                forced_f0_frame=ff0_fr,
                energy_delta_frame=en_fr_t,
            )
        mel_np = out["mel"][0].detach().cpu().numpy().astype(np.float32)
        t_out = mel_np.shape[1]
        t_midi = np.asarray(ph["target_midi_frame"], dtype=np.float32) + float(pitch_shift_semitones)
        v_mask = np.asarray(ph["voiced_mask"], dtype=bool)
        if t_midi.size != t_out:
            t_midi = np.resize(t_midi, t_out)
            v_mask = np.resize(v_mask, t_out)

        mel_parts.append(mel_np)
        midi_parts.append(t_midi)
        voiced_parts.append(v_mask)
        total_breaths += int(ph.get("breaths_inserted", 0))
        total_pitch_curves += int(ph.get("pitch_curves_used", 0))

    full_mel = np.concatenate(mel_parts, axis=1)
    full_target_midi = np.concatenate(midi_parts, axis=0)
    full_voiced_mask = np.concatenate(voiced_parts, axis=0)
    return {
        "mel": full_mel,
        "notes_count": len(notes),
        "phrases_count": len(phrases),
        "base_midi": used_base_midi,
        "target_midi_curve": full_target_midi,
        "voiced_frame_mask": full_voiced_mask,
        "breaths_inserted": total_breaths,
        "pitch_curves_used": total_pitch_curves,
    }


def _resample_target_to_world(
    target_midi: np.ndarray,
    voiced_mask: np.ndarray,
    n_world: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Переносит покадровую MIDI-цель и маску озвонченности с сетки мела на сетку WORLD."""
    n_mel = int(target_midi.size)
    if n_mel == 0 or n_world == 0:
        return np.full(n_world, np.nan, dtype=np.float64), np.zeros(n_world, dtype=bool)
    if n_mel == n_world:
        return target_midi.astype(np.float64), voiced_mask.astype(bool)

    idx_f = np.linspace(0.0, max(0.0, n_mel - 1.0), n_world, dtype=np.float64)
    idx_nn = np.clip(np.round(idx_f).astype(np.int64), 0, n_mel - 1)
    vm_w = voiced_mask[idx_nn].astype(bool)

    finite = np.isfinite(target_midi)
    tm_w = np.full(n_world, np.nan, dtype=np.float64)
    if np.any(finite):
        x_fin = np.flatnonzero(finite).astype(np.float64)
        y_fin = target_midi[finite].astype(np.float64)
        interp_all = np.interp(idx_f, x_fin, y_fin)
        # Сохраняем NaN там, где ближайший кадр мела был паузой
        tm_w[finite[idx_nn]] = interp_all[finite[idx_nn]]
    return tm_w, vm_w


def tune_singing_wav(
    wav: np.ndarray,
    sr: int,
    target_midi_curve: np.ndarray,
    voiced_mask: np.ndarray,
    hop_length: int = 256,
    strength: float = 0.75,
    mode: str = "octave_concert",
    max_shift_semi: float = 5.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Формантно-сберегающая доводка интонации готового вокала через WORLD (pyworld).

    Режимы (`mode`):
    - "octave_concert" (по умолчанию): сохраняет естественную октаву голоса (без «бурундука»),
      но сажает все ноты строго в концертный строй (A4 = 440 Гц) по партитуре;
    - "exact_midi": тянет точно в записанные MIDI-ноты партитуры (+ pitch_shift);
    - "relative": сохраняет природный центр высоты голоса, исправляя только интервалы между нотами.
    """
    strength = float(np.clip(strength, 0.0, 1.0))
    wav_in = np.asarray(wav, dtype=np.float32).reshape(-1)
    if strength <= 1e-4 or wav_in.size < max(512, hop_length * 4):
        return wav_in, {"applied": False, "backend": "off"}

    try:
        import pyworld as pw  # type: ignore
    except Exception:
        return wav_in, {"applied": False, "backend": "pyworld_not_installed"}

    frame_period = 1000.0 * float(hop_length) / float(sr)
    x64 = wav_in.astype(np.float64)

    # 1. Анализ речи/вокала через WORLD (сохраняет тембр и форманты при сдвиге F0!)
    f0, t_axis = pw.dio(x64, sr, f0_floor=60.0, f0_ceil=950.0, frame_period=frame_period)
    f0 = pw.stonemask(x64, f0, t_axis, sr)
    sp = pw.cheaptrick(x64, f0, t_axis, sr)
    ap = pw.d4c(x64, f0, t_axis, sr)

    tm_w, vm_w = _resample_target_to_world(target_midi_curve, voiced_mask, len(f0))
    valid = (f0 > 55.0) & vm_w & np.isfinite(tm_w)
    if int(np.sum(valid)) < 4:
        return wav_in, {"applied": False, "backend": "pyworld_no_voiced_frames"}

    meas_midi = np.zeros_like(f0)
    meas_midi[valid] = 69.0 + 12.0 * np.log2(f0[valid] / 440.0)
    raw_offset = float(np.median(meas_midi[valid] - tm_w[valid]))

    if mode == "exact_midi":
        reg_shift = 0.0
    elif mode == "relative":
        reg_shift = raw_offset
    else:
        # "octave_concert": кратный октаве сдвиг -> свой тембр + идеальный концертный строй!
        reg_shift = 12.0 * round(raw_offset / 12.0)

    eff_target = tm_w + reg_shift
    diff_semi = np.zeros_like(f0)
    diff_semi[valid] = eff_target[valid] - meas_midi[valid]

    # Защита от октавных выбросов F0-детектора (если ошибка > 9 полутонов, считаем сбоем анализа)
    outlier = valid & (np.abs(diff_semi) > 9.0)
    valid_clean = valid & (~outlier)
    if int(np.sum(valid_clean)) < 3:
        return wav_in, {"applied": False, "backend": "pyworld_outliers_only"}

    err_before_cents = float(np.mean(np.abs(diff_semi[valid_clean])) * 100.0)

    shift_semi = np.zeros_like(f0)
    shift_semi[valid_clean] = np.clip(diff_semi[valid_clean], -float(max_shift_semi), float(max_shift_semi)) * strength

    # Лёгкое 3-кадровое сглаживание поправки на смежных озвонченных участках
    if shift_semi.size >= 3:
        ker = np.array([0.25, 0.5, 0.25], dtype=np.float64)
        sm = np.convolve(shift_semi, ker, mode="same")
        shift_semi = np.where(valid_clean, sm, 0.0)

    f0_new = f0.copy()
    f0_new[valid_clean] = np.clip(f0[valid_clean] * (2.0 ** (shift_semi[valid_clean] / 12.0)), 55.0, 1050.0)

    err_after_cents = float(np.mean(np.abs(eff_target[valid_clean] - (meas_midi[valid_clean] + shift_semi[valid_clean]))) * 100.0)

    # 2. Ресинтез WORLD с теми же sp (формантами) и ap (воздухом/согласными)
    y_out = pw.synthesize(f0_new, sp, ap, sr, frame_period=frame_period).astype(np.float32)

    # Выравниваем длину точно под входной WAV
    if y_out.size < wav_in.size:
        y_out = np.pad(y_out, (0, wav_in.size - y_out.size))
    elif y_out.size > wav_in.size:
        y_out = y_out[: wav_in.size]

    # Мягко сохраняем исходный уровень RMS и защищаем от клиппинга
    rms_in = float(np.sqrt(np.mean(wav_in ** 2) + 1e-12))
    rms_out = float(np.sqrt(np.mean(y_out ** 2) + 1e-12))
    if rms_out > 1e-6:
        y_out = y_out * float(np.clip(rms_in / rms_out, 0.5, 2.0))
    peak = float(np.max(np.abs(y_out))) if y_out.size else 0.0
    if peak > 0.98:
        y_out = y_out * (0.98 / peak)

    return y_out.astype(np.float32), {
        "applied": True,
        "backend": "pyworld",
        "mode": mode,
        "strength": strength,
        "reg_shift_semi": round(reg_shift, 2),
        "err_before_cents": round(err_before_cents, 1),
        "err_after_cents": round(err_after_cents, 1),
        "voiced_frames": int(np.sum(valid_clean)),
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
    ap.add_argument("--steps", type=int, default=12, help="Шаги OT-CFM")
    ap.add_argument("--cfg-scale", type=float, default=1.5)
    ap.add_argument("--solver", default="midpoint", choices=["euler", "midpoint"])
    ap.add_argument("--sway-coef", type=float, default=-1.0)
    ap.add_argument("--no-ust-pitch", action="store_true", help="Игнорировать питч-кривые и VBR из .ust/.ustx")
    ap.add_argument("--glide-ms", type=float, default=50.0, help="Авто-портаменто между нотами в мс (0 = выкл)")
    ap.add_argument("--vibrato-depth", type=float, default=0.25, help="Глубина авто-вибрато в полутонах (0 = выкл)")
    ap.add_argument("--vibrato-rate", type=float, default=5.3, help="Частота авто-вибрато в Гц")
    ap.add_argument("--auto-breath", action="store_true", help="Опционально: вставлять мягкие вдохи <BREATH> на паузах")
    ap.add_argument("--dynamic-energy", action="store_true", help="Опционально: динамическая огибающая энергии нот")
    ap.add_argument("--tuner-strength", type=float, default=0.0, help="Опциональный WORLD-тюнер высоты (0.0..1.0)")
    ap.add_argument("--tuner-mode", default="octave_concert", choices=["octave_concert", "exact_midi", "relative"])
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
        n_timesteps=args.steps,
        cfg_scale=args.cfg_scale,
        solver=args.solver,
        sway_coef=args.sway_coef,
        part_index=args.part_index,
        use_ust_pitch=(not args.no_ust_pitch),
        glide_ms=args.glide_ms,
        vibrato_depth=args.vibrato_depth,
        vibrato_rate_hz=args.vibrato_rate,
        auto_breath=args.auto_breath,
        dynamic_energy=args.dynamic_energy,
        device=dev,
    )
    bridge = ModularVocoderBridge(cfg=cfg, mode=args.vocoder_mode, device=str(dev))
    wav = bridge.decode(res["mel"])
    tuner_info = ""
    if args.tuner_strength > 0.0:
        wav, t_st = tune_singing_wav(
            wav,
            sr=cfg.sample_rate,
            target_midi_curve=res["target_midi_curve"],
            voiced_mask=res["voiced_frame_mask"],
            hop_length=cfg.hop_length,
            strength=args.tuner_strength,
            mode=args.tuner_mode,
        )
        if t_st.get("applied"):
            tuner_info = (
                f" | tuner({t_st['mode']}, {t_st['strength']:.2f}): "
                f"{t_st['err_before_cents']:.0f} -> {t_st['err_after_cents']:.0f} cents"
            )
        else:
            tuner_info = f" | tuner skipped ({t_st.get('backend')})"
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_p), wav, cfg.sample_rate, subtype="PCM_16")
    print(
        f"[OK] Спето нот: {res['notes_count']} | base_midi={res['base_midi']:.1f} "
        f"| кривых={res['pitch_curves_used']} | вдохов={res['breaths_inserted']}{tuner_info} -> {out_p}"
    )


if __name__ == "__main__":
    main()
