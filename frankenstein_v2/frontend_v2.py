# -*- coding: utf-8 -*-
"""
frontend_v2.py — Русский препроцессор для v2 с нативным мини-SSML, акцентом, шёпотом и вдохом.

Поддерживает:
- <pause=300ms> / <pause=0.5s> -> токен <PAUSE> с точной длительностью в мс;
- <prosody rate="0.85" pitch="+2">...</prosody> -> пофонемные множители длительности и тона;
- <whisper level="0.8">...</whisper> -> пофонемный уровень шёпота 0..1;
- <breath/> -> короткий вдох (токен <BREATH> + снижение энергии и тона);
- *слово* -> токен логического акцента <EMPH> и мягкое выделение интонации;
- Восклицание `!` -> маркер экспрессии <EXC>.
"""

import re
from typing import Any, Dict, List, Tuple
from frankenstein_engine.frontend_ru import (
    TOKEN_PATTERN,
    latin_word_to_ru_cyrillic,
    ru_word_to_phonemes,
)
from .config_v2 import SYMBOL_TO_ID_V2

TAG_RE = re.compile(
    r"<pause\s*=\s*(?P<pv>[0-9]+(?:\.[0-9]+)?)\s*(?P<pu>ms|s|мс|с)?\s*/?>"
    r"|<whisper\b(?P<wattrs>[^>]*)>(?P<winner>.*?)</whisper>"
    r"|<prosody\b(?P<pattrs>[^>]*)>(?P<pinner>.*?)</prosody>"
    r"|<breath\s*/?>"
    r"|\*(?P<eword>[^\*]+)\*",
    flags=re.IGNORECASE | re.DOTALL,
)

BREATH_MS = 260.0


def _encode_plain_chunk(
    text: str,
    rate: float,
    pitch_delta: float,
    emph: bool = False,
    whisper: float = 0.0,
) -> Tuple[List[str], List[int], List[float], List[float], List[float], List[float]]:
    tokens: List[str] = []
    langs: List[int] = []
    rates: List[float] = []
    pitches: List[float] = []
    pauses_ms: List[float] = []
    whisper_lv: List[float] = []

    def _add(tok: str, lang: int, r: float, p: float, pause: float = 0.0) -> None:
        tokens.append(tok)
        langs.append(lang)
        rates.append(r)
        pitches.append(p)
        pauses_ms.append(pause)
        whisper_lv.append(whisper)

    if emph:
        _add("<EMPH>", 0, 1.0, 0.0)

    parts = TOKEN_PATTERN.findall(text)
    for part in parts:
        if part in ("<sp1>", "<sp2>", "<sp3>"):
            _add(part, 0, rate, pitch_delta)
        elif part in ",.:!?-":
            if tokens and tokens[-1] != " ":
                _add(" ", 0, 1.0, 0.0)
            _add(part, 0, 1.0, 0.0)
            _add(" ", 0, 1.0, 0.0)
        elif re.match(r"^[A-Za-z]", part):
            ru_approx = latin_word_to_ru_cyrillic(part)
            for p in ru_word_to_phonemes(ru_approx):
                _add(p, 1, rate, pitch_delta)
            _add(" ", 1, 1.0, 0.0)
        else:
            for p in ru_word_to_phonemes(part):
                _add(p, 0, rate, pitch_delta)
            _add(" ", 0, 1.0, 0.0)

    if emph and tokens:
        while tokens and tokens[-1] == " ":
            tokens.pop(); langs.pop(); rates.pop(); pitches.pop(); pauses_ms.pop(); whisper_lv.pop()
        _add("<EMPH>", 0, 1.0, 0.0)
        _add(" ", 0, 1.0, 0.0)

    return tokens, langs, rates, pitches, pauses_ms, whisper_lv


def text_to_v2_inputs(raw_text: str) -> Dict[str, Any]:
    """Преобразует текст с мини-SSML в тензорные списки для FrankensteinTTSv2."""
    text = (raw_text or "").strip()
    is_question = "?" in text
    is_excl = "!" in text and not is_question

    tokens: List[str] = ["^"]
    langs: List[int] = [0]
    rates: List[float] = [1.0]
    pitches: List[float] = [0.0]
    pauses_ms: List[float] = [0.0]
    whisper_lv: List[float] = [0.0]
    breath_flags: List[float] = [0.0]

    def _extend(bundle) -> None:
        t, l, r, p, pm, wl = bundle
        tokens.extend(t); langs.extend(l); rates.extend(r)
        pitches.extend(p); pauses_ms.extend(pm); whisper_lv.extend(wl)
        breath_flags.extend([0.0] * len(t))

    def _single(tok: str, pause: float = 0.0, breath: float = 0.0, whisper: float = 0.0) -> None:
        tokens.append(tok); langs.append(0)
        rates.append(1.0); pitches.append(0.0)
        pauses_ms.append(pause); whisper_lv.append(whisper); breath_flags.append(breath)

    if is_question:
        _single("<Q>")
    elif is_excl:
        _single("<EXC>")

    def _walk(chunk: str, rate: float, pitch_delta: float, emph: bool = False, whisper: float = 0.0):
        pos = 0
        for m in TAG_RE.finditer(chunk):
            before = chunk[pos:m.start()]
            if before.strip():
                _extend(_encode_plain_chunk(before, rate, pitch_delta, emph=emph, whisper=whisper))

            if m.group("pv") is not None:
                val = float(m.group("pv"))
                unit = (m.group("pu") or "ms").lower()
                ms = val * 1000.0 if unit in ("s", "с") else val
                _single("<PAUSE>", pause=max(20.0, min(5000.0, ms)), whisper=whisper)
            elif m.group("winner") is not None:
                attrs = m.group("wattrs") or ""
                wm = re.search(r"level\s*=\s*[\"']?([0-9]+(?:\.[0-9]+)?)[\"']?", attrs, flags=re.I)
                sub_w = max(0.0, min(1.0, float(wm.group(1)) if wm else 0.8))
                _walk(
                    m.group("winner") or "",
                    rate,
                    pitch_delta,
                    emph=emph,
                    whisper=max(whisper, sub_w),
                )
            elif m.group("pinner") is not None:
                attrs = m.group("pattrs") or ""
                rm = re.search(r"rate\s*=\s*[\"']?([0-9]+(?:\.[0-9]+)?)[\"']?", attrs, flags=re.I)
                pm = re.search(r"pitch\s*=\s*[\"']?([+\-]?[0-9]+(?:\.[0-9]+)?)[\"']?", attrs, flags=re.I)
                sub_rate = max(0.35, min(2.5, rate * (float(rm.group(1)) if rm else 1.0)))
                sub_pitch = pitch_delta + (float(pm.group(1)) if pm else 0.0)
                _walk(m.group("pinner") or "", sub_rate, sub_pitch, emph=emph, whisper=whisper)
            elif m.group("eword") is not None:
                # rate < 1.0 означает медленнее (в model_v2 длительность делится на rate_scales)
                _walk(
                    m.group("eword") or "",
                    max(0.35, rate * 0.90),
                    pitch_delta + 1.2,
                    emph=True,
                    whisper=whisper,
                )
            elif m.group(0).lower().startswith("<breath"):
                _single("<BREATH>", pause=BREATH_MS, breath=1.0, whisper=whisper)

            pos = m.end()

        tail = chunk[pos:]
        if tail.strip():
            _extend(_encode_plain_chunk(tail, rate, pitch_delta, emph=emph, whisper=whisper))

    _walk(text, 1.0, 0.0, emph=False)

    while tokens and tokens[-1] == " ":
        tokens.pop(); langs.pop(); rates.pop(); pitches.pop()
        pauses_ms.pop(); whisper_lv.pop(); breath_flags.pop()

    if is_question:
        _single("<Q>")
    elif is_excl:
        _single("<EXC>")

    _single("~")

    ids = [SYMBOL_TO_ID_V2.get(t, SYMBOL_TO_ID_V2[" "]) for t in tokens]
    return {
        "phoneme_str": " ".join(tokens[1:-1]),
        "phoneme_ids": ids,
        "lang_ids": langs,
        "rate_scales": rates,
        "pitch_deltas": pitches,
        "pause_ms": pauses_ms,
        "whisper_levels": whisper_lv,
        "breath_flags": breath_flags,
    }
