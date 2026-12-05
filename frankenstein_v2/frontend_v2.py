# -*- coding: utf-8 -*-
"""
frontend_v2.py — Русский препроцессор для v2 с нативным мини-SSML и логическим акцентом.

Поддерживает:
- <pause=300ms> / <pause=0.5s> -> токен <PAUSE> с точной длительностью в мс;
- <prosody rate="0.85" pitch="+2">...</prosody> -> пофонемные множители длительности и тона;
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

_TAG_OR_EMPH_RE = re.compile(
    r"(<pause\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*(ms|s|мс|с)?\s*/?>|<prosody\b([^>]*)>(.*?)</prosody>|\*([^\*]+)\*)",
    flags=re.IGNORECASE | re.DOTALL,
)


def _encode_plain_chunk(
    text: str,
    rate: float,
    pitch_delta: float,
    emph: bool = False,
) -> Tuple[List[str], List[int], List[float], List[float], List[float]]:
    tokens: List[str] = []
    langs: List[int] = []
    rates: List[float] = []
    pitches: List[float] = []
    pauses_ms: List[float] = []

    if emph:
        tokens.append("<EMPH>")
        langs.append(0)
        rates.append(1.0)
        pitches.append(0.0)
        pauses_ms.append(0.0)

    parts = TOKEN_PATTERN.findall(text)
    for part in parts:
        if part in ("<sp1>", "<sp2>", "<sp3>"):
            tokens.append(part); langs.append(0)
            rates.append(rate); pitches.append(pitch_delta); pauses_ms.append(0.0)
        elif part in ",.:!?-":
            if tokens and tokens[-1] != " ":
                tokens.append(" "); langs.append(0)
                rates.append(1.0); pitches.append(0.0); pauses_ms.append(0.0)
            tokens.append(part); langs.append(0)
            rates.append(1.0); pitches.append(0.0); pauses_ms.append(0.0)
            tokens.append(" "); langs.append(0)
            rates.append(1.0); pitches.append(0.0); pauses_ms.append(0.0)
        elif re.match(r"^[A-Za-z]", part):
            ru_approx = latin_word_to_ru_cyrillic(part)
            phons = ru_word_to_phonemes(ru_approx)
            for p in phons:
                tokens.append(p); langs.append(1)
                rates.append(rate); pitches.append(pitch_delta); pauses_ms.append(0.0)
            tokens.append(" "); langs.append(1)
            rates.append(1.0); pitches.append(0.0); pauses_ms.append(0.0)
        else:
            phons = ru_word_to_phonemes(part)
            for p in phons:
                tokens.append(p); langs.append(0)
                rates.append(rate); pitches.append(pitch_delta); pauses_ms.append(0.0)
            tokens.append(" "); langs.append(0)
            rates.append(1.0); pitches.append(0.0); pauses_ms.append(0.0)

    if emph and tokens:
        while tokens and tokens[-1] == " ":
            tokens.pop(); langs.pop(); rates.pop(); pitches.pop(); pauses_ms.pop()
        tokens.append("<EMPH>"); langs.append(0)
        rates.append(1.0); pitches.append(0.0); pauses_ms.append(0.0)
        tokens.append(" "); langs.append(0)
        rates.append(1.0); pitches.append(0.0); pauses_ms.append(0.0)

    return tokens, langs, rates, pitches, pauses_ms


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

    if is_question:
        tokens.append("<Q>"); langs.append(0); rates.append(1.0); pitches.append(0.0); pauses_ms.append(0.0)
    elif is_excl:
        tokens.append("<EXC>"); langs.append(0); rates.append(1.0); pitches.append(0.0); pauses_ms.append(0.0)

    def _walk(chunk: str, rate: float, pitch_delta: float, emph: bool = False):
        pos = 0
        for m in _TAG_OR_EMPH_RE.finditer(chunk):
            before = chunk[pos:m.start()]
            if before.strip():
                t, l, r, p, pm = _encode_plain_chunk(before, rate, pitch_delta, emph=emph)
                tokens.extend(t); langs.extend(l); rates.extend(r); pitches.extend(p); pauses_ms.extend(pm)

            if m.group(2) is not None:
                val = float(m.group(2))
                unit = (m.group(3) or "ms").lower()
                ms = val * 1000.0 if unit in ("s", "с") else val
                tokens.append("<PAUSE>"); langs.append(0)
                rates.append(1.0); pitches.append(0.0); pauses_ms.append(max(20.0, min(5000.0, ms)))
            elif m.group(5) is not None:
                attrs = m.group(4) or ""
                inner = m.group(5) or ""
                rm = re.search(r"rate\s*=\s*[\"']?([0-9]+(?:\.[0-9]+)?)[\"']?", attrs, flags=re.I)
                pm = re.search(r"pitch\s*=\s*[\"']?([+\-]?[0-9]+(?:\.[0-9]+)?)[\"']?", attrs, flags=re.I)
                sub_rate = max(0.35, min(2.5, rate * (float(rm.group(1)) if rm else 1.0)))
                sub_pitch = pitch_delta + (float(pm.group(1)) if pm else 0.0)
                _walk(inner, sub_rate, sub_pitch, emph=emph)
            elif m.group(6) is not None:
                # rate < 1.0 означает медленнее (в model_v2 длительность делится на rate_scales)
                _walk(m.group(6), max(0.35, rate * 0.90), pitch_delta + 1.2, emph=True)

            pos = m.end()

        tail = chunk[pos:]
        if tail.strip():
            t, l, r, p, pm = _encode_plain_chunk(tail, rate, pitch_delta, emph=emph)
            tokens.extend(t); langs.extend(l); rates.extend(r); pitches.extend(p); pauses_ms.extend(pm)

    _walk(text, 1.0, 0.0, emph=False)

    while tokens and tokens[-1] == " ":
        tokens.pop(); langs.pop(); rates.pop(); pitches.pop(); pauses_ms.pop()

    if is_question:
        tokens.append("<Q>"); langs.append(0); rates.append(1.0); pitches.append(0.0); pauses_ms.append(0.0)
    elif is_excl:
        tokens.append("<EXC>"); langs.append(0); rates.append(1.0); pitches.append(0.0); pauses_ms.append(0.0)

    tokens.append("~"); langs.append(0); rates.append(1.0); pitches.append(0.0); pauses_ms.append(0.0)

    ids = [SYMBOL_TO_ID_V2.get(t, SYMBOL_TO_ID_V2[" "]) for t in tokens]
    return {
        "phoneme_str": " ".join(tokens[1:-1]),
        "phoneme_ids": ids,
        "lang_ids": langs,
        "rate_scales": rates,
        "pitch_deltas": pitches,
        "pause_ms": pauses_ms,
    }
