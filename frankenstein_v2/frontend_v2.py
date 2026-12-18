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
    normalize_text_for_frontend,
    ru_word_to_phonemes,
)
from .config_v2 import ARPABET_EN_SYMBOLS, SYMBOL_TO_ID_V2, SYMBOL_TO_ID_V2_EN

_ARPABET_SET = {s[4:-1] for s in ARPABET_EN_SYMBOLS}
_G2P_EN_CACHE = None

# Базовый rule-based G2P для английского на случай, если не установлен g2p_en
_EN_DIGRAPHS = [
    ("tion", ["SH", "AH", "N"]),
    ("sion", ["ZH", "AH", "N"]),
    ("sh", ["SH"]),
    ("ch", ["CH"]),
    ("th", ["TH"]),
    ("ph", ["F"]),
    ("ng", ["NG"]),
    ("qu", ["K", "W"]),
    ("ck", ["K"]),
    ("ee", ["IY"]),
    ("ea", ["IY"]),
    ("oo", ["UW"]),
    ("ou", ["AW"]),
    ("ow", ["AW"]),
    ("ai", ["EY"]),
    ("ay", ["EY"]),
    ("oi", ["OY"]),
    ("oy", ["OY"]),
    ("ar", ["AA", "R"]),
    ("or", ["AO", "R"]),
    ("er", ["ER"]),
    ("ir", ["ER"]),
    ("ur", ["ER"]),
]

_EN_CHAR_MAP = {
    "a": ["AE"], "b": ["B"], "c": ["K"], "d": ["D"], "e": ["EH"],
    "f": ["F"], "g": ["G"], "h": ["HH"], "i": ["IH"], "j": ["JH"],
    "k": ["K"], "l": ["L"], "m": ["M"], "n": ["N"], "o": ["AA"],
    "p": ["P"], "q": ["K"], "r": ["R"], "s": ["S"], "t": ["T"],
    "u": ["AH"], "v": ["V"], "w": ["W"], "x": ["K", "S"], "y": ["Y"], "z": ["Z"],
}

_IPA_TO_ARPABET = [
    ("tʃ", "CH"), ("dʒ", "JH"), ("eɪ", "EY"), ("aɪ", "AY"), ("ɔɪ", "OY"),
    ("aʊ", "AW"), ("oʊ", "OW"), ("əʊ", "OW"), ("iː", "IY"), ("uː", "UW"),
    ("ɑː", "AA"), ("ɔː", "AO"), ("ɜː", "ER"),
    ("æ", "AE"), ("ɑ", "AA"), ("ɒ", "AA"), ("ɔ", "AO"), ("ə", "AH"),
    ("ʌ", "AH"), ("ɜ", "ER"), ("ɚ", "ER"), ("ɛ", "EH"), ("e", "EH"),
    ("ɪ", "IH"), ("i", "IY"), ("ʊ", "UH"), ("u", "UW"), ("o", "OW"),
    ("ʃ", "SH"), ("ʒ", "ZH"), ("θ", "TH"), ("ð", "DH"), ("ŋ", "NG"),
    ("ɹ", "R"), ("r", "R"), ("j", "Y"), ("w", "W"), ("h", "HH"),
    ("p", "P"), ("b", "B"), ("t", "T"), ("d", "D"), ("k", "K"), ("ɡ", "G"), ("g", "G"),
    ("f", "F"), ("v", "V"), ("s", "S"), ("z", "Z"), ("m", "M"), ("n", "N"), ("l", "L"),
]

_ARPABET_TO_RU = {
    "AA": "а", "AE": "э", "AH": "а", "AO": "о", "AW": "ау", "AY": "ай",
    "EH": "э", "ER": "ёр", "EY": "эй", "IH": "и", "IY": "и", "OW": "оу",
    "OY": "ой", "UH": "у", "UW": "у",
    "B": "б", "CH": "ч", "D": "д", "DH": "з", "F": "ф", "G": "г",
    "HH": "х", "JH": "дж", "K": "к", "L": "л", "M": "м", "N": "н",
    "NG": "нг", "P": "п", "R": "р", "S": "с", "SH": "ш", "T": "т",
    "TH": "с", "V": "в", "W": "у", "Y": "й", "Z": "з", "ZH": "ж",
}


def english_word_to_arpabet(word: str) -> List[str]:
    """Преобразует английское слово в токены <en:XX> (через g2p_en при наличии, иначе rule-based)."""
    global _G2P_EN_CACHE
    w = re.sub(r"[^A-Za-z']", "", word or "").strip()
    if not w:
        return []
    phones: List[str] = []
    try:
        if _G2P_EN_CACHE is None:
            from g2p_en import G2p
            _G2P_EN_CACHE = G2p()
        raw_p = _G2P_EN_CACHE(w)
        for p in raw_p:
            p_clean = re.sub(r"[0-9]", "", p).upper()
            if p_clean in _ARPABET_SET:
                if p.endswith("1"):
                    phones.append("+")
                phones.append(f"<en:{p_clean}>")
        if phones:
            return phones
    except Exception:
        pass

    lw = w.lower()
    if lw.endswith("e") and len(lw) > 2 and lw[-2] not in "aeiouy":
        lw = lw[:-1]
    i = 0
    stressed_done = False
    while i < len(lw):
        matched = False
        for dg, seq in _EN_DIGRAPHS:
            if lw.startswith(dg, i):
                for ph in seq:
                    if not stressed_done and ph in ("AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"):
                        phones.append("+")
                        stressed_done = True
                    phones.append(f"<en:{ph}>")
                i += len(dg)
                matched = True
                break
        if matched:
            continue
        ch = lw[i]
        for ph in _EN_CHAR_MAP.get(ch, []):
            if not stressed_done and ph in ("AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"):
                phones.append("+")
                stressed_done = True
            phones.append(f"<en:{ph}>")
        i += 1
    return phones


def ipa_to_tokens(ipa_str: str, use_en_arpabet: bool = False) -> List[str]:
    """Переводит IPA-транскрипцию в <en:XX> (если use_en_arpabet=True) или в русские фонемы."""
    s = (ipa_str or "").strip()
    out: List[str] = []
    i = 0
    while i < len(s):
        ch = s[i]
        if ch in ("ˈ", "ˌ"):
            out.append("+")
            i += 1
            continue
        if ch in (" ", "\t", ",", ".", "!", "?", "-"):
            out.append(" " if ch in (" ", "\t") else ch)
            i += 1
            continue
        if ch in ("ː", "ˑ", "/", "[", "]"):
            i += 1
            continue
        arp = None
        for pat, code in _IPA_TO_ARPABET:
            if s.startswith(pat, i):
                arp = code
                i += len(pat)
                break
        if arp is None:
            i += 1
            continue
        if use_en_arpabet:
            out.append(f"<en:{arp}>")
        else:
            for ru_ch in _ARPABET_TO_RU.get(arp, ""):
                out.append(ru_ch)
    if not use_en_arpabet and out:
        # Переводим собранную русскую транскрипцию в канонические IPA-токены 140-токенного словаря
        ru_str = "".join(out)
        ph_out: List[str] = []
        for tok in re.findall(r"\+?[А-Яа-яЁё\+]+|[,.:!?\- ]", ru_str):
            if tok in ",.:!?- ":
                ph_out.append(tok)
            else:
                ph_out.extend(ru_word_to_phonemes(tok))
        return ph_out
    return out


TAG_RE = re.compile(
    r"<pause\s*=\s*(?P<pv>[0-9]+(?:\.[0-9]+)?)\s*(?P<pu>ms|s|мс|с)?\s*/?>"
    r"|<whisper\b(?P<wattrs>[^>]*)>(?P<winner>.*?)</whisper>"
    r"|<prosody\b(?P<pattrs>[^>]*)>(?P<pinner>.*?)</prosody>"
    r"|<en>(?P<eninner>.*?)</en>"
    r"|<ipa>(?P<ipainner>.*?)</ipa>"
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
    english_mode: str = "ru_accent",
    use_en_arpabet: bool = False,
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

    norm_chunk = normalize_text_for_frontend(text)
    parts = TOKEN_PATTERN.findall(norm_chunk)
    for part in parts:
        if part in ("<sp1>", "<sp2>", "<sp3>"):
            _add(part, 0, rate, pitch_delta)
        elif part in ",.:!?-":
            if tokens and tokens[-1] != " ":
                _add(" ", 0, 1.0, 0.0)
            _add(part, 0, 1.0, 0.0)
            _add(" ", 0, 1.0, 0.0)
        elif re.match(r"^[A-Za-z]", part):
            if use_en_arpabet and english_mode == "arpabet":
                for p in english_word_to_arpabet(part):
                    _add(p, 1, rate, pitch_delta)
                _add(" ", 1, 1.0, 0.0)
            else:
                ru_approx = latin_word_to_ru_cyrillic(part)
                for sub_w in ru_approx.split():
                    for p in ru_word_to_phonemes(sub_w):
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


def text_to_v2_inputs(
    raw_text: str,
    english_mode: str = "ru_accent",
    use_en_arpabet: bool = False,
) -> Dict[str, Any]:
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

    def _walk(
        chunk: str,
        rate: float,
        pitch_delta: float,
        emph: bool = False,
        whisper: float = 0.0,
        cur_en_mode: str = english_mode,
    ):
        pos = 0
        for m in TAG_RE.finditer(chunk):
            before = chunk[pos:m.start()]
            if before.strip():
                _extend(_encode_plain_chunk(
                    before, rate, pitch_delta, emph=emph, whisper=whisper,
                    english_mode=cur_en_mode, use_en_arpabet=use_en_arpabet,
                ))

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
                    cur_en_mode=cur_en_mode,
                )
            elif m.group("eninner") is not None:
                _walk(
                    m.group("eninner") or "",
                    rate,
                    pitch_delta,
                    emph=emph,
                    whisper=whisper,
                    cur_en_mode="arpabet" if use_en_arpabet else cur_en_mode,
                )
            elif m.group("ipainner") is not None:
                ipa_toks = ipa_to_tokens(m.group("ipainner") or "", use_en_arpabet=use_en_arpabet)
                if ipa_toks:
                    if ipa_toks[-1] != " ":
                        ipa_toks = list(ipa_toks) + [" "]
                    _extend((
                        ipa_toks,
                        [1 if use_en_arpabet else 0] * len(ipa_toks),
                        [rate] * len(ipa_toks),
                        [pitch_delta] * len(ipa_toks),
                        [0.0] * len(ipa_toks),
                        [whisper] * len(ipa_toks),
                    ))
            elif m.group("pinner") is not None:
                attrs = m.group("pattrs") or ""
                rm = re.search(r"rate\s*=\s*[\"']?([0-9]+(?:\.[0-9]+)?)[\"']?", attrs, flags=re.I)
                pm = re.search(r"pitch\s*=\s*[\"']?([+\-]?[0-9]+(?:\.[0-9]+)?)[\"']?", attrs, flags=re.I)
                sub_rate = max(0.35, min(2.5, rate * (float(rm.group(1)) if rm else 1.0)))
                sub_pitch = pitch_delta + (float(pm.group(1)) if pm else 0.0)
                _walk(m.group("pinner") or "", sub_rate, sub_pitch, emph=emph, whisper=whisper, cur_en_mode=cur_en_mode)
            elif m.group("eword") is not None:
                # rate < 1.0 означает медленнее (в model_v2 длительность делится на rate_scales)
                _walk(
                    m.group("eword") or "",
                    max(0.35, rate * 0.90),
                    pitch_delta + 1.2,
                    emph=True,
                    whisper=whisper,
                    cur_en_mode=cur_en_mode,
                )
            elif m.group(0).lower().startswith("<breath"):
                _single("<BREATH>", pause=BREATH_MS, breath=1.0, whisper=whisper)

            pos = m.end()

        tail = chunk[pos:]
        if tail.strip():
            _extend(_encode_plain_chunk(
                tail, rate, pitch_delta, emph=emph, whisper=whisper,
                english_mode=cur_en_mode, use_en_arpabet=use_en_arpabet,
            ))

    _walk(text, 1.0, 0.0, emph=False, whisper=0.0, cur_en_mode=english_mode)

    while tokens and tokens[-1] == " ":
        tokens.pop(); langs.pop(); rates.pop(); pitches.pop()
        pauses_ms.pop(); whisper_lv.pop(); breath_flags.pop()

    if is_question:
        _single("<Q>")
    elif is_excl:
        _single("<EXC>")

    _single("~")

    sym_map = SYMBOL_TO_ID_V2_EN if use_en_arpabet else SYMBOL_TO_ID_V2
    ids = [sym_map.get(t, sym_map[" "]) for t in tokens]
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
