# -*- coding: utf-8 -*-
"""
frontend_ru.py — Русский фонемный препроцессор + «Зеркальный Uberduck» для латиницы.

Что умеет без тяжёлых внешних зависимостей (работает и на Windows, и в Colab):
1. Переводит русский текст с метками ударений (`+` перед гласной или символ `́`) в
   последовательность русских IPA-фонем с палатализацией (`ʲ`), редукцией безударных
   гласных, оглушением концов слов и упрощением групп (`ться/тся -> tsːa`, `сч -> ɕː`).
2. Если в конце предложения стоит `?`, оборачивает ВСЮ фразу токеном `<Q>` и в начале,
   и в конце — чтобы даже авторегрессионные или короткооконные блоки знали про русскую
   вопросительную интонацию ИК-3 с первого слога!
3. Любые английские/латинские слова переводит через встроенные правила в БЛИЖАЙШИЕ
   русские фонемы (`lang_id = 1`) — ровно как старый Tacotron 2 в Uberduck читал
   русский через английский ARPAbet, только наоборот: Денис и Николай читают
   английские вставки без единой дырки с плотным колоритным русским акцентом!
"""

import re
from typing import List, Tuple
from .config import SYMBOL_TO_ID, BOS_ID, EOS_ID

# Словарь частых техно-терминов для идеального чтения с русским акцентом
TECH_LATIN_RU = {
    "github": "г+итхаб",
    "google": "г+угл",
    "colab": "кол+аб",
    "windows": "в+индоус",
    "linux": "л+инукс",
    "python": "п+айтон",
    "pytorch": "пайт+орч",
    "tensorflow": "тэнзорфл+оу",
    "tacotron": "такотр+он",
    "vits": "в+итс",
    "piper": "п+айпэр",
    "vocos": "в+окос",
    "hifigan": "хайфайг+ан",
    "waveglow": "вэйвгл+оу",
    "onnx": "он+икс",
    "sapi": "с+апи",
    "digalo": "диг+ало",
    "nicolai": "никол+ай",
    "nikolai": "никол+ай",
    "elan": "эл+ан",
    "acapela": "акап+эла",
    "intel": "+интэл",
    "core": "к+ор",
    "tesla": "т+эсла",
    "flow": "фл+оу",
    "decoder": "дэк+одэр",
    "encoder": "энк+одэр",
    "apex": "+апэкс",
    "cuda": "к+уда",
    "wav": "в+ав",
    "mp3": "эмпэтр+и",
}

LATIN_DIGRAPHS = [
    ("tion", "шэн"), ("sion", "жэн"), ("tch", "ч"), ("sh", "ш"), ("ch", "ч"),
    ("th", "з"), ("ph", "ф"), ("ck", "к"), ("ng", "нг"), ("qu", "кв"),
    ("ee", "и"), ("ea", "и"), ("oo", "у"), ("ou", "ау"), ("ow", "оу"),
    ("ai", "эй"), ("ay", "эй"), ("oi", "ой"), ("oy", "ой"), ("igh", "ай"),
]

LATIN_CHAR_MAP = {
    "a": "а", "b": "б", "c": "к", "d": "д", "e": "э", "f": "ф", "g": "г",
    "h": "х", "i": "и", "j": "дж", "k": "к", "l": "л", "m": "м", "n": "н",
    "o": "о", "p": "п", "q": "к", "r": "р", "s": "с", "t": "т", "u": "у",
    "v": "в", "w": "в", "x": "кс", "y": "й", "z": "з",
}

RU_VOWELS = set("аеёиоуыэюя")
SOFTENING_VOWELS = {"е": "e", "ё": "o", "и": "i", "ю": "u", "я": "a"}
HARD_VOWELS = {"а": "a", "о": "o", "у": "u", "ы": "ɨ", "э": "ɛ"}

CONSONANT_BASE = {
    "б": "b", "п": "p", "в": "v", "ф": "f", "д": "d", "т": "t",
    "з": "z", "с": "s", "ж": "ʒ", "ш": "ʃ", "г": "g", "к": "k",
    "х": "x", "м": "m", "н": "n", "л": "l", "р": "r",
    "ц": "ts", "ч": "tɕ", "щ": "ɕ", "й": "j",
}
ALWAYS_HARD = {"ж", "ш", "ц"}
ALWAYS_SOFT = {"ч", "щ", "й"}
DEVOICE_END = {"b": "p", "v": "f", "d": "t", "z": "s", "ʒ": "ʃ", "g": "k"}


def latin_word_to_ru_cyrillic(word: str) -> str:
    low = word.lower()
    if low in TECH_LATIN_RU:
        return TECH_LATIN_RU[low]
    s = low
    for pat, rep in LATIN_DIGRAPHS:
        s = s.replace(pat, rep)
    out = "".join(LATIN_CHAR_MAP.get(ch, ch) for ch in s)
    # Если ударение не проставлено, ставим на первый гласный слог
    if "+" not in out:
        for i, ch in enumerate(out):
            if ch in RU_VOWELS:
                out = out[:i] + "+" + out[i:]
                break
    return out


def ru_word_to_phonemes(word: str) -> List[str]:
    """Превращает одно русское слово (с опциональным `+` перед ударной гласной) в список токенов."""
    w = word.lower().replace("́", "")
    # Переводим комбо `гласная + \u0301` если было, но выше уже чистим; поддерживаем `+гласная` и `ё`
    if "+" not in w and "ё" in w:
        idx = w.index("ё")
        w = w[:idx] + "+" + w[idx:]

    # Упрощение типичных орфографических кластеров
    w = re.sub(r"т\+?(?:ь)?ся$", lambda m: "ц+а" if "+" in m.group(0) else "ца", w)
    w = w.replace("сч", "щ").replace("зч", "щ").replace("ТС", "ц")

    # Разбиваем на позиции с учётом маркера `+`
    chars = []
    stressed_pos = -1
    i = 0
    while i < len(w):
        if w[i] == "+":
            stressed_pos = len(chars)
            i += 1
            continue
        chars.append(w[i])
        i += 1

    # Если в односложном слове нет `+`, считаем единственную гласную ударной
    vowel_indices = [idx for idx, c in enumerate(chars) if c in RU_VOWELS]
    if stressed_pos < 0 and len(vowel_indices) == 1:
        stressed_pos = vowel_indices[0]

    tokens: List[str] = []
    n = len(chars)
    idx = 0
    while idx < n:
        ch = chars[idx]
        is_stressed = (idx == stressed_pos)

        if ch in ("ъ", "ь"):
            idx += 1
            continue

        if ch in RU_VOWELS:
            # Йотированные в начале слова, после гласной или после ъ/ь дают j + гласный
            prev_ch = chars[idx - 1] if idx > 0 else ""
            iotated = ch in ("е", "ё", "ю", "я") and (idx == 0 or prev_ch in RU_VOWELS or prev_ch in ("ъ", "ь"))
            if iotated:
                tokens.append("j")
            if is_stressed:
                tokens.append("ˈ")
                v_tok = SOFTENING_VOWELS.get(ch) or HARD_VOWELS.get(ch, "a")
            else:
                # Базовая редукция безударных гласных (аканье / иканье)
                if ch in ("а", "о"):
                    v_tok = "ɐ"
                elif ch in ("е", "я"):
                    v_tok = "i"
                else:
                    v_tok = SOFTENING_VOWELS.get(ch) or HARD_VOWELS.get(ch, "ə")
            tokens.append(v_tok)
            idx += 1
            continue

        if ch in CONSONANT_BASE:
            base = CONSONANT_BASE[ch]
            next_ch = chars[idx + 1] if idx + 1 < n else ""
            soft = (ch in ALWAYS_SOFT) or (
                ch not in ALWAYS_HARD and (next_ch in SOFTENING_VOWELS or next_ch == "ь")
            )
            # Оглушение звонкого шумного на абсолютном конце слова
            is_word_end = (idx == n - 1) or (idx == n - 2 and next_ch == "ь")
            if is_word_end and base in DEVOICE_END:
                base = DEVOICE_END[base]
            tokens.append(base)
            if soft and ch not in ALWAYS_SOFT:
                tokens.append("ʲ")
            if ch == "щ":
                tokens.append("ː")
            idx += 1
            continue

        idx += 1

    return tokens


TOKEN_PATTERN = re.compile(r"(<sp[123]>|\+?[А-Яа-яЁё][А-Яа-яЁё\+]*|[A-Za-z][A-Za-z0-9]*|[,.:!?\-])")


def text_to_phonemes_and_ids(text: str) -> Tuple[str, List[int], List[int]]:
    """Возвращает (строку фонем через пробел, список phoneme_ids, список lang_ids)."""
    is_question = "?" in text
    tokens: List[str] = ["^"]
    langs: List[int] = [0]

    if is_question:
        tokens.append("<Q>")
        langs.append(0)

    parts = TOKEN_PATTERN.findall(text)
    for part in parts:
        if part in ("<sp1>", "<sp2>", "<sp3>"):
            tokens.append(part)
            langs.append(0)
        elif part in ",.:!?-":
            if tokens and tokens[-1] != " ":
                tokens.append(" "); langs.append(0)
            tokens.append(part)
            langs.append(0)
            tokens.append(" "); langs.append(0)
        elif re.match(r"^[A-Za-z]", part):
            ru_approx = latin_word_to_ru_cyrillic(part)
            phons = ru_word_to_phonemes(ru_approx)
            for p in phons:
                tokens.append(p)
                langs.append(1)  # 1 = латиница с русским акцентом
            tokens.append(" "); langs.append(1)
        else:
            phons = ru_word_to_phonemes(part)
            for p in phons:
                tokens.append(p)
                langs.append(0)
            tokens.append(" "); langs.append(0)

    while tokens and tokens[-1] == " ":
        tokens.pop(); langs.pop()

    if is_question:
        tokens.append("<Q>")
        langs.append(0)

    tokens.append("~")
    langs.append(0)

    ids = [SYMBOL_TO_ID.get(t, SYMBOL_TO_ID[" "]) for t in tokens]
    phoneme_str = " ".join(tokens[1:-1])
    return phoneme_str, ids, langs
