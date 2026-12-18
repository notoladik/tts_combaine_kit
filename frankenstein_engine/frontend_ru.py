# -*- coding: utf-8 -*-
"""
frontend_ru.py — Русский фонемный препроцессор + «Зеркальный Uberduck» для латиницы.

Работает без тяжёлых внешних зависимостей (Windows + Linux + Colab) поверх канонического
140-токенного словаря из config.py.

Умеет:
1. Нормализовать текст перед токенизацией: тире `—/–/‑` -> `-`, многоточие `…` -> `...`,
   `;` -> `,`, раскрывать числа (`2026`, `50%`, `3.14`) русскими словами с ударениями.
2. Полноценную русскую фонетику (`ru_word_to_phonemes`):
   - поддержка `+` перед гласной И комбинирующего ударения `\\u0301` после гласной + авто-ударение на `ё`;
   - частые орфоэпические исключения (`что/чтобы -> што`, `конечно/скучно -> шн`, `-ого/-его -> ово/ево`,
     `сегодня -> севодня`);
   - непроизносимые согласные (`солнце`, `сердце`, `чувство`, `здравствуйте`, `стн -> сн`, `здн -> зн`, `стлив -> слив`);
   - кластеры (`ться/тся -> ца`, `сч/зч/жч -> щ`, `тск/дск -> цк`, `тц/дц -> ц`);
   - отвердение гласных после `ж/ш/ц` (`жи/ши/ци -> ɨ`, `же/ше/це -> ɛ / ɨ`);
   - регрессивная ассимиляция согласных по звонкости/глухости внутри слова (с учётом того, что `в` и сонорные
     не озвончают предшествующий глухой!) + оглушение на конце слова;
   - безопасный фолбэк для многосложных слов без `+` (не превращает все гласные в `ɐ/i`).
3. Расширенный словарь + улучшенные правила транслитерации английских вставок с русским акцентом.
"""

import re
from typing import List, Tuple
from .config import SYMBOL_TO_ID, BOS_ID, EOS_ID


# ---------------------------------------------------------------------------
# 1. Раскрытие чисел и нормализация пунктуации (без внешних зависимостей)
# ---------------------------------------------------------------------------

_UNITS_M = ["н+оль", "од+ин", "дв+а", "тр+и", "чет+ыре", "п+ять", "ш+есть", "с+емь", "в+осемь", "д+евять"]
_UNITS_F = ["н+оль", "одн+а", "дв+е", "тр+и", "чет+ыре", "п+ять", "ш+есть", "с+емь", "в+осемь", "д+евять"]
_TEENS = [
    "д+есять", "од+иннадцать", "двен+адцать", "трин+адцать", "чет+ырнадцать",
    "пятн+адцать", "шестн+адцать", "семн+адцать", "восемн+адцать", "девятн+адцать",
]
_TENS = [
    "", "", "дв+адцать", "тр+идцать", "с+орок", "пятьдес+ят",
    "шестьдес+ят", "с+емьдесят", "в+осемьдесят", "девян+осто",
]
_HUNDS = [
    "", "ст+о", "дв+ести", "тр+иста", "чет+ыреста", "пятьс+от",
    "шестьс+от", "семьс+от", "восемьс+от", "девятьс+от",
]


def _ru_plural(n: int, form1: str, form2: str, form5: str) -> str:
    n_abs = abs(int(n)) % 100
    if 11 <= n_abs <= 19:
        return form5
    last = n_abs % 10
    if last == 1:
        return form1
    if 2 <= last <= 4:
        return form2
    return form5


def int_to_ru_stressed(n: int, feminine: bool = False) -> str:
    """Переводит целое число в русские слова с ударениями '+' (до 999 999 999)."""
    if n < 0:
        return "м+инус " + int_to_ru_stressed(-n, feminine=feminine)
    if n < 10:
        return (_UNITS_F if feminine else _UNITS_M)[n]
    if n < 20:
        return _TEENS[n - 10]
    if n < 100:
        t, u = divmod(n, 10)
        return _TENS[t] if u == 0 else f"{_TENS[t]} {(_UNITS_F if feminine else _UNITS_M)[u]}"
    if n < 1000:
        h, rem = divmod(n, 100)
        return _HUNDS[h] if rem == 0 else f"{_HUNDS[h]} {int_to_ru_stressed(rem, feminine=feminine)}"
    if n < 1_000_000:
        th, rem = divmod(n, 1000)
        w_th = int_to_ru_stressed(th, feminine=True)
        unit = _ru_plural(th, "т+ысяча", "т+ысячи", "т+ысяч")
        return f"{w_th} {unit}" if rem == 0 else f"{w_th} {unit} {int_to_ru_stressed(rem, feminine=feminine)}"
    if n < 1_000_000_000:
        ml, rem = divmod(n, 1_000_000)
        w_ml = int_to_ru_stressed(ml, feminine=False)
        unit = _ru_plural(ml, "милли+он", "милли+она", "милли+онов")
        return f"{w_ml} {unit}" if rem == 0 else f"{w_ml} {unit} {int_to_ru_stressed(rem, feminine=feminine)}"
    return " ".join(_UNITS_M[int(ch)] for ch in str(n) if ch.isdigit())


def _expand_decimal_match(m: re.Match) -> str:
    whole_s, frac_s = m.group(1), m.group(2)
    if len(whole_s) > 9:
        return m.group(0)
    whole_n = int(whole_s)
    frac_n = int(frac_s)
    w_part = int_to_ru_stressed(whole_n, feminine=True)
    w_unit = _ru_plural(whole_n, "ц+елая", "ц+елых", "ц+елых")
    if len(frac_s) == 1:
        f_part = int_to_ru_stressed(frac_n, feminine=True)
        f_unit = _ru_plural(frac_n, "дес+ятая", "дес+ятых", "дес+ятых")
        return f"{w_part} {w_unit} {f_part} {f_unit}"
    if len(frac_s) == 2:
        f_part = int_to_ru_stressed(frac_n, feminine=True)
        f_unit = _ru_plural(frac_n, "с+отая", "с+отых", "с+отых")
        return f"{w_part} {w_unit} {f_part} {f_unit}"
    f_digits = " ".join(_UNITS_M[int(ch)] for ch in frac_s)
    return f"{int_to_ru_stressed(whole_n)} т+очка {f_digits}"


def normalize_text_for_frontend(text: str) -> str:
    """
    Мягкая нормализация обычного текстового фрагмента (вне SSML-тегов):
    - переводит юникодные тире, многоточие и `;` в токены 140-словного словаря;
    - раскрывает проценты (`50%`), дроби (`3.14`) и целые числа (`2026`) русскими словами.
    """
    s = (text or "").replace("\u00a0", " ")
    s = s.replace("…", "...").replace(";", ",")
    s = s.replace("—", " - ").replace("–", " - ").replace("\u2011", "-")

    # Проценты (целые и дробные): 50% -> пятьдесят процентов
    def _pct_repl(m: re.Match) -> str:
        num_s = m.group(1).replace(",", ".")
        if "." in num_s:
            dm = re.match(r"^(\d+)\.(\d+)$", num_s)
            if dm:
                return f"{_expand_decimal_match(dm)} проц+ента"
        n = int(num_s)
        return f"{int_to_ru_stressed(n)} {_ru_plural(n, 'проц+ент', 'проц+ента', 'проц+ентов')}"

    s = re.sub(r"(?<![A-Za-zА-Яа-яЁё0-9])(\d+(?:[.,]\d+)?)\s*%", _pct_repl, s)

    # Десятичные дроби: 3.14 / 3,5 (не трогаем даты 12.05.2026, но корректно берём 3.14. и 3.14...)
    s = re.sub(r"(?<![A-Za-zА-Яа-яЁё0-9.])(\d+)[.,](\d+)(?![A-Za-zА-Яа-яЁё0-9]|\.\d)", _expand_decimal_match, s)

    # Целые числа (отдельные или через дефис после кириллицы, например ГАЗ-61, но не внутри mp3)
    def _int_repl(m: re.Match) -> str:
        raw = m.group(1)
        if len(raw) > 9:
            return " ".join(_UNITS_M[int(c)] for c in raw)
        return int_to_ru_stressed(int(raw))

    s = re.sub(r"(?<![A-Za-z0-9])(\d+)(?![A-Za-z0-9])", _int_repl, s)
    return s


# ---------------------------------------------------------------------------
# 2. Словарь частых английских/техно-слов и улучшенные правила латиницы -> RU
# ---------------------------------------------------------------------------

TECH_LATIN_RU = {
    # IT / AI / TTS термины
    "github": "г+итхаб",
    "google": "г+угл",
    "colab": "кол+аб",
    "kaggle": "к+эгл",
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
    "bigvgan": "бигвиг+ан",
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
    "lora": "л+ора",
    "openutau": "оупэнут+ау",
    "utau": "ут+ау",
    "diffsinger": "дифс+ингер",
    "world": "в+ёрлд",
    "ai": "эй +ай",
    "api": "эй пи +ай",
    "cpu": "си пи +ю",
    "gpu": "джи пи +ю",
    "ram": "р+эм",
    "ssd": "эс эс д+и",
    "usb": "ю эс б+и",
    "pdf": "пэ дэ +эф",
    "wifi": "вай ф+ай",
    "bluetooth": "блют+ус",
    "apple": "+эпл",
    "iphone": "айф+он",
    "android": "андр+оид",
    "youtube": "ют+уб",
    "telegram": "телегр+ам",
    "discord": "диск+орд",
    "steam": "ст+им",
    "minecraft": "майнкр+афт",
    "hadoop": "хад+уп",
    "spark": "сп+арк",
    "etf": "и ти +эф",
    "nft": "эн эф т+и",
    "ico": "ай си +оу",
    "defi": "д+ифай",
    "esg": "и эс дж+и",
    "usd": "ю эс д+и",
    "vip": "в+ип",
    # Частые обиходные английские слова (в т.ч. из Dialogs)
    "the": "з+э",
    "a": "+э",
    "an": "+эн",
    "i": "+ай",
    "you": "+ю",
    "your": "+ёр",
    "we": "в+и",
    "they": "з+эй",
    "he": "х+и",
    "she": "ш+и",
    "it": "+ит",
    "this": "з+ис",
    "that": "з+эт",
    "here": "х+иа",
    "there": "з+эа",
    "is": "+из",
    "are": "+а",
    "was": "в+оз",
    "were": "в+ё",
    "be": "б+и",
    "been": "б+ин",
    "have": "х+эв",
    "has": "х+эз",
    "had": "х+эд",
    "do": "д+у",
    "does": "д+аз",
    "did": "д+ид",
    "done": "д+ан",
    "make": "м+эйк",
    "made": "м+эйд",
    "could": "к+уд",
    "would": "в+уд",
    "should": "ш+уд",
    "can": "к+эн",
    "will": "в+ил",
    "what": "в+от",
    "where": "в+эа",
    "when": "в+эн",
    "why": "в+ай",
    "how": "х+ау",
    "who": "х+у",
    "with": "в+из",
    "from": "фр+ом",
    "to": "т+у",
    "of": "+оф",
    "for": "ф+о",
    "on": "+он",
    "in": "+ин",
    "at": "+эт",
    "by": "б+ай",
    "my": "м+ай",
    "me": "м+и",
    "hello": "хэл+оу",
    "hi": "х+ай",
    "bye": "б+ай",
    "please": "пл+из",
    "thank": "с+энк",
    "thanks": "с+энкс",
    "sorry": "с+ори",
    "yes": "+ес",
    "no": "н+оу",
    "ok": "ок+ей",
    "okay": "ок+ей",
    "good": "г+уд",
    "nice": "н+айс",
    "cool": "к+ул",
    "love": "л+ав",
    "like": "л+айк",
    "time": "т+айм",
    "give": "г+ив",
    "take": "т+эйк",
    "let": "л+эт",
    "get": "г+эт",
    "cat": "к+эт",
    "out": "+аут",
    "break": "бр+эйк",
    "ice": "+айс",
    "cake": "к+эйк",
    "pen": "п+эн",
    "one": "в+ан",
    "two": "т+у",
    "music": "мь+юзик",
    "coffee": "к+офи",
    "mistake": "мист+эйк",
    "dishes": "д+ишэс",
    "progress": "пр+огрэс",
}

LATIN_DIGRAPHS = [
    ("tion", "шэн"), ("sion", "жэн"), ("ough", "аф"), ("igh", "ай"), ("tch", "ч"),
    ("sh", "ш"), ("ch", "ч"), ("th", "з"), ("ph", "ф"), ("wh", "в"), ("kn", "н"),
    ("wr", "р"), ("ck", "к"), ("ng", "нг"), ("qu", "кв"),
    ("ee", "и"), ("ea", "и"), ("oo", "у"), ("ou", "ау"), ("ow", "оу"),
    ("ai", "эй"), ("ay", "эй"), ("ei", "эй"), ("ey", "эй"),
    ("oi", "ой"), ("oy", "ой"), ("au", "о"), ("aw", "о"),
]

LATIN_CHAR_MAP = {
    "a": "а", "b": "б", "c": "к", "d": "д", "e": "э", "f": "ф", "g": "г",
    "h": "х", "i": "и", "j": "дж", "k": "к", "l": "л", "m": "м", "n": "н",
    "o": "о", "p": "п", "q": "к", "r": "р", "s": "с", "t": "т", "u": "у",
    "v": "в", "w": "в", "x": "кс", "y": "й", "z": "з",
}


# ---------------------------------------------------------------------------
# 3. Русская фонетика: таблицы, исключения и ассимиляция
# ---------------------------------------------------------------------------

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

# Таблицы ассимиляции согласных по звонкости/глухости (по русской орфоэпии)
DEVOICE_END = {"b": "p", "v": "f", "d": "t", "z": "s", "ʒ": "ʃ", "g": "k"}
VOICE_MAP = {"p": "b", "f": "v", "t": "d", "s": "z", "ʃ": "ʒ", "k": "g"}
DEVOICE_TRIGGERS = set(VOICE_MAP.keys()) | {"x", "ts", "tɕ", "ɕ"}
# ВАЖНО: 'v' и сонорные (m, n, l, r, j) НЕ озвончают предшествующий глухой ('свой', 'свет', 'книга')!
VOICE_TRIGGERS = {"b", "d", "z", "ʒ", "g"}

# Слова на -ого/-его, в которых 'г' произносится именно как [g], а НЕ как [v]
_OGO_KEEP_G = {
    "ого", "много", "немного", "строго", "нестрого", "убого",
    "дорого", "недорого", "полого", "отлого", "лого", "лего", "танго", "манго",
}

# Слова, где 'чн' в литературном русском читается как 'шн'
_CHN_TO_SHN_STEMS = (
    "конечн", "скучн", "нарочн", "яичниц", "скворечник",
    "пустячн", "горчичник", "прачечн",
)

# Точные формы слов с 'что -> што'
_CHTO_EXACT = {"что", "чтобы", "чтоб", "ничто"}


def latin_word_to_ru_cyrillic(word: str) -> str:
    low = (word or "").lower()
    if not low:
        return ""
    if low in TECH_LATIN_RU:
        return TECH_LATIN_RU[low]

    # Одиночная латинская буква (витамины C, B, D, E, A, K и т.д.)
    if len(low) == 1:
        single_map = {
            "a": "+а", "b": "б+э", "c": "ц+э", "d": "д+э", "e": "+е",
            "f": "+эф", "g": "дж+и", "h": "+эйч", "i": "+ай", "j": "дж+эй",
            "k": "к+а", "l": "+эль", "m": "+эм", "n": "+эн", "o": "+о",
            "p": "п+э", "q": "кь+ю", "r": "+эр", "s": "+эс", "t": "т+э",
            "u": "+ю", "v": "в+э", "w": "дабл +ю", "x": "+икс", "y": "+игрек", "z": "з+эт",
        }
        if low in single_map:
            return single_map[low]

    s = low
    # c перед e/i/y читается как с (city, ice, nice); конечное -y после согласной -> i (city -> сити)
    s = re.sub(r"c(?=[eiy])", "s", s)
    s = re.sub(r"(?<=[^aeiouy])y$", "i", s)
    # Немая конечная -e после согласной (make, cake, time, like)
    open_syllable = False
    if len(s) >= 3 and s.endswith("e") and s[-2] not in "aeiouy":
        s = s[:-1]
        open_syllable = True

    for pat, rep in LATIN_DIGRAPHS:
        s = s.replace(pat, rep)

    if open_syllable and len(s) >= 2:
        # Долгая гласная перед немой e: a->эй, i->ай, o->оу
        s = re.sub(r"a([^aeiouyаеёиоуыэюя])$", r"эй\1", s)
        s = re.sub(r"i([^aeiouyаеёиоуыэюя])$", r"ай\1", s)
        s = re.sub(r"o([^aeiouyаеёиоуыэюя])$", r"оу\1", s)

    out = "".join(LATIN_CHAR_MAP.get(ch, ch) for ch in s)
    if "+" not in out:
        for i, ch in enumerate(out):
            if ch in RU_VOWELS:
                out = out[:i] + "+" + out[i:]
                break
    return out


def _apply_ru_orthoepy(w: str) -> str:
    """
    Применяет безопасные правила русской орфоэпии (сохраняя маркер ударения '+'):
    - что/чтобы -> што;
    - конечно/скучно -> шн;
    - -ого/-его -> -ово/-ево (с белым списком исключений вроде 'много', 'дорого', 'строго');
    - сегодня* -> севодня*;
    - непроизносимые согласные (солнце, сердце, чувство, здравствуйте, стн->сн, здн->зн, стлив->слив);
    - кластеры ться/тся -> ца, сч/зч/жч -> щ, тск/дск -> цк, тц/дц -> ц.
    """
    plain = w.replace("+", "")

    # 1. что / чтобы / чтоб / ничто
    if plain in _CHTO_EXACT:
        w = w.replace("чт", "шт", 1)
        plain = w.replace("+", "")

    # 2. конечно / скучно / нарочно / яичница ...
    if any(plain.startswith(st) for st in _CHN_TO_SHN_STEMS):
        w = w.replace("чн", "шн")

    # 3. сегодня / сегодняшний -> севодня / севодняшний
    if plain.startswith("сегодн"):
        w = w.replace("сег", "сев", 1)

    # 4. Окончание родительного падежа -ого / -его -> -ово / -ево (если слово не в исключениях)
    if plain not in _OGO_KEEP_G and len(plain) >= 3:
        if plain.endswith("ого") or plain.endswith("его"):
            w = re.sub(r"([ое]\+?)г(\+?о)$", r"\1в\2", w)

    # 5. Непроизносимые согласные
    w = w.replace("солнц", "сонц").replace("с+олнц", "с+онц")
    w = w.replace("сердц", "серц").replace("с+ердц", "с+ерц")
    w = w.replace("лестниц", "лесниц").replace("л+естниц", "л+есниц")
    # чувство / здравствуйте (вств после у/а -> ств)
    w = re.sub(r"(?<=[уа])вств", "ств", w)
    # стн -> сн, здн -> зн, стлив -> слив
    w = w.replace("стн", "сн").replace("здн", "зн").replace("стлив", "слив").replace("стл+ив", "сл+ив")

    # 6. Упрощение орфографических групп согласных
    w = re.sub(r"т\+?(?:ь)?ся$", lambda m: "ц+а" if "+" in m.group(0) else "ца", w)
    w = w.replace("сч", "щ").replace("зч", "щ").replace("жч", "щ").replace("шч", "щ")
    w = w.replace("тск", "цк").replace("дск", "цк")
    w = w.replace("тств", "цтв").replace("дств", "цтв")
    w = w.replace("тц", "ц").replace("дц", "ц")
    return w


def _assimilate_consonants(tokens: List[str]) -> List[str]:
    """
    Регрессивная ассимиляция согласных по звонкости/глухости внутри слова (справа налево):
    - звонкий на конце слова -> глухой ('дуб' -> 'dup', 'кровь' -> 'krofʲ');
    - звонкий перед глухим -> глухой ('сказка' -> 'skaska', 'лодка' -> 'lotka', 'всё' -> 'fsʲo');
    - глухой перед звонким (кроме 'v' и сонорных!) -> звонкий ('сделать' -> 'zdʲelɐtʲ', 'просьба' -> 'prozʲbɐ').
    """
    all_cons = set(CONSONANT_BASE.values())
    out = list(tokens)

    # Индексы всех консонантных позиций в токенах (пропуская ʲ и ː, привязанные к согласной)
    n = len(out)
    # Одиночный предлог ('в') не оглушаем на конце, чтобы 'в доме / в году' не превращалось в 'ф'
    if len(out) <= 1:
        return out

    # Идём справа налево; храним тип непосредственно прилегающего правого согласного (без гласных между ними!)
    next_cons_right: str = ""
    at_word_end = True

    for idx in range(n - 1, -1, -1):
        tok = out[idx]
        if tok in ("ʲ", "ː"):
            continue
        if tok in all_cons:
            if at_word_end:
                if tok in DEVOICE_END:
                    tok = DEVOICE_END[tok]
                    out[idx] = tok
            elif next_cons_right:
                if next_cons_right in DEVOICE_TRIGGERS and tok in DEVOICE_END:
                    tok = DEVOICE_END[tok]
                    out[idx] = tok
                elif next_cons_right in VOICE_TRIGGERS and tok in VOICE_MAP:
                    tok = VOICE_MAP[tok]
                    out[idx] = tok
            next_cons_right = tok
            at_word_end = False
        else:
            # Гласный или ударение разрывает кластер согласных
            next_cons_right = ""
            at_word_end = False
    return out


def ru_word_to_phonemes(word: str) -> List[str]:
    """Превращает одно русское слово (с опциональным `+` перед ударной гласной) в список IPA-токенов."""
    w = (word or "").lower()
    # Поддержка комбинирующего ударения U+0301 после гласной: `а\u0301` -> `+а`
    if "\u0301" in w:
        w = re.sub(r"([аеёиоуыэюя])\u0301", r"+\1", w).replace("\u0301", "")
    # Авто-ударение на `ё`, если `+` явно не задан
    if "+" not in w and "ё" in w:
        idx_yo = w.index("ё")
        w = w[:idx_yo] + "+" + w[idx_yo:]

    # Применяем русскую орфоэпию (исключения, непроизносимые, кластеры)
    w = _apply_ru_orthoepy(w)

    # Разбираем позиции символов и индекс ударной гласной
    chars: List[str] = []
    stressed_pos = -1
    i = 0
    while i < len(w):
        if w[i] == "+":
            stressed_pos = len(chars)
            i += 1
            continue
        chars.append(w[i])
        i += 1

    # В односложном слове единственная гласная ударная
    vowel_indices = [idx for idx, c in enumerate(chars) if c in RU_VOWELS]
    if stressed_pos < 0 and len(vowel_indices) == 1:
        stressed_pos = vowel_indices[0]
    has_known_stress = stressed_pos >= 0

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
            prev_ch = chars[idx - 1] if idx > 0 else ""
            after_always_hard = prev_ch in ALWAYS_HARD
            iotated = ch in ("е", "ё", "ю", "я") and (idx == 0 or prev_ch in RU_VOWELS or prev_ch in ("ъ", "ь"))
            if iotated:
                tokens.append("j")

            if is_stressed:
                tokens.append("ˈ")
                if after_always_hard and ch == "и":
                    v_tok = "ɨ"
                elif after_always_hard and ch == "е":
                    v_tok = "ɛ"
                else:
                    v_tok = SOFTENING_VOWELS.get(ch) or HARD_VOWELS.get(ch, "a")
            elif not has_known_stress:
                # Безопасный фолбэк для многосложных слов БЕЗ '+': не убиваем все гласные в ɐ/i!
                if after_always_hard and ch == "и":
                    v_tok = "ɨ"
                elif after_always_hard and ch == "е":
                    v_tok = "ɛ"
                else:
                    v_tok = SOFTENING_VOWELS.get(ch) or HARD_VOWELS.get(ch, "a")
            else:
                # Точная редукция безударных гласных (аканье / иканье + твёрдое 'ɨ' после ж/ш/ц)
                if after_always_hard and ch in ("и", "е"):
                    v_tok = "ɨ"
                elif ch in ("а", "о"):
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
            tokens.append(base)
            if soft and ch not in ALWAYS_SOFT:
                tokens.append("ʲ")
            if ch == "щ":
                tokens.append("ː")
            idx += 1
            continue

        idx += 1

    # Регрессивная ассимиляция согласных по звонкости/глухости + оглушение в конце слова
    return _assimilate_consonants(tokens)


TOKEN_PATTERN = re.compile(r"(<sp[123]>|\+?[А-Яа-яЁё][А-Яа-яЁё\+\u0301]*|[A-Za-z][A-Za-z0-9]*|[,.:!?\-])")


def text_to_phonemes_and_ids(text: str) -> Tuple[str, List[int], List[int]]:
    """Возвращает (строку фонем через пробел, список phoneme_ids, список lang_ids)."""
    norm_text = normalize_text_for_frontend(text)
    is_question = "?" in norm_text
    tokens: List[str] = ["^"]
    langs: List[int] = [0]

    if is_question:
        tokens.append("<Q>")
        langs.append(0)

    parts = TOKEN_PATTERN.findall(norm_text)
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
            for sub_w in ru_approx.split():
                phons = ru_word_to_phonemes(sub_w)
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
