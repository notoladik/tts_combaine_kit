#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
prepare_helpers.py — Общие помощники нормализации русского текста и загрузки silero-stress для pc_tools.
"""

import re
from pc_tools import __init__ as _pkg  # noqa: F401


UNITS_RU = ["ноль", "один", "два", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять"]
TEENS_RU = [
    "десять", "одиннадцать", "двенадцать", "тринадцать", "четырнадцать",
    "пятнадцать", "шестнадцать", "семнадцать", "восемнадцать", "девятнадцать",
]
TENS_RU = ["", "", "двадцать", "тридцать", "сорок", "пятьдесят", "шестьдесят", "семьдесят", "восемьдесят", "девяносто"]
HUNDS_RU = ["", "сто", "двести", "триста", "четыреста", "пятьсот", "шестьсот", "семьсот", "восемьсот", "девятьсот"]

_LAT_TO_CYR = str.maketrans({
    "A": "А", "B": "В", "C": "С", "E": "Е", "H": "Н", "K": "К",
    "M": "М", "O": "О", "P": "Р", "T": "Т", "X": "Х",
    "a": "а", "c": "с", "e": "е", "o": "о", "p": "р", "x": "х",
})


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


def fix_cyrillic_homoglyphs(text: str) -> str:
    def _repl(m):
        w = m.group(0)
        return w.translate(_LAT_TO_CYR) if re.search(r"[а-яА-ЯёЁ]", w) else w
    return re.sub(r"[A-Za-zа-яА-ЯёЁ]+", _repl, text)


def normalize_ru_text_safe(text: str, accentor=None) -> str:
    text = text.replace("\u00a0", " ").strip()
    text = fix_cyrillic_homoglyphs(text)
    for q in ("«", "»", "„", "“", '"'):
        text = text.replace(q, "")
    text = text.replace("—", " - ").replace("–", " - ").replace("…", "...")
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"([,;:])([А-Яа-яЁёA-Za-z])", r"\1 \2", text)
    text = re.sub(r"(\d+)\s*%", lambda m: f"{int_to_ru(int(m.group(1)))} процентов", text)
    text = re.sub(r"\b\d+\b", lambda m: int_to_ru(int(m.group(0))), text)
    text = re.sub(r"\s+", " ", text).strip()
    if accentor is not None:
        try:
            text = accentor(text)
        except Exception:
            pass
    return text


def load_accentor_safe():
    try:
        from silero_stress import load_accentor
        acc = load_accentor()
        print("[OK] silero-stress подключён (буква «ё» и ударения +).")
        return acc
    except Exception:
        print("[INFO] silero-stress не установлен — идём без автоударений.")
        return None
