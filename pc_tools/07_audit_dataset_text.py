#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
07_audit_dataset_text.py — Аудит орфографии, запятых, пунктуации, цифр, латиницы и буквы «ё»
в любых TTS-датасетах (manifest.jsonl, metadata.csv, list.txt).

Примеры:
  python pc_tools/07_audit_dataset_text.py --input "C:\\Users\\oladik\\Documents\\говорилка\\multispeker\\list.txt"
  python pc_tools/07_audit_dataset_text.py --input "D:\\странные проекты\\tts_combaine_kit\\denis_clean" --report report.txt
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import List, Tuple


# Частые орфографические ошибки и просторечные опечатки в ручных датасетах
TYPO_PATTERNS = [
    (r"\bздела\w*", "здела* -> сдела*"),
    (r"\bсдесь\b", "сдесь -> здесь"),
    (r"\bвобще\w*", "вобще -> вообще"),
    (r"\bвообщем\b", "вообщем -> в общем"),
    (r"\bизвен\w*", "извен* -> извин*"),
    (r"\bнезнаю\b", "незнаю -> не знаю"),
    (r"\bнемогу\b", "немогу -> не могу"),
    (r"\bнебуду\b", "небуду -> не буду"),
    (r"\bнебыло\b", "небыло -> не было"),
    (r"\bкатор\w*", "катор* -> котор*"),
    (r"\bпришол\b", "пришол -> пришёл"),
    (r"\bпошол\b", "пошол -> пошёл"),
    (r"\bсимпотич\w*", "симпотич* -> симпатич*"),
    (r"\bдевчен\w*", "девчен* -> девчон*"),
    (r"\bбудующ\w*", "будующ* -> будущ*"),
    (r"\bпотму\b|\bпатаму\b", "потму/патаму -> потому"),
    (r"\bнизна\w*", "низна* -> не зна*"),
    (r"\bкагда\b", "кагда -> когда"),
    (r"\bтагда\b", "тагда -> тогда"),
    (r"\bшто\b", "што -> что"),
    (r"[жш]ы[а-яё]*", "жы/шы"),
    (r"[чщ]я[а-яё]*", "чя/щя"),
]
COMPILED_TYPOS = [(re.compile(p, re.IGNORECASE), label) for p, label in TYPO_PATTERNS]

# Пропущенные запятые перед очевидными союзами в середине предложения
MISSING_COMMA_RE = re.compile(
    r"[а-яё]{2,}\s+(а|но|однако|потому\s+что|чтобы|хотя|если|когда|который|которая|которое|которые|будто)\b",
    re.IGNORECASE,
)


def load_entries(path: Path) -> List[Tuple[str, str]]:
    """Возвращает список (id_or_line, text) из файла или папки датасета."""
    if path.is_dir():
        for cand in ("manifest.jsonl", "metadata.csv", "list.txt"):
            if (path / cand).exists():
                path = path / cand
                break
        else:
            raise FileNotFoundError(f"В папке {path} не найден manifest.jsonl / metadata.csv / list.txt")

    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    out: List[Tuple[str, str]] = []
    if path.suffix.lower() == ".jsonl":
        for i, ln in enumerate(lines, 1):
            if not ln.strip():
                continue
            obj = json.loads(ln)
            txt = obj.get("text_clean") or obj.get("text") or ""
            uid = str(obj.get("id") or obj.get("wav") or i)
            out.append((uid, txt.strip()))
    else:
        for i, ln in enumerate(lines, 1):
            if not ln.strip():
                continue
            parts = ln.split("|")
            if len(parts) >= 2:
                out.append((parts[0].strip(), parts[1].strip()))
            else:
                out.append((str(i), ln.strip()))
    return out


def audit_dataset(name: str, entries: List[Tuple[str, str]], max_samples: int = 4) -> dict:
    n = len(entries)
    stats = {
        "name": name,
        "total": n,
        "no_end_punct": [],
        "long_no_comma": [],
        "likely_missing_comma": [],
        "space_before_punct": [],
        "no_space_after_punct": [],
        "digits": [],
        "latin": [],
        "homoglyphs": [],
        "typos": [],
        "double_words": [],
        "has_yo": 0,
        "has_stress": 0,
        "weird_chars": Counter(),
    }
    if n == 0:
        return stats

    for uid, raw in entries:
        s = raw.strip()
        if not s:
            continue
        # Убираем служебные теги вроде <sp1> и ударения + для чистой проверки орфографии
        clean = re.sub(r"<[^>]+>", " ", s).replace("+", "")
        clean = re.sub(r"\s+", " ", clean).strip()
        if "+" in s:
            stats["has_stress"] += 1
        if "ё" in clean.lower():
            stats["has_yo"] += 1

        if clean and clean[-1] not in ".!?…»\"":
            stats["no_end_punct"].append((uid, clean))

        words = re.findall(r"[А-Яа-яЁё]+", clean)
        if len(words) >= 10 and not any(ch in clean for ch in ",;:—-"):
            stats["long_no_comma"].append((uid, clean))

        mc = MISSING_COMMA_RE.search(clean)
        if mc:
            # Исключаем начало фразы и случаи типа "не только ... но и" уже с запятой
            before = clean[: mc.start()].rstrip()
            if before and before[-1] not in ",;:—-(":
                stats["likely_missing_comma"].append((uid, mc.group(0), clean))

        if re.search(r"\s+[,.;:!?]", clean):
            stats["space_before_punct"].append((uid, clean))

        if re.search(r"[,;:!?][А-Яа-яЁёA-Za-z]", clean):
            stats["no_space_after_punct"].append((uid, clean))

        if re.search(r"\d", clean):
            stats["digits"].append((uid, clean))

        # Смешанные слова (латинские буквы внутри русских слов)
        if re.search(r"[А-Яа-яЁё][A-Za-z]|[A-Za-z][А-Яа-яЁё]", clean):
            stats["homoglyphs"].append((uid, clean))
        elif re.search(r"[A-Za-z]", clean):
            stats["latin"].append((uid, clean))

        for rx, label in COMPILED_TYPOS:
            m = rx.search(clean)
            if m:
                stats["typos"].append((uid, f"{m.group(0)} ({label})", clean))
                break

        dm = re.search(r"\b([А-Яа-яЁё]{2,})\s+\1\b", clean, re.IGNORECASE)
        if dm:
            stats["double_words"].append((uid, dm.group(0), clean))

        for ch in re.findall(r"[^А-Яа-яЁёA-Za-z0-9\s.,!?;:\-—–«»\"\'()…]", clean):
            stats["weird_chars"][ch] += 1

    print(f"\n=== {name} ({n} фраз) ===")
    print(
        f"  нет знака в конце: {len(stats['no_end_punct'])} ({len(stats['no_end_punct'])*100/n:.1f}%) | "
        f"длинных(10+ слов) без запятых: {len(stats['long_no_comma'])} | "
        f"вероятно нет запятой перед союзом: {len(stats['likely_missing_comma'])}"
    )
    print(
        f"  пробел перед знаком: {len(stats['space_before_punct'])} | "
        f"нет пробела после знака: {len(stats['no_space_after_punct'])} | "
        f"цифры: {len(stats['digits'])} | латиница: {len(stats['latin'])} | гомоглифы: {len(stats['homoglyphs'])}"
    )
    print(
        f"  опечатки/орфография: {len(stats['typos'])} | повторы слов: {len(stats['double_words'])} | "
        f"есть «ё»: {stats['has_yo']} ({stats['has_yo']*100/n:.1f}%) | ударения '+': {stats['has_stress']}"
    )
    if stats["weird_chars"]:
        print(f"  странные символы: {dict(stats['weird_chars'].most_common(6))}")

    def _show(title, items):
        if not items:
            return
        print(f"  {title}:")
        for it in items[:max_samples]:
            if len(it) == 2:
                print(f"    - [{it[0]}] {it[1][:95]}")
            else:
                print(f"    - [{it[0]}] ({it[1]}) -> {it[2][:85]}")

    _show("опечатки", stats["typos"])
    _show("вероятно пропущена запятая", stats["likely_missing_comma"])
    _show("длинные без запятых", stats["long_no_comma"])
    _show("цифры", stats["digits"])
    _show("пробелы/слипшиеся знаки", stats["space_before_punct"][:2] + stats["no_space_after_punct"][:2])
    return stats


def main():
    parser = argparse.ArgumentParser(description="Аудит орфографии и пунктуации в TTS-датасетах")
    parser.add_argument("--input", nargs="+", required=True, help="Пути к файлам или папкам датасетов")
    parser.add_argument("--samples", type=int, default=3, help="Сколько примеров печатать на категорию")
    args = parser.parse_args()

    for p_str in args.input:
        p = Path(p_str)
        if not p.exists():
            print(f"[SKIP] Не найден путь: {p}")
            continue
        entries = load_entries(p)
        audit_dataset(str(p), entries, max_samples=args.samples)


if __name__ == "__main__":
    main()
