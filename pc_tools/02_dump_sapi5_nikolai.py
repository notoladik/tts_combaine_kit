#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
02_dump_sapi5_nikolai.py — Пакетная выгрузка SAPI5 голоса Николая (с защитой от отключения света!).
"""

import os
import re
import json
import argparse
import threading
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def find_powershell_exe(force_x86: bool = True) -> str:
    if os.name == "nt" and force_x86:
        sys_root = os.environ.get("SystemRoot", "C:\\Windows")
        wow64 = Path(sys_root) / "SysWOW64" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
        if wow64.exists():
            return str(wow64)
    return "powershell.exe"


def list_sapi5_voices():
    for arch_label, x86 in [("32-bit SysWOW64 (тут живут старые голоса!)", True), ("64-bit", False)]:
        ps = find_powershell_exe(force_x86=x86)
        cmd = [
            ps, "-NoProfile", "-Command",
            "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$s.GetInstalledVoices() | ForEach-Object { "
            "$v = $_.VoiceInfo; Write-Output ($v.Name + ' | ' + $v.Culture + ' | ' + $v.Description) }"
        ]
        print(f"\n=== Голоса SAPI5 [{arch_label}] ===")
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            print(res.stdout.strip() or "(пусто)")
        except Exception as e:
            print(f"Не удалось опросить PowerShell ({e})")


def greedy_select_phonetic_sentences(book_path: Path, target_count: int = 1500):
    raw = book_path.read_text(encoding="utf-8-sig", errors="replace")
    raw = re.sub(r"\s+", " ", raw)
    candidates = re.split(r"(?<=[.!?])\s+", raw)

    clean_cands = []
    for s in candidates:
        s = s.strip(" —–-«»\"'")
        if 35 <= len(s) <= 150 and re.search(r"[а-яёА-ЯЁ]", s) and not re.search(r"\d", s):
            low = re.sub(r"[^а-яё ]", "", s.lower())
            trigrams = {low[i : i + 3] for i in range(len(low) - 2) if "  " not in low[i : i + 3]}
            if "?" in s:
                trigrams.add("<Q_MARK>")
            if len(trigrams) >= 10:
                clean_cands.append((s, trigrams))

    covered = {}
    selected = []
    used_idx = set()

    for _ in range(min(target_count, len(clean_cands))):
        best_i, best_gain = -1, -1.0
        for i, (_, tris) in enumerate(clean_cands):
            if i in used_idx:
                continue
            gain = sum(1.0 / (1 + covered.get(t, 0)) for t in tris if covered.get(t, 0) < 15)
            if gain > best_gain:
                best_gain = gain
                best_i = i
        if best_i < 0 or best_gain <= 0.05:
            break
        used_idx.add(best_i)
        sent, tris = clean_cands[best_i]
        selected.append(sent)
        for t in tris:
            covered[t] = covered.get(t, 0) + 1

    print(f"[Greedy Cover] Выбрано {len(selected)} фраз из {len(clean_cands)}, покрыто {len(covered)} триграмм.")
    return [f"greedy_{i:05d}|{s}" for i, s in enumerate(selected, 1)]


def parse_prompt_files(paths):
    items = []
    for p in paths:
        pth = Path(p)
        for line_no, line in enumerate(pth.read_text(encoding="utf-8-sig").splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "|" in line:
                uid, txt = line.split("|", 1)
                uid = f"{pth.stem}_{uid.strip()}"
            else:
                uid, txt = f"{pth.stem}_{line_no:05d}", line
            sapi_clean_txt = txt.replace("+", "")
            items.append((uid, txt.strip(), sapi_clean_txt.strip()))
    return items


def run_powershell_batch(items, out_dir: Path, voice_substr: str, rate: int = 0, x86: bool = True, workers: int = 1):
    ps_exe = find_powershell_exe(force_x86=x86)
    ps_script = "\n".join([
        "[Console]::InputEncoding = [System.Text.Encoding]::UTF8",
        "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8",
        "$sp = New-Object -ComObject SAPI.SpVoice",
        "$target = $env:SAPI_VOICE",
        "$rate = [int]$env:SAPI_RATE",
        "if ([string]::IsNullOrWhiteSpace($target)) { Write-Error 'EMPTY_TARGET'; exit 4 }",
        "$matched = $sp.GetVoices() | Where-Object { $_.GetDescription() -like \"*$target*\" } | Select-Object -First 1",
        "if (-not $matched) { Write-Error \"VOICE_NOT_FOUND: $target\"; exit 2 }",
        "$sp.Voice = $matched",
        "$sp.Rate = $rate",
        "$active = $sp.Voice.GetDescription()",
        "if ($active -notlike \"*$target*\") { Write-Error \"VOICE_MISMATCH: $active\"; exit 3 }",
        "Write-Output (\"SELECTED_VOICE|\" + $active)",
        "while (($line = [Console]::In.ReadLine()) -ne $null) {",
        "    if ($line -eq \"__EXIT__\") { break }",
        "    $parts = $line -split \"\\|\", 2",
        "    $wavPath = $parts[0]",
        "    $text = $parts[1]",
        "    $stream = New-Object -ComObject SAPI.SpFileStream",
        "    $stream.Open($wavPath, 3, $false)",
        "    $sp.AudioOutputStream = $stream",
        "    $sp.Speak($text) | Out-Null",
        "    $stream.Close()",
        "    $sp.AudioOutputStream = $null",
        "    Write-Output (\"OK|\" + $wavPath)",
        "}",
    ])

    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"

    done_ids = set()
    if manifest_path.exists():
        for row in manifest_path.read_text(encoding="utf-8").splitlines():
            if row.strip():
                obj = json.loads(row)
                if (out_dir / obj["wav"]).exists():
                    done_ids.add(obj["id"])
    if done_ids:
        print(f"[Автоподхват] Уже готово файлов: {len(done_ids)} — пропускаю!")

    pending = [
        (uid, stressed_txt, sapi_txt)
        for uid, stressed_txt, sapi_txt in items
        if not (f"nikolai_{uid}" in done_ids and (wav_dir / f"nikolai_{uid}.wav").exists())
    ]
    if not pending:
        print("[Готово] Все файлы уже выгружены!")
        return

    env = os.environ.copy()
    env["SAPI_VOICE"] = voice_substr
    env["SAPI_RATE"] = str(rate)
    mf_lock = threading.Lock()
    counter = [0]
    total = len(pending)
    n_workers = max(1, min(workers, total))

    with open(manifest_path, "a", encoding="utf-8") as mf:
        def _worker(worker_id: int, shard):
            proc = subprocess.Popen(
                [ps_exe, "-NoProfile", "-Command", ps_script],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, encoding="utf-8", bufsize=1, env=env
            )
            header = proc.stdout.readline().strip()
            if not header.startswith("SELECTED_VOICE|"):
                err = proc.stderr.read()
                raise RuntimeError(f"[Worker {worker_id}] Не удалось выбрать голос '{voice_substr}': {header} {err}")
            if worker_id == 0:
                print(f"[SAPI5 x{n_workers}] Активен голос: {header.split('|', 1)[1]}")

            for uid, stressed_txt, sapi_txt in shard:
                full_id = f"nikolai_{uid}"
                final_wav = wav_dir / f"{full_id}.wav"
                part_wav = wav_dir / f"{full_id}.part.wav"
                if part_wav.exists():
                    part_wav.unlink()

                proc.stdin.write(f"{part_wav.resolve()}|{sapi_txt}\n")
                proc.stdin.flush()
                resp = proc.stdout.readline().strip()
                if not resp.startswith("OK|"):
                    raise RuntimeError(f"Сбой SAPI5 на {full_id}: {resp}")

                os.replace(part_wav, final_wav)
                line_json = json.dumps({
                    "id": full_id,
                    "wav": f"wavs/{full_id}.wav",
                    "text": stressed_txt,
                    "speaker_id": 1,
                    "prosody_id": 1,
                    "bw_id": 0,
                }, ensure_ascii=False)
                with mf_lock:
                    mf.write(line_json + "\n")
                    mf.flush()
                    counter[0] += 1
                    if counter[0] % 100 == 0 or counter[0] == total:
                        print(f"[{counter[0]}/{total}] Выгружено атомарно: {final_wav.name}")

            proc.stdin.write("__EXIT__\n")
            proc.stdin.flush()
            proc.wait()

        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(_worker, w, pending[w::n_workers]) for w in range(n_workers)]
            for f in futs:
                f.result()


def run_balcon_batch(items, out_dir: Path, balcon_exe: str, voice_substr: str, dic_path: str = ""):
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"
    done_ids = set()
    if manifest_path.exists():
        for row in manifest_path.read_text(encoding="utf-8").splitlines():
            if row.strip():
                done_ids.add(json.loads(row)["id"])

    with open(manifest_path, "a", encoding="utf-8") as mf:
        for idx, (uid, stressed_txt, sapi_txt) in enumerate(items, 1):
            full_id = f"nikolai_{uid}"
            final_wav = wav_dir / f"{full_id}.wav"
            part_wav = wav_dir / f"{full_id}.part.wav"
            if full_id in done_ids and final_wav.exists():
                continue
            cmd = [balcon_exe, "-n", voice_substr, "-w", str(part_wav), "-t", sapi_txt, "-enc", "utf8"]
            if dic_path:
                cmd.extend(["-d", dic_path])
            subprocess.run(cmd, check=True)
            os.replace(part_wav, final_wav)
            mf.write(json.dumps({
                "id": full_id,
                "wav": f"wavs/{full_id}.wav",
                "text": stressed_txt,
                "speaker_id": 1,
                "prosody_id": 1,
                "bw_id": 0,
            }, ensure_ascii=False) + "\n")
            mf.flush()


def main():
    parser = argparse.ArgumentParser(description="Выгрузка SAPI5 Николая с докачкой после отключения света")
    parser.add_argument("--list-voices", action="store_true", help="Показать все установленные голоса SAPI5")
    parser.add_argument("--select-greedy", type=int, default=0, help="Набрать N фонетически плотных фраз из книги")
    parser.add_argument("--from-text", type=str, default="", help="Путь к .txt книге для жадного отбора")
    parser.add_argument("--save-list", type=str, default="greedy_selected.txt", help="Куда сохранить отобранные фразы")
    parser.add_argument("--backend", choices=["powershell", "balcon"], default="powershell")
    parser.add_argument("--x64", action="store_true", help="Искать 64-битный SAPI5 вместо SysWOW64 (32-bit)")
    parser.add_argument("--voice", type=str, default="Nicolai", help="Подстрока имени голоса (например Nicolai)")
    parser.add_argument("--rate", type=int, default=0, help="Скорость SAPI5 от -10 до 10")
    parser.add_argument("--workers", type=int, default=1, help="Число параллельных процессов PowerShell SAPI5")
    parser.add_argument("--balcon-exe", type=str, default="balcon.exe")
    parser.add_argument("--dic", type=str, default="", help="Путь к Digalo Russian Nicolai.dic (для balcon)")
    parser.add_argument("--texts", nargs="*", default=[], help="Файлы со строками id|текст")
    parser.add_argument("--output", type=str, default="nikolai_raw", help="Папка вывода")
    args = parser.parse_args()

    if args.list_voices:
        list_sapi5_voices()
        return

    if args.select_greedy > 0:
        if not args.from_text:
            raise SystemExit("Укажи --from-text путь_к_книге.txt")
        lines = greedy_select_phonetic_sentences(Path(args.from_text), args.select_greedy)
        Path(args.save_list).write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Сохранено в {args.save_list}")
        if not args.texts:
            return

    if not args.texts:
        raise SystemExit("Укажи хотя бы один текстовый список через --texts или запусти --list-voices")

    items = parse_prompt_files(args.texts)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.backend == "powershell":
        run_powershell_batch(items, out_dir, args.voice, rate=args.rate, x86=not args.x64, workers=args.workers)
    else:
        run_balcon_batch(items, out_dir, args.balcon_exe, args.voice, dic_path=args.dic)


if __name__ == "__main__":
    main()
