#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
infer_custom_text.py — Универсальный инференс ЛЮБОГО обученного движка (Франкенштейн .pt/.onnx,
музейные PyTorch Tacotron2 / DC-TTS / ForwardTacotron, Coqui, Piper, Matcha-TTS, legacy GitHub)
и динамическое сравнение всех голосов, движков и вокодеров без хардкода.
"""

import argparse
import html
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frankenstein_engine.config import FrankensteinConfig
from frankenstein_engine.frontend_ru import text_to_phonemes_and_ids
from frankenstein_engine.mel_and_mask import CanonicalMelExtractor
from frankenstein_engine.vocoder_bridge import (
    ModularVocoderBridge,
    default_bigvgan_repo_for_cfg,
    discover_trained_vocoders,
    mel_to_wav_griffin_lim,
    resolve_remote_or_local_file,
)
from museum_harness.model_registry import (
    discover_all_models,
    inspect_pt_light,
    resolve_checkpoint_smart,
)
from museum_harness.render_blind_matrix_html import render_mel_png_base64


_ACCENTOR_CACHE = None
_CKPT_INFO_CACHE: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
_RUNTIME_MODEL_CACHE: Dict[Tuple[Any, ...], Any] = {}
_RUNTIME_VOCODER_CACHE: Dict[Tuple[Any, ...], ModularVocoderBridge] = {}

_TAG_OR_FOREIGN_RE = re.compile(
    r"(<(?:en|ipa)\b[^>]*>.*?</(?:en|ipa)>|<[^>]+>)",
    flags=re.IGNORECASE | re.DOTALL,
)
_V2_ONLY_TAG_RE = re.compile(
    r"<\s*/?\s*(?:whisper|en|ipa)\b[^>]*>|<\s*breath\s*/?\s*>",
    flags=re.IGNORECASE,
)


def _file_sig(p: Path) -> Tuple[str, int, int]:
    try:
        st = p.stat()
        return (str(p.resolve()), int(st.st_size), int(st.st_mtime))
    except Exception:
        return (str(p), -1, -1)


def _put_cache(cache: Dict[Any, Any], key: Any, val: Any, max_items: int = 4) -> Any:
    if key in cache:
        cache.pop(key, None)
    elif len(cache) >= max_items:
        oldest = next(iter(cache))
        cache.pop(oldest, None)
    cache[key] = val
    return val


def _inspect_pt_cached(p: Path) -> Dict[str, Any]:
    sig = _file_sig(p)
    if sig in _CKPT_INFO_CACHE:
        return dict(_CKPT_INFO_CACHE[sig])
    info = inspect_pt_light(p)
    _put_cache(_CKPT_INFO_CACHE, sig, dict(info), max_items=32)
    return info


def _strip_v2_only_tags(text: str) -> str:
    """Убирает v2-теги (<whisper>, <breath/>, <en>, <ipa>) для v1 и музейных движков, чтобы они не читались вслух."""
    if "<" not in text:
        return text
    # Если <breath/> стоит сразу после знака препинания (например «Привет! <breath/>»),
    # не плодим двойную пунктуацию («Привет! ,»), чтобы не вставлять лишнюю паузу.
    out = re.sub(r"([.!?,;:\-—–])\s*<\s*breath\s*/?\s*>", r"\1 ", text, flags=re.IGNORECASE)
    out = re.sub(r"<\s*breath\s*/?\s*>", ", ", out, flags=re.IGNORECASE)
    out = _V2_ONLY_TAG_RE.sub("", out)
    return re.sub(r"\s{2,}", " ", out).strip()


_EMOTION_TAG_RE = re.compile(r"<\s*emotion\b(?P<attrs>[^>]*)>", re.IGNORECASE)
_EMOTION_CLOSE_RE = re.compile(r"<\s*/\s*emotion\s*>", re.IGNORECASE)


def extract_emotion_tag(text: str):
    """Вынимает <emotion=angry>, <emotion=angry strength=1.5> или <emotion name="angry" strength="1.5">.
    Возвращает (текст_без_тегов, имя_или_None, сила_или_None); все теги эмоций вырезаются."""
    if not text or "<" not in text:
        return text, None, None
    first = _EMOTION_TAG_RE.search(text)
    if first is None:
        cleaned = _EMOTION_CLOSE_RE.sub("", text)
        if cleaned == text:
            return text, None, None
        return re.sub(r"\s{2,}", " ", cleaned).strip(), None, None
    attrs = first.group("attrs") or ""
    emo_name = None
    m_name = re.match(r'\s*=\s*"?([^\s">]+)"?', attrs)
    if m_name is None:
        m_name = re.search(r'\bname\s*=\s*"?([^\s">]+)"?', attrs, re.IGNORECASE)
    if m_name is not None:
        emo_name = m_name.group(1).strip()
    emo_strength = None
    m_str = re.search(r'\bstrength\s*=\s*"?([0-9]+(?:\.[0-9]+)?)"?', attrs, re.IGNORECASE)
    if m_str is not None:
        try:
            emo_strength = max(0.0, min(3.0, float(m_str.group(1))))
        except ValueError:
            emo_strength = None
    cleaned = _EMOTION_TAG_RE.sub("", text)
    cleaned = _EMOTION_CLOSE_RE.sub("", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned, emo_name, emo_strength


def load_cached_v2_model(ckpt_file: Path, device: str):
    """Загружает и кэширует в RAM модель FrankensteinTTSv2 (используется и в речи, и в пении)."""
    import torch
    from frankenstein_v2.config_v2 import FrankensteinV2Config
    from frankenstein_v2.model_v2 import FrankensteinTTSv2

    sig = _file_sig(ckpt_file)
    ckey = ("v2", sig[0], sig[1], sig[2], str(device))
    if ckey in _RUNTIME_MODEL_CACHE:
        return _RUNTIME_MODEL_CACHE[ckey]

    ck = torch.load(str(ckpt_file), map_location=device, weights_only=False)
    if ck.get("version") != 2 and "frankenstein_v2" not in str(ck.get("engine", "")).lower():
        raise ValueError(f"Чекпоинт {ckpt_file.name} не относится к FrankensteinTTS v2 (version={ck.get('version')})!")
    m_cfg = FrankensteinV2Config(**ck.get("config", {}))
    tts_v2 = FrankensteinTTSv2(m_cfg).to(device).eval()
    sd = ck.get("model", {})
    has_lora_keys = any(".lora_a." in k or ".lora_b." in k for k in sd.keys())
    if has_lora_keys:
        ft_s_lora = int(ck.get("finetune_speaker_id") or 5)
        tts_v2.enable_lora_finetune(new_speaker_id=ft_s_lora, donor_speaker_id=0)
    tts_v2.load_state_dict(sd, strict=False)
    if has_lora_keys:
        # Вплавляем LoRA-адаптеры обратно в базовые свёртки — математически 1-в-1, но быстрее на ~15–25% на CPU!
        tts_v2.merge_lora_weights()
    active_spks = resolve_active_speakers_from_ckpt(ck)
    ft_s = ck.get("finetune_speaker_id")
    entry = (tts_v2, m_cfg, active_spks, int(ft_s) if ft_s is not None else None)
    return _put_cache(_RUNTIME_MODEL_CACHE, ckey, entry, max_items=3)


def _preserve_user_yo(orig_text: str, stressed_text: str) -> str:
    """Возвращает исходные буквы `е`/`ё` пользователя, сохраняя расставленные silero-stress плюсы `+`."""
    orig_words = list(re.finditer(r"[А-Яа-яЁё]+", orig_text))
    acc_words = list(re.finditer(r"[А-Яа-яЁё\+]+", stressed_text))
    if len(orig_words) != len(acc_words):
        return stressed_text

    out_parts = []
    pos = 0
    for ow_m, aw_m in zip(orig_words, acc_words):
        out_parts.append(stressed_text[pos:aw_m.start()])
        ow = ow_m.group(0)
        aw = aw_m.group(0)
        plain_aw = aw.replace("+", "")
        if len(ow) == len(plain_aw) and ow.lower().replace("ё", "е") == plain_aw.lower().replace("ё", "е"):
            rebuilt = []
            k = 0
            for ch in aw:
                if ch == "+":
                    rebuilt.append("+")
                else:
                    rebuilt.append(ow[k])
                    k += 1
            out_parts.append("".join(rebuilt))
        else:
            out_parts.append(aw)
        pos = aw_m.end()
    out_parts.append(stressed_text[pos:])
    return "".join(out_parts)


def maybe_auto_stress(text: str) -> str:
    """Если пользователь не поставил `+` вручную (вне тегов), ставит ударения через silero-stress, сохраняя теги и `е`/`ё`."""
    global _ACCENTOR_CACHE
    text = text.strip()
    if not text:
        return text
    plain_no_tags = re.sub(r"<[^>]+>", " ", text)
    if "+" in plain_no_tags:
        return text
    try:
        if _ACCENTOR_CACHE is None:
            from silero_stress import load_accentor
            _ACCENTOR_CACHE = load_accentor()

        def _accent_chunk(chunk: str) -> str:
            if not chunk or not re.search(r"[А-Яа-яЁё]", chunk):
                return chunk
            stressed_c = _ACCENTOR_CACHE(chunk)
            return _preserve_user_yo(chunk, stressed_c)

        if "<" not in text:
            return _accent_chunk(text)

        parts = _TAG_OR_FOREIGN_RE.split(text)
        out_parts: List[str] = []
        for idx, part in enumerate(parts):
            if idx % 2 == 1:
                out_parts.append(part)
            else:
                out_parts.append(_accent_chunk(part))
        return "".join(out_parts)
    except Exception:
        return text


def build_random_speaker_weights(active_speakers: List[int], seed: Optional[int] = None) -> Tuple[Dict[int, float], str]:
    """Генерирует воспроизводимый случайный микс по активным слотам и возвращает (веса, строковый рецепт)."""
    pool = sorted({int(s) for s in (active_speakers or [0, 1])})
    if len(pool) == 1:
        sid = pool[0]
        return {sid: 1.0}, f"{sid}:1.00"
    rng = np.random.default_rng(seed)
    k = min(len(pool), int(rng.integers(2, min(4, len(pool)) + 1)))
    chosen = sorted(int(x) for x in rng.choice(pool, size=k, replace=False))
    raw_w = rng.dirichlet(np.ones(k, dtype=np.float64) * 1.4)
    # Небольшой контраст от среднего для более выразительного уникального тембра
    weights = {sid: round(float(w), 3) for sid, w in zip(chosen, raw_w)}
    recipe = " ".join(f"{sid}:{w:.3f}" for sid, w in weights.items())
    return weights, recipe


_PAUSE_TAG_RE = re.compile(
    r"(<\s*pause\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*(ms|s|мс|с)?\s*/?\s*>|<\s*break\s+time\s*=\s*[\"']([0-9]+(?:\.[0-9]+)?)(ms|s)[\"']\s*/?\s*>)",
    flags=re.IGNORECASE,
)
_PROSODY_TAG_RE = re.compile(
    r"<\s*prosody\b([^>]*)>(.*?)<\s*/\s*prosody\s*>",
    flags=re.IGNORECASE | re.DOTALL,
)
_EMPH_STAR_RE = re.compile(r"\*([^\*]+)\*")


def parse_mini_ssml_segments(
    raw_text: str,
    base_length_scale: float = 1.0,
    base_pitch_shift: float = 0.0,
) -> List[Dict[str, Any]]:
    """
    Разбирает мини-SSML теги в тексте:
    - <pause=300ms> / <pause=0.5s> / <break time="300ms"/> -> пауза тишины;
    - <prosody rate="0.85" pitch="+2">текст</prosody> -> локальный сдвиг темпа и высоты тона;
    - *слово* -> лёгкое выделение интонации (+1.2 полутона и чуть медленнее).
    Возвращает список сегментов: {"type": "pause", "ms": ...} или {"type": "speech", "text": ..., "length_scale": ..., "pitch_shift": ...}.
    """
    text = (raw_text or "").strip()
    if not text:
        return []

    def _split_emph(chunk_txt: str, cur_len_scale: float, cur_pitch: float) -> List[Dict[str, Any]]:
        if "*" not in chunk_txt:
            return [{"type": "speech", "text": chunk_txt, "length_scale": cur_len_scale, "pitch_shift": cur_pitch}]
        out_e: List[Dict[str, Any]] = []
        p_e = 0
        for em in _EMPH_STAR_RE.finditer(chunk_txt):
            bef = chunk_txt[p_e:em.start()].strip()
            if bef:
                out_e.append({"type": "speech", "text": bef, "length_scale": cur_len_scale, "pitch_shift": cur_pitch})
            word = em.group(1).strip()
            if word:
                out_e.append({"type": "speech", "text": word, "length_scale": cur_len_scale * 1.10, "pitch_shift": cur_pitch + 1.2})
            p_e = em.end()
        tail_e = chunk_txt[p_e:].strip()
        if tail_e:
            out_e.append({"type": "speech", "text": tail_e, "length_scale": cur_len_scale, "pitch_shift": cur_pitch})
        return out_e

    def _split_pauses(chunk: str, cur_len_scale: float, cur_pitch: float) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        pos = 0
        for m in _PAUSE_TAG_RE.finditer(chunk):
            before = chunk[pos:m.start()].strip()
            if before:
                out.extend(_split_emph(before, cur_len_scale, cur_pitch))
            val_str = m.group(2) or m.group(4) or "250"
            unit = (m.group(3) or m.group(5) or "ms").lower()
            val = float(val_str)
            ms = val * 1000.0 if unit in ("s", "с") else val
            out.append({"type": "pause", "ms": max(20.0, min(5000.0, ms))})
            pos = m.end()
        tail = chunk[pos:].strip()
        if tail:
            out.extend(_split_emph(tail, cur_len_scale, cur_pitch))
        return out

    segments: List[Dict[str, Any]] = []
    pos = 0
    for pm in _PROSODY_TAG_RE.finditer(text):
        before = text[pos:pm.start()]
        if before.strip():
            segments.extend(_split_pauses(before, base_length_scale, base_pitch_shift))
        attrs = pm.group(1) or ""
        inner = pm.group(2) or ""
        rate_m = re.search(r"rate\s*=\s*[\"']?([0-9]+(?:\.[0-9]+)?)[\"']?", attrs, flags=re.IGNORECASE)
        pitch_m = re.search(r"pitch\s*=\s*[\"']?([+\-]?[0-9]+(?:\.[0-9]+)?)[\"']?", attrs, flags=re.IGNORECASE)
        seg_len_scale = base_length_scale / max(0.35, min(2.5, float(rate_m.group(1)))) if rate_m else base_length_scale
        seg_pitch = base_pitch_shift + (float(pitch_m.group(1)) if pitch_m else 0.0)
        if inner.strip():
            segments.extend(_split_pauses(inner, seg_len_scale, seg_pitch))
        pos = pm.end()

    rest = text[pos:]
    if rest.strip():
        segments.extend(_split_pauses(rest, base_length_scale, base_pitch_shift))

    # Склеиваем висячую одиночную пунктуацию (например точку после </prosody>) с предыдущим речевым сегментом
    merged: List[Dict[str, Any]] = []
    for seg in segments:
        if seg["type"] == "speech" and not re.search(r"[А-Яа-яЁёA-Za-z0-9]", seg["text"]):
            if merged and merged[-1]["type"] == "speech":
                merged[-1]["text"] = merged[-1]["text"].rstrip() + seg["text"]
            continue
        merged.append(seg)
    return merged


def _concat_wav_segments(parts: List[np.ndarray], sr: int, fade_ms: float = 5.0) -> np.ndarray:
    """Мягко склеивает WAV-сегменты и паузы без щелчков на стыках."""
    if not parts:
        return np.zeros(int(0.1 * sr), dtype=np.float32)
    if len(parts) == 1:
        return np.asarray(parts[0], dtype=np.float32)
    fade_n = max(1, int(sr * fade_ms / 1000.0))
    cleaned: List[np.ndarray] = []
    for p in parts:
        arr = np.asarray(p, dtype=np.float32).copy()
        if arr.size > 2 * fade_n and np.max(np.abs(arr)) > 1e-6:
            ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
            arr[:fade_n] *= ramp
            arr[-fade_n:] *= ramp[::-1]
        cleaned.append(arr)
    return np.concatenate(cleaned, axis=0)


_ABBREV_RE = re.compile(r"(?:^|[\s(])(?:т\.д|т\.п|т\.е|т\.к|и\.о|г|гг|ул|д|кв|др|пр|см|стр|рис|гл|ст|руб|коп|млн|млрд|тыс)\.$", re.IGNORECASE)


def split_long_text_smart(raw_text: str, max_chars: int = 180) -> List[Tuple[str, float]]:
    """
    Умная нарезка длинного текста на предложения с сохранением тегов (<prosody>, <whisper>, <en>, <ipa>, <pause>, <breath/>).
    Возвращает список `(часть_текста, пауза_после_в_мс)`.
    Короткие однострочные фразы (<= max_chars и без переносов строк) возвращаются одним куском.
    """
    text = (raw_text or "").strip()
    if not text:
        return []
    if len(text) <= max_chars and "\n" not in text:
        return [(text, 0.0)]

    # 1. Разбиваем по внешним переносам строк и концам предложений (не заходя внутрь <...></...>)
    raw_units: List[Tuple[str, float]] = []
    buf: List[str] = []
    in_angle = False
    open_paired_tags = 0
    paired_names = ("prosody", "whisper", "en", "ipa", "spk")
    n = len(text)
    i = 0

    def _flush(pause_ms: float):
        chunk = "".join(buf).strip()
        buf.clear()
        if chunk:
            raw_units.append((chunk, pause_ms))

    while i < n:
        ch = text[i]
        if ch == "<":
            close_idx = text.find(">", i + 1)
            if close_idx != -1:
                tag_tok = text[i : close_idx + 1]
                tag_low = tag_tok.lower()
                if not tag_low.endswith("/>"):
                    if tag_low.startswith("</"):
                        tname = tag_low[2:].split()[0].rstrip(">")
                        if any(tname.startswith(p) for p in paired_names):
                            open_paired_tags = max(0, open_paired_tags - 1)
                    else:
                        tname = tag_low[1:].split()[0].rstrip(">").split(":")[0]
                        if any(tname.startswith(p) for p in paired_names):
                            open_paired_tags += 1
                buf.append(tag_tok)
                i = close_idx + 1
                continue
            in_angle = True
            buf.append(ch)
            i += 1
            continue
        if in_angle:
            buf.append(ch)
            if ch == ">":
                in_angle = False
            i += 1
            continue

        if ch == "\n" and open_paired_tags == 0:
            while i + 1 < n and text[i + 1] in "\r\n":
                i += 1
            _flush(280.0)
            i += 1
            continue

        buf.append(ch)
        # Конец предложения вне парных тегов: . ! ? … (не дробное число 3.14 и не сокращение т.д.)
        if open_paired_tags == 0 and ch in ".!?…":
            while i + 1 < n and text[i + 1] in ".!?…\"'»)":
                i += 1
                buf.append(text[i])
            nxt = text[i + 1] if (i + 1 < n) else " "
            cur_s = "".join(buf)
            is_decimal = (ch == "." and len(cur_s) >= 2 and cur_s[-2].isdigit() and (i + 1 < n and text[i + 1].isdigit()))
            is_abbrev = (ch == "." and bool(_ABBREV_RE.search(cur_s)))
            if nxt.isspace() and not is_decimal and not is_abbrev:
                pause_ms = 240.0 if ch in "!?" else 200.0
                _flush(pause_ms)
        i += 1
    _flush(0.0)

    if len(raw_units) <= 1:
        # Одно очень длинное предложение без точек -> мягко делим по запятой/точке с запятой/тире
        only_txt = raw_units[0][0] if raw_units else text
        if len(only_txt) <= int(max_chars * 1.35):
            return [(only_txt, 0.0)]

        def _safe_mask(s_in: str) -> List[bool]:
            """True на позициях вне угловых скобок и вне парных тегов (<prosody>, <whisper>, <en>, <ipa>, <spk>)."""
            safe = [True] * len(s_in)
            p_open = 0
            j = 0
            m_len = len(s_in)
            while j < m_len:
                if s_in[j] == "<":
                    c_end = s_in.find(">", j + 1)
                    if c_end != -1:
                        tok = s_in[j : c_end + 1].lower()
                        for k in range(j, c_end + 1):
                            safe[k] = False
                        if not tok.endswith("/>"):
                            if tok.startswith("</"):
                                tn = tok[2:].split()[0].rstrip(">")
                                if any(tn.startswith(p) for p in paired_names):
                                    p_open = max(0, p_open - 1)
                            else:
                                tn = tok[1:].split()[0].rstrip(">").split(":")[0]
                                if any(tn.startswith(p) for p in paired_names):
                                    p_open += 1
                        j = c_end + 1
                        continue
                if p_open > 0:
                    safe[j] = False
                j += 1
            return safe

        sub_parts: List[Tuple[str, float]] = []
        rem = only_txt
        while len(rem) > max_chars:
            safe_pos = _safe_mask(rem)
            cut_pos = -1
            for idx_c in range(min(len(rem) - 1, max_chars), max(30, max_chars // 3), -1):
                if safe_pos[idx_c] and rem[idx_c] in ";,:—–":
                    cut_pos = idx_c + 1
                    break
            if cut_pos == -1:
                for idx_c in range(min(len(rem) - 1, max_chars), max(30, max_chars // 2), -1):
                    if safe_pos[idx_c] and rem[idx_c] == " ":
                        cut_pos = idx_c
                        break
            if cut_pos <= 0:
                break
            sub_parts.append((rem[:cut_pos].strip(), 110.0))
            rem = rem[cut_pos:].strip()
        if rem:
            sub_parts.append((rem, 0.0))
        return sub_parts if len(sub_parts) > 1 else [(only_txt, 0.0)]

    # 2. Склеиваем мелкие соседние предложения в сбалансированные чанки до max_chars
    merged: List[Tuple[str, float]] = []
    cur_txt, cur_pause = raw_units[0]
    for nxt_txt, nxt_pause in raw_units[1:]:
        # Не склеиваем через абзацный перенос (pause >= 270 мс) и не превышаем max_chars
        if cur_pause < 270.0 and len(cur_txt) + 1 + len(nxt_txt) <= max_chars:
            cur_txt = f"{cur_txt} {nxt_txt}"
            cur_pause = nxt_pause
        else:
            merged.append((cur_txt, cur_pause))
            cur_txt, cur_pause = nxt_txt, nxt_pause
    merged.append((cur_txt, 0.0))
    return merged


def _trim_wav_edges(
    wav: np.ndarray,
    sr: int,
    trim_left: bool = True,
    trim_right: bool = True,
    margin_ms: float = 16.0,
    thr_db: float = -38.0,
) -> np.ndarray:
    """
    Аккуратно обрезает мёртвую краевую тишину на внутренних стыках сегментов
    (оставляя естественный запас ~16 мс, чтобы не срезать придыхания и взрывные согласные).
    """
    arr = np.asarray(wav, dtype=np.float32)
    if arr.size == 0 or (not trim_left and not trim_right):
        return arr
    peak = float(np.max(np.abs(arr)))
    if peak < 1e-5:
        return arr
    thr = max(1e-4, peak * (10.0 ** (thr_db / 20.0)))
    active = np.where(np.abs(arr) > thr)[0]
    if active.size == 0:
        return arr
    margin = int(round(sr * max(0.0, margin_ms) / 1000.0))
    start = max(0, int(active[0]) - margin) if trim_left else 0
    end = min(arr.size, int(active[-1]) + 1 + margin) if trim_right else arr.size
    if end <= start:
        return arr
    return arr[start:end].copy()


def _build_v1_inline_prosody(
    speech_segs: List[Dict[str, Any]],
    auto_stress: bool,
    base_length_scale: float,
    base_pitch_shift: float,
) -> Tuple[str, List[int], List[int], List[float], List[float], str]:
    """
    Собирает непрерывную последовательность фонем для v1 с пофонемными rate_scales / pitch_deltas
    из тегов *слово* и <prosody>, чтобы v1 синтезировал всю фразу ОДНИМ прогоном без обрывов!
    """
    from frankenstein_engine.config import BOS_ID, EOS_ID, SYMBOL_TO_ID

    space_id = SYMBOL_TO_ID[" "]
    base_ls = max(0.1, float(base_length_scale))
    base_ps = float(base_pitch_shift)

    pids: List[int] = [BOS_ID]
    lids: List[int] = [0]
    r_scales: List[float] = [1.0]
    p_deltas: List[float] = [0.0]
    phon_parts: List[str] = []
    stressed_parts: List[str] = []

    for idx, seg in enumerate(speech_segs):
        raw_s = str(seg.get("text") or "").strip()
        if not raw_s:
            continue
        t_s = maybe_auto_stress(raw_s) if auto_stress else raw_s
        stressed_parts.append(t_s)
        ph_s, seg_p, seg_l = text_to_phonemes_and_ids(t_s)
        # Снимаем внутренние BOS/EOS, оставляя только содержательные фонемы
        if len(seg_p) >= 2 and seg_p[0] == BOS_ID and seg_p[-1] == EOS_ID:
            seg_p = seg_p[1:-1]
            seg_l = seg_l[1:-1]
        if not seg_p:
            continue
        if len(pids) > 1 and not re.match(r"^[,.\!\?\:\;\-\)]", raw_s):
            pids.append(space_id)
            lids.append(0)
            r_scales.append(1.0)
            p_deltas.append(0.0)
        rel_rate = float(seg.get("length_scale", base_ls)) / base_ls
        rel_pitch = float(seg.get("pitch_shift", base_ps)) - base_ps
        pids.extend(seg_p)
        lids.extend(seg_l)
        r_scales.extend([rel_rate] * len(seg_p))
        p_deltas.extend([rel_pitch] * len(seg_p))
        phon_parts.append(ph_s)

    pids.append(EOS_ID)
    lids.append(0)
    r_scales.append(1.0)
    p_deltas.append(0.0)
    return " ".join(phon_parts), pids, lids, r_scales, p_deltas, " ".join(stressed_parts)


def _concat_wav_with_crossfade(
    segments: List[Tuple[np.ndarray, float]],
    sr: int,
    crossfade_ms: float = 20.0,
    trim_internal_silence: bool = True,
) -> np.ndarray:
    """
    Склеивает список `(wav, pause_after_ms)` с естественными паузами между предложениями,
    обрезкой лишней внутренней краевой тишины моделей и плавным кроссфейдом (20 мс).
    """
    if not segments:
        return np.zeros(int(0.1 * sr), dtype=np.float32)
    if len(segments) == 1:
        return np.asarray(segments[0][0], dtype=np.float32)

    edge_n = max(1, int(sr * 8.0 / 1000.0))
    cf_n = max(1, int(sr * crossfade_ms / 1000.0))
    out = np.asarray(segments[0][0], dtype=np.float32).copy()
    if trim_internal_silence:
        out = _trim_wav_edges(out, sr, trim_left=False, trim_right=True, margin_ms=16.0)
    if out.size > 2 * edge_n:
        out[:edge_n] *= np.linspace(0.0, 1.0, edge_n, dtype=np.float32)

    last_idx = len(segments) - 1
    for idx in range(last_idx):
        pause_ms = float(segments[idx][1])
        nxt = np.asarray(segments[idx + 1][0], dtype=np.float32).copy()
        if nxt.size == 0:
            continue
        if trim_internal_silence:
            nxt = _trim_wav_edges(nxt, sr, trim_left=True, trim_right=(idx + 1 < last_idx), margin_ms=16.0)
        if pause_ms > 15.0:
            # Мягкий спад/подъём 8 мс + чистая пауза нужной длины (без удвоения краевыми полями модели!)
            if out.size > edge_n:
                out[-edge_n:] *= np.linspace(1.0, 0.0, edge_n, dtype=np.float32)
            if nxt.size > edge_n:
                nxt[:edge_n] *= np.linspace(0.0, 1.0, edge_n, dtype=np.float32)
            sil = np.zeros(max(1, int(round(sr * pause_ms / 1000.0))), dtype=np.float32)
            out = np.concatenate([out, sil, nxt], axis=0)
        else:
            # Настоящий перекрывающийся кроссфейд
            ov = min(cf_n, out.size // 2, nxt.size // 2)
            if ov > 1:
                w_out = np.linspace(1.0, 0.0, ov, dtype=np.float32)
                w_in = np.linspace(0.0, 1.0, ov, dtype=np.float32)
                mixed = out[-ov:] * w_out + nxt[:ov] * w_in
                out = np.concatenate([out[:-ov], mixed, nxt[ov:]], axis=0)
            else:
                out = np.concatenate([out, nxt], axis=0)

    if out.size > edge_n:
        out[-edge_n:] *= np.linspace(1.0, 0.0, edge_n, dtype=np.float32)
    return out


def _mix_wav_segments_with_overlap(
    parts: List[Tuple[np.ndarray, float, float]],
    sr: int,
    fade_ms: float = 8.0,
) -> np.ndarray:
    """
    Склеивает и микширует WAV-сегменты с поддержкой нахлёста (перебивания).
    parts: список (wav, overlap_sec, duck_tail)
      - overlap_sec > 0: следующий голос вклинивается на overlap_sec раньше конца предыдущего;
      - duck_tail: до какой громкости (0.0..1.0) приглушить перекрываемый хвост предыдущего сегмента.
    """
    if not parts:
        return np.zeros(int(0.1 * sr), dtype=np.float32)
    if len(parts) == 1:
        return np.asarray(parts[0][0], dtype=np.float32)

    fade_n = max(1, int(sr * fade_ms / 1000.0))
    cleaned: List[Tuple[np.ndarray, int, float]] = []
    for wav_raw, ov_sec, duck in parts:
        arr = np.asarray(wav_raw, dtype=np.float32).copy()
        if arr.size > 2 * fade_n and np.max(np.abs(arr)) > 1e-6:
            ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
            arr[:fade_n] *= ramp
            arr[-fade_n:] *= ramp[::-1]
        ov_n = max(0, int(round(max(0.0, float(ov_sec)) * sr)))
        cleaned.append((arr, ov_n, max(0.0, min(1.0, float(duck)))))

    starts = [0]
    cur_end = len(cleaned[0][0])
    for i in range(1, len(cleaned)):
        prev_len = len(cleaned[i - 1][0])
        ov_n = min(cleaned[i][1], max(0, int(prev_len * 0.7)))
        st = max(0, cur_end - ov_n)
        starts.append(st)
        cur_end = max(cur_end, st + len(cleaned[i][0]))

    out = np.zeros(cur_end, dtype=np.float32)
    for i, (arr, ov_n, duck) in enumerate(cleaned):
        st = starts[i]
        en = st + len(arr)
        if i > 0 and ov_n > 0:
            ov_real = min(ov_n, cur_end - st, len(arr))
            if ov_real > 0 and duck < 0.99:
                duck_curve = np.linspace(1.0, duck, ov_real, dtype=np.float32)
                out[st:st + ov_real] *= duck_curve
        out[st:en] += arr

    peak = float(np.max(np.abs(out))) if out.size > 0 else 0.0
    if peak > 0.98:
        out = out * (0.98 / peak)
    return out


_SPK_TAG_RE = re.compile(
    r"<\s*(/?)\s*spk\s*:\s*([^>\s]+)(?:\s+([^>]*))?\s*>",
    flags=re.IGNORECASE,
)


def _parse_overlap_attr(attrs: str) -> Tuple[float, float]:
    ov_sec = 0.0
    duck = 0.25
    if not attrs:
        return ov_sec, duck
    ov_m = re.search(
        r"(?:overlap|ov)\s*=\s*[\"']?([0-9]+(?:\.[0-9]+)?)\s*(ms|s|мс|с)?[\"']?",
        attrs,
        flags=re.IGNORECASE,
    )
    if ov_m:
        val = float(ov_m.group(1))
        unit = (ov_m.group(2) or "").lower()
        if unit in ("ms", "мс") or (not unit and val > 5.0):
            ov_sec = val / 1000.0
        else:
            ov_sec = val
    duck_m = re.search(r"duck\s*=\s*[\"']?([0-9]+(?:\.[0-9]+)?)[\"']?", attrs, flags=re.IGNORECASE)
    if duck_m:
        duck = max(0.0, min(1.0, float(duck_m.group(1))))
    return ov_sec, duck


def parse_speaker_switch_segments(
    raw_text: str,
    default_speaker_id: Optional[int] = None,
    default_weighting: str = "",
) -> List[Dict[str, Any]]:
    """
    Разбирает теги переключения и перебивания дикторов:
      - <spk:0>привет</spk:0> <spk:3 overlap="0.3">помолчи!</spk:3>
      - <spk:0>начал первый <spk:3 overlap=0.25>перебил второй
      - <spk:0:0.5,3:0.5>микс</spk:0> или <spk:random>случайный
    """
    text = (raw_text or "").strip()
    if not text or "<spk:" not in text.lower():
        return []

    matches = list(_SPK_TAG_RE.finditer(text))
    if not matches:
        return []

    segs: List[Dict[str, Any]] = []
    cur_sid = default_speaker_id
    cur_w = default_weighting
    cur_ov = 0.0
    cur_duck = 0.25
    pos = 0

    for m in matches:
        chunk = text[pos:m.start()].strip()
        if chunk:
            segs.append({
                "text": chunk,
                "speaker_id": cur_sid,
                "speaker_weighting": cur_w,
                "overlap": cur_ov,
                "duck": cur_duck,
            })
            cur_ov = 0.0

        is_close = bool(m.group(1))
        spec = (m.group(2) or "").strip()
        attrs = (m.group(3) or "").strip()

        if is_close:
            cur_sid = default_speaker_id
            cur_w = default_weighting
            cur_ov = 0.0
            cur_duck = 0.25
        else:
            ov_sec, duck = _parse_overlap_attr(attrs)
            cur_ov = ov_sec
            cur_duck = duck
            if spec.lower().startswith("random"):
                cur_sid = None
                cur_w = spec
            elif ":" in spec or "," in spec:
                cur_sid = None
                cur_w = spec.replace(",", " ")
            else:
                try:
                    cur_sid = int(spec)
                    cur_w = ""
                except ValueError:
                    cur_sid = default_speaker_id
                    cur_w = default_weighting
        pos = m.end()

    tail = text[pos:].strip()
    if tail:
        segs.append({
            "text": tail,
            "speaker_id": cur_sid,
            "speaker_weighting": cur_w,
            "overlap": cur_ov,
            "duck": cur_duck,
        })
    return [s for s in segs if s["text"]]


def parse_speaker_weighting(spec: str) -> Dict[int, float]:
    """Разбирает строку весов (`0:0.5 3:0.5` или `1:1.25 0:-0.25`) в словарь."""
    weights: Dict[int, float] = {}
    for token in (spec or "").strip().replace(",", " ").split():
        if ":" not in token:
            continue
        sid_str, w_str = token.split(":", 1)
        weights[int(sid_str)] = float(w_str)
    return weights


def _load_speakers_json_map(speakers_json: Optional[str]) -> Dict[int, str]:
    if not speakers_json:
        return {}
    p = Path(speakers_json)
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        out: Dict[int, str] = {}
        if isinstance(data, dict):
            for name, info in data.items():
                if isinstance(info, dict) and "speaker_id" in info:
                    out[int(info["speaker_id"])] = str(name)
        return out
    except Exception:
        return {}


def resolve_active_speakers_from_ckpt(
    ck: Optional[Dict[str, Any]],
    spk_names: Optional[Dict[int, str]] = None,
    include_base_in_finetune: bool = False,
) -> List[int]:
    """Извлекает реальный список обученных слотов из чекпоинта и speakers.json без хардкода.
    Для файнтюнов по умолчанию скрывает базовые слоты 0..4, оставляя только finetune_speaker_id."""
    if isinstance(ck, dict) and ck.get("finetune_speaker_id") is not None and not include_base_in_finetune:
        return [int(ck["finetune_speaker_id"])]
    ids = set()
    if isinstance(ck, dict):
        for s in ck.get("active_speakers") or []:
            ids.add(int(s))
        if ck.get("finetune_speaker_id") is not None:
            ids.add(int(ck["finetune_speaker_id"]))
        for k in (ck.get("speaker_f0_hz") or {}).keys():
            try:
                ids.add(int(k))
            except Exception:
                pass
    if spk_names:
        ids.update(int(k) for k in spk_names.keys())
    return sorted(ids) if ids else [0, 1]


def extract_canonical_mel_from_wav(wav: np.ndarray, sr: int, cfg: Optional[FrankensteinConfig] = None) -> np.ndarray:
    """Извлекает канонический 80-канальный Log-Mel из любого синтезированного WAV (включая E2E движки)."""
    import torch
    cfg = cfg or FrankensteinConfig()
    audio = np.asarray(wav, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != cfg.sample_rate and audio.size > 0:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(int(cfg.sample_rate), int(sr))
        audio = resample_poly(audio, cfg.sample_rate // g, sr // g).astype(np.float32)
    if audio.size < cfg.n_fft:
        audio = np.pad(audio, (0, cfg.n_fft - audio.size))
    ext = CanonicalMelExtractor(cfg)
    with torch.no_grad():
        mel = ext(torch.from_numpy(audio).unsqueeze(0)).squeeze(0).numpy()
    return mel


def build_smart_vocoder_bridge(
    drive_dir: Optional[Path],
    cfg: FrankensteinConfig,
    vocoder_mode: str = "bigvgan_pt",
    vocoder_source: str = "",
    vocoder_config: str = "",
    device: str = "auto",
    use_cache: bool = True,
) -> ModularVocoderBridge:
    """Создаёт мост вокодера с поддержкой своих обученных вокодеров на Google Drive (.onnx и museum_vocoder_pt) и RAM-кэшем."""
    v_src = (vocoder_source or "").strip()
    v_cfg = (vocoder_config or "").strip()
    need_scan = (
        vocoder_mode in ("trained_auto", "auto_with_bigvgan", "auto")
        or (vocoder_mode in ("onnx", "museum_vocoder_pt", "vocos_ckpt", "nsf_hifigan_pt") and not v_src)
    )
    trained = discover_trained_vocoders(drive_dir) if (need_scan and drive_dir and Path(drive_dir).exists()) else []
    target_n_mels = int(getattr(cfg, "n_mels", 80) or 80)
    if trained and not v_src:
        if target_n_mels != 80:
            want_tags = ("44k", "128mel") if target_n_mels >= 120 else ("24k", "100mel")
            trained = [
                tv for tv in trained
                if any(tag in f"{tv.get('label', '')} {tv.get('path', '')}".lower() for tag in want_tags)
            ]
        else:
            other_tags = ("24k", "100mel", "44k", "128mel")
            trained = [
                tv for tv in trained
                if not any(tag in f"{tv.get('label', '')} {tv.get('path', '')}".lower() for tag in other_tags)
            ]

    eff_mode = vocoder_mode
    v_onnx: Optional[str] = None
    m_pt: Optional[str] = None

    if eff_mode in ("trained_auto", "auto_with_bigvgan"):
        if v_src:
            if Path(v_src).suffix.lower() == ".onnx":
                eff_mode, v_onnx = "onnx", v_src
            else:
                eff_mode, m_pt = "museum_vocoder_pt", v_src
        else:
            picked = False
            for tv in trained:
                if tv["kind"] == "onnx":
                    eff_mode, v_onnx, picked = "onnx", str(tv["path"]), True
                    break
                if tv["kind"] == "museum_vocoder_pt":
                    eff_mode, m_pt, picked = "museum_vocoder_pt", str(tv["path"]), True
                    break
            if not picked:
                if eff_mode == "trained_auto":
                    raise FileNotFoundError("В DRIVE_DIR/vocoders и museum_runs/vocoder_* пока нет своих обученных вокодеров!")
                eff_mode = "bigvgan_pt"
    else:
        onnx_cands = [tv["path"] for tv in trained if tv["kind"] == "onnx"]
        pt_cands = [tv["path"] for tv in trained if tv["kind"] == "museum_vocoder_pt"]
        v_onnx = v_src if (eff_mode == "onnx" and v_src) else (str(onnx_cands[0]) if onnx_cands else None)
        if eff_mode in ("museum_vocoder_pt", "vocos_ckpt", "nsf_hifigan_pt"):
            if v_src:
                m_pt = v_src
            else:
                hint = "vocos" if eff_mode == "vocos_ckpt" else ("nsf_hifigan" if eff_mode == "nsf_hifigan_pt" else "")
                matched = [p for p in pt_cands if hint and hint in str(p).lower()]
                m_pt = str(matched[0]) if matched else (str(pt_cands[0]) if pt_cands else None)
                if m_pt is None:
                    print(f"[vocoder warn] Для режима '{eff_mode}' чекпоинт не найден — будет откат в Griffin-Lim.")
            if m_pt:
                eff_mode = "museum_vocoder_pt"
        elif eff_mode == "auto" and pt_cands:
            m_pt = str(pt_cands[0])

    bg_repo = v_src if (eff_mode == "bigvgan_pt" and v_src) else default_bigvgan_repo_for_cfg(cfg)
    cache_src = v_onnx or m_pt or v_src or bg_repo
    src_sig = _file_sig(Path(cache_src)) if (cache_src and Path(cache_src).is_file()) else (cache_src, -1, -1)
    cache_key = (eff_mode, src_sig, v_cfg, str(device), int(cfg.sample_rate), int(cfg.n_mels))
    if use_cache and cache_key in _RUNTIME_VOCODER_CACHE:
        return _RUNTIME_VOCODER_CACHE[cache_key]

    bridge = ModularVocoderBridge(
        onnx_path=v_onnx,
        cfg=cfg,
        mode=eff_mode,
        hifigan_ckpt=v_src if eff_mode == "hifigan_pt" else None,
        hifigan_config=v_cfg if (eff_mode == "hifigan_pt" and v_cfg) else None,
        vocos_ckpt=v_src if eff_mode == "vocos_pt" else None,
        vocos_config=v_cfg if (eff_mode == "vocos_pt" and v_cfg) else None,
        museum_vocoder_ckpt=m_pt,
        bigvgan_repo=bg_repo,
        device=device,
    )
    if use_cache:
        _put_cache(_RUNTIME_VOCODER_CACHE, cache_key, bridge, max_items=4)
    return bridge


def _mel_cfg_for_sr(sr: int, default_cfg: FrankensteinConfig):
    if int(sr) == int(default_cfg.sample_rate):
        return default_cfg
    from frankenstein_v2.config_v2 import FrankensteinV2Config
    prof = "44k_128mel" if int(sr) >= 40000 else ("24k_100mel" if int(sr) >= 23500 else "22k_80mel")
    return FrankensteinV2Config(audio_profile=prof)


def _synth_legacy_checkpoint(
    engine_tag: str,
    ckpt_path: Path,
    phoneme_ids: List[int],
    speaker_id: int,
    vocoder_bridge: ModularVocoderBridge,
    device: str = "auto",
) -> Tuple[np.ndarray, int, Optional[np.ndarray], Optional[np.ndarray]]:
    """Запускает инференс оригинальных репозиториев legacy:* (vits_orig, glow_tts, tacotron2_nvidia)."""
    import torch
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    repo_key = engine_tag.split(":", 1)[-1]
    legacy_root = Path("/content/legacy_repos") if Path("/content").exists() else Path("legacy_museum_repos")
    repo_dir = legacy_root / repo_key
    if not repo_dir.exists():
        from museum_harness.train_engine import _ensure_legacy_repo
        repo_dir = _ensure_legacy_repo(repo_key, legacy_root, "notoladik")

    run_dir = ckpt_path.parent
    cfg_json = run_dir / "canonical_config.json"

    if repo_key in ("vits_orig", "glow_tts") and cfg_json.exists():
        if str(repo_dir) not in sys.path:
            sys.path.insert(0, str(repo_dir))
        import utils as leg_utils
        import models as leg_models
        hps = leg_utils.get_hparams_from_file(str(cfg_json))
        n_sym = len(getattr(hps, "symbols", [])) or 140
        if repo_key == "vits_orig":
            net_g = leg_models.SynthesizerTrn(
                n_sym,
                hps.data.filter_length // 2 + 1,
                hps.train.segment_size // hps.data.hop_length,
                n_speakers=hps.data.n_speakers,
                **hps.model,
            ).to(dev).eval()
            leg_utils.load_checkpoint(str(ckpt_path), net_g, None)
            x = torch.tensor([phoneme_ids], dtype=torch.long, device=dev)
            x_len = torch.tensor([len(phoneme_ids)], dtype=torch.long, device=dev)
            sid = torch.tensor([min(speaker_id, max(0, hps.data.n_speakers - 1))], dtype=torch.long, device=dev)
            with torch.no_grad():
                out = net_g.infer(x, x_len, sid=sid, noise_scale=0.667, noise_scale_w=0.8, length_scale=1.0)
                wav = out[0][0, 0].cpu().numpy().astype(np.float32)
                attn = out[1][0, 0].cpu().numpy() if len(out) > 1 and out[1] is not None else None
            return wav, int(hps.data.sampling_rate), None, attn
        else:
            net_g = leg_models.FlowGenerator(
                n_vocab=n_sym,
                out_channels=hps.data.n_mel_channels,
                **hps.model,
            ).to(dev).eval()
            leg_utils.load_checkpoint(str(ckpt_path), net_g, None)
            x = torch.tensor([phoneme_ids], dtype=torch.long, device=dev)
            x_len = torch.tensor([len(phoneme_ids)], dtype=torch.long, device=dev)
            with torch.no_grad():
                (mel_t, *_), attn_t, *_ = net_g(x, x_len, gen=True, noise_scale=0.667, length_scale=1.0)
            mel = mel_t[0].cpu().numpy()
            attn = attn_t[0, 0].cpu().numpy() if attn_t is not None else None
            wav = vocoder_bridge.decode(mel)
            return wav, 22050, mel, attn

    raise RuntimeError(f"Инференс для {engine_tag} ({ckpt_path.name}) требует валидного чекпоинта и конфига.")


def synth_single_universal(
    raw_text: str,
    drive_dir: Path,
    engine_target: str = "auto",
    model_select: str = "auto",
    custom_model_source: str = "",
    speaker_id: Optional[int] = None,
    morph_speaker_b: Optional[int] = None,
    morph_alpha: float = 0.0,
    speaker_weighting: str = "",
    prosody_id: Optional[int] = None,
    length_scale: float = 1.0,
    pitch_shift_semitones: float = 0.0,
    noise_scale: float = 0.45,
    variation_scale: float = 0.0,
    vocoder_mode: str = "bigvgan_pt",
    vocoder_source: str = "",
    vocoder_config: str = "",
    auto_stress: bool = True,
    device: str = "auto",
    _allow_spk_tags: bool = True,
    v2_n_timesteps: Optional[int] = None,
    v2_cfg_scale: Optional[float] = None,
    v2_solver: str = "midpoint",
    v2_sway_coef: float = -1.0,
    v2_whisper_level: float = 0.0,
    v2_random_seed: Optional[int] = None,
    v2_ref_audio: Optional[Any] = None,
    v2_emotion: str = "",
    v2_emotion_strength: float = 1.0,
    auto_split: bool = True,
    max_chunk_chars: int = 180,
    _allow_auto_split: bool = True,
) -> Dict[str, Any]:
    """
    Универсальная озвучка одной фразы ЛЮБЫМ движком из реестра (или внешним URL/Drive ID).
    Возвращает звук, предсказанный мел (если акустика), реальный мел WAV (всегда), матрицу выравнивания и метаданные.
    """
    import torch

    if _allow_spk_tags and "<spk:" in (raw_text or "").lower():
        spk_segs = parse_speaker_switch_segments(
            raw_text, default_speaker_id=speaker_id, default_weighting=speaker_weighting
        )
        if spk_segs:
            cfg = FrankensteinConfig()
            wav_ov_parts: List[Tuple[np.ndarray, float, float]] = []
            last_res: Optional[Dict[str, Any]] = None
            sr_out = cfg.sample_rate
            stressed_parts: List[str] = []
            for seg in spk_segs:
                sub_res = synth_single_universal(
                    raw_text=seg["text"],
                    drive_dir=drive_dir,
                    engine_target=engine_target,
                    model_select=model_select,
                    custom_model_source=custom_model_source,
                    speaker_id=seg["speaker_id"],
                    morph_speaker_b=morph_speaker_b,
                    morph_alpha=morph_alpha,
                    speaker_weighting=seg["speaker_weighting"],
                    prosody_id=prosody_id,
                    length_scale=length_scale,
                    pitch_shift_semitones=pitch_shift_semitones,
                    noise_scale=noise_scale,
                    variation_scale=variation_scale,
                    vocoder_mode=vocoder_mode,
                    vocoder_source=vocoder_source,
                    vocoder_config=vocoder_config,
                    auto_stress=auto_stress,
                    device=device,
                    _allow_spk_tags=False,
                    v2_n_timesteps=v2_n_timesteps,
                    v2_cfg_scale=v2_cfg_scale,
                    v2_solver=v2_solver,
                    v2_sway_coef=v2_sway_coef,
                    v2_whisper_level=v2_whisper_level,
                    v2_random_seed=v2_random_seed,
                    v2_ref_audio=v2_ref_audio,
                    v2_emotion=v2_emotion,
                    v2_emotion_strength=v2_emotion_strength,
                    auto_split=auto_split,
                    max_chunk_chars=max_chunk_chars,
                    _allow_auto_split=_allow_auto_split,
                )
                sr_out = sub_res["sr"]
                wav_ov_parts.append((sub_res["wav"], seg["overlap"], seg["duck"]))
                stressed_parts.append(f"[spk:{sub_res.get('speaker_id', seg['speaker_id'])}] {sub_res.get('stressed', seg['text'])}")
                last_res = sub_res
            full_wav = _mix_wav_segments_with_overlap(wav_ov_parts, sr_out)
            wav_mel = extract_canonical_mel_from_wav(full_wav, sr_out, _mel_cfg_for_sr(sr_out, cfg))
            base_out = dict(last_res or {})
            base_out.update({
                "wav": full_wav,
                "sr": sr_out,
                "wav_mel": wav_mel,
                "stressed": " | ".join(stressed_parts),
            })
            return base_out

    raw_text, _tag_emo, _tag_str = extract_emotion_tag(raw_text)
    if _tag_emo:
        v2_emotion = _tag_emo
    if _tag_str is not None:
        v2_emotion_strength = float(_tag_str)

    # Умное авто-разбиение длинных текстов по предложениям + мягкая кроссфейд-склейка
    if auto_split and _allow_auto_split:
        text_chunks = split_long_text_smart(raw_text, max_chars=max(60, int(max_chunk_chars)))
        if len(text_chunks) > 1:
            cfg = FrankensteinConfig()
            wav_chunks: List[Tuple[np.ndarray, float]] = []
            stressed_chunks: List[str] = []
            phon_chunks: List[str] = []
            last_res = None
            sr_out = cfg.sample_rate
            eff_weighting = speaker_weighting
            fixed_recipe = ""
            for ch_txt, pause_ms in text_chunks:
                sub_res = synth_single_universal(
                    raw_text=ch_txt,
                    drive_dir=drive_dir,
                    engine_target=engine_target,
                    model_select=model_select,
                    custom_model_source=custom_model_source,
                    speaker_id=speaker_id,
                    morph_speaker_b=morph_speaker_b,
                    morph_alpha=morph_alpha,
                    speaker_weighting=eff_weighting,
                    prosody_id=prosody_id,
                    length_scale=length_scale,
                    pitch_shift_semitones=pitch_shift_semitones,
                    noise_scale=noise_scale,
                    variation_scale=variation_scale,
                    vocoder_mode=vocoder_mode,
                    vocoder_source=vocoder_source,
                    vocoder_config=vocoder_config,
                    auto_stress=auto_stress,
                    device=device,
                    _allow_spk_tags=False,
                    v2_n_timesteps=v2_n_timesteps,
                    v2_cfg_scale=v2_cfg_scale,
                    v2_solver=v2_solver,
                    v2_sway_coef=v2_sway_coef,
                    v2_whisper_level=v2_whisper_level,
                    v2_random_seed=v2_random_seed,
                    v2_ref_audio=v2_ref_audio,
                    v2_emotion=v2_emotion,
                    v2_emotion_strength=v2_emotion_strength,
                    auto_split=False,
                    _allow_auto_split=False,
                )
                if sub_res.get("mix_recipe") and not fixed_recipe:
                    fixed_recipe = sub_res["mix_recipe"]
                    eff_weighting = fixed_recipe
                sr_out = sub_res["sr"]
                wav_chunks.append((sub_res["wav"], pause_ms))
                stressed_chunks.append(sub_res.get("stressed", ch_txt))
                if sub_res.get("phonemes"):
                    phon_chunks.append(sub_res["phonemes"])
                last_res = sub_res
            full_wav = _concat_wav_with_crossfade(wav_chunks, sr_out, crossfade_ms=20.0)
            wav_mel = extract_canonical_mel_from_wav(full_wav, sr_out, _mel_cfg_for_sr(sr_out, cfg))
            base_out = dict(last_res or {})
            base_out.update({
                "wav": full_wav,
                "sr": sr_out,
                "wav_mel": wav_mel,
                "pred_mel": None,
                "attn": None,
                "stressed": " | ".join(stressed_chunks),
                "phonemes": " / ".join(phon_chunks),
                "chunks_count": len(text_chunks),
            })
            return base_out

    drive_dir = Path(drive_dir)
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    cfg = FrankensteinConfig()

    if Path("/kaggle/working").exists():
        cache_dir = Path("/kaggle/working/model_cache")
    elif Path("/content").exists():
        cache_dir = Path("/content/model_cache")
    else:
        cache_dir = Path("vocoder_cache")
    if custom_model_source and custom_model_source.strip():
        ext_guess = ".onnx" if custom_model_source.strip().lower().endswith(".onnx") else ".pt"
        ckpt_file = resolve_remote_or_local_file(
            custom_model_source.strip(), cache_dir, f"custom_model{ext_guess}", drive_dir=drive_dir
        )
        info = _inspect_pt_cached(ckpt_file)
    else:
        ckpt_file, info = resolve_checkpoint_smart(drive_dir, engine_target, model_select)

    if ckpt_file is None or not ckpt_file.exists():
        raise FileNotFoundError(
            f"Не найдена обученная модель для запроса engine='{engine_target}', select='{model_select}' в {drive_dir}!"
        )

    eng = str(info.get("engine") or "frankenstein")

    # Поддержка мини-SSML (<pause=...>, <prosody rate="..." pitch="...">, *слово*) для v1 и музейных движков:
    # - для frankenstein_v2 все теги обрабатываются нативно за один прогон;
    # - для frankenstein v1 (*слово* и <prosody>) теперь ТОЖЕ применяются пофонемно за один слитный прогон
    #   (режем только на явных <pause=...>), чтобы речь не становилась обрывистой;
    # - для музейных движков при склейке обрезаем лишнюю внутреннюю краевую тишину + делаем кроссфейд 16 мс.
    v1_rate_scales_list: Optional[List[float]] = None
    v1_pitch_deltas_list: Optional[List[float]] = None
    v1_inline_encoded: Optional[Tuple[str, List[int], List[int], List[float], List[float], str]] = None

    if eng in ("frankenstein", "frankenstein_finetune"):
        clean_non_v2 = _strip_v2_only_tags(raw_text)
        ssml_segs = parse_mini_ssml_segments(clean_non_v2, length_scale, pitch_shift_semitones)
        has_pause = any(s["type"] == "pause" for s in ssml_segs)
        has_inline_mod = any(
            s["type"] == "speech" and (
                abs(s.get("length_scale", length_scale) - length_scale) > 1e-6
                or abs(s.get("pitch_shift", pitch_shift_semitones) - pitch_shift_semitones) > 1e-6
            )
            for s in ssml_segs
        )
        if has_pause:
            # Группируем все подряд идущие речевые сегменты между <pause=...> в единые непрерывные прогоны
            grouped: List[Tuple[List[Dict[str, Any]], float]] = []
            cur_grp: List[Dict[str, Any]] = []
            leading_pause_ms = 0.0
            for seg in ssml_segs:
                if seg["type"] == "pause":
                    if cur_grp:
                        grouped.append((cur_grp, float(seg["ms"])))
                        cur_grp = []
                    elif grouped:
                        prev_g, prev_p = grouped[-1]
                        grouped[-1] = (prev_g, prev_p + float(seg["ms"]))
                    else:
                        leading_pause_ms += float(seg["ms"])
                else:
                    cur_grp.append(seg)
            if cur_grp:
                grouped.append((cur_grp, 0.0))

            if grouped:
                stitched: List[Tuple[np.ndarray, float]] = []
                stressed_segs: List[str] = []
                phon_segs: List[str] = []
                last_res: Optional[Dict[str, Any]] = None
                sr_out = cfg.sample_rate
                effective_weighting = speaker_weighting
                fixed_recipe = ""
                for grp_segs, pause_after in grouped:
                    # Восстанавливаем фрагмент текста с тегами просодии, но уже БЕЗ <pause>
                    grp_text_parts: List[str] = []
                    for s in grp_segs:
                        ls_s = float(s.get("length_scale", length_scale))
                        ps_s = float(s.get("pitch_shift", pitch_shift_semitones))
                        if abs(ls_s - length_scale) > 1e-6 or abs(ps_s - pitch_shift_semitones) > 1e-6:
                            rate_val = max(0.35, min(2.5, float(length_scale) / max(0.1, ls_s)))
                            dp_val = ps_s - float(pitch_shift_semitones)
                            grp_text_parts.append(f'<prosody rate="{rate_val:.3f}" pitch="{dp_val:+.2f}">{s["text"]}</prosody>')
                        else:
                            grp_text_parts.append(s["text"])
                    sub_res = synth_single_universal(
                        raw_text=" ".join(grp_text_parts),
                        drive_dir=drive_dir,
                        engine_target=engine_target,
                        model_select=model_select,
                        custom_model_source=custom_model_source,
                        speaker_id=speaker_id,
                        morph_speaker_b=morph_speaker_b,
                        morph_alpha=morph_alpha,
                        speaker_weighting=effective_weighting,
                        prosody_id=prosody_id,
                        length_scale=length_scale,
                        pitch_shift_semitones=pitch_shift_semitones,
                        noise_scale=noise_scale,
                        variation_scale=variation_scale,
                        vocoder_mode=vocoder_mode,
                        vocoder_source=vocoder_source,
                        vocoder_config=vocoder_config,
                        auto_stress=auto_stress,
                        device=device,
                        auto_split=False,
                        _allow_auto_split=False,
                    )
                    if sub_res.get("mix_recipe") and not fixed_recipe:
                        fixed_recipe = sub_res["mix_recipe"]
                        effective_weighting = fixed_recipe
                    sr_out = sub_res["sr"]
                    stitched.append((sub_res["wav"], pause_after))
                    stressed_segs.append(sub_res.get("stressed", ""))
                    if sub_res.get("phonemes"):
                        phon_segs.append(sub_res["phonemes"])
                    last_res = sub_res
                full_wav = _concat_wav_with_crossfade(stitched, sr_out, crossfade_ms=16.0, trim_internal_silence=True)
                if leading_pause_ms > 15.0:
                    full_wav = np.concatenate([
                        np.zeros(max(1, int(round(sr_out * leading_pause_ms / 1000.0))), dtype=np.float32),
                        full_wav,
                    ])
                wav_mel = extract_canonical_mel_from_wav(full_wav, sr_out, _mel_cfg_for_sr(sr_out, cfg))
                base_out = dict(last_res or {})
                base_out.update({
                    "wav": full_wav,
                    "sr": sr_out,
                    "wav_mel": wav_mel,
                    "pred_mel": None if len(stitched) > 1 else base_out.get("pred_mel"),
                    "attn": None if len(stitched) > 1 else base_out.get("attn"),
                    "stressed": " | ".join(stressed_segs),
                    "phonemes": " / ".join(phon_segs) if phon_segs else base_out.get("phonemes", ""),
                })
                return base_out
        elif has_inline_mod and ssml_segs:
            v1_inline_encoded = _build_v1_inline_prosody(ssml_segs, auto_stress, length_scale, pitch_shift_semitones)

    elif eng not in ("frankenstein_v2", "frankenstein_v2_finetune"):
        clean_non_v2 = _strip_v2_only_tags(raw_text)
        ssml_segs = parse_mini_ssml_segments(clean_non_v2, length_scale, pitch_shift_semitones)
        if len(ssml_segs) > 1 or (len(ssml_segs) == 1 and (
            abs(ssml_segs[0].get("length_scale", length_scale) - length_scale) > 1e-6
            or abs(ssml_segs[0].get("pitch_shift", pitch_shift_semitones) - pitch_shift_semitones) > 1e-6
            or ssml_segs[0]["type"] == "pause"
        )):
            stitched_m: List[Tuple[np.ndarray, float]] = []
            stressed_segs = []
            last_res = None
            sr_out = cfg.sample_rate
            effective_weighting = speaker_weighting
            fixed_recipe = ""
            leading_pause_ms = 0.0
            for seg in ssml_segs:
                if seg["type"] == "pause":
                    if stitched_m:
                        pw, pm = stitched_m[-1]
                        stitched_m[-1] = (pw, pm + float(seg["ms"]))
                    else:
                        leading_pause_ms += float(seg["ms"])
                    continue
                sub_res = synth_single_universal(
                    raw_text=seg["text"],
                    drive_dir=drive_dir,
                    engine_target=engine_target,
                    model_select=model_select,
                    custom_model_source=custom_model_source,
                    speaker_id=speaker_id,
                    morph_speaker_b=morph_speaker_b,
                    morph_alpha=morph_alpha,
                    speaker_weighting=effective_weighting,
                    prosody_id=prosody_id,
                    length_scale=seg["length_scale"],
                    pitch_shift_semitones=seg["pitch_shift"],
                    noise_scale=noise_scale,
                    variation_scale=variation_scale,
                    vocoder_mode=vocoder_mode,
                    vocoder_source=vocoder_source,
                    vocoder_config=vocoder_config,
                    auto_stress=auto_stress,
                    device=device,
                    auto_split=False,
                    _allow_auto_split=False,
                )
                if sub_res.get("mix_recipe") and not fixed_recipe:
                    fixed_recipe = sub_res["mix_recipe"]
                    effective_weighting = fixed_recipe
                sr_out = sub_res["sr"]
                stitched_m.append((sub_res["wav"], 0.0))
                stressed_segs.append(sub_res.get("stressed", seg["text"]))
                last_res = sub_res
            full_wav = _concat_wav_with_crossfade(stitched_m, sr_out, crossfade_ms=16.0, trim_internal_silence=True)
            if leading_pause_ms > 15.0:
                full_wav = np.concatenate([
                    np.zeros(max(1, int(round(sr_out * leading_pause_ms / 1000.0))), dtype=np.float32),
                    full_wav,
                ])
            wav_mel = extract_canonical_mel_from_wav(full_wav, sr_out, _mel_cfg_for_sr(sr_out, cfg))
            base_out = dict(last_res or {})
            base_out.update({
                "wav": full_wav,
                "sr": sr_out,
                "wav_mel": wav_mel,
                "stressed": " | ".join(stressed_segs),
            })
            return base_out

    if v1_inline_encoded is not None:
        phon_str, pids, lids, v1_rate_scales_list, v1_pitch_deltas_list, text_in = v1_inline_encoded
    else:
        clean_raw = raw_text if eng in ("frankenstein_v2", "frankenstein_v2_finetune") else _strip_v2_only_tags(raw_text)
        text_in = maybe_auto_stress(clean_raw) if auto_stress else clean_raw.strip()
        phon_str, pids, lids = text_to_phonemes_and_ids(text_in)

    is_e2e = eng in ("piper", "coqui:vits", "legacy:vits_orig", "legacy:vits2", "museum:vits")
    mel_cfg: Any = cfg
    voc: Optional[ModularVocoderBridge] = None

    def _get_voc(target_cfg: Any) -> ModularVocoderBridge:
        nonlocal voc
        voc = build_smart_vocoder_bridge(
            drive_dir, target_cfg, vocoder_mode=vocoder_mode, vocoder_source=vocoder_source, vocoder_config=vocoder_config, device=dev
        )
        return voc

    pred_mel: Optional[np.ndarray] = None
    attn: Optional[np.ndarray] = None
    retro_bin: Optional[int] = None
    active_spks: List[int] = info.get("active_speakers") or [0]
    used_sid = int(speaker_id) if speaker_id is not None else int(info.get("finetune_speaker_id") or (active_spks[0] if active_spks else 0))
    mix_recipe = ""

    if eng in ("frankenstein", "frankenstein_finetune"):
        from frankenstein_engine.model import FrankensteinTTS
        sig = _file_sig(ckpt_file)
        ckey = ("v1", sig[0], sig[1], sig[2], str(dev))
        if ckey in _RUNTIME_MODEL_CACHE:
            tts, m_cfg, active_spks, ft_s = _RUNTIME_MODEL_CACHE[ckey]
        else:
            ck = torch.load(str(ckpt_file), map_location=dev, weights_only=False)
            m_cfg = FrankensteinConfig(**ck.get("config", {}))
            tts = FrankensteinTTS(m_cfg).to(dev).eval()
            tts.load_state_dict(ck["model"])
            active_spks = resolve_active_speakers_from_ckpt(ck)
            ft_s = ck.get("finetune_speaker_id")
            _put_cache(_RUNTIME_MODEL_CACHE, ckey, (tts, m_cfg, active_spks, ft_s), max_items=3)
        if speaker_id is None:
            used_sid = int(ft_s) if ft_s is not None else (active_spks[0] if active_spks else 0)
        sw_raw = (speaker_weighting or "").strip()
        if sw_raw.lower().startswith("random"):
            seed_val = None
            if ":" in sw_raw:
                try:
                    seed_val = int(sw_raw.split(":", 1)[1].strip())
                except Exception:
                    seed_val = None
            spk_w, mix_recipe = build_random_speaker_weights(active_spks, seed=seed_val)
        else:
            spk_w = parse_speaker_weighting(sw_raw)
        p_id = int(prosody_id) if prosody_id is not None else used_sid
        if not (0 <= p_id < m_cfg.n_prosodies):
            p_id = 0
        with torch.no_grad():
            rs_t = torch.tensor([v1_rate_scales_list], dtype=torch.float32, device=dev) if v1_rate_scales_list is not None else None
            pd_t = torch.tensor([v1_pitch_deltas_list], dtype=torch.float32, device=dev) if v1_pitch_deltas_list is not None else None
            out = tts.infer(
                torch.tensor([pids], dtype=torch.long, device=dev),
                torch.tensor([lids], dtype=torch.long, device=dev),
                speaker_id=used_sid,
                prosody_id=p_id,
                bw_id=1,
                morph_speaker_b=morph_speaker_b if (not spk_w and morph_alpha > 0 and morph_speaker_b is not None) else None,
                morph_alpha=morph_alpha if not spk_w else 0.0,
                speaker_weights=spk_w or None,
                active_speaker_ids=active_spks,
                length_scale=length_scale,
                pitch_shift_semitones=pitch_shift_semitones,
                noise_scale=noise_scale,
                variation_scale=variation_scale,
                rate_scales=rs_t,
                pitch_deltas=pd_t,
            )
        pred_mel = out["mel"][0].cpu().numpy()
        attn = out["attn"][0].cpu().numpy()
        retro_bin = tts.retro_cutoff_bin
        mel_cfg = m_cfg
        wav = _get_voc(m_cfg).decode(pred_mel)
        sr = m_cfg.sample_rate

    elif eng in ("frankenstein_v2", "frankenstein_v2_finetune"):
        from frankenstein_v2.frontend_v2 import text_to_v2_inputs

        tts_v2, m_cfg, active_spks, ft_s = load_cached_v2_model(ckpt_file, dev)
        mel_cfg = m_cfg
        _get_voc(m_cfg)
        if speaker_id is None:
            used_sid = int(ft_s) if ft_s is not None else (active_spks[0] if active_spks else 0)

        use_en = bool(getattr(m_cfg, "use_en_arpabet", False))
        v2_inp = text_to_v2_inputs(
            text_in,
            english_mode="arpabet" if use_en else "ru_accent",
            use_en_arpabet=use_en,
        )
        phon_str = v2_inp["phoneme_str"]
        pids = v2_inp["phoneme_ids"]
        lids = v2_inp["lang_ids"]

        sw_raw = (speaker_weighting or "").strip()
        if sw_raw.lower().startswith("random"):
            seed_val = None
            if ":" in sw_raw:
                try:
                    seed_val = int(sw_raw.split(":", 1)[1].strip())
                except Exception:
                    seed_val = None
            spk_w, mix_recipe = build_random_speaker_weights(active_spks, seed=seed_val)
        else:
            spk_w = parse_speaker_weighting(sw_raw)
            if not spk_w and morph_alpha > 0 and morph_speaker_b is not None:
                a = max(0.0, min(1.0, float(morph_alpha)))
                spk_w = {int(used_sid): 1.0 - a, int(morph_speaker_b): a}

        ref_mel_t = None
        if v2_ref_audio is not None and str(v2_ref_audio).strip():
            try:
                if isinstance(v2_ref_audio, (str, Path)) and Path(str(v2_ref_audio)).is_file():
                    ref_w, ref_sr = sf.read(str(v2_ref_audio), dtype="float32")
                    if ref_w.ndim > 1:
                        ref_w = ref_w.mean(axis=1)
                    ref_mel_np = extract_canonical_mel_from_wav(ref_w, int(ref_sr), m_cfg)
                    ref_mel_t = torch.from_numpy(ref_mel_np).unsqueeze(0).to(dev)
            except Exception as exc:
                print(f"[v2 ref_audio warn] Не удалось прочитать референс стиля: {exc}")

        emo_id_v2 = None
        emo_name = (v2_emotion or "").strip()
        if emo_name and emo_name.lower() not in ("none", "auto", "off"):
            from frankenstein_v2.config_v2 import emotion_to_id, EMOTIONS_V2
            emo_id_v2 = emotion_to_id(emo_name)
            if emo_id_v2 == 0 and emo_name.lower() not in ("neutral", "0", "нейтрально", "нейтральная"):
                print(f"[v2 emotion warn] Неизвестная эмоция '{emo_name}'. Доступно: {', '.join(EMOTIONS_V2)}")
            if hasattr(tts_v2, "emotion_emb") and float(tts_v2.emotion_emb.weight.detach().abs().max()) == 0.0:
                print("[v2 emotion] Эта модель ещё не обучена с метками эмоций — тег не изменит звук. Дообучите v2 на датасете с полем emotion.")
            if ref_mel_t is not None:
                print("[v2 emotion] Задан V2_REF_AUDIO — стиль берётся из референса, эмоция игнорируется.")

        with torch.no_grad():
            out = tts_v2.infer(
                torch.tensor([pids], dtype=torch.long, device=dev),
                torch.tensor([lids], dtype=torch.long, device=dev),
                speaker_id=used_sid,
                speaker_weights=spk_w or None,
                active_speaker_ids=active_spks,
                random_seed=v2_random_seed,
                ref_mel=ref_mel_t,
                length_scale=length_scale,
                pitch_shift_semitones=pitch_shift_semitones,
                dur_noise=max(0.0, float(noise_scale)),
                n_timesteps=v2_n_timesteps,
                cfg_scale=v2_cfg_scale,
                solver=v2_solver or "midpoint",
                sway_coef=float(v2_sway_coef),
                whisper_level=float(v2_whisper_level or 0.0),
                rate_scales=torch.tensor([v2_inp["rate_scales"]], dtype=torch.float32, device=dev),
                pitch_deltas=torch.tensor([v2_inp["pitch_deltas"]], dtype=torch.float32, device=dev),
                pause_ms=torch.tensor([v2_inp["pause_ms"]], dtype=torch.float32, device=dev),
                whisper_levels=torch.tensor([v2_inp["whisper_levels"]], dtype=torch.float32, device=dev),
                breath_flags=torch.tensor([v2_inp["breath_flags"]], dtype=torch.float32, device=dev),
                emotion_id=emo_id_v2,
                emotion_strength=float(v2_emotion_strength or 1.0),
            )
        pred_mel = out["mel"][0].cpu().numpy()
        attn = out["attn"][0].cpu().numpy()
        wav = voc.decode(pred_mel)
        sr = m_cfg.sample_rate

    elif eng == "frankenstein_onnx":
        import onnxruntime as ort
        sig = _file_sig(ckpt_file)
        ckey = ("onnx", sig[0], sig[1], sig[2], "cpu")
        if ckey in _RUNTIME_MODEL_CACHE:
            sess = _RUNTIME_MODEL_CACHE[ckey]
        else:
            sess = ort.InferenceSession(str(ckpt_file), providers=["CPUExecutionProvider"])
            _put_cache(_RUNTIME_MODEL_CACHE, ckey, sess, max_items=3)
        sp_b = int(morph_speaker_b) if (morph_alpha > 0 and morph_speaker_b is not None) else used_sid
        p_id = int(prosody_id) if prosody_id is not None else used_sid
        if not (0 <= p_id < cfg.n_prosodies):
            p_id = 0
        inputs = {
            "phoneme_ids": np.asarray([pids], dtype=np.int64),
            "lang_ids": np.asarray([lids], dtype=np.int64),
            "speaker_a": np.asarray([used_sid], dtype=np.int64),
            "speaker_b": np.asarray([sp_b], dtype=np.int64),
            "morph_alpha": np.asarray([float(morph_alpha)], dtype=np.float32),
            "prosody_id": np.asarray([p_id], dtype=np.int64),
            "bw_id": np.asarray([1], dtype=np.int64),
            "scales": np.asarray([float(length_scale), 1.0, float(pitch_shift_semitones), float(noise_scale)], dtype=np.float32),
        }
        pred_mel = sess.run(["log_mel"], inputs)[0][0]
        prof_ox = "44k_128mel" if pred_mel.shape[0] >= 120 else ("24k_100mel" if pred_mel.shape[0] >= 96 else "22k_80mel")
        mel_cfg = FrankensteinConfig(audio_profile=prof_ox) if prof_ox != "22k_80mel" else cfg
        wav = _get_voc(mel_cfg).decode(pred_mel)
        sr = mel_cfg.sample_rate

    elif eng.startswith("museum:"):
        arch = eng.split(":", 1)[1]
        sig = _file_sig(ckpt_file)
        ckey = (f"museum:{arch}", sig[0], sig[1], sig[2], str(dev))
        if ckey in _RUNTIME_MODEL_CACHE:
            model, m_cfg, active_spks = _RUNTIME_MODEL_CACHE[ckey]
        else:
            ck = torch.load(str(ckpt_file), map_location=dev, weights_only=False)
            m_cfg = FrankensteinConfig(**ck.get("config", {})) if isinstance(ck.get("config"), dict) else cfg
            active_spks = resolve_active_speakers_from_ckpt(ck)
            if arch == "vits":
                from museum_engines.vits_e2e import MuseumVITS
                model = MuseumVITS(m_cfg).to(dev).eval()
                model.load_state_dict(ck["model"])
            else:
                from museum_engines.train_acoustic import build_acoustic_model
                model = build_acoustic_model(arch, m_cfg).to(dev).eval()
                model.load_state_dict(ck["model"])
            _put_cache(_RUNTIME_MODEL_CACHE, ckey, (model, m_cfg, active_spks), max_items=3)
        if speaker_id is None:
            used_sid = active_spks[0] if active_spks else 0
        mel_cfg = m_cfg
        if arch == "vits":
            with torch.no_grad():
                out = model.infer(
                    torch.tensor([pids], dtype=torch.long, device=dev),
                    speaker_id=used_sid, bw_id=1,
                    length_scale=length_scale, noise_scale=noise_scale,
                )
            wav = out["wav"][0].cpu().numpy()
            attn = out["attn"][0].cpu().numpy() if "attn" in out and out["attn"] is not None else None
            sr = m_cfg.sample_rate
        else:
            with torch.no_grad():
                if arch == "glow_tts":
                    out = model.infer(
                        torch.tensor([pids], dtype=torch.long, device=dev),
                        speaker_id=used_sid, bw_id=1,
                        length_scale=length_scale, noise_scale=noise_scale,
                    )
                else:
                    out = model.infer(torch.tensor([pids], dtype=torch.long, device=dev), speaker_id=used_sid, bw_id=1)
            pred_mel = out["mel"][0].cpu().numpy()
            attn = out["attn"][0].cpu().numpy() if "attn" in out and out["attn"] is not None else None
            retro_bin = getattr(model, "retro_cutoff_bin", None)
            wav = _get_voc(m_cfg).decode(pred_mel)
            sr = m_cfg.sample_rate

    elif eng == "piper":
        import io
        import wave
        from piper import PiperVoice
        voice = PiperVoice.load(str(ckpt_file))
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            voice.synthesize(raw_text.replace("+", ""), wf)
        buf.seek(0)
        wav, sr = sf.read(buf, dtype="float32")
        active_spks = [0]

    elif eng == "matcha_tts":
        from matcha.models.matcha_tts import MatchaTTS
        m = MatchaTTS.load_from_checkpoint(str(ckpt_file), map_location=dev).eval()
        seq = torch.tensor([pids], dtype=torch.long, device=dev)
        seq_len = torch.tensor([seq.size(1)], dtype=torch.long, device=dev)
        with torch.no_grad():
            out = m.synthesise(seq, seq_len, n_timesteps=10, spks=torch.tensor([used_sid], device=dev), length_scale=length_scale)
        pred_mel = out["mel"][0].cpu().numpy()
        attn = out["attn"][0].cpu().numpy() if "attn" in out and out["attn"] is not None else None
        prof_m = "44k_128mel" if pred_mel.shape[0] >= 120 else ("24k_100mel" if pred_mel.shape[0] >= 96 else "22k_80mel")
        mel_cfg = FrankensteinConfig(audio_profile=prof_m) if prof_m != "22k_80mel" else cfg
        wav = _get_voc(mel_cfg).decode(pred_mel)
        sr = mel_cfg.sample_rate

    elif eng.startswith("coqui:"):
        from TTS.utils.synthesizer import Synthesizer
        cfg_json = ckpt_file.parent / "config.json"
        syn = Synthesizer(tts_checkpoint=str(ckpt_file), tts_config_path=str(cfg_json), use_cuda=(dev == "cuda"))
        sm = getattr(getattr(syn, "tts_model", None), "speaker_manager", None)
        avail = list(getattr(sm, "name_to_id", {}).keys()) if sm else []
        spk_arg = avail[min(used_sid, len(avail) - 1)] if avail else None
        wav = np.asarray(syn.tts(phon_str, speaker_name=spk_arg), dtype=np.float32)
        sr = int(syn.output_sample_rate)
        mel_cfg = _mel_cfg_for_sr(sr, cfg)

    elif eng.startswith("legacy:"):
        wav, sr, pred_mel, attn = _synth_legacy_checkpoint(eng, ckpt_file, pids, used_sid, _get_voc(cfg), device=dev)

    else:
        raise ValueError(f"Неизвестный тип движка: {eng} ({ckpt_file})")

    wav_mel = extract_canonical_mel_from_wav(wav, sr, mel_cfg)
    voc_label = "встроенный E2E" if is_e2e else (voc.pt_kind or "griffin_lim")
    return {
        "wav": wav,
        "sr": sr,
        "pred_mel": pred_mel,
        "wav_mel": wav_mel,
        "attn": attn,
        "retro_bin": retro_bin,
        "engine": eng,
        "ckpt_path": ckpt_file,
        "model_label": f"{eng} | {ckpt_file.name}",
        "vocoder_label": voc_label,
        "speaker_id": used_sid,
        "mix_recipe": mix_recipe,
        "active_speakers": active_spks,
        "stressed": text_in,
        "phonemes": phon_str,
    }


def synth_frankenstein_variants(
    text_stressed: str,
    ckpt_path: Optional[Path],
    onnx_path: Optional[Path],
    vocoder_onnx: Optional[Path],
    out_dir: Path,
    device: str = "auto",
    vocoder_bridge: Optional[ModularVocoderBridge] = None,
    speaker_weighting: str = "",
    spk_names: Optional[Dict[int, str]] = None,
    speaker_mode: str = "all",
    single_speaker_id: int = 0,
    extra_ckpts: Optional[List[Path]] = None,
) -> Tuple[List[Tuple[str, Path]], Optional[np.ndarray]]:
    """
    Динамически синтезирует реальные обученные слоты из чекпоинта Франкенштейна (без хардкода spk1_retro / bw_id=0!)
    плюс все дополнительные дообученные модели (finetune_*.pt / именованные модели), если переданы.
    """
    cfg = FrankensteinConfig()
    voc = vocoder_bridge or ModularVocoderBridge(str(vocoder_onnx) if vocoder_onnx else None, cfg)
    _, pids, lids = text_to_phonemes_and_ids(text_stressed)
    spk_names = spk_names or {}
    custom_weights = parse_speaker_weighting(speaker_weighting)

    results: List[Tuple[str, Path]] = []
    saved_mel: Optional[np.ndarray] = None

    if ckpt_path and ckpt_path.exists():
        import torch
        from frankenstein_engine.model import FrankensteinTTS

        dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        all_ckpts = [ckpt_path] + [p for p in (extra_ckpts or []) if p.exists() and p.resolve() != ckpt_path.resolve()]

        p_t = torch.tensor([pids], dtype=torch.long, device=dev)
        l_t = torch.tensor([lids], dtype=torch.long, device=dev)

        for idx_c, cur_pt in enumerate(all_ckpts):
            ck = torch.load(str(cur_pt), map_location=dev, weights_only=False)
            m_cfg = FrankensteinConfig(**ck.get("config", {}))
            tts = FrankensteinTTS(m_cfg).to(dev).eval()
            tts.load_state_dict(ck["model"], strict=True)

            active_ids = resolve_active_speakers_from_ckpt(ck, spk_names if idx_c == 0 else None)
            ft_sid = ck.get("finetune_speaker_id")
            m_tag = ck.get("model_name") or cur_pt.stem

            if ft_sid is not None and speaker_mode != "all_plus_morph" and not custom_weights:
                slots_to_run = [int(ft_sid)]
            elif speaker_mode == "single":
                slots_to_run = [int(single_speaker_id) if int(single_speaker_id) in active_ids else active_ids[0]]
            else:
                slots_to_run = active_ids

            with torch.no_grad():
                if idx_c == 0 and custom_weights:
                    mel = tts.infer(
                        p_t, l_t, prosody_id=active_ids[0], bw_id=1,
                        speaker_weights=custom_weights, active_speaker_ids=active_ids, noise_scale=0.45,
                    )["mel"][0].cpu().numpy()
                    saved_mel = mel
                    wav = voc.decode(mel)
                    out_wav = out_dir / "frankenstein_custom_mix.wav"
                    sf.write(str(out_wav), wav, m_cfg.sample_rate, subtype="PCM_16")
                    results.append(("frankenstein_custom_mix", out_wav))

                for sid in slots_to_run:
                    sname = spk_names.get(sid, f"slot{sid}")
                    prefix = "frankenstein" if idx_c == 0 else f"ft_{m_tag}"
                    label = f"{prefix}__spk{sid}_{sname}"
                    mel = tts.infer(
                        p_t, l_t, speaker_id=sid, prosody_id=sid, bw_id=1, noise_scale=0.45,
                    )["mel"][0].cpu().numpy()
                    if saved_mel is None:
                        saved_mel = mel
                    wav = voc.decode(mel)
                    out_wav = out_dir / f"{label}.wav"
                    sf.write(str(out_wav), wav, m_cfg.sample_rate, subtype="PCM_16")
                    results.append((label, out_wav))

                if idx_c == 0 and speaker_mode == "all_plus_morph" and len(active_ids) >= 2:
                    sa, sb = active_ids[0], active_ids[-1]
                    label = f"frankenstein__morph50_spk{sa}_spk{sb}"
                    mel = tts.infer(
                        p_t, l_t, speaker_id=sa, prosody_id=sa, bw_id=1,
                        morph_speaker_b=sb, morph_alpha=0.5, noise_scale=0.45,
                    )["mel"][0].cpu().numpy()
                    wav = voc.decode(mel)
                    out_wav = out_dir / f"{label}.wav"
                    sf.write(str(out_wav), wav, m_cfg.sample_rate, subtype="PCM_16")
                    results.append((label, out_wav))
        return results, saved_mel

    if onnx_path and onnx_path.exists():
        import onnxruntime as ort
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        slots_to_run = [int(single_speaker_id)] if speaker_mode == "single" else (sorted(spk_names.keys()) or [0, 1, 2, 3, 4])
        for sid in slots_to_run:
            sname = spk_names.get(sid, f"slot{sid}")
            label = f"frankenstein_onnx__spk{sid}_{sname}"
            inputs = {
                "phoneme_ids": np.asarray([pids], dtype=np.int64),
                "lang_ids": np.asarray([lids], dtype=np.int64),
                "speaker_a": np.asarray([sid], dtype=np.int64),
                "speaker_b": np.asarray([sid], dtype=np.int64),
                "morph_alpha": np.asarray([0.0], dtype=np.float32),
                "prosody_id": np.asarray([sid], dtype=np.int64),
                "bw_id": np.asarray([1], dtype=np.int64),
                "scales": np.asarray([1.0, 1.0, 0.0, 0.45], dtype=np.float32),
            }
            mel = sess.run(["log_mel"], inputs)[0][0]
            if saved_mel is None:
                saved_mel = mel
            wav = voc.decode(mel)
            out_wav = out_dir / f"{label}.wav"
            sf.write(str(out_wav), wav, cfg.sample_rate, subtype="PCM_16")
            results.append((label, out_wav))

    return results, saved_mel


def synth_museum_engines(
    text_stressed: str,
    museum_runs_dir: Path,
    vocoder_bridge: ModularVocoderBridge,
    out_dir: Path,
    device: str = "auto",
    speaker_mode: str = "all",
    single_speaker_id: int = 0,
    spk_names: Optional[Dict[int, str]] = None,
) -> List[Tuple[str, Path]]:
    """Динамически находит ВСЕ обученные PyTorch-модели `museum_*` (включая именованные папки) и синтезирует речь."""
    results: List[Tuple[str, Path]] = []
    if not museum_runs_dir.exists():
        return results
    try:
        import torch
        from museum_engines.train_acoustic import build_acoustic_model
    except Exception:
        return results

    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    cfg = FrankensteinConfig()
    _, pids, _ = text_to_phonemes_and_ids(text_stressed)
    p_t = torch.tensor([pids], dtype=torch.long, device=dev)
    spk_names = spk_names or {}

    for run_dir in sorted(p for p in museum_runs_dir.iterdir() if p.is_dir()):
        if "vocoder" in run_dir.name.lower():
            continue
        ckpt_p = (run_dir / "best_val.pt") if (run_dir / "best_val.pt").exists() else (run_dir / "latest.pt")
        if not ckpt_p.exists():
            continue
        try:
            ck = torch.load(str(ckpt_p), map_location=dev, weights_only=False)
            arch = ck.get("arch")
            if not arch:
                for cand in ("dc_tts", "tacotron2", "mellotron", "forward_tacotron", "glow_tts"):
                    if cand in run_dir.name.lower():
                        arch = cand
                        break
            if arch not in ("dc_tts", "tacotron2", "mellotron", "forward_tacotron", "glow_tts"):
                continue
            m_cfg = FrankensteinConfig(**ck.get("config", {})) if isinstance(ck.get("config"), dict) else cfg
            model = build_acoustic_model(arch, m_cfg).to(dev).eval()
            model.load_state_dict(ck["model"])
            active_ids = resolve_active_speakers_from_ckpt(ck, spk_names)
            slots = [int(single_speaker_id) if int(single_speaker_id) in active_ids else active_ids[0]] if speaker_mode == "single" else active_ids
            for sid in slots:
                sname = spk_names.get(sid, f"slot{sid}")
                lbl = f"{run_dir.name}__spk{sid}_{sname}"
                with torch.no_grad():
                    mel = model.infer(p_t, speaker_id=sid, bw_id=1)["mel"][0].cpu().numpy()
                wav = vocoder_bridge.decode(mel)
                out_wav = out_dir / f"{lbl}.wav"
                sf.write(str(out_wav), wav, m_cfg.sample_rate, subtype="PCM_16")
                results.append((lbl, out_wav))
        except Exception as exc:
            print(f"[Museum skip {run_dir.name}] {exc}")
    return results


def synth_piper_matcha_legacy(
    raw_text: str,
    phoneme_ids: List[int],
    museum_runs_dir: Path,
    vocoder_bridge: ModularVocoderBridge,
    out_dir: Path,
    single_speaker_id: int = 0,
    device: str = "auto",
) -> List[Tuple[str, Path]]:
    """Динамически подхватывает все обученные папки Piper, Matcha-TTS и legacy_* из museum_runs/."""
    results: List[Tuple[str, Path]] = []
    if not museum_runs_dir.exists():
        return results

    for run_dir in sorted(p for p in museum_runs_dir.iterdir() if p.is_dir()):
        dlow = run_dir.name.lower()
        if "vocoder" in dlow:
            continue
        if dlow.startswith("piper"):
            onnx_cands = sorted(run_dir.rglob("*.onnx"), key=lambda p: p.stat().st_mtime, reverse=True)
            if onnx_cands:
                try:
                    import wave
                    from piper import PiperVoice
                    voice = PiperVoice.load(str(onnx_cands[0]))
                    out_wav = out_dir / f"{run_dir.name}.wav"
                    with wave.open(str(out_wav), "wb") as wf:
                        voice.synthesize(raw_text.replace("+", ""), wf)
                    results.append((run_dir.name, out_wav))
                except Exception as exc:
                    print(f"[Piper skip {run_dir.name}] {exc}")
        elif dlow.startswith("matcha"):
            ckpt_cands = sorted(run_dir.rglob("*.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True)
            if ckpt_cands:
                try:
                    import torch
                    from matcha.models.matcha_tts import MatchaTTS
                    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
                    m = MatchaTTS.load_from_checkpoint(str(ckpt_cands[0]), map_location=dev).eval()
                    seq = torch.tensor([phoneme_ids], dtype=torch.long, device=dev)
                    seq_len = torch.tensor([seq.size(1)], dtype=torch.long, device=dev)
                    with torch.no_grad():
                        out = m.synthesise(seq, seq_len, n_timesteps=10, spks=torch.tensor([single_speaker_id], device=dev))
                    wav = vocoder_bridge.decode(out["mel"][0].cpu().numpy())
                    out_wav = out_dir / f"{run_dir.name}.wav"
                    sf.write(str(out_wav), wav, vocoder_bridge.cfg.sample_rate, subtype="PCM_16")
                    results.append((run_dir.name, out_wav))
                except Exception as exc:
                    print(f"[Matcha skip {run_dir.name}] {exc}")
        elif dlow.startswith("legacy_"):
            g_cands = sorted(list(run_dir.glob("G_*.pth")) + list(run_dir.glob("checkpoint_*")), key=lambda p: p.stat().st_mtime, reverse=True)
            if g_cands:
                try:
                    base_repo = run_dir.name.split("__", 1)[0][len("legacy_"):]
                    wav, sr, _, _ = _synth_legacy_checkpoint(f"legacy:{base_repo}", g_cands[0], phoneme_ids, single_speaker_id, vocoder_bridge, device=device)
                    out_wav = out_dir / f"{run_dir.name}.wav"
                    sf.write(str(out_wav), wav, sr, subtype="PCM_16")
                    results.append((run_dir.name, out_wav))
                except Exception as exc:
                    print(f"[Legacy skip {run_dir.name}] {exc}")
    return results


def synth_coqui_museum(
    phoneme_text: str,
    museum_runs_dir: Path,
    out_dir: Path,
    speaker_name: str = "auto",
) -> List[Tuple[str, Path]]:
    """Ищет обученные чекпоинты Coqui в museum_runs/* (пропуская вокодеры) и синтезирует речь."""
    results: List[Tuple[str, Path]] = []
    if not museum_runs_dir.exists():
        return results
    try:
        from TTS.utils.synthesizer import Synthesizer
    except Exception:
        return results

    for run_dir in sorted(museum_runs_dir.iterdir()):
        if not run_dir.is_dir() or "vocoder" in run_dir.name.lower() or run_dir.name.lower().startswith(("museum_", "legacy_", "piper", "matcha")):
            continue
        best_pth = None
        cfg_json = None
        for sub in [run_dir, *sorted(p for p in run_dir.iterdir() if p.is_dir())]:
            if (sub / "best_model.pth").exists() and (sub / "config.json").exists():
                best_pth, cfg_json = sub / "best_model.pth", sub / "config.json"
                break
            if (sub / "checkpoint_latest.pth").exists() and (sub / "config.json").exists():
                best_pth, cfg_json = sub / "checkpoint_latest.pth", sub / "config.json"
        if not best_pth or not cfg_json:
            continue
        try:
            import torch
            syn = Synthesizer(tts_checkpoint=str(best_pth), tts_config_path=str(cfg_json), use_cuda=torch.cuda.is_available())
            sm = getattr(getattr(syn, "tts_model", None), "speaker_manager", None)
            avail = list(getattr(sm, "name_to_id", {}).keys()) if sm else []
            targets = avail if (speaker_name == "all" and avail) else ([avail[0]] if (avail and speaker_name in ("", "auto")) else ([speaker_name] if avail else [None]))
            for spk_arg in targets:
                wav = np.asarray(syn.tts(phoneme_text, speaker_name=spk_arg), dtype=np.float32)
                tag = f"coqui_{run_dir.name}" + (f"_{spk_arg}" if spk_arg else "")
                out_wav = out_dir / f"{tag}.wav"
                sf.write(str(out_wav), wav, syn.output_sample_rate, subtype="PCM_16")
                results.append((tag, out_wav))
        except Exception as exc:
            print(f"[Coqui skip] {run_dir.name}: {exc}")
    return results


def compare_vocoders_on_mel(
    mel_2d: np.ndarray,
    out_dir: Path,
    cfg: FrankensteinConfig,
    vocoder_onnx_list: List[Path],
    drive_dir: Optional[Path] = None,
    include_builtin: bool = True,
    device: str = "auto",
    bigvgan_repo: str = "nvidia/bigvgan_v2_22khz_80band_256x",
) -> List[Tuple[str, Path]]:
    """
    Динамически сравнивает на ОДНОЙ и той же мел-спектрограмме:
    1) все свои обученные вокодеры с Google Drive (`.onnx`, `museum_runs/vocoder_*/*.pt`, Coqui-вокодеры);
    2) при `include_builtin=True` — эталонные встроенные вокодеры (`BigVGAN v2`, `Vocos`, `WaveGlow`, `WORLD`, `Griffin-Lim`).
    """
    results: List[Tuple[str, Path]] = []
    seen_onnx = set()

    if drive_dir and Path(drive_dir).exists():
        for tv in discover_trained_vocoders(Path(drive_dir)):
            lbl_clean = tv["label"].replace(":", "_").replace("/", "_")
            try:
                if tv["kind"] == "onnx":
                    seen_onnx.add(str(Path(tv["path"]).resolve()))
                    bridge = ModularVocoderBridge(onnx_path=str(tv["path"]), cfg=cfg, mode="onnx", device=device)
                    wav = bridge.decode(mel_2d)
                elif tv["kind"] == "museum_vocoder_pt":
                    bridge = ModularVocoderBridge(cfg=cfg, mode="museum_vocoder_pt", museum_vocoder_ckpt=str(tv["path"]), device=device)
                    wav = bridge.decode(mel_2d)
                else:
                    continue
                out_wav = out_dir / f"vocoder_trained__{lbl_clean}.wav"
                sf.write(str(out_wav), wav, cfg.sample_rate, subtype="PCM_16")
                results.append((f"vocoder_trained__{lbl_clean}", out_wav))
            except Exception as exc:
                print(f"[Trained vocoder skip {tv['label']}] {exc}")

    for vp in vocoder_onnx_list:
        if vp.exists() and str(vp.resolve()) not in seen_onnx:
            try:
                bridge = ModularVocoderBridge(str(vp), cfg)
                wav = bridge.decode(mel_2d)
                out_wav = out_dir / f"vocoder_onnx__{vp.stem}.wav"
                sf.write(str(out_wav), wav, cfg.sample_rate, subtype="PCM_16")
                results.append((f"vocoder_onnx__{vp.stem}", out_wav))
            except Exception as exc:
                print(f"[ONNX vocoder skip {vp.name}] {exc}")

    if include_builtin:
        for mode, label in [("bigvgan_pt", "bigvgan_v2"), ("vocos_pt", "vocos_istft"), ("waveglow_pt", "waveglow_flow"), ("world", "world_retro")]:
            try:
                bridge = ModularVocoderBridge(cfg=cfg, mode=mode, bigvgan_repo=bigvgan_repo, device=device)
                wav = bridge.decode(mel_2d)
                out_wav = out_dir / f"vocoder_ref__{label}.wav"
                sf.write(str(out_wav), wav, cfg.sample_rate, subtype="PCM_16")
                results.append((f"vocoder_ref__{label}", out_wav))
            except Exception as exc:
                print(f"[Vocoder skip {label}] {exc}")

        gl_wav = mel_to_wav_griffin_lim(mel_2d, cfg, n_iter=32)
        gl_path = out_dir / "vocoder_ref__griffin_lim.wav"
        sf.write(str(gl_path), gl_wav, cfg.sample_rate, subtype="PCM_16")
        results.append(("vocoder_ref__griffin_lim", gl_path))

    return results


def write_custom_html(text: str, stressed: str, items: List[Tuple[str, Path]], out_html: Path):
    rows = []
    for label, wav_path in items:
        rel = wav_path.name
        img_uri = render_mel_png_base64(wav_path)
        img_tag = f"<img src='{img_uri}' alt='spec'/>" if img_uri else ""
        rows.append(
            f"<tr><td><b>{html.escape(label)}</b></td>"
            f"<td>{img_tag}<audio controls src='{html.escape(rel)}'></audio></td></tr>"
        )
    doc = f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><title>Синтез и сравнение моделей</title>
<style>
  body {{ background:#0f1117; color:#e6e8f0; font-family:system-ui,sans-serif; margin:20px; }}
  table {{ border-collapse:collapse; width:100%; max-width:920px; }}
  th, td {{ border:1px solid #2a2f3d; padding:10px; vertical-align:middle; }}
  th {{ background:#1b1f2a; text-align:left; }}
  audio {{ width:320px; display:block; margin-top:6px; }}
  img {{ width:320px; border-radius:4px; display:block; }}
</style></head><body>
<h3>Текст: {html.escape(text)}</h3>
<p style="color:#8be9fd">Ударения и фонетика: {html.escape(stressed)}</p>
<table><thead><tr><th>Модель / Слот / Вокодер</th><th>Спектр и звук</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></body></html>"""
    out_html.write_text(doc, encoding="utf-8")


def run_once(args, raw_text: str):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stressed = maybe_auto_stress(raw_text)
    phon_str, pids, _ = text_to_phonemes_and_ids(stressed)

    drive_p = Path(args.drive_dir) if args.drive_dir else None
    cfg = FrankensteinConfig()
    voc_bridge = build_smart_vocoder_bridge(
        drive_p,
        cfg,
        vocoder_mode=args.vocoder_mode,
        vocoder_source=args.hifigan_ckpt or args.vocos_ckpt or (args.vocoder_onnx[0] if args.vocoder_onnx else ""),
        vocoder_config=args.hifigan_config or args.vocos_config or "",
        device=args.device,
    )
    spk_names = _load_speakers_json_map(args.speakers_json)

    extra_fts: List[Path] = []
    if args.include_finetunes and drive_p and drive_p.exists():
        for m in discover_all_models(drive_p, include_onnx=False):
            if m.get("engine") == "frankenstein_finetune":
                extra_fts.append(Path(m["path"]))

    all_items: List[Tuple[str, Path]] = []
    fr_mel: Optional[np.ndarray] = None

    if not args.vocoders_only:
        fr_items, fr_mel = synth_frankenstein_variants(
            stressed,
            Path(args.frankenstein_ckpt) if args.frankenstein_ckpt else None,
            Path(args.frankenstein_onnx) if args.frankenstein_onnx else None,
            Path(args.vocoder_onnx[0]) if args.vocoder_onnx else None,
            out_dir,
            device=args.device,
            vocoder_bridge=voc_bridge,
            speaker_weighting=args.speaker_weighting,
            spk_names=spk_names,
            speaker_mode=args.speaker_mode,
            single_speaker_id=args.speaker_id,
            extra_ckpts=extra_fts,
        )
        all_items.extend(fr_items)

        m_root = Path(args.museum_runs) if args.museum_runs else (drive_p / "museum_runs" if drive_p else None)
        if m_root and m_root.exists() and args.compare_engines:
            all_items.extend(
                synth_museum_engines(
                    stressed, m_root, voc_bridge, out_dir,
                    device=args.device, speaker_mode=args.speaker_mode,
                    single_speaker_id=args.speaker_id, spk_names=spk_names,
                )
            )
            all_items.extend(
                synth_piper_matcha_legacy(
                    raw_text, pids, m_root, voc_bridge, out_dir,
                    single_speaker_id=args.speaker_id, device=args.device,
                )
            )
            all_items.extend(
                synth_coqui_museum(phon_str, m_root, out_dir, speaker_name="all" if args.speaker_mode != "single" else args.coqui_speaker)
            )
    else:
        # Нужно только сравнить вокодеры на меле одного выбранного движка/слота
        res_one = synth_single_universal(
            raw_text, drive_p or Path("."), engine_target="auto",
            model_select=args.frankenstein_ckpt or "auto",
            speaker_id=args.speaker_id, vocoder_mode="griffin_lim", device=args.device,
        )
        fr_mel = res_one["pred_mel"] if res_one["pred_mel"] is not None else res_one["wav_mel"]

    if fr_mel is not None and (args.compare_vocoders or args.vocoders_only):
        v_paths = [Path(p) for p in (args.vocoder_onnx or [])]
        all_items.extend(
            compare_vocoders_on_mel(
                fr_mel, out_dir, cfg, v_paths, drive_dir=drive_p,
                include_builtin=not args.only_trained_vocoders,
                device=args.device, bigvgan_repo=args.bigvgan_repo,
            )
        )

    if all_items:
        html_path = out_dir / "custom_compare.html"
        write_custom_html(raw_text, stressed, all_items, html_path)
        print(f"[OK] Сгенерировано дорожек: {len(all_items)} -> {html_path}")
    else:
        print("[!] Не найдено ни одного обученного чекпоинта или .onnx модели.")


def main():
    ap = argparse.ArgumentParser(description="Универсальная озвучка и динамическое сравнение голосов, движков и вокодеров")
    ap.add_argument("--text", default=None, help="Своя фраза (можно ставить + перед ударной гласной)")
    ap.add_argument("--interactive", action="store_true", help="Интерактивный ввод фраз в терминале на ПК")
    ap.add_argument("--drive-dir", default="", help="Корень папки проекта на Google Drive для автопоиска моделей и вокодеров")
    ap.add_argument("--frankenstein-ckpt", default=None, help="Путь к .pt чекпоинту Франкенштейна")
    ap.add_argument("--frankenstein-onnx", default=None, help="Путь к frankenstein_acoustic.onnx (локальный CPU)")
    ap.add_argument("--speaker-mode", default="all", choices=["all", "single", "all_plus_morph"], help="Прогнать все обученные слоты или один выбранный")
    ap.add_argument("--speaker-id", type=int, default=0, help="Номер слота для режима --speaker-mode single")
    ap.add_argument("--include-finetunes", action="store_true", help="Подхватить все дообученные finetune_*.pt модели с Диска")
    ap.add_argument("--speaker-weighting", default="", help="Взвешивание спикеров: '0:0.5 3:0.5'")
    ap.add_argument("--speakers-json", default="", help="Путь к speakers.json (опционально, для красивых подписей слотов)")
    ap.add_argument("--museum-runs", default=None, help="Папка museum_runs с другими обученными движками")
    ap.add_argument("--compare-engines", action="store_true", default=True, help="Включить все обученные движки из museum_runs")
    ap.add_argument("--no-compare-engines", dest="compare_engines", action="store_false")
    ap.add_argument("--coqui-speaker", default="auto", help="Спикер для Coqui")
    ap.add_argument("--vocoder-mode", default="bigvgan_pt", choices=["auto", "trained_auto", "auto_with_bigvgan", "bigvgan_pt", "vocos_pt", "waveglow_pt", "world", "griffin_lim", "onnx", "hifigan_pt", "museum_vocoder_pt"])
    ap.add_argument("--vocoder-onnx", nargs="*", default=[], help="Дополнительные .onnx вокодеры")
    ap.add_argument("--bigvgan-repo", default="nvidia/bigvgan_v2_22khz_80band_256x")
    ap.add_argument("--hifigan-ckpt", default="")
    ap.add_argument("--hifigan-config", default="")
    ap.add_argument("--vocos-ckpt", default="")
    ap.add_argument("--vocos-config", default="")
    ap.add_argument("--compare-vocoders", action="store_true", help="Прогнать мел через все обученные и эталонные вокодеры")
    ap.add_argument("--vocoders-only", action="store_true", help="Сравнить только вокодеры на одной мел-спектрограмме")
    ap.add_argument("--only-trained-vocoders", action="store_true", help="Сравнивать только свои обученные вокодеры без встроенных")
    ap.add_argument("--out-dir", default="eval_outputs/custom_phrase")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    if args.text:
        run_once(args, args.text)
        return

    if args.interactive or not args.text:
        print("=== Интерактивный синтез (введи пустую строку или q для выхода) ===")
        while True:
            try:
                line = input("\nФраза по-русски > ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not line or line.lower() in ("q", "quit", "exit"):
                break
            run_once(args, line)


if __name__ == "__main__":
    main()
