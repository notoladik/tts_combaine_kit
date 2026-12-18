# -*- coding: utf-8 -*-
"""
export_openutau_ds.py — Экспорт нативной модели FrankensteinTTS v2 (и вокодера Vocoders Lab)
в формат нативного DiffSinger-войсбанка для OpenUtau (ONNX).

Главная идея:
- модель обучается/файнтюнится как обычно в Frankenstein v2 (просто аудио + текст, MAS выравнивает сам,
  никакой ручной разметки фонем по спектрограммам!);
- экспортёр вплавляет LoRA (merge_lora_weights), «запекает» нужный слот голоса (или микс слотов)
  и оборачивает модель в точный контракт OpenUtau DiffSingerRenderer.cs:
    * acoustic.onnx: inputs = (tokens [1,N], durations [1,N], f0 [1,T] Hz, speedup [1]) -> mel [1,T,n_mels]
    * dsvocoder/model.onnx: inputs = (mel [1,T,n_mels], f0 [1,T]) -> waveform [1,T*hop]
    * phonemes.txt (140/179 строк 1-в-1 со словарём v2, где <PAUSE>->SP, <BREATH>->AP)
    * dsdict.yaml (автогенерируемый словарь русских слогов + латиницы для встроенного DiffSingerPhonemizer)
    * dsconfig.yaml, character.yaml, character.txt, dsvocoder/vocoder.yaml
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from frankenstein_engine.frontend_ru import latin_word_to_ru_cyrillic, ru_word_to_phonemes
from .config_v2 import (
    FrankensteinV2Config,
    VOCAB_V2_EN_SYMBOLS,
    VOCAB_V2_SYMBOLS,
)
from .model_v2 import FrankensteinTTSv2

# Классификация IPA-символов v2 для dsdict.yaml OpenUtau
_IPA_VOWELS = {"a", "ɐ", "ə", "e", "ɛ", "i", "ɨ", "o", "u", "ʉ", "æ", "ʌ", "ʊ", "ɔ"}
_IPA_STOPS = {"p", "b", "t", "d", "k", "g", "ʔ"}
_IPA_AFFRICATES = {"ts", "tʃ", "tɕ", "dʒ", "dz"}
_IPA_FRICATIVES = {"f", "v", "s", "z", "ʃ", "ʒ", "ɕ", "ʑ", "x", "ɣ", "h", "θ", "ð"}
_IPA_NASALS = {"m", "n", "ŋ", "ɴ"}
_IPA_LIQUIDS = {"r", "ɾ", "ɹ", "l", "ɫ"}
_IPA_SEMIVOWELS = {"j", "w"}


def midi_to_hz(midi_note: float) -> float:
    return float(440.0 * (2.0 ** ((float(midi_note) - 69.0) / 12.0)))


def _parse_speaker_weights(spec: str) -> Optional[Dict[int, float]]:
    s = (spec or "").strip()
    if not s:
        return None
    out: Dict[int, float] = {}
    for tok in s.replace(";", ",").split(","):
        tok = tok.strip()
        if not tok or ":" not in tok:
            continue
        k, v = tok.split(":", 1)
        out[int(k.strip())] = float(v.strip())
    return out or None


def build_openutau_phoneme_list(use_en_arpabet: bool = False) -> Tuple[List[str], int, int]:
    """
    Возвращает (phonemes_list, sp_id, ap_id), где индекс каждой строки строго совпадает
    с ID токена в FrankensteinTTSv2, а <PAUSE> -> 'SP' и <BREATH> -> 'AP' для OpenUtau.
    """
    raw_vocab = list(VOCAB_V2_EN_SYMBOLS if use_en_arpabet else VOCAB_V2_SYMBOLS)
    ph_list: List[str] = []
    sp_id = 0
    ap_id = 0
    for idx, sym in enumerate(raw_vocab):
        if sym == "<PAUSE>":
            ph_list.append("SP")
            sp_id = idx
        elif sym == "<BREATH>":
            ph_list.append("AP")
            ap_id = idx
        elif sym == " ":
            # В phonemes.txt пробел на отдельной строке может проигнорироваться парсером YAML/TXT -> безопасный маркер
            ph_list.append("<SPACE>")
        else:
            ph_list.append(sym)
    return ph_list, sp_id, ap_id


def _classify_phoneme_type(sym: str) -> str:
    if sym in _IPA_VOWELS:
        return "vowel"
    if sym.startswith("<en:") and sym.endswith(">"):
        code = sym[4:-1]
        if code in {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}:
            return "vowel"
        return "consonant"
    if sym in _IPA_STOPS:
        return "stop"
    if sym in _IPA_AFFRICATES:
        return "affricate"
    if sym in _IPA_FRICATIVES:
        return "fricative"
    if sym in _IPA_NASALS:
        return "nasal"
    if sym in _IPA_LIQUIDS:
        return "liquid"
    if sym in _IPA_SEMIVOWELS:
        return "semivowel"
    return "consonant"


def _yaml_quote(s: str) -> str:
    esc = s.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{esc}"'


def build_dsdict_yaml(phonemes: List[str]) -> str:
    """
    Генерирует словарь dsdict.yaml для встроенного OpenUtau DiffSingerPhonemizer:
    - symbols: все реальные фонемы (гласные/согласные) + SP/AP;
    - entries: ~1500+ русских слогов (V, CV, CCV, VC, мягкие/твёрдые, частые слоги песен),
      латинских/ромадзи слогов и прямых IPA-символов — строго через ru_word_to_phonemes().
    """
    valid_set = set(phonemes)
    # Исключаем служебные модификаторы ударения из слогов OpenUtau (в пении высота задаётся F0,
    # а одиночные 'ˈ'/'ʲ' в OpenUtau мешают авторазбиению слога; мягкость 'ʲ' сохраняем рядом с согласной)
    skip_in_entry = {"ˈ", "ˌ", "ː"}

    sym_lines: List[str] = []
    used_symbols: set[str] = set()

    def _add_symbol(sym: str, stype: str) -> None:
        if sym in valid_set and sym not in used_symbols:
            used_symbols.add(sym)
            sym_lines.append(f"  - {{symbol: {_yaml_quote(sym)}, type: {stype}}}")

    # Сперва добавляем все реальные речевые фонемы
    for sym in phonemes:
        if sym in ("_", "^", "~", "<SPACE>", ",", ".", "!", "?", "-", ":", "<Q>", "<sp1>", "<sp2>", "<sp3>",
                   "ˈ", "ˌ", "ː", "[", "]", "<EXC>", "<EMPH>", "<WHISP>") or sym.startswith("<res_"):
            continue
        if sym in ("SP", "AP"):
            continue
        _add_symbol(sym, _classify_phoneme_type(sym))

    entries: Dict[str, List[str]] = {}

    def _register_syllable(grapheme: str, cyr_source: str) -> None:
        g = grapheme.strip()
        if not g or g in entries:
            return
        raw_ph = ru_word_to_phonemes(cyr_source)
        # Оставляем только валидные фонемы (без маркера ударения ˈ)
        ph = [p for p in raw_ph if p in valid_set and p not in skip_in_entry]
        # Убедимся, что все символы из записи есть в symbols
        ph = [p for p in ph if p in used_symbols]
        if ph:
            entries[g] = ph

    ru_vowels = list("аеёиоуыэюя")
    ru_cons = list("бвгджзйклмнпрстфхцчшщ")
    common_clusters = [
        "бл", "бр", "вл", "вр", "вс", "вз", "гл", "гр", "дв", "дл", "др", "жр",
        "зв", "зд", "зл", "зн", "зр", "кл", "кн", "кр", "кс", "кт", "мг", "мл",
        "мн", "мр", "нр", "пл", "пр", "пс", "пт", "св", "сд", "ск", "сл", "см",
        "сн", "сп", "ср", "ст", "сх", "сц", "тв", "тл", "тр", "фл", "фр", "хв",
        "хл", "хм", "хр", "цв", "чт", "шв", "шк", "шл", "шм", "шн", "шп", "шр", "шт",
        "стр", "скр", "спр", "встр", "взгл", "здр",
    ]
    coda_cons = list("мнлрйсшхткпвф")

    # 1. Одиночные гласные (V)
    for v in ru_vowels:
        _register_syllable(v, v)

    # 2. Все русские CV-слоги (21 * 10 = 210) + с мягким знаком / твёрдым знаком
    for c in ru_cons:
        for v in ru_vowels:
            _register_syllable(c + v, c + v)
        _register_syllable(c + "ь", c + "ь")
        _register_syllable(c, c)

    # 3. Распространённые CCV-слоги (кластеры согласных + гласная)
    for cl in common_clusters:
        for v in ru_vowels:
            _register_syllable(cl + v, cl + v)

    # 4. Частые VC-слоги (гласная + финальная согласная)
    for v in ru_vowels:
        for cd in coda_cons:
            _register_syllable(v + cd, v + cd)

    # 5. Частые закрытые слоги/слова для песен на русском
    song_words = [
        "дом", "сон", "свет", "день", "ночь", "мир", "боль", "жизнь", "путь", "снег",
        "дождь", "вет", "тер", "лес", "степ", "кровь", "лю", "бовь", "серд", "це",
        "при", "вет", "как", "так", "там", "тут", "вот", "нет", "да", "мой", "твой",
        "свой", "наш", "ваш", "все", "всё", "кто", "что", "где", "раз", "два", "три",
        "без", "под", "над", "про", "для", "при", "или", "если", "лишь", "вновь",
    ]
    for w in song_words:
        _register_syllable(w, w)

    # 6. Ромадзи / латинские слоги (удобно для готовых японских/универсальных .ustx!)
    romaji_onsets = ["", "k", "s", "t", "n", "h", "m", "y", "r", "l", "w", "g", "z", "d", "b", "p", "f", "v", "sh", "ch", "ts", "j"]
    romaji_vowels = ["a", "i", "u", "e", "o", "ya", "yu", "yo"]
    for ro in romaji_onsets:
        for rv in romaji_vowels:
            syl = ro + rv
            if syl and syl not in entries:
                cyr = latin_word_to_ru_cyrillic(syl)
                _register_syllable(syl, cyr)

    # 7. Прямой ввод IPA-символов из словаря
    for sym in sorted(used_symbols):
        if sym not in entries:
            entries[sym] = [sym]

    lines = [
        "%YAML 1.2",
        "---",
        "symbols:",
        *sym_lines,
        "",
        "entries:",
    ]
    for g in sorted(entries.keys()):
        phs_str = ", ".join(_yaml_quote(p) for p in entries[g])
        lines.append(f"  - {{grapheme: {_yaml_quote(g)}, phonemes: [{phs_str}]}}")
    lines.append("")
    return "\n".join(lines)


class FrankensteinOpenUtauAcousticWrapper(nn.Module):
    """
    ONNX-совместимая обёртка FrankensteinTTSv2 строго под OpenUtau DiffSingerRenderer.cs:
      inputs:
        tokens:    int64   [B, N]
        durations: int64   [B, N]
        f0:        float32 [B, T]  (Гц)
        speedup:   int64   [1]
      output:
        mel:       float32 [B, T, n_mels]  (натуральный логарифм -> mel_base: "e")
    """

    def __init__(
        self,
        tts_v2: FrankensteinTTSv2,
        timbre_vec: torch.Tensor,
        style_vec: torch.Tensor,
        ap_token_id: int,
        base_f0_hz: float = 220.0,
        n_steps: int = 8,
        cfg_scale: float = 1.4,
        sway_coef: float = -1.0,
        deterministic_noise: bool = False,
    ):
        super().__init__()
        self.encoder = tts_v2.encoder
        self.variance = tts_v2.variance
        self.frame_proj = tts_v2.frame_proj
        self.cfm = tts_v2.cfm

        self.n_mels = int(tts_v2.cfg.n_mels)
        self.use_en_arpabet = bool(tts_v2.cfg.use_en_arpabet)
        self.ap_token_id = int(ap_token_id)
        self.base_f0_hz = float(max(50.0, base_f0_hz))
        self.n_steps = max(2, int(n_steps))
        self.cfg_scale = float(cfg_scale)
        self.deterministic_noise = bool(deterministic_noise)

        # Запекаем векторы тембра и стиля как буферы
        self.register_buffer("timbre_vec", timbre_vec.detach().clone().float())  # [1, spk_emb_dim]
        self.register_buffer("style_vec", style_vec.detach().clone().float())    # [1, style_dim]
        self.register_buffer("cond_vec", torch.cat([timbre_vec, style_vec], dim=-1).detach().clone().float())

        # Предрасчитанная сетка шагов Sway-sampling (F5-TTS)
        steps = self.n_steps
        u_grid = [float(i) / float(steps) for i in range(steps + 1)]
        sc = max(-1.0, min(1.0, float(sway_coef)))
        if abs(sc) > 1e-6:
            t_grid = [0.0] + [
                min(1.0, max(0.0, u + sc * (math.cos(0.5 * math.pi * u) - 1.0 + u)))
                for u in u_grid[1:-1]
            ] + [1.0]
        else:
            t_grid = u_grid
        self.t_grid: List[float] = t_grid

    def _build_attn_from_durations(self, durations: torch.Tensor, t_mel: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        # Чисто векторный ONNX-совместимый length regulator (без Python-циклов и repeat_interleave)
        dur_pos = torch.clamp(durations, min=0)
        c_end = torch.cumsum(dur_pos, dim=1)                 # [B, N]
        c_start = c_end - dur_pos                            # [B, N]
        grid = torch.arange(t_mel, device=durations.device, dtype=durations.dtype).view(1, 1, -1)  # [1, 1, T]
        attn = (grid >= c_start.unsqueeze(2)) & (grid < c_end.unsqueeze(2))
        return attn.to(dtype=dtype)

    def forward(
        self,
        tokens: torch.Tensor,
        durations: torch.Tensor,
        f0: torch.Tensor,
        speedup: torch.Tensor,
    ) -> torch.Tensor:
        b = tokens.shape[0]
        t_text = tokens.shape[1]
        t_mel = f0.shape[1]

        text_mask = torch.ones((b, 1, t_text), device=tokens.device, dtype=f0.dtype)
        frame_mask = torch.ones((b, 1, t_mel), device=tokens.device, dtype=f0.dtype)

        if self.use_en_arpabet:
            lang_ids = (tokens >= 140).to(torch.long)
        else:
            lang_ids = torch.zeros_like(tokens)

        h_text, _, _ = self.encoder(tokens, lang_ids, text_mask)

        style_b = self.style_vec.expand(b, -1).to(dtype=h_text.dtype)
        cond_b = self.cond_vec.expand(b, -1).to(dtype=h_text.dtype)
        _, _, _, energy = self.variance.predict_params(h_text, style_b, text_mask)

        # Токен AP (<BREATH>) гасит энергию и голос на кадрах вдоха
        bf = (tokens == self.ap_token_id).to(dtype=h_text.dtype)
        energy = energy - 3.5 * bf

        attn = self._build_attn_from_durations(durations, t_mel, h_text.dtype)  # [B, N, T]

        # Перевод входного f0 (Гц) из OpenUtau в относительные полутоны v2
        voiced = (f0 > 1.0).to(dtype=h_text.dtype)
        f0_safe = torch.clamp(f0, min=40.0)
        f0_semi = (12.0 * torch.log2(f0_safe / self.base_f0_hz)).clamp(-18.0, 18.0) * voiced
        bf_f = torch.bmm(bf.unsqueeze(1), attn).squeeze(1).clamp(0.0, 1.0)
        f0_semi = f0_semi * (1.0 - bf_f)

        en_f = torch.bmm(energy.unsqueeze(1), attn).squeeze(1)
        h_text_f = torch.matmul(h_text * text_mask, attn)
        h_enriched_f = (
            h_text_f
            + self.variance.pitch_emb(f0_semi.unsqueeze(1))
            + self.variance.energy_emb(en_f.unsqueeze(1))
        ) * frame_mask
        h_frame = self.frame_proj(h_enriched_f) * frame_mask

        # Инициализация x0 через zeros_like/randn_like -> 100% динамический T_mel в ONNX!
        zero_mel = f0.unsqueeze(1).expand(b, self.n_mels, t_mel) * 0.0
        # Сохраняем вход speedup в графе ONNX (нулевая добавка, чтобы экспортёр не вырезал вход)
        zero_mel = zero_mel + (speedup.to(dtype=h_frame.dtype).sum() * 0.0)
        if self.deterministic_noise:
            x = zero_mel
        else:
            x = torch.randn_like(zero_mel) * frame_mask

        mel_ctx = zero_mel
        span_mask = frame_mask
        use_cfg = abs(self.cfg_scale - 1.0) > 1e-4

        if use_cfg:
            zero_h = torch.zeros_like(h_frame)
            zero_c = torch.zeros_like(cond_b)
            h_cat = torch.cat([h_frame, zero_h], dim=0)
            c_cat = torch.cat([cond_b, zero_c], dim=0)
            m_cat = torch.cat([frame_mask, frame_mask], dim=0)
            ctx_cat = torch.cat([mel_ctx, mel_ctx], dim=0)
            span_cat = torch.cat([span_mask, span_mask], dim=0)

        # Развёрнутый цикл Sway-Euler OT-CFM (чистые статические тензоры t_vec для ONNX)
        for i in range(self.n_steps):
            t0 = self.t_grid[i]
            t1 = self.t_grid[i + 1]
            dt = t1 - t0
            if dt <= 1e-8:
                continue
            if use_cfg:
                x_cat = torch.cat([x, x], dim=0)
                t_cat = torch.full((b * 2,), t0, device=x.device, dtype=x.dtype)
                v_cat = self.cfm.forward_velocity(x_cat, t_cat, h_cat, c_cat, m_cat, ctx_cat, span_cat)
                v_cond, v_uncond = v_cat.chunk(2, dim=0)
                v = v_uncond + self.cfg_scale * (v_cond - v_uncond)
            else:
                t_vec = torch.full((b,), t0, device=x.device, dtype=x.dtype)
                v = self.cfm.forward_velocity(x, t_vec, h_frame, cond_b, frame_mask, mel_ctx, span_mask)
            x = (x + dt * v) * frame_mask

        mel_bct = self.cfm._denorm_mel(x) * frame_mask
        # OpenUtau DiffSingerRenderer.cs ожидает [B, T, n_mels]!
        return mel_bct.transpose(1, 2).contiguous()


class OpenUtauVocoderWrapper(nn.Module):
    """
    ONNX-обёртка вокодеров Vocoders Lab (Vocos22k / HiFi-GAN / NSF-HiFiGAN) под OpenUtau DsVocoder:
      inputs:
        mel:      float32 [B, T, n_mels]
        f0:       float32 [B, T]  (Гц)
      output:
        waveform: float32 [B, T * hop]
    """

    def __init__(self, gen: nn.Module, use_external_f0_for_nsf: bool = False):
        super().__init__()
        self.gen = gen
        self.use_external_f0_for_nsf = bool(
            use_external_f0_for_nsf and hasattr(gen, "_build_source") and hasattr(gen, "source_down") and hasattr(gen, "hifigan")
        )

    def forward(self, mel: torch.Tensor, f0: torch.Tensor) -> torch.Tensor:
        log_mel = mel.transpose(1, 2).contiguous()  # [B, n_mels, T]
        if self.use_external_f0_for_nsf:
            # Инъекция реального F0 из пиано-ролла OpenUtau напрямую в гармонический источник NSF-HiFiGAN!
            g = self.gen
            f0_hz = torch.clamp(f0.unsqueeze(1), min=55.0, max=750.0)
            uv = (f0.unsqueeze(1) > 40.0).to(dtype=log_mel.dtype)
            hop_f = float(int(g.hop))
            f0_up = F.interpolate(f0_hz, scale_factor=hop_f, mode="linear", align_corners=False)
            uv_up = F.interpolate(uv, scale_factor=hop_f, mode="linear", align_corners=False)
            rad = torch.cumsum(f0_up / float(g.sr), dim=-1) * (2.0 * math.pi)
            harms = [torch.sin(rad * float(h)) for h in range(1, int(g.n_harmonics) + 1)]
            noise = torch.zeros_like(f0_up)
            src_stack = torch.cat(harms + [noise], dim=1).transpose(1, 2)
            exc = torch.tanh(g.harmonic_mix(src_stack)).transpose(1, 2)
            src = exc * uv_up
            src_feat = g.source_down(src)
            x = g.hifigan.conv_pre(log_mel) + src_feat
            for i, up in enumerate(g.hifigan.ups):
                x = F.leaky_relu(x, 0.1)
                x = up(x)
                xs = None
                for j in range(g.hifigan.num_kernels):
                    r = g.hifigan.resblocks[i * g.hifigan.num_kernels + j](x)
                    xs = r if xs is None else (xs + r)
                x = xs / g.hifigan.num_kernels
            x = F.leaky_relu(x)
            wav = torch.tanh(g.hifigan.conv_post(x))
        else:
            wav = self.gen(log_mel)
            # Сохраняем вход f0 в графе ONNX
            wav = wav + (f0.sum() * 0.0)
        if wav.dim() == 3:
            wav = wav.squeeze(1)
        return wav


def _load_vocoder_checkpoint(vocoder_ckpt: Path) -> Tuple[nn.Module, str, int]:
    """Загружает генератор вокодера музея (Vocos / NSF-HiFiGAN / HiFi-GAN / iSTFTNet / MelGAN)."""
    from museum_engines.gan_vocoders import build_vocoder_generator

    ck = torch.load(str(vocoder_ckpt), map_location="cpu", weights_only=False)
    arch = str(ck.get("arch") or "").strip().lower()
    if not arch:
        name_low = vocoder_ckpt.parent.name.lower() + " " + vocoder_ckpt.name.lower()
        for cand in ("vocos", "nsf_hifigan", "hifigan_v1", "hifigan_v2", "istftnet", "melgan"):
            if cand in name_low:
                arch = cand
                break
        if not arch and "hifigan" in name_low:
            arch = "hifigan_v1"
    if not arch:
        raise ValueError(f"Не удалось определить архитектуру вокодера из {vocoder_ckpt}")

    n_mels = int(ck.get("n_mels", 80))
    gen = build_vocoder_generator(arch, n_mels=n_mels)
    state = ck.get("generator") or ck.get("model") or ck.get("state_dict") or ck
    gen.load_state_dict(state, strict=False)
    gen.eval()
    return gen, arch, n_mels


def _export_onnx_safe(
    module: nn.Module,
    dummy_args: Tuple[torch.Tensor, ...],
    out_path: Path,
    input_names: List[str],
    output_names: List[str],
    dynamic_axes: Dict[str, Dict[int, str]],
    opset: int = 17,
) -> None:
    try:
        import onnx  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Для экспорта .onnx нужен пакет `onnx` (сейчас он не установлен в этом Python).\n"
            "Установите его командой: pip install onnx"
        ) from exc

    export_kw = dict(
        opset_version=opset,
        do_constant_folding=True,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
    )
    try:
        torch.onnx.export(module, dummy_args, str(out_path), dynamo=False, **export_kw)
    except TypeError:
        torch.onnx.export(module, dummy_args, str(out_path), **export_kw)


def export_openutau_voicebank(
    ckpt_path: Path,
    out_dir: Path,
    voicebank_name: str = "FrankensteinV2_RU",
    speaker_id: int = 0,
    speaker_weights: Optional[Dict[int, float]] = None,
    base_midi: float = 57.0,
    n_steps: int = 8,
    cfg_scale: float = 1.4,
    sway_coef: float = -1.0,
    vocoder_ckpt: Optional[Path] = None,
    use_external_f0_for_nsf: bool = False,
    deterministic_noise: bool = False,
    opset: int = 17,
    metadata_only: bool = False,
) -> Dict[str, Any]:
    """
    Экспортирует чекпоинт FrankensteinTTS v2 (+ опционально вокодер Vocoders Lab)
    в готовую папку DiffSinger-войсбанка для OpenUtau.
    """
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if ck.get("version") != 2 and "frankenstein_v2" not in str(ck.get("engine", "")).lower():
        raise ValueError(f"Чекпоинт {ckpt_path.name} не относится к FrankensteinTTS v2!")

    cfg = FrankensteinV2Config(**ck.get("config", {}))
    tts_v2 = FrankensteinTTSv2(cfg).eval()
    sd = ck.get("model", {})
    has_lora_keys = any(".lora_a." in k or ".lora_b." in k for k in sd.keys())
    if has_lora_keys:
        ft_s = int(ck.get("finetune_speaker_id") or speaker_id or 5)
        tts_v2.enable_lora_finetune(new_speaker_id=ft_s, donor_speaker_id=0)
    tts_v2.load_state_dict(sd, strict=False)
    merged_lora = tts_v2.merge_lora_weights() if has_lora_keys else 0
    tts_v2.eval()

    # Запекаем вектор голоса (один слот или микс)
    with torch.no_grad():
        def _resolve_vec(emb: nn.Embedding) -> torch.Tensor:
            if speaker_weights:
                pool = sorted(set(speaker_weights.keys()))
                base_e = emb(torch.tensor(pool, dtype=torch.long)).mean(dim=0, keepdim=True)
                off = torch.zeros_like(base_e)
                for sid, wt in speaker_weights.items():
                    off = off + float(wt) * (emb(torch.tensor([int(sid)], dtype=torch.long)) - base_e)
                return base_e + off
            return emb(torch.tensor([int(speaker_id)], dtype=torch.long))

        timbre_vec = _resolve_vec(tts_v2.timbre_emb)
        style_vec = _resolve_vec(tts_v2.style_emb)

    vb_dir = Path(out_dir) / voicebank_name
    vb_dir.mkdir(parents=True, exist_ok=True)

    phonemes, sp_id, ap_id = build_openutau_phoneme_list(use_en_arpabet=bool(cfg.use_en_arpabet))
    (vb_dir / "phonemes.txt").write_text("\n".join(phonemes) + "\n", encoding="utf-8")
    (vb_dir / "dsdict.yaml").write_text(build_dsdict_yaml(phonemes), encoding="utf-8")

    # character.txt (UTAU legacy) и character.yaml (OpenUtau native)
    (vb_dir / "character.txt").write_text(
        f"name={voicebank_name}\n"
        f"author=FrankensteinTTS v2 (MAS + OT-CFM)\n"
        f"web=https://github.com/notoladik/tts_combaine_kit\n",
        encoding="utf-8",
    )
    (vb_dir / "character.yaml").write_text(
        f"name: {_yaml_quote(voicebank_name)}\n"
        f"singer_type: diffsinger\n"
        f"default_phonemizer: OpenUtau.Core.DiffSinger.DiffSingerPhonemizer\n",
        encoding="utf-8",
    )

    has_bundled_vocoder = vocoder_ckpt is not None and Path(vocoder_ckpt).is_file()
    vocoder_arch = ""
    vocoder_pitch_ctrl = False

    if has_bundled_vocoder:
        voc_dir = vb_dir / "dsvocoder"
        voc_dir.mkdir(parents=True, exist_ok=True)
        gen, vocoder_arch, voc_mels = _load_vocoder_checkpoint(Path(vocoder_ckpt))
        if voc_mels != int(cfg.n_mels):
            raise ValueError(f"Несовпадение n_mels: модель v2={cfg.n_mels}, вокодер={voc_mels}!")
        voc_wrap = OpenUtauVocoderWrapper(gen, use_external_f0_for_nsf=use_external_f0_for_nsf).eval()
        vocoder_pitch_ctrl = bool(voc_wrap.use_external_f0_for_nsf)

        if not metadata_only:
            d_mel = torch.randn(1, 32, int(cfg.n_mels), dtype=torch.float32)
            d_f0 = torch.full((1, 32), midi_to_hz(base_midi), dtype=torch.float32)
            _export_onnx_safe(
                voc_wrap,
                (d_mel, d_f0),
                voc_dir / "model.onnx",
                input_names=["mel", "f0"],
                output_names=["waveform"],
                dynamic_axes={
                    "mel": {0: "batch_size", 1: "n_frames"},
                    "f0": {0: "batch_size", 1: "n_frames"},
                    "waveform": {0: "batch_size", 1: "n_samples"},
                },
                opset=opset,
            )

        (voc_dir / "vocoder.yaml").write_text(
            f"name: {_yaml_quote(f'frankenstein_{vocoder_arch}_{cfg.sample_rate}')}\n"
            f"model: model.onnx\n"
            f"sample_rate: {int(cfg.sample_rate)}\n"
            f"hop_size: {int(cfg.hop_length)}\n"
            f"win_size: {int(cfg.win_length)}\n"
            f"fft_size: {int(cfg.n_fft)}\n"
            f"num_mel_bins: {int(cfg.n_mels)}\n"
            f"mel_fmin: {float(cfg.fmin)}\n"
            f"mel_fmax: {float(cfg.fmax)}\n"
            f"mel_base: \"e\"\n"
            f"mel_scale: slaney\n"
            f"pitch_controllable: {'true' if vocoder_pitch_ctrl else 'false'}\n",
            encoding="utf-8",
        )

    # dsconfig.yaml строго по DsConfig.cs из OpenUtau
    dsconfig_txt = (
        f"phonemes: phonemes.txt\n"
        f"acoustic: acoustic.onnx\n"
        f"vocoder: {'dsvocoder' if has_bundled_vocoder else 'nsf_hifigan'}\n"
        f"sample_rate: {int(cfg.sample_rate)}\n"
        f"hop_size: {int(cfg.hop_length)}\n"
        f"win_size: {int(cfg.win_length)}\n"
        f"fft_size: {int(cfg.n_fft)}\n"
        f"num_mel_bins: {int(cfg.n_mels)}\n"
        f"mel_fmin: {float(cfg.fmin)}\n"
        f"mel_fmax: {float(cfg.fmax)}\n"
        f"mel_base: \"e\"\n"
        f"mel_scale: slaney\n"
        f"use_continuous_acceleration: false\n"
        f"use_shallow_diffusion: false\n"
        f"use_variable_depth: false\n"
        f"use_key_shift_embed: false\n"
        f"use_speed_embed: false\n"
        f"use_energy_embed: false\n"
        f"use_breathiness_embed: false\n"
        f"use_voicing_embed: false\n"
        f"use_tension_embed: false\n"
        f"use_speaker_id: false\n"
        f"use_lang_id: false\n"
        f"hidden_size: {int(cfg.d_model)}\n"
    )
    (vb_dir / "dsconfig.yaml").write_text(dsconfig_txt, encoding="utf-8")

    base_f0_hz = midi_to_hz(base_midi)
    acoustic_wrap = FrankensteinOpenUtauAcousticWrapper(
        tts_v2=tts_v2,
        timbre_vec=timbre_vec,
        style_vec=style_vec,
        ap_token_id=ap_id,
        base_f0_hz=base_f0_hz,
        n_steps=n_steps,
        cfg_scale=cfg_scale,
        sway_coef=sway_coef,
        deterministic_noise=deterministic_noise,
    ).eval()

    if not metadata_only:
        d_tok = torch.tensor([[sp_id, 32, 18, 38, 18, sp_id]], dtype=torch.long)
        d_dur = torch.tensor([[4, 3, 14, 3, 14, 4]], dtype=torch.long)
        d_t = int(d_dur.sum().item())
        d_f0 = torch.full((1, d_t), base_f0_hz, dtype=torch.float32)
        d_spd = torch.tensor([max(1, 1000 // max(1, int(n_steps)))], dtype=torch.long)
        _export_onnx_safe(
            acoustic_wrap,
            (d_tok, d_dur, d_f0, d_spd),
            vb_dir / "acoustic.onnx",
            input_names=["tokens", "durations", "f0", "speedup"],
            output_names=["mel"],
            dynamic_axes={
                "tokens": {0: "batch_size", 1: "n_tokens"},
                "durations": {0: "batch_size", 1: "n_tokens"},
                "f0": {0: "batch_size", 1: "n_frames"},
                "mel": {0: "batch_size", 1: "n_frames"},
            },
            opset=opset,
        )

    readme_txt = (
        f"=== OpenUtau DiffSinger Voicebank: {voicebank_name} ===\n"
        f"Экспортировано из нативной модели FrankensteinTTS v2 (MAS + OT-CFM).\n"
        f"Аудиопрофиль: {cfg.sample_rate} Гц | hop={cfg.hop_length} | n_mels={cfg.n_mels} | mel_base=e\n"
        f"Опорная нота (0 полутонов модели): MIDI {base_midi:.1f} ({base_f0_hz:.1f} Гц)\n"
        f"Шаги OT-CFM в ONNX: {n_steps} (Sway={sway_coef:.1f}, CFG={cfg_scale:.1f})\n"
        f"Вплавлено LoRA-слоёв: {merged_lora}\n"
        f"Встроенный вокодер (dsvocoder): {vocoder_arch if has_bundled_vocoder else 'НЕ встроен (укажите --vocoder-ckpt!)'}\n\n"
        f"Как установить в OpenUtau:\n"
        f"1. Скопируйте всю папку `{voicebank_name}` в папку OpenUtau `Singers/` (или перетащите ZIP в окно OpenUtau).\n"
        f"2. Выберите дорожку -> Singer: `{voicebank_name}` -> Phonemizer: `DIFFS` (DiffSingerPhonemizer).\n"
        f"3. Пишите русские слоги (`ма`, `ка`, `при`, `вет`, `свет`, `дом`...) или ромадзи (`la`, `ka`, `mi`...), паузы `R`, вдохи `AP`.\n"
        f"4. Совет: для стабильной высоты в OpenUtau лучше экспортировать вместе с вашим обученным вокодером\n"
        f"   Vocos или NSF-HiFiGAN (он автоматически попадёт в папку `dsvocoder/`).\n"
    )
    (vb_dir / "README_OpenUtau.txt").write_text(readme_txt, encoding="utf-8")

    return {
        "voicebank_dir": str(vb_dir.resolve()),
        "voicebank_name": voicebank_name,
        "phonemes_count": len(phonemes),
        "merged_lora_layers": merged_lora,
        "has_bundled_vocoder": has_bundled_vocoder,
        "vocoder_arch": vocoder_arch,
        "vocoder_pitch_controllable": vocoder_pitch_ctrl,
        "base_midi": float(base_midi),
        "base_f0_hz": round(base_f0_hz, 2),
        "metadata_only": bool(metadata_only),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Экспорт FrankensteinTTS v2 в нативный DiffSinger-войсбанк OpenUtau (.onnx)")
    ap.add_argument("--ckpt", required=True, help="Путь к .pt чекпоинту frankenstein_v2 (база или LoRA)")
    ap.add_argument("--vocoder-ckpt", default="", help="Путь к .pt вокодеру Vocoders Lab (Vocos / NSF-HiFiGAN / HiFi-GAN)")
    ap.add_argument("--out-dir", default="eval_outputs/openutau_voicebanks", help="Куда создать папку войсбанка")
    ap.add_argument("--name", default="FrankensteinV2_RU", help="Имя войсбанка в OpenUtau")
    ap.add_argument("--speaker-id", type=int, default=0, help="Слот голоса (speaker_id)")
    ap.add_argument("--speaker-weights", default="", help="Опциональный микс слотов, например '0:0.6,3:0.4'")
    ap.add_argument("--base-midi", type=float, default=57.0, help="Опорная MIDI-нота голоса (A3=57 ~220Гц; мужской ~48..52)")
    ap.add_argument("--steps", type=int, default=8, help="Число шагов OT-CFM в ONNX (6..12 оптимально для CPU)")
    ap.add_argument("--cfg-scale", type=float, default=1.4, help="CFG scale (1.0 быстрее в 2x)")
    ap.add_argument("--sway-coef", type=float, default=-1.0, help="Sway-sampling коэффициент (-1.0..0.0)")
    ap.add_argument("--nsf-external-f0", action="store_true", help="Для NSF-HiFiGAN: подавать F0 из OpenUtau напрямую в гармонический источник")
    ap.add_argument("--deterministic", action="store_true", help="Нулевой старт x0 вместо случайного шума (детерминированный рендер)")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--metadata-only", action="store_true", help="Сгенерировать только YAML/TXT/dsdict без .onnx")
    args = ap.parse_args()

    res = export_openutau_voicebank(
        ckpt_path=Path(args.ckpt),
        out_dir=Path(args.out_dir),
        voicebank_name=args.name.strip() or "FrankensteinV2_RU",
        speaker_id=int(args.speaker_id),
        speaker_weights=_parse_speaker_weights(args.speaker_weights),
        base_midi=float(args.base_midi),
        n_steps=int(args.steps),
        cfg_scale=float(args.cfg_scale),
        sway_coef=float(args.sway_coef),
        vocoder_ckpt=(Path(args.vocoder_ckpt) if args.vocoder_ckpt.strip() else None),
        use_external_f0_for_nsf=bool(args.nsf_external_f0),
        deterministic_noise=bool(args.deterministic),
        opset=int(args.opset),
        metadata_only=bool(args.metadata_only),
    )
    print(
        f"[OK] OpenUtau DiffSinger войсбанк готов: {res['voicebank_dir']}\n"
        f"     фонем={res['phonemes_count']} | LoRA слито={res['merged_lora_layers']} | "
        f"вокодер={res['vocoder_arch'] or 'нет'} | base_midi={res['base_midi']} ({res['base_f0_hz']} Гц)"
    )


if __name__ == "__main__":
    main()
