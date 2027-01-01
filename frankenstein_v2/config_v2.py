# -*- coding: utf-8 -*-
"""
config_v2.py — Конфигурация FrankensteinTTS v2 с выбираемыми аудио-профилями
и обратно-совместимым словарём фонем поверх v1 (140 токенов).
"""

from dataclasses import dataclass, field
from typing import Dict
from frankenstein_engine.config import VOCAB_SYMBOLS


AUDIO_PROFILES: Dict[str, Dict[str, float | int]] = {
    # Стандарт по умолчанию: полная совместимость со всеми вокодерами Vocoders Lab и BigVGAN v2
    "22k_80mel": {
        "sample_rate": 22050,
        "n_fft": 1024,
        "win_length": 1024,
        "hop_length": 256,
        "n_mels": 80,
        "fmin": 0.0,
        "fmax": 11025.0,
    },
    # Повышенная чёткость шипящих и воздуха (требует вокодер под 24k / 100 mel)
    "24k_100mel": {
        "sample_rate": 24000,
        "n_fft": 1024,
        "win_length": 1024,
        "hop_length": 256,
        "n_mels": 100,
        "fmin": 0.0,
        "fmax": 12000.0,
    },
    # HD-профиль (под высокочастотные вокодеры)
    "44k_128mel": {
        "sample_rate": 44100,
        "n_fft": 2048,
        "win_length": 2048,
        "hop_length": 512,
        "n_mels": 128,
        "fmin": 0.0,
        "fmax": 22050.0,
    },
}


# Наследуем все 140 позиций v1, заменяя первые резервные ячейки <res_00..03> на маркеры экспрессии v2
VOCAB_V2_SYMBOLS = list(VOCAB_SYMBOLS)
_V2_EXTRA = ["<EXC>", "<EMPH>", "<WHISP>", "<PAUSE>", "<BREATH>"]
_RES_SLOTS = [s for s in VOCAB_V2_SYMBOLS if s.startswith("<res_")]
for _idx, _tok in enumerate(_V2_EXTRA):
    if _idx < len(_RES_SLOTS):
        VOCAB_V2_SYMBOLS[VOCAB_V2_SYMBOLS.index(_RES_SLOTS[_idx])] = _tok
    else:
        VOCAB_V2_SYMBOLS.append(_tok)

SYMBOL_TO_ID_V2 = {s: i for i, s in enumerate(VOCAB_V2_SYMBOLS)}
ID_TO_SYMBOL_V2 = {i: s for i, s in enumerate(VOCAB_V2_SYMBOLS)}

# Опциональный английский ARPAbet (добавляется в хвост поверх 140 русских токенов — старый претрейн не ломается)
ARPABET_EN_SYMBOLS = [
    "<en:AA>", "<en:AE>", "<en:AH>", "<en:AO>", "<en:AW>",
    "<en:AY>", "<en:EH>", "<en:ER>", "<en:EY>", "<en:IH>",
    "<en:IY>", "<en:OW>", "<en:OY>", "<en:UH>", "<en:UW>",
    "<en:B>", "<en:CH>", "<en:D>", "<en:DH>", "<en:F>",
    "<en:G>", "<en:HH>", "<en:JH>", "<en:K>", "<en:L>",
    "<en:M>", "<en:N>", "<en:NG>", "<en:P>", "<en:R>",
    "<en:S>", "<en:SH>", "<en:T>", "<en:TH>", "<en:V>",
    "<en:W>", "<en:Y>", "<en:Z>", "<en:ZH>",
]
VOCAB_V2_EN_SYMBOLS = list(VOCAB_V2_SYMBOLS) + list(ARPABET_EN_SYMBOLS)
SYMBOL_TO_ID_V2_EN = {s: i for i, s in enumerate(VOCAB_V2_EN_SYMBOLS)}
ID_TO_SYMBOL_V2_EN = {i: s for i, s in enumerate(VOCAB_V2_EN_SYMBOLS)}

EMOTIONS_V2 = [
    "neutral", "happy", "sad", "angry", "surprise", "fear", "disgust",
    "arrogance", "laughing", "whisper", "poem", "tongue_twister",
]
EMOTION_ALIASES_V2 = {
    "sgorogovrki": "tongue_twister", "скороговорка": "tongue_twister", "скороговорки": "tongue_twister",
    "нейтрально": "neutral", "нейтральная": "neutral", "радость": "happy", "весело": "happy",
    "грусть": "sad", "грустно": "sad", "злость": "angry", "злой": "angry", "гнев": "angry",
    "удивление": "surprise", "страх": "fear", "отвращение": "disgust", "надменность": "arrogance",
    "смех": "laughing", "шёпот": "whisper", "шепот": "whisper", "стих": "poem", "стихи": "poem",
}
EMOTION_TO_ID_V2 = {e: i for i, e in enumerate(EMOTIONS_V2)}


def emotion_to_id(name) -> int:
    """Возвращает id эмоции (0 = neutral для пустых/неизвестных)."""
    if name is None:
        return 0
    if isinstance(name, int):
        return name if 0 <= name < len(EMOTIONS_V2) else 0
    key = str(name).strip().lower()
    if key.isdigit():
        return emotion_to_id(int(key))
    key = EMOTION_ALIASES_V2.get(key, key)
    return EMOTION_TO_ID_V2.get(key, 0)


@dataclass
class FrankensteinV2Config:
    # Выборочный аудио-профиль (фиксируется на этапе обучения базы)
    audio_profile: str = "22k_80mel"
    sample_rate: int = 22050
    n_fft: int = 1024
    win_length: int = 1024
    hop_length: int = 256
    n_mels: int = 80
    fmin: float = 0.0
    fmax: float = 11025.0

    # Словарь и таблица голосов / стилей (убраны bw_emb и костыли 16 кГц)
    vocab_size: int = 140
    use_en_arpabet: bool = False
    n_speakers: int = 128
    n_langs: int = 8
    n_emotions: int = 16

    # Расширенный энкодер с RoPE + SwiGLU
    d_model: int = 256
    spk_emb_dim: int = 256
    style_dim: int = 128
    n_heads: int = 4
    enc_layers: int = 6
    enc_kernel_size: int = 5
    enc_dropout: float = 0.1

    # Стохастическая длительность и стиль (узкий bottleneck + GRL защищают стиль от утечки тембра)
    dur_noise_default: float = 0.6
    ref_style_channels: int = 128
    style_bottleneck_dim: int = 32
    style_grl_lambda: float = 0.05

    # OT-CFM декодер (Conditional Flow Matching)
    cfm_channels: int = 256
    cfm_layers: int = 4
    cfm_kernel_size: int = 5
    cfm_steps_default: int = 8
    cfg_dropout: float = 0.1
    cfg_scale_default: float = 1.4
    sigma_min: float = 1e-4

    # Безопасный файнтюн коротких голосов
    lora_rank: int = 8
    lora_alpha: float = 16.0

    def __post_init__(self):
        if self.use_en_arpabet:
            self.vocab_size = max(int(self.vocab_size), len(VOCAB_V2_EN_SYMBOLS))
        if self.audio_profile in AUDIO_PROFILES:
            prof = AUDIO_PROFILES[self.audio_profile]
            self.sample_rate = int(prof["sample_rate"])
            self.n_fft = int(prof["n_fft"])
            self.win_length = int(prof["win_length"])
            self.hop_length = int(prof["hop_length"])
            self.n_mels = int(prof["n_mels"])
            self.fmin = float(prof["fmin"])
            self.fmax = float(prof["fmax"])
