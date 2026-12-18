# -*- coding: utf-8 -*-
"""
config.py — Канонические параметры мультиспикерного движка «Франкенштейн» и словарь на 140 токенов.
"""

from dataclasses import dataclass
from typing import Dict

AUDIO_PROFILES: Dict[str, Dict[str, float | int]] = {
    "22k_80mel": {
        "sample_rate": 22050,
        "n_fft": 1024,
        "win_length": 1024,
        "hop_length": 256,
        "n_mels": 80,
        "fmin": 0.0,
        "fmax": 11025.0,
    },
    "24k_100mel": {
        "sample_rate": 24000,
        "n_fft": 1024,
        "win_length": 1024,
        "hop_length": 256,
        "n_mels": 100,
        "fmin": 0.0,
        "fmax": 12000.0,
    },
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


def infer_audio_profile(sample_rate: int = 22050, n_mels: int = 80) -> str:
    if int(sample_rate) >= 40000 or int(n_mels) >= 120:
        return "44k_128mel"
    if int(sample_rate) >= 23500 or int(n_mels) >= 96:
        return "24k_100mel"
    return "22k_80mel"

# Базовые спецсимволы, пунктуация, маркеры просодии и русские + резервные IPA фонемы
_CORE_SYMBOLS = [
    "_", "^", "~", " ", ",", ".", "!", "?", "-", ":",
    "<Q>", "<sp1>", "<sp2>", "<sp3>",
    "ˈ", "ˌ", "ʲ", "ː",
    # Гласные (ударные и редуцированные аллофоны)
    "a", "ɐ", "ə", "e", "ɛ", "i", "ɨ", "o", "u", "ʉ", "æ", "ʌ", "ʊ", "ɔ",
    # Согласные русские + резерв под английский/японский акцент в будущем
    "p", "b", "t", "d", "k", "g", "m", "n", "ŋ",
    "f", "v", "s", "z", "ʃ", "ʒ", "ɕ", "ʑ", "x", "ɣ", "h",
    "ts", "tʃ", "tɕ", "dʒ", "dz",
    "r", "ɾ", "ɹ", "l", "ɫ", "j", "w", "θ", "ð",
    # Японские маркеры подъёма/спада тона на будущее (резерв, чтобы не ломать чекпоинты!)
    "[", "]", "ɴ", "ʔ",
]

# Добиваем словарь ровно до 140 слотов резервными ячейками <res_XX>
VOCAB_SYMBOLS = _CORE_SYMBOLS + [f"<res_{i:02d}>" for i in range(140 - len(_CORE_SYMBOLS))]
assert len(VOCAB_SYMBOLS) == 140, f"Ожидалось 140 символов, получилось {len(VOCAB_SYMBOLS)}"

SYMBOL_TO_ID = {s: i for i, s in enumerate(VOCAB_SYMBOLS)}
ID_TO_SYMBOL = {i: s for i, s in enumerate(VOCAB_SYMBOLS)}
PAD_ID = SYMBOL_TO_ID["_"]
BOS_ID = SYMBOL_TO_ID["^"]
EOS_ID = SYMBOL_TO_ID["~"]


@dataclass
class FrankensteinConfig:
    # Выборочный аудио-профиль (22k_80mel по умолчанию для 100% совместимости со старыми чекпоинтами)
    audio_profile: str = "22k_80mel"
    sample_rate: int = 22050
    n_fft: int = 1024
    win_length: int = 1024
    hop_length: int = 256
    n_mels: int = 80
    fmin: float = 0.0
    fmax: float = 11025.0

    # Граница маскирования лосса для узкополосных ретро-голосов (Digalo 16 кГц -> срез ~7600 Гц)
    retro_cutoff_hz: float = 7600.0

    # Мультиспикерная таблица «на вырост» (0 = Денис, 1 = Николай, 2..63 = будущие файнтюны)
    vocab_size: int = 140
    n_speakers: int = 64
    n_prosodies: int = 16
    n_bandwidths: int = 2   # 0 = ретро 16 кГц (узкий верх), 1 = полный 22.05 кГц
    n_langs: int = 8        # 0 = ru, 1 = ru_latin_accent, 2..7 = резерв (en, ja и др.)

    # Размеры нейросети (влезает в ~7–9 ГБ VRAM на бесплатной Tesla T4 в Colab при batch=24)
    d_model: int = 192
    spk_emb_dim: int = 192
    n_heads: int = 4
    enc_layers: int = 6
    enc_kernel_size: int = 3
    enc_dropout: float = 0.1
    window_rel_pos: int = 4

    # Декодер Flow + свёрточный PostNet (гибрид Glow-TTS + Tacotron 2)
    flow_layers: int = 4
    flow_dilation_layers: int = 4
    flow_kernel_size: int = 5
    postnet_layers: int = 5
    postnet_channels: int = 256
    postnet_kernel_size: int = 5

    # Вес штрафа GRL (0.0 на чисто русском старте; включается >0 при добавлении чужих языков)
    grl_lambda: float = 0.0

    def __post_init__(self):
        if self.audio_profile == "22k_80mel" and (self.sample_rate != 22050 or self.n_mels != 80):
            self.audio_profile = infer_audio_profile(self.sample_rate, self.n_mels)
            return
        if self.audio_profile in AUDIO_PROFILES:
            prof = AUDIO_PROFILES[self.audio_profile]
            self.sample_rate = int(prof["sample_rate"])
            self.n_fft = int(prof["n_fft"])
            self.win_length = int(prof["win_length"])
            self.hop_length = int(prof["hop_length"])
            self.n_mels = int(prof["n_mels"])
            self.fmin = float(prof["fmin"])
            self.fmax = float(prof["fmax"])
