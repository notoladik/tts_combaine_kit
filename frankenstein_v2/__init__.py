# -*- coding: utf-8 -*-
"""
frankenstein_v2 — Прототип и наработки архитектуры FrankensteinTTS v2:
- Выборочные аудио-профили до старта обучения (22k_80mel / 24k_100mel / 44k_128mel);
- Энкодер фонем на RoPE + SwiGLU (без torch.gather, чистый экспорт ONNX);
- Стохастический предиктор длительности (вариативность темпа и пауз);
- Reference Style Encoder (перенос интонации с 3–5 сек аудио);
- Декодер OT-CFM (Optimal Transport Conditional Flow Matching + Classifier-Free Guidance);
- LoRA-адаптеры для безопасного файнтюна коротких (5–7 мин) голосов;
- Пофонемный мини-SSML (<pause=...>, <prosody rate="..." pitch="...">, *акцент*).
"""

from .config_v2 import AUDIO_PROFILES, FrankensteinV2Config, VOCAB_V2_SYMBOLS, SYMBOL_TO_ID_V2
from .dataset_v2 import CanonicalMelExtractorV2, FrankensteinV2Dataset, collate_v2
from .frontend_v2 import text_to_v2_inputs
from .model_v2 import FrankensteinTTSv2

__all__ = [
    "AUDIO_PROFILES",
    "FrankensteinV2Config",
    "VOCAB_V2_SYMBOLS",
    "SYMBOL_TO_ID_V2",
    "CanonicalMelExtractorV2",
    "FrankensteinV2Dataset",
    "collate_v2",
    "text_to_v2_inputs",
    "FrankensteinTTSv2",
]
