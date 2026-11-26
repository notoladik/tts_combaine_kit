================================================================================
КОМПЛЕКТ ДВИЖКОВ: «МУЗЕЙ СТАРЫХ TTS» + МУЛЬТИСПИКЕРНЫЙ «ФРАНКЕНШТЕЙН» (v1.0)
Собрано и проверено на синтетическом графе (без прогона на живом аудио), чтобы
всё лежало наготове к моменту, когда дадут свет и дойдут руки до ПК.
================================================================================

ПОЛНОЕ ДЕРЕВО ФАЙЛОВ АРХИВА:

├── README_START_HERE.txt                  — эта шпаргалка и порядок запуска
├── benchmark_ru_50.txt                    — 50 эталонных фраз для честного сравнения
├── Colab_Combaine_and_Frankenstein.ipynb  — готовый ноутбук для Google Colab (Tesla T4)
│
├── pc_tools/                              — УТИЛИТЫ ДЛЯ ДОМАШНЕГО ПК (Windows)
│   ├── 01_prepare_denis.py                — ревизия, возврат «ё»/ударений, -20 LUFS, 22050 Гц
│   ├── 02_dump_sapi5_nikolai.py           — прямая выгрузка SAPI5 Николая с защитой от отключения света!
│   ├── 03_pack_for_colab.py               — сборка единого dataset_pack.tar без тысяч мелких файлов
│   └── phonetic_drill_ru.txt              — фонетическая «отмычка» со сложными стыками согласных
│
├── museum_harness/                        — СТЕНД СТАРЫХ ДВИЖКОВ (2017–2023)
│   ├── autopatch_legacy_repos.py          — авто-патчер старых репо (замена apex, stft, librosa, MAS)
│   ├── coqui_museum_runner.py             — единые конфиги Tacotron2/Glow-TTS/FastPitch/OverFlow/VITS
│   └── render_blind_matrix_html.py        — сборка офлайн HTML-таблицы с плеерами и спектрограммами
│
└── frankenstein_engine/                   — МОДУЛЬНЫЙ МУЛЬТИСПИКЕРНЫЙ ФРАНКЕНШТЕЙН (PyTorch 2.x)
    ├── config.py                          — 64 слота голосов, 16 стилей просодии, 140 токенов словаря
    ├── frontend_ru.py                     — русская фонетика + ИК-3 <Q> + латиница с русским акцентом
    ├── mel_and_mask.py                    — канонический 80-мел + обнуление лосса >7.2 кГц для Николая
    ├── mas_aligner.py                     — выравнивание MAS на Numba/NumPy без сборки Cython и MFA
    ├── modules.py                         — Transformer (без спикера) + FastPitch Variance + PostNet + Flow
    ├── model.py                           — сборка модели, морфинг alpha (хоть 1.25!) и заморозка под файнтюн
    ├── vocoder_bridge.py                  — мост под ONNX HiFi-GAN/Vocos + автономный Fast Griffin-Lim
    ├── dataset.py                         — кэш .mel.npy/.f0.npy на SSD + баланс 50/50 в батче
    ├── train.py                           — обучение с автоподхватом latest.pt и ротацией на Google Drive
    ├── finetune_new_voice.py              — дообучение голосов #2..#63 за 15–30 минут без поломки дикции
    └── export_and_infer_onnx.py           — экспорт в ONNX (opset 17) и быстрый синтез на обычном CPU

--------------------------------------------------------------------------------
КРАТКИЙ МАРШРУТ ПОСЛЕ ВКЛЮЧЕНИЯ ЭЛЕКТРИЧЕСТВА:
--------------------------------------------------------------------------------
Шаг 1 (на ПК):
  python pc_tools/01_prepare_denis.py --input D:\путь_к_денису --out D:\tts_work\denis_clean

Шаг 2 (на ПК, можно прерывать в любой момент — прогресс не пропадёт!):
  python pc_tools/02_dump_sapi5_nikolai.py --denis-manifest D:\tts_work\denis_clean\manifest.jsonl ^
      --extra-lines pc_tools/phonetic_drill_ru.txt --out D:\tts_work\nikolai_raw --voice "Nicolai"

Шаг 3 (на ПК):
  python pc_tools/03_pack_for_colab.py --denis D:\tts_work\denis_clean ^
      --nikolai D:\tts_work\nikolai_raw --out-tar D:\tts_work\dataset_pack.tar

Шаг 4 (Google Colab):
  Закинь `dataset_pack.tar` и `tts_combaine_kit.zip` в папку `MyDrive/tts_frankenstein`,
  открой `Colab_Combaine_and_Frankenstein.ipynb` и запускай ячейки по порядку!
