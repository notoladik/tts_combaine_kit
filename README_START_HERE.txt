================================================================================
КОМПЛЕКТ ДВИЖКОВ: «МУЗЕЙ СТАРЫХ TTS» + МУЛЬТИСПИКЕРНЫЙ «ФРАНКЕНШТЕЙН»
Краткая карта проекта и быстрый старт (подробный гайд — в GUIDE_FOR_DUMMIES.md)
================================================================================

ДЕРЕВО ФАЙЛОВ ПРОЕКТА:
├── GUIDE_FOR_DUMMIES.md                   — подробный гайд: от .zip в Colab до CPU-запуска
├── README_START_HERE.txt                  — краткая шпаргалка по файлам и командам
├── AGENTS.md                              — техническая спецификация для AI-агентов / IDE
├── benchmark_ru_50.txt                    — 50 эталонных фраз для честного слепого теста
├── Colab_Frankenstein_Simple.ipynb        — ПРОСТОЙ блокнот (претрейн + быстрый файнтюн своего голоса)
├── Colab_Inference.ipynb                  — ЧИСТЫЙ ИНФЕРЕНС в облаке без скачивания датасетов
├── Colab_Vocoders_Lab.ipynb               — ЛАБОРАТОРИЯ ВОКОДЕРОВ (Vocos, iSTFTNet, WaveGlow, HiFi-GAN)
├── Colab_Combaine_and_Frankenstein.ipynb  — МУЗЕЙНЫЙ СТЕНД всех акустических и E2E движков
│
├── pc_tools/                              — ЛЁГКИЕ УТИЛИТЫ ДЛЯ ПК (Windows / Linux CPU)
│   ├── 01_prepare_voice.py                — ревизия, обрезка тишины, 22050 Гц и автоударения silero-stress
│   ├── 02_dump_sapi5_voice.py             — пакетная выгрузка системных голосов Windows SAPI5 (с докачкой)
│   ├── 03_pack_for_colab.py               — сборка 1..N голосов в единый архив dataset_pack.tar
│   └── phonetic_drill_ru.txt              — фонетический тренажёр редких буквосочетаний русского языка
│
├── museum_engines/                        — ЧИСТЫЕ PYTORCH 2.x РЕАЛИЗАЦИИ МУЗЕЙНЫХ АРХИТЕКТУР
│   ├── dc_tts.py / tacotron2.py / forward_tacotron.py
│   ├── vocos_22k.py / gan_vocoders.py     — Vocos, HiFi-GAN v1/v2, iSTFTNet, MelGAN, PWG, WaveGlow-lite
│   └── train_acoustic.py / train_vocoders.py
│
├── museum_harness/                        — ЕДИНАЯ ОБВЯЗКА ОБУЧЕНИЯ И СРАВНЕНИЯ
│   ├── colab_dataset_loader.py            — всеядный загрузчик (.tar, .zip, UPLOAD_HERE + автофикс аудио)
│   ├── train_engine.py                    — единый диспетчер запуска всех движков и файнтюнов
│   ├── infer_custom_text.py               — озвучка своего текста всеми моделями + интерактивный CLI
│   ├── coqui_museum_runner.py / standalone_runners.py / autopatch_legacy_repos.py
│   └── render_blind_matrix_html.py / spec_plots.py
│
└── frankenstein_engine/                   — ЯДРО МУЛЬТИСПИКЕРНОГО «ФРАНКЕНШТЕЙНА»
    ├── config.py                          — 64 слота голосов, маска 7.6 кГц, словарь 140 токенов
    ├── frontend_ru.py                     — ударения, фонемы, маркер вопроса <Q>, латиница с акцентом
    ├── mel_and_mask.py / mas_aligner.py   — канонический 80-мел Slaney и выравнивание MAS без MFA/Cython
    ├── modules.py / model.py              — Transformer + FastPitch Variance + PostNet + Flow + морфинг
    ├── dataset.py / train.py              — кэш на SSD, баланс батчей, best_val.pt, TensorBoard
    ├── vocoder_bridge.py                  — мост вокодеров (BigVGAN v2, Vocos, WaveGlow, WORLD, ONNX, GL)
    ├── finetune_new_voice.py              — быстрый файнтюн нового голоса в слот 2..63 за 15–30 минут
    └── export_and_infer_onnx.py           — сжатие претрейна (.pt), экспорт в ONNX и синтез на CPU


================================================================================
ВАРИАНТ 1: БЫСТРЫЙ ФАЙНТЮН СВОЕГО ГОЛОСА ПОВЕРХ ГОТОВОГО ПРЕТРЕЙНА (РАННИЙ ДОСТУП)
================================================================================
В базовом претрейне (`frankenstein_finalized.pt`) уже обучена русская фонетика:
  * Слот 0 — базовый живой студийный голос (22.05 кГц);
  * Слот 1 — базовый ретро-синтезатор (чёткая дикция, эталонная дикция);
  * Слоты 2..63 — свободные слоты под пользовательские голоса.

1. Собери 15–30 минут чистых записей своего голоса в `.zip` (`wavs/` + `metadata.csv`
   или пары `0001.wav` + `0001.txt`).
2. Открой `Colab_Frankenstein_Simple.ipynb` в Google Colab (GPU T4):
   - Шаг 1: подключи Google Drive (`MyDrive/tts_frankenstein`).
   - Шаг 2: закинь `.zip` с любыми записями (`44.1 / 48 кГц`, стерео/моно) в `/content/UPLOAD_HERE` (или укажи в `DATASETS`) — аудио и ударения подготовятся автоматически.
   - Шаг 4: выбери `MODE = "Дообучить голос поверх претрейна (Finetune)"`, укажи путь или
     Google Drive ID базового `frankenstein_finalized.pt` в `BASE_PRETRAINED_CKPT`,
     оставь `TARGET_SPEAKER_ID = 2` и `FINETUNE_STEPS = 4000`.
   - Шаг 5: выбери пресет `Слот 2: Дообученный голос (файнтюн)` и вокодер `BigVGAN v2`.


================================================================================
ВАРИАНТ 2: СБОРКА ДАТАСЕТА НА ПК И ОБУЧЕНИЕ СВОЕЙ БАЗЫ / ДВИЖКОВ МУЗЕЯ
================================================================================
1. На ПК установи лёгкие зависимости:
   pip install -r requirements-pc.txt
   pip install silero-stress

2. Очисти и нормализуй свои голосовые папки (приводит к 22050 Гц моно и ставит ударения `+`):
   python pc_tools/01_prepare_voice.py --input D:\my_voice_0 --output voice0_clean --speaker-id 0 --speaker-name voice_0
   python pc_tools/01_prepare_voice.py --input D:\my_voice_1 --output voice1_clean --speaker-id 1 --speaker-name voice_1

   (Опционально — выгрузка системного голоса Windows SAPI5 в опорный корпус):
   python pc_tools/02_dump_sapi5_voice.py --list-voices
   python pc_tools/02_dump_sapi5_voice.py --voice "ИМЯ_ГОЛОСА" --texts voice0_clean\prompts.txt pc_tools\phonetic_drill_ru.txt --output sapi_raw

3. Собери единый `dataset_pack.tar` для быстрой загрузки в Google Colab:
   python pc_tools/03_pack_for_colab.py --voice voice_0:0:voice0_clean --voice voice_1:1:voice1_clean --out-tar dataset_pack.tar

   (Старые алиасы `01_prepare_denis.py`, `02_dump_sapi5_nikolai.py` и флаги `--denis` / `--nikolai`
   также полностью сохранены для обратной совместимости.)

4. Положи `dataset_pack.tar` в `MyDrive/tts_frankenstein` и открой `Colab_Combaine_and_Frankenstein.ipynb`
   (для сравнения архитектур музея) или `Colab_Vocoders_Lab.ipynb` (для обучения вокодеров).


================================================================================
ВАРИАНТ 3: ЛОКАЛЬНЫЙ ЗАПУСК НА ДОМАШНЕМ ПРОЦЕССОРЕ (CPU БЕЗ ВИДЕОКАРТЫ)
================================================================================
  python -m frankenstein_engine.export_and_infer_onnx say ^
      --onnx frankenstein_acoustic.onnx ^
      --text "Прив+ет! Это локальный тест синтеза речи на процессоре." ^
      --speaker 0 --out local_test_out.wav

  Интерактивный консольный пульт:
  python -m museum_harness.infer_custom_text --interactive --frankenstein-ckpt checkpoints\best_val.pt
