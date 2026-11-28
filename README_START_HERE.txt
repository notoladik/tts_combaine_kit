================================================================================
КОМПЛЕКТ ДВИЖКОВ: «МУЗЕЙ СТАРЫХ TTS» + МУЛЬТИСПИКЕРНЫЙ «ФРАНКЕНШТЕЙН»
Полная пошаговая инструкция: для тебя и для тех, кто захочет обучить свою модель!
================================================================================

ДЕРЕВО ФАЙЛОВ ПРОЕКТА:
├── README_START_HERE.txt                  — эта инструкция
├── GUIDE_FOR_DUMMIES.md                   — подробный гайд для новичков: сбор датасета, Colab и CPU-запуск
├── AGENTS.md                              — правила проекта для Antigravity / AI-агентов
├── benchmark_ru_50.txt                    — 50 эталонных фраз для честного теста
├── Colab_Frankenstein_Simple.ipynb        — ПРОСТОЙ блокнот (только Франкенштейн: претрейн + файнтюн)
├── Colab_Vocoders_Lab.ipynb               — ОТДЕЛЬНЫЙ блокнот для обучения и сравнения вокодеров
├── Colab_Combaine_and_Frankenstein.ipynb  — полный стенд акустик и E2E музея (Coqui, Piper, Matcha, legacy)
├── Colab_Inference.ipynb                  — ОТДЕЛЬНЫЙ блокнот инференса (озвучка, морфинг и спектрограммы)
│
├── pc_tools/                              — УТИЛИТЫ ПОДГОТОВКИ ДАННЫХ (на ПК)
│   ├── 01_prepare_denis.py                — чистка, возврат «ё», ударения, 22050 Гц (подходит для ЛЮБОГО голоса!)
│   ├── 02_dump_sapi5_nikolai.py           — выгрузка голоса из SAPI5 Windows с докачкой при сбоях света
│   ├── 03_pack_for_colab.py               — сборка единого dataset_pack.tar из 1..N голосов
│   └── phonetic_drill_ru.txt              — фонетический тренажёр со сложными стыками согласных
│
├── museum_engines/                        — ЧИСТЫЕ PYTORCH 2.x МОДЕЛИ И ВОКОДЕРЫ (без Coqui/TF1)
│   ├── dc_tts.py / tacotron2.py / forward_tacotron.py — музейная акустика с маской >7.6 кГц
│   ├── vocos_22k.py / gan_vocoders.py     — Vocos (iSTFT->ONNX), HiFi-GAN v1/v2, MelGAN, ParallelWaveGAN
│   └── train_acoustic.py / train_vocoders.py — общие тренеры с best_val.pt и экспортом в ONNX
│
├── museum_harness/                        — СТЕНД ДВИЖКОВ И ПАТЧЕР
│   ├── train_engine.py                    — единый запуск обучения выбранного движка/вокодера
│   ├── infer_custom_text.py               — озвучка своего текста всеми движками + CLI для CPU
│   ├── autopatch_legacy_repos.py          — авто-патч старых репо 2017–2022 под PyTorch 2.x
│   ├── coqui_museum_runner.py             — генератор конфигов Tacotron2/Glow-TTS/FastPitch/OverFlow/VITS
│   ├── standalone_runners.py              — списки и конфиги для Piper, Matcha-TTS, ParallelWaveGAN и legacy
│   └── render_blind_matrix_html.py        — HTML-стенд с плеерами и спектрограммами
│
└── frankenstein_engine/                   — ЯДРО МУЛЬТИСПИКЕРНОГО «ФРАНКЕНШТЕЙНА»
    ├── config.py                          — 64 слота голосов, маска 7.6 кГц, словарь 140 токенов
    ├── frontend_ru.py                     — ударения, фонемы, маркер вопроса <Q>, латиница с русским акцентом
    ├── mel_and_mask.py                    — канонический 80-мел + маска верхних частот для ретро-TTS
    ├── mas_aligner.py                     — монотонный элайнер MAS без сборки Cython и MFA
    ├── modules.py / model.py              — Transformer + FastPitch Variance + PostNet + Flow + N-спикерный морфинг
    ├── dataset.py / train.py              — кэш на SSD, баланс батчей, best_val.pt, lr_decay, TensorBoard
    ├── vocoder_bridge.py                  — мост вокодеров (BigVGAN v2, WORLD, Vocos, HiFi-GAN, ONNX, Griffin-Lim)
    ├── finetune_new_voice.py              — быстрый файнтюн нового голоса в слот 2..63 за 15–30 минут
    └── export_and_infer_onnx.py           — finalize (.pt без оптимизатора), экспорт в ONNX и синтез на CPU


================================================================================
ВАЖНО ПОНИМАТЬ ПРО СТОРОННИЕ ДВИЖКИ:
================================================================================
- Каждый движок учит СВОЮ ОТДЕЛЬНУЮ МОДЕЛЬ в своей папке на Google Drive:
  * `frankenstein` -> `<DRIVE_DIR>/checkpoints/latest.pt` и `best_val.pt`
  * `museum:*` / `vocoder:*` / `coqui:*` / `legacy:*` / `piper` / `matcha_tts` -> `<DRIVE_DIR>/museum_runs/<движок>/`
  * Обученные вокодеры автоматически выгружают `.onnx` в `<DRIVE_DIR>/vocoders/`!
- Общий у них только датасет (`dataset_pack.tar`) и единый стандарт звука
  (22050 Гц, 80 мел-каналов, hop 256). Поэтому вокодеры совместимы между собой!


================================================================================
СЦЕНАРИЙ А: ЗАПУСК НА ТЕКУЩЕЙ ПАРЕ «ДЕНИС + НИКОЛАЙ» (ИЛИ СМЕНА ДВИЖКА)
================================================================================
1. На ПК подготовь зависимости:
   pip install -r requirements-pc.txt

2. (Если делаешь заново) почисти живой голос, выгрузи SAPI5 и собери tar:
   python pc_tools/01_prepare_denis.py --input D:\путь_к_голосу --output denis_clean
   python pc_tools/02_dump_sapi5_nikolai.py --texts denis_clean\prompts_from_denis.txt ^
       pc_tools\phonetic_drill_ru.txt --output nikolai_raw --voice "ELAN TTS Russian (Nicolai 16Khz)"
   python pc_tools/03_pack_for_colab.py --denis denis_clean --nikolai nikolai_raw --out-tar dataset_pack.tar

3. Закинь на Google Диск в папку `MyDrive/tts_frankenstein`:
   - `dataset_pack.tar`
   - `Colab_Combaine_and_Frankenstein.ipynb`
   - `tts_combaine_kit.zip` (если репозиторий GitHub приватный и не хочется вводить PAT-токен)

4. Открой `Colab_Combaine_and_Frankenstein.ipynb` в Google Colab (GPU T4):
   - Шаг 1 (`Setup & Dependencies`): жми Play. (Если тянешь прямо с GitHub, переключи `CODE_SOURCE` на `GitHub` и выбери ветку `patches` или `main`).
   - Шаг 2 (`Load Dataset, Autofix & Inspect Spectrum`): жми Play — распакует `dataset_pack.tar`, при желании докинет `EXTRA_DATASETS`, проверит вокодеры и нарисует спектры.
   - Шаг 3 (`Launch TensorBoard`): запускает TensorBoard (графики, матрицы внимания и звук) в отдельной ячейке.
   - Шаг 4 (`Select Engine / Vocoder & Begin Training!`): выбери `[Акустика]`, `[E2E Текст->Звук]` или `[Вокодер]` и жми Play.
   - Шаг 5 (`Morphing Lab, Vocoder Picker & Mel/Attention Plot`): озвучка своего текста с выбором вокодера (`BigVGAN v2`, `WORLD`, `Vocos`, `HiFi-GAN`, `ONNX`, `Griffin-Lim`), смешиванием `0:0.5 1:0.5` и графиками `Mel + Attention`.
   - Шаг 6 (`Bonus: All Speakers / Engines / Vocoders + Download ZIP`): пакетный прогон всех голосов/движков/вокодеров и скачивание `allsynth.zip`.
   - Шаг 7 (`Finalize`): сжатие в `frankenstein_finalized.pt`, экспорт `frankenstein_acoustic.onnx` и сборка `museum_matrix.html`.


================================================================================
СЦЕНАРИЙ Б: КАК ДРУГОМУ ЧЕЛОВЕКУ ОБУЧИТЬ СВОИ СОБСТВЕННЫЕ ГОЛОСА
================================================================================
Датасет на входе может быть в одном из трёх форматов:
  - `metadata.csv` (LJSpeech/Piper: `имя_файла|текст` или `файл|сырой|нормализованный`)
  - `manifest.jsonl` (построчный JSON с полями `wav`/`audio` и `text`)
  - Пары `0001.wav` + `0001.txt` в одной папке

1. Подготовь каждый свой голос скриптом `01_prepare_denis.py`:
   # Первый голос (ID 0, полный спектр 22 кГц или автоопределение -1):
   python pc_tools/01_prepare_denis.py --input D:\my_voice_1 --output voice1_clean --speaker-id 0 --speaker-name anna

   # (Опционально) второй голос (ID 1):
   python pc_tools/01_prepare_denis.py --input D:\my_voice_2 --output voice2_clean --speaker-id 1 --speaker-name ivan

   (Если голос взят из старого узкополосного синтезатора <= 16 кГц — скрипт сам определит срез по спектру или добавь `--bw-id 0`).

2. Собери свой `dataset_pack.tar` универсальным флагом `--voice`:
   python pc_tools/03_pack_for_colab.py ^
       --voice anna:0:voice1_clean ^
       --voice ivan:1:voice2_clean ^
       --out-tar dataset_pack.tar

   (Если голос пока всего один — передай один `--voice anna:0:voice1_clean`, а в Colab на шаге 4 поставь `WARMUP_STEPS = 0`).

3. Закинь свой `dataset_pack.tar` в `MyDrive/tts_frankenstein` (или в другую папку, указав её в `DRIVE_DIR` на шаге 1) и запускай обучение любого движка!

4. Быстрый файнтюн нового голоса поверх уже готовой базы `latest.pt`:
   - Положи подготовленный `manifest.jsonl` нового голоса на Google Drive или на `/content/`.
   - В шаге 4 выбери `ENGINE = "frankenstein_finetune"`, задай `TARGET_SPEAKER_ID = 2` (или 3..63) и `FINETUNE_MANIFEST` — обучение займёт 15–30 минут.


================================================================================
ЗАПУСК ГОТОВОЙ МОДЕЛИ НА ДОМАШНЕМ ПК (БЕЗ ВИДЕОКАРТЫ, CPU):
================================================================================
  python -m frankenstein_engine.export_and_infer_onnx say ^
      --onnx frankenstein_acoustic.onnx ^
      --text "Прив+ет! Это локальный тест на процессоре." ^
      --speaker 0 --prosody 0 --bw 1 --out local_test_out

  Или интерактивный пульт для разных движков:
  python -m museum_harness.infer_custom_text --interactive --frankenstein-ckpt checkpoints\latest.pt
