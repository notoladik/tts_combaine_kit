# TTS Combaine Kit & FrankensteinTTS (v1 / v2)

Модульный русскоязычный TTS-комбайн: собственный мультиспикерный движок **FrankensteinTTS (v1 и v2)** на 64 слота голосов, **музей нейросетевых TTS-архитектур и вокодеров** на едином стандарте аудио и локальная **ПК-студия (Gradio)** для быстрого синтеза без облака.

> **Статус:** ранний доступ для ограниченного круга пользователей. Ветка по умолчанию — `main`.

---

## Возможности проекта

- **FrankensteinTTS v2 (`frankenstein_v2/`)** — современная модульная архитектура:
  - `OT-CFM` (Conditional Flow Matching) декодер вместо WaveNet + PostNet + RealNVP;
  - `RoPE` Transformer-энкодер + выравнивание `MAS` (без внешнего MFA);
  - `Stochastic Duration Predictor`, `Reference Style Encoder` с GRL (перенос манеры с референсного аудио `ref_mel`) и Voicebox-inpainting;
  - быстрый `LoRA`-файнтюн нового голоса (`~106k` обучаемых параметров) и полный претрейн с профилями `22k_80mel`, `24k_100mel`, `44k_128mel`;
  - нативные теги подачи: `<pause=350>`, `<prosody rate="..." pitch="...">`, `*акцент*`, `<whisper>...</whisper>`, `<breath/>`;
  - опциональное расширение словаря **ARPAbet / IPA** (`--use-en-arpabet`, `140 -> 179` токенов с переносом весов старой базы) и теги `<en>...</en>`, `<ipa>...</ipa>`;
  - экспериментальный режим **пения по нотам** из файлов `.ust` и `.ustx` (`frankenstein_v2/singing_v2.py`).
- **FrankensteinTTS v1 (`frankenstein_engine/`)** — проверенная базовая версия:
  - Transformer + `MAS` + FastSpeech2 Variance Adaptor + PostNet + 4-слойный `Flow`;
  - быстрый файнтюн нового голоса (от `5–15` минут чистой речи), сохранение `*_best_val.pt` и шаговых снимков;
  - экспорт в компактный `.onnx` для быстрого запуска на CPU.
- **Универсальный инференс (`museum_harness/infer_custom_text.py`)**:
  - поддержка всех движков комбайна, морфинга и смешивания слотов (`0:0.6,3:0.4`, `random`);
  - переключение и **перебивание дикторов** прямо в тексте: `<spk:0>Я хотел сказать</spk:0> <spk:3 overlap="0.3">хватит уже!</spk:3>`;
  - автоударения `silero-stress` с сохранением авторской буквы «ё» и защитой тегов;
  - автоматическое скрытие базовых слотов `0..4` в файнтюнах (показывается только целевой голос);
  - RAM-кэш моделей/вокодеров и локальный `gen_only`-кэш тяжёлых чекпоинтов вокодеров.
- **Музей TTS-движков (`museum_engines/` + `museum_harness/`)**:
  - чистый PyTorch 2.x: `museum:dc_tts`, `museum:tacotron2`, `museum:mellotron` (с переносом весов из `Tacotron 2` и поддержкой `F0 + GST`), `museum:forward_tacotron`, `museum:glow_tts`, `museum:vits` (E2E);
  - внешние раннеры: `coqui:*`, `piper`, `matcha_tts`, `legacy:*`.
- **Лаборатория вокодеров (`museum_engines/gan_vocoders.py`, `vocos_22k.py`)**:
  - `vocoder:vocos` (сверхбыстрый на CPU, `RTF < 0.4x`), `vocoder:nsf_hifigan` (оптимален для экспрессии и пения), `hifigan_v1/v2`, `istftnet`, `melgan`, `pwg`, `waveglow`, а также готовый `BigVGAN v2` и `Griffin-Lim`.
- **Локальная ПК-студия (`pc_tools/pc_gui.py` + `start_gui.bat`)**:
  - веб-интерфейс на `Gradio` с вкладками **Озвучка (v1/v2/музей)**, **Пение (.ust/.ustx)** и **Бенчмарк вокодеров на CPU**.

---

## Быстрый старт

### 1. Обучение и файнтюн в облаке (Colab / Kaggle)

Все блокноты работают на GPU (`Tesla T4`), оформлены с русскими формами и автоматически подтягивают код из ветки `main`:

| Задача | Google Colab | Kaggle |
| :--- | :--- | :--- |
| Быстрый старт / файнтюн Франкенштейна | `Colab_Frankenstein_Simple.ipynb` | `Kaggle_Frankenstein_Simple.ipynb` |
| Полный комбайн (v1, v2 и весь музей) | `Colab_Combaine_and_Frankenstein.ipynb` | `Kaggle_Combaine_and_Frankenstein.ipynb` |
| Обучение и сравнение вокодеров | `Colab_Vocoders_Lab.ipynb` | `Kaggle_Vocoders_Lab.ipynb` |
| Только озвучка и морфинг без датасетов | `Colab_Inference.ipynb` | `Kaggle_Inference.ipynb` |

Подробная пошаговая инструкция для новичков лежит в [`GUIDE_FOR_DUMMIES.md`](GUIDE_FOR_DUMMIES.md).

### 2. Локальный запуск на ПК (Windows / CPU)

1. Установите зависимости:
   ```powershell
   pip install -r requirements-pc.txt
   pip install gradio torch pyyaml silero-stress
   ```
2. Запустите студию двойным кликом по **`start_gui.bat`** или командой:
   ```powershell
   python pc_tools/pc_gui.py
   ```

### 3. Подготовка своего датасета на ПК

- Автоматическая нарезка и расшифровка длинного аудио/видео (или уже нарезанных фраз с `--no-vad`):
  ```powershell
  python pc_tools/06_auto_transcribe_slice.py --input "D:\voice_raw" --name my_voice --model medium --device cpu --zip
  ```
  Подробности и флаги — в [`pc_tools/AUTO_TRANSCRIBE_GUIDE.txt`](pc_tools/AUTO_TRANSCRIBE_GUIDE.txt).
- Проверка текста на опечатки, цифры и пунктуацию:
  ```powershell
  python pc_tools/07_audit_dataset_text.py --input "local_data\my_voice"
  ```
- Очистка и нормализация готового датасета (`22050 Гц`, моно, `-20 dBFS`, ударения `+`):
  ```powershell
  python pc_tools/01_prepare_voice.py --input "D:\dataset" --output "local_data\my_voice"
  ```

---

## Структура репозитория

```text
tts_combaine_kit/
├── README.md                              # Общая карта проекта и быстрый старт
├── GUIDE_FOR_DUMMIES.md                   # Подробный гайд по датасетам, Colab/Kaggle и ПК
├── FRANKENSTEIN_ARCHITECTURE.md           # Архитектура FrankensteinTTS v1 и v2 простыми словами
├── FRANKENSTEIN_V2_ROADMAP.md             # Статус развития v2 и список будущих улучшений
├── AGENTS.md                              # Контекст и правила проекта для ИИ-ассистентов / IDE
├── benchmark_ru_50.txt                    # 50 эталонных фраз для слепых сравнений
├── start_gui.bat                          # Быстрый запуск ПК-студии (Gradio) на Windows
│
├── Colab_*.ipynb / Kaggle_*.ipynb         # 8 готовых облачных блокнотов (4 Colab + 4 Kaggle)
│
├── frankenstein_v2/                       # Ядро FrankensteinTTS v2 (OT-CFM, RoPE, LoRA, пение)
│   ├── config_v2.py                       # Профили 22k/24k/44k и опциональный словарь ARPAbet
│   ├── frontend_v2.py                     # Фонемы, теги подачи, <whisper>, <en>, <ipa>
│   ├── modules_v2.py / model_v2.py        # RoPE Encoder, SDP, RefStyle+GRL, OT-CFM, LoRA
│   ├── dataset_v2.py / train_v2.py        # Обучение, AMP, валидация, TensorBoard (графики/аудио/png)
│   └── singing_v2.py                      # Синтез пения по файлам .ust / .ustx
│
├── frankenstein_engine/                   # Ядро FrankensteinTTS v1 (Flow + ONNX CPU)
│   ├── config.py / frontend_ru.py         # Словарь 140 токенов, ударения, <Q>, латиница
│   ├── mel_and_mask.py / mas_aligner.py   # Канонический 80-мел Slaney и Numba MAS
│   ├── modules.py / model.py              # Transformer + Variance + PostNet + RealNVP Flow
│   ├── dataset.py / train.py              # Кэш, баланс батчей, best_val.pt, TensorBoard
│   ├── finetune_new_voice.py              # Авто-файнтюн нового голоса в свободный слот 5..63
│   ├── vocoder_bridge.py                  # Универсальный мост вокодеров + локальный gen_only-кэш
│   └── export_and_infer_onnx.py           # Финализация, экспорт ONNX и CPU-инференс
│
├── museum_engines/                        # Чистые PyTorch 2.x модели и вокодеры музея
│   ├── dc_tts.py / tacotron2.py / mellotron.py / forward_tacotron.py / glow_tts.py / vits_e2e.py
│   ├── vocos_22k.py / gan_vocoders.py / common_vocoder_losses.py
│   └── train_acoustic.py / train_vocoders.py
│
├── museum_harness/                        # Единая обвязка обучения, инференса и сравнения
│   ├── colab_dataset_loader.py            # Всеядный загрузчик (.tar/.zip/папки) + очистка стейта
│   ├── train_engine.py                    # Единый диспетчер всех движков и файнтюнов
│   ├── infer_custom_text.py               # Инференс, <spk:N overlap>, mini-SSML, RAM-кэш
│   ├── model_registry.py                  # Умный резолвер чекпоинтов и таблица моделей
│   ├── spec_plots.py / render_blind_matrix_html.py
│   └── coqui_museum_runner.py / standalone_runners.py / autopatch_legacy_repos.py
│
└── pc_tools/                              # Локальные CPU-утилиты и GUI для ПК
    ├── pc_gui.py                          # Gradio-студия (речь, v2, пение, бенчмарк вокодеров)
    ├── 01_prepare_voice.py                # Чистка, нормализация и расстановка ударений
    ├── 02_dump_sapi5_voice.py             # Пакетный дамп Windows SAPI5 голосов
    ├── 03_pack_for_colab.py               # Упаковка датасетов в dataset_pack.tar
    ├── 06_auto_transcribe_slice.py        # Автонарезка Silero VAD + faster-whisper (+ --no-vad)
    ├── 07_audit_dataset_text.py           # Аудит текстов датасета
    └── AUTO_TRANSCRIBE_GUIDE.txt / phonetic_drill_ru.txt
```
