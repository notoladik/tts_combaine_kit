# AGENTS.md — Правила и контекст проекта `tts_combaine_kit`

> Этот файл автоматически читается **Google Antigravity** (v1.20.3+ / 2.x, из корня репозитория) и служит полным стартовым брифом для ИИ-ассистентов.
> *(Примечание для Antigravity: если дробить правила по `.agents/rules/*.md`, каждый файл там обязан начинаться с YAML-фронтматтера `trigger: always_on` в snake_case. Для корневого `AGENTS.md` фронтматтер не нужен.)*

## 1. Суть и две цели проекта

1. **Музей-комбайн нейросетевых TTS-движков и вокодеров**: честное сравнение архитектур разных эпох (`DC-TTS`, `Tacotron 2`, `Mellotron`, `ForwardTacotron`, `Glow-TTS`, `VITS`, `Piper`, `Matcha-TTS`, `Coqui:*`) и вокодеров (`Vocos`, `NSF-HiFiGAN`, `HiFi-GAN v1/v2`, `iSTFTNet`, `MelGAN`, `ParallelWaveGAN`, `WaveGlow`, `BigVGAN v2`, `Griffin-Lim`) на одном русском датасете, единой фонемной разметке и 50 эталонных фразах (`benchmark_ru_50.txt`).
2. **Собственный модульный движок «Франкенштейн» (два поколения)** на **64 слота голосов** для быстрого файнтюна новых голосов (в Colab/Kaggle на T4) и локального CPU-инференса:
   - **`frankenstein_engine/` (v1)**: проверенная база (Transformer + MAS + FastSpeech2 Variance Adaptor + PostNet + 4-слойный RealNVP Flow) с экспортом в `.onnx`.
   - **`frankenstein_v2/` (v2)**: новое поколение на базе `OT-CFM` (Conditional Flow Matching) + `RoPE` Transformer + `Stochastic Duration Predictor` + `Reference Style Encoder (GRL)` + Voicebox inpainting + `LoRA`-файнтюн + нативный mini-SSML/шёпот/вдохи + опциональный `ARPAbet/IPA` + пение по `.ust`/`.ustx`.
   - Базовый претрейн обучен на 5 голосах (`dataset_pack.tar`, слоты `0..4`, все приведены к `22050 Гц` моно, `bw_id = 1`); слоты `5..63` свободны под пользовательские файнтюны.

## 2. Жёсткие архитектурные инварианты (НЕ ЛОМАТЬ!)

- **Канонический стандарт аудио и мел-спектрограммы (`22050 Гц` по умолчанию)**:
  - `sample_rate = 22050`, моно `PCM_16`, нормализация `-20 dBFS` (тишина по краям `100 мс` / `150 мс`).
  - `n_fft = 1024`, `win_length = 1024`, `hop_length = 256`, `n_mels = 80`, `fmin = 0.0`, `fmax = 11025.0`, шкала **Slaney** (`mel_and_mask.py`, побитово совместима с `nvidia/bigvgan_v2_22khz_80band_256x`).
  - В `frankenstein_v2/config_v2.py` дополнительно поддержаны профили `22k_80mel`, `24k_100mel`, `44k_128mel` (выбираются до начала обучения, кэш в `dataset_v2.py` разделён по профилю).
- **Обратная совместимость словаря (`140` базовых токенов)**:
  - Индексы первых `140` токенов фиксированы — **не сдвигать**, чтобы не сломать существующие чекпоинты v1 и v2!
  - В `frankenstein_v2` опциональный флаг `use_en_arpabet=True` (`--use-en-arpabet`) дописывает 39 английских фонем `<en:AA>`..`<en:ZH>` в хвост (`140 -> 179`), а `_load_state_with_vocab_expand` в `train_v2.py` переносит старые 140 строк `encoder.emb.weight` без потери совместимости.
- **Чистота v2 и совместимость v1**:
  - В v1 `bw_emb` / `bw_id=1` оставлены **только** для совместимости со старыми чекпоинтами. В v2 нет `bw_emb` и `retro_cutoff_bin`.
  - В `frankenstein_v2/modules_v2.py` зажаты нижние пороги дисперсии (`logs_prior >= -3.0`, `log_std >= -1.5`), а в `_evaluate` `use_ref_style_prob=0.0`, чтобы `val/loss` не взрывался при переобучении и не пилил.
  - В `frankenstein_v2/model_v2.py` `infer()` принимает опциональные `forced_durations` и `forced_f0_semi` (используются в `singing_v2.py`, при `None` обычный речевой режим работает 1-в-1).
  - В `museum_engines/mellotron.py` имена слоёв совпадают с `museum_engines/tacotron2.py`, а `train_acoustic.py` переносит префикс `attn_rnn.weight_ih` (81/81 слоёв) для тёплого старта `Mellotron` из `Tacotron 2`.
- **Инварианты инференса (`museum_harness/infer_custom_text.py` и `model_registry.py`)**:
  - В файнтюнах базовые слоты `0..4` **скрыты по умолчанию** (`active_speakers` отдаёт только `finetune_speaker_id`), чтобы не путать пользователей.
  - Работает RAM-кэш моделей, метаданных и вокодеров + локальный `gen_only`-кэш в `vocoder_cache/` (вырезает веса генератора из 900-МБ чекпоинтов вокодеров для загрузки за ~0.15 с вместо 100+ с с Google Drive).
  - `maybe_auto_stress` сохраняет пользовательскую букву «ё» (`_preserve_user_yo`) и защищает теги `<prosody pitch="+2">`, `<en>`, `<ipa>`, `<spk:...>`, `<whisper>`, `<breath/>` от порчи ударениями.
  - На v1 и музейных движках v2-теги (`<whisper>`, `<breath/>`, `<en>`, `<ipa>`) вырезаются до `mini-SSML`, чтобы они не читались вслух.
- **Границы проекта**:
  - Никаких голосовых конвертеров (`RVC`, `so-vits-svc`) поверх чужого аудио — только TTS из текста/фонем (и нот).
  - Репозиторий открытый (`https://github.com/notoladik/tts_combaine_kit`): в блокнотах и гайдах **нет** `GITHUB_TOKEN`, личных имён/датасетов и упоминаний «16 кГц» / `AUTOFIX_AUDIO`; ветка по умолчанию в блокнотах — `main`.

## 3. Среды работы и правила для агентов

- **Git и Google Antigravity**:
  - Агенту **разрешено коммитить и пушить проверенные изменения** в `origin/patches` и синхронизировать `origin/main` (`git push origin HEAD:main`).
  - Тяжёлые файлы (аудио, `.tar`, веса `.pt/.onnx`, `vocoder_cache/`, `eval_outputs/`, датасеты) исключены в `.gitignore` — никогда не коммитить их.
  - Синхронизацию с Google Drive (`S:\Мой диск\tts_frankenstein`) делать только по явному запросу пользователя.
- **Домашний ПК (Windows, `i5-3570`, `GTX 650`, нестабильный интернет/свет)**:
  - Используется для CPU-подготовки датасетов (`pc_tools/`), локального инференса и ПК-студии (`start_gui.bat` → `pc_tools/pc_gui.py`).
  - **Внимание к PATH на Windows**: первым в `PATH` может стоять Python из `/opt/devkitpro/msys2` — для запуска Python использовать системный `C:\Users\oladik\AppData\Local\Programs\Python\Python310\python.exe`.
  - Для CPU-вокодинга на ПК основной быстрый вариант — обученный `vocos_ckpt` (`museum_vocoder:vocos`, `RTF ~0.38x`), а `bigvgan_pt` использовать в Colab/GPU.
  - **Правило для Windows SAPI5 (`02_dump_sapi5_voice.py` / `02_dump_sapi5_nikolai.py`)**: использовать нативный COM `SAPI.SpVoice` + `SAPI.SpFileStream` через 32-битный PowerShell (`SysWOW64`), `--workers 1`, атомарную запись `.part.wav` → `os.replace` с пропуском готовых ID.
- **Облачное обучение (Google Colab `T4` и Kaggle)**:
  - 4 Colab-ноутбука (с `#@title` и `cellView: form`) + 4 зеркальных Kaggle-ноутбука (`/kaggle/working`, датасеты из `/kaggle/input`, HF Sync через Secrets).
  - Логи `frankenstein_v2` и музейных движков пишутся в `museum_runs/<run_name>/tb_logs` (включая картинки и аудио-превью на валидации `v2`); в TensorBoard на шаге 3 выбирать `Museum Runs (museum_runs)`.
  - Для `torch.onnx.export` на PyTorch ≥ 2.5 передавать `dynamo=False` (с фолбэком). Для `BigVGAN v2` грузить `config.json` и `bigvgan_generator.pt` напрямую через `hf_hub_download`.

## 4. Актуальная карта репозитория

- `frankenstein_v2/` — ядро v2 (`config_v2.py`, `frontend_v2.py`, `modules_v2.py`, `model_v2.py`, `dataset_v2.py`, `train_v2.py`, `singing_v2.py`).
- `frankenstein_engine/` — ядро v1 (`config.py`, `frontend_ru.py`, `mel_and_mask.py`, `mas_aligner.py`, `modules.py`, `model.py`, `dataset.py`, `train.py`, `finetune_new_voice.py`, `vocoder_bridge.py`, `export_and_infer_onnx.py`).
- `museum_engines/` — чистые PyTorch 2.x движки и вокодеры (`dc_tts.py`, `tacotron2.py`, `mellotron.py`, `forward_tacotron.py`, `glow_tts.py`, `vits_e2e.py`, `vocos_22k.py`, `gan_vocoders.py`, `common_vocoder_losses.py`, `train_acoustic.py`, `train_vocoders.py`).
- `museum_harness/` — единая обвязка (`colab_dataset_loader.py`, `train_engine.py`, `infer_custom_text.py`, `model_registry.py`, `spec_plots.py`, `render_blind_matrix_html.py`, `coqui_museum_runner.py`, `standalone_runners.py`, `autopatch_legacy_repos.py`).
- `pc_tools/` — утилиты и GUI для ПК (`pc_gui.py`, `01_prepare_voice.py` / `01_prepare_denis.py`, `02_dump_sapi5_voice.py` / `02_dump_sapi5_nikolai.py`, `03_pack_for_colab.py`, `06_auto_transcribe_slice.py`, `07_audit_dataset_text.py`, `prepare_helpers.py`, `AUTO_TRANSCRIBE_GUIDE.txt`, `phonetic_drill_ru.txt`).
- `start_gui.bat` — лаунчер `pc_tools/pc_gui.py` для Windows.
- `Colab_*.ipynb` и `Kaggle_*.ipynb` — 8 облачных блокнотов (`Simple`, `Combaine_and_Frankenstein`, `Vocoders_Lab`, `Inference`).
- Документация: `README.md`, `GUIDE_FOR_DUMMIES.md`, `FRANKENSTEIN_ARCHITECTURE.md`, `FRANKENSTEIN_V2_ROADMAP.md`, `AGENTS.md`, `benchmark_ru_50.txt`.
