# AGENTS.md — Правила и контекст проекта `tts-combaine-frankenstein`

> Этот файл автоматически читается **Google Antigravity** (v1.20.3+ / 2.x, из корня репозитория), а также подходит как полный стартовый бриф при открытии нового чата с ИИ-ассистентом.
> *(Примечание для Antigravity: если будешь дробить правила по папке `.agents/rules/*.md`, каждый файл там обязан начинаться с YAML-фронтматтера `trigger: always_on` в snake_case, иначе IDE молча проигнорирует правило. Для корневого `AGENTS.md` фронтматтер не нужен.)*

## 1. Суть и две цели проекта

1. **Музей-комбайн старых нейросетевых TTS**: честное сравнение исторических и переходных архитектур (от `DC-TTS`, `Tacotron 2`, `ForwardTacotron`, `Glow-TTS`, `FastPitch`, `OverFlow` до `VITS`, `Piper` и `Matcha-TTS`) и вокодеров (`Griffin-Lim`, `WaveGlow`, `MelGAN`, `ParallelWaveGAN`, `HiFi-GAN`, `Vocos`) на **одном и том же русском датасете**, единой фонемной разметке и 50 эталонных фразах (`benchmark_ru_50.txt`).
2. **Собственный модульный движок «Франкенштейн» (`frankenstein_engine/`)**: двухстадийный мультиспикерный акустический движок на **64 слота голосов** с запасом под будущие быстрые файнтюны (за 15–30 минут аудио в Colab) и лёгким CPU-выходом в `ONNX` (с прицелом на обёртку в локальный драйвер `SAPI5`).
   - Слот `speaker_id = 0` (`prosody_id = 0`, `bw_id = 1`): живой диктор **Денис** (спокойная подача без актёрских эмоциональных качелей).
   - Слот `speaker_id = 1` (`prosody_id = 1`, `bw_id = 0`): старый дифонный голос **Digalo Николай** (`Acapela ELAN SpeechCube`, SAPI5 `ELAN TTS Russian (Nicolai 16Khz)`, 16 кГц с реальным завалом спектра выше ~7600 Гц по живому замеру из `ДЕФОЛТ.wav`).
   - Слоты `2..63`: резерв под будущие голоса (и, при желании в далёком будущем, эмоции как отдельные спикер-слоты).

## 2. Жёсткие архитектурные инварианты (НЕ ЛОМАТЬ!)

- **Канонический стандарт аудио и мел-спектрограммы** (общий для Франкенштейна и всех музейных конфигов, чтобы любую акустику можно было скрестить с любым вокодером):
  - `sample_rate = 22050`, моно `PCM_16`, громкость `-20 LUFS`, тишина по краям `100 мс` / `150 мс`.
  - `n_fft = 1024`, `win_length = 1024`, `hop_length = 256`, `n_mels = 80`, `fmin = 0.0`, `fmax = 11025.0`, шкала мел-фильтров **Slaney** (`mel_and_mask.py` считает её сам без зависимости от версии `librosa`, побитово совпадает с `nvidia/bigvgan_v2_22khz_80band_256x`).
- **Лечение узкого спектра Digalo Николая (`retro_cutoff_hz = 7600.0`)**:
  - У Николая выше ~7.6 кГц пустая полка. Никогда не прогонять исходники Николая целиком через «слепые» нейро-улучшайзеры речи, стирающие его дифонный тембр!
  - В `BandwidthAwareMelLoss` для всех сэмплов с `bw_id == 0` ошибка лосса выше `retro_cutoff_bin` **маскируется нулём**, а декодер получает явный эмбеддинг ширины полосы `bw_emb` (`0 = ретро 16 кГц`, `1 = полный 22.05 кГц`). На синтезе подача `speaker_id=1, bw_id=1` достраивает Николаю чистые верха по знаниям от живого Дениса.
- **Неизменный словарь на 140 токенов (`frankenstein_engine/config.py`)**:
  - Размер `vocab_size = 140` зафиксирован с резервными слотами `<res_XX>` и заделом под IPA / японские маркеры тона `[` `]`. Не менять индексы существующих символов, чтобы не ломать сохранённые чекпоинты!
- **Развязка фонетики, просодии и тембра**:
  - `PhonemeTransformerEncoder` **не получает `speaker_id`** (учит чистое чтение русских фонем на общем корпусе Дениса + Николая; при файнтюне новых голосов замораживается целиком).
  - `VarianceAdaptor` (длительность, полутоновый сдвиг `F0` и энергия) кондиционируется через `prosody_id`, а не `speaker_id` — на инференсе можно дать тембру Николая живое дыхание Дениса (`speaker=1, prosody=0`) или наоборот.
  - `PostNet` и 4-слойный обратимый `Flow` кондиционируются через `speaker_id` + `bw_id` с поддержкой линейной интерполяции и экстраполяции тембра (`morph_alpha = 1.25` для гипер-ретро).
- **Осознанные ограничения текущего этапа**:
  - Никаких `RVC` / `so-vits-svc` (голосовых конвертеров поверх аудио) — только честный синтез из текста и фонем.
  - Без эмоциональной разметки на старте.
  - Без иноязычных датасетов на старте: латиница и английские термины переводятся в ближайшие русские фонемы с `lang_id = 1` в `frontend_ru.py` («зеркальный Uberduck» — чтение английских слов с плотным русским акцентом без проглатывания слов). Вопросительные предложения оборачиваются токеном `<Q>` в начале и в конце для русской интонации ИК-3.

## 3. Разделение сред (Домашний ПК vs Google Colab) и правила живучести

- **Инструкции для Google Antigravity**:
  - Агенту **разрешено коммитить и пушить изменения прямо в GitHub-репозиторий** (в активную рабочую ветку, например `patches`), если код проверен и готов.
  - Тяжёлые файлы (веса, `.tar`, `.wav`, `.npy`) защищены через `.gitignore`, поэтому обычный `git push` полностью безопасен.

- **Домашний ПК (Windows)**:
  - Используется **только для CPU-задач**: ревизия и чистка локального датасета Дениса (`pc_tools/01_prepare_denis.py`), пакетный дамп `SAPI5` Николая (`pc_tools/02_dump_sapi5_nikolai.py`), упаковка в единый `dataset_pack.tar` (`pc_tools/03_pack_for_colab.py`) и быстрый локальный синтез через `onnxruntime` CPU.
  - Не требовать на ПК тяжёлого `CUDA PyTorch`, `Cython`-компиляции или `Montreal Forced Aligner`. Ставить только `requirements-pc.txt`.
  - **Правило для SAPI5 Николая (КРИТИЧНО!)**: в системе есть декомпилированные/модифицированные сборки (`ELAN Nikolai`, `Pitch Coef 500`, `Next-Gen Hi-Res`) — их **не трогать**, работать строго с оригиналом **`ELAN TTS Russian (Nicolai 16Khz)`**. В PowerShell использовать **только нативный COM `SAPI.SpVoice` + `SAPI.SpFileStream`** с передачей имени голоса через `$env:SAPI_VOICE` (никогда `.NET System.Speech` — он падает на `SelectVoice` и молча откатывается на `Microsoft Irina Desktop`!). Запускать с `--workers 1`, так как старая 32-битная DLL ELAN блокируется при параллельных процессах.
  - **Защита от отключения электричества**: любые длинные генерации на ПК обязаны писать через временный файл `.part.wav` с атомарным переименованием `os.replace` и мгновенным пропуском уже готовых ID при повторном старте (`02_dump_sapi5_nikolai.py`).
- **Google Colab (`Tesla T4`, ~15 ГБ VRAM) и нестабильный интернет**:
  - Никогда не заливать на Google Drive десятки тысяч мелких `.wav` поштучно — только одним архивом `dataset_pack.tar`, который в начале сессии распаковывается на быстрый локальный SSD `/content/local_data`.
  - Обучение сохраняет `latest.pt`, `best_val.pt` (по минимуму `val_loss`) и ротирует вехи `step_*.pt` (последние 3). Для `torch.onnx.export` на PyTorch ≥ 2.5 передавать `dynamo=False` (с фолбэком `try/except TypeError`).
  - Для `BigVGAN v2` (`nvidia/bigvgan_v2_22khz_80band_256x`) в `vocoder_bridge.py` грузить `config.json` и `bigvgan_generator.pt` напрямую через `hf_hub_download` (в обход несовместимости `BigVGAN._from_pretrained` со свежим `huggingface_hub` в Python 3.13).
  - Баланс сэмплера при обучении базы — строго `50/50` (`BalancedSpeakerSampler`), даже если синтетики Николая больше; первые `2000` шагов — прогрев матрицы внимания `MAS` на ровном Николае (`--nikolai-warmup-steps 2000`).

## 4. Пять независимых веток запуска (не только Coqui!)

1. **`frankenstein_engine/` (основная самодостаточная ветка, PyTorch 2.x без Coqui)**:
   - Предрасчёт фич: `python -m frankenstein_engine.dataset` (через `precompute_features`)
   - Обучение базы: `python -m frankenstein_engine.train --data-root /content/local_data/dataset --ckpt-dir <drive>/checkpoints`
   - Быстрый файнтюн слота `2..63`: `python -m frankenstein_engine.finetune_new_voice --base-ckpt latest.pt --speaker-slot 2 ...`
   - Сжатие (`finalize`), экспорт (`export`) и озвучка на CPU (`say`): `python -m frankenstein_engine.export_and_infer_onnx ...`
2. **`museum_engines/` (переписанные чистые PyTorch 2.x модели и вокодеры без Coqui/TF1/apex)**:
   - Акустика (`train_acoustic.py`): `dc_tts.py`, `tacotron2.py`, `forward_tacotron.py` — все на едином 80-меле, 140 фонемах и `BandwidthAwareMelLoss`.
   - Вокодеры (`train_vocoders.py`): `vocos_22k.py` (ONNX-безопасный матричный iSTFT без комплексного `istft`), `gan_vocoders.py` (`hifigan_v1`, `hifigan_v2`, `melgan`, `pwg`) с автоэкспортом в `.onnx`.
3. **`museum_harness/standalone_runners.py` (отдельные движки БЕЗ Coqui)**:
   - Готовит списки файлов и канонические конфиги под **`OHF-Voice/piper1-gpl` (Piper)**, **`shivammehta25/Matcha-TTS`**, **`kan-bayashi/ParallelWaveGAN`** и оригинальные репо 2018–2021.
4. **`museum_harness/autopatch_legacy_repos.py` (живая археология старых репо)**:
   - Клонирует и на лету лечит `NVIDIA/tacotron2`, `jaywalnut310/glow-tts`, `jaywalnut310/vits`, `as-ideas/ForwardTacotron`, `jik876/hifi-gan`, `kyubyong/dc_tts` и др.: подкладывает `apex`-шим, заменяет `monotonic_align` на Numba/NumPy, чинит `torch.stft`, `torch.load(..., weights_only=False)`, `librosa` и `NumPy 2.x`.
5. **`museum_harness/coqui_museum_runner.py` (опциональная витрина `coqui-tts`)**:
   - Пакетный прогон `Tacotron2-DDC`, `Glow-TTS`, `FastPitch`, `OverFlow`, `SpeedySpeech`, `VITS` и Coqui-вокодеров на едином `metadata_coqui.csv`.

## 5. Карта репозитория и статус готовности

- `frankenstein_engine/` — ядро модели (`config.py`, `frontend_ru.py`, `mel_and_mask.py`, `mas_aligner.py`, `modules.py`, `model.py`, `dataset.py`, `train.py`, `finetune_new_voice.py`, `vocoder_bridge.py`, `export_and_infer_onnx.py`).
- `museum_engines/` — чистые PyTorch 2.x модели музея (`common_vocoder_losses.py`, `vocos_22k.py`, `gan_vocoders.py`, `train_vocoders.py`, `dc_tts.py`, `tacotron2.py`, `forward_tacotron.py`, `train_acoustic.py`).
- `pc_tools/` — утилиты для домашнего Windows ПК (`01_prepare_denis.py`, `02_dump_sapi5_nikolai.py`, `03_pack_for_colab.py`, `phonetic_drill_ru.txt`).
- `museum_harness/` — единый лаунчер, загрузчик и патчи (`colab_dataset_loader.py`, `spec_plots.py`, `train_engine.py`, `infer_custom_text.py`, `standalone_runners.py`, `autopatch_legacy_repos.py`, `coqui_museum_runner.py`, `render_blind_matrix_html.py`).
- `benchmark_ru_50.txt` — 50 неизменных русских тестовых фраз (новости, длинные 35+ слов, вопросы ИК-3, шипящие/омографы, латиница).
- Ноутбуки Google Colab T4:
  - `Colab_Frankenstein_Simple.ipynb` — минималистичный блокнот в стиле Uberduck (только «Франкенштейн»: простой вход `.zip` / `UPLOAD_HERE` / `.tar`, претрейн и дообучение).
  - `Colab_Vocoders_Lab.ipynb` — отдельное обучение и слепое сравнение вокодеров с экспортом в `.onnx` и спектрограммами.
  - `Colab_Combaine_and_Frankenstein.ipynb` — полный стенд сравнения акустических и E2E моделей музея.
  - `Colab_Inference.ipynb` — отдельный чистый блокнот инференса (озвучка, морфинг, сетка движков/вокодеров, `Log-Mel + MAS + Waveform` и просмотр превью с обучения).

**Текущий статус**:
- На ПК уже подготовлены датасеты `denis_clean/` (`1114` клипов, `1.35 ч`, с ударениями `silero-stress`) и `nikolai_raw/` (`2598` валидных клипов `ELAN TTS Russian (Nicolai 16Khz)`, `4.80 ч`, с ударениями `silero-stress`; сборка `dataset_pack.tar` через `03_pack_for_colab.py` запускается одной командой).
- Вся кодовая база (`frankenstein_engine/`, `museum_engines/`, `museum_harness/`, `Colab_Combaine_and_Frankenstein.ipynb`) проверена на компиляцию, AST и синтетический forward/backward/infer/trace проход.
