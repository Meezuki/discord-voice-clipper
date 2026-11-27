# Technical Report — COMP6822001 Final Project
## Discord Voice Clipper: Real-Time Local Wake-Word Detection and Retroactive Meeting Speech Recognition

- **Course:** COMP6822001 — Speech Recognition  
- **Academic Year:** 2026/2027  
- **Project Type:** Final Project (Working Real-Time Local Speech Recognition Application)  
- **Repository:** `https://github.com/Meezuki/discord-voice-clipper`  

---

## 1. Introduction

### 1.1 Background
In online collaborative meetings, project discussions, and study sessions conducted over Discord voice channels, important verbal decisions, deadlines, and technical explanations are frequently forgotten ("meeting amnesia"). Manually taking notes interrupts conversation flow, while recording full-hour calls creates massive unindexed audio files. Furthermore, cloud-based transcription bots require sending private voice streams to external third-party servers, introducing privacy concerns and API costs.

### 1.2 Real-World Problem & Target Users
* **Target Users:** University Computer Science students and software project teams (specifically our 5-member student project group and peer student teams) who hold technical discussions, sprint syncs, and study reviews in Discord voice channels.
* **User Problem:** During fast-paced Discord calls, participants cannot pause discussions to write down key points or rewind the last 30 seconds of conversation, yet they do not want to record entire meetings or upload private voice audio to cloud APIs.

### 1.3 Proposed Solution & Usage Scenario
**Discord Voice Clipper** runs 100% locally as a Discord bot (with a Windows dark-slate desktop launcher GUI) inside a voice channel. It continuously captures and mixes incoming multi-speaker audio into an in-memory circular ring buffer (default `30s`, configurable from `10s` to `60m`) while running a continuous, low-latency, custom-trained wake-word detector on every 100 ms audio chunk. Whenever a participant speaks the trigger phrase **`"bot clip that"`** (or issues `!clip`), the bot freezes the captured window, saves a playable 16-bit WAV clip, transcribes the speech locally using `faster-whisper`, and posts the result to the team's Discord text channel (attaching `.wav` directly for `<= 30s` clips, or saving `.wav` locally and attaching the full `.txt` transcript when `> 30s` due to Discord upload limits).

### 1.4 Problem Statement & Objectives
* **Problem Statement:** How to design and evaluate a completely offline, real-time Discord voice clipping and local speech recognition system whose wake-word detector is trained on multi-speaker group voice data with minimal false alarms and low latency?
* **Project Objectives:**
  1. Build a continuous real-time audio ingestion and 3:1 decimation pipeline (`48 kHz` stereo $\rightarrow$ `16 kHz` mono) with multi-speaker soft-clipping and configurable buffer duration (`10s`–`60m`).
  2. Train and evaluate a speaker-independent wake-word model for `"bot clip that"` using a 5-speaker group dataset, data-quality auditing, and hard-negative mining via 5-Fold Leave-One-Speaker-Out (LOSO) cross-validation.
  3. Integrate local `faster-whisper` ASR (`en` / `id`) to transcribe frozen audio buffers without external Speech Recognition APIs.
  4. Provide a user-friendly local desktop GUI (`gui.py` + `LaunchBot.bat`) and quantitatively evaluate both KWS and ASR subsystems across clean, unseen-speaker, noisy, acoustic, and streaming conditions, followed by user testing with $\ge 5$ real target users.

### 1.5 Project Scope
* Runs completely offline for speech inference (only Discord Gateway/Voice transport uses the network).
* Supports English (`en`, default), Indonesian (`id`), and bilingual auto-detection (`auto`) via `!lang`.
* Keeps default `30s` clips strictly in RAM unless `!savelocal on` or `duration > 30s` is configured, in which case `.wav` and `.txt` outputs are archived locally under `recordings/`.

---

## 2. Speech Recognition Fundamentals

### 2.1 Speech Recognition Concepts & Signal Processing
Digital speech recognition converts continuous acoustic waveforms into discrete linguistic or command outputs:
1. **Sampling & Decimation:** Discord transmits 48 kHz stereo Opus/PCM packets (`20 ms` frames = `960` stereo samples). Both KWS and ASR models operate at `16 kHz` mono (`320` samples per `20 ms`). Downsampling uses a polyphase FIR anti-aliasing filter (`scipy.signal.resample_poly`, 3:1 integer decimation) to prevent high-frequency aliasing.
2. **Multi-Speaker Mixing:** When multiple participants speak simultaneously, linear sample addition can overflow 16-bit integer bounds (`[-32768, 32767]`). Applying hyperbolic tangent soft-clipping ($y = \tanh(\sum_i x_i)$) in `float32` bounds amplitude smoothly without wrap-around distortion.
3. **Time-Frequency Representation (Log-Mel Spectrogram):** Short-Time Fourier Transform (STFT) windows (`10 ms` hop) are mapped onto 32 Mel-frequency bands compressing linear frequency into human-perceptual pitch resolution.

### 2.2 Selected Models & Architectures
The system separates **continuous streaming Keyword Spotting (KWS)** from **on-trigger Automatic Speech Recognition (ASR)**:

1. **Wake-Word Detection (`"bot clip that"`): Frozen Speech Embedding + Trained PyTorch BiGRU-Attention (`bot_clip_that.onnx`)**
   * **Feature Backbone (Frozen ONNX):** `melspectrogram.onnx` converts 16 kHz audio into 32-bin Mel frames (`8` frames per `80 ms` step), and `embedding_model.onnx` maps sliding `76`-frame (`760 ms`) Mel contexts into `96`-dimensional phonetic-acoustic embeddings.
   * **Trainable Classifier Head (`WakeWordBiGRU`):** `LayerNorm(96)` $\rightarrow$ `Linear(96, 64) + GELU + Dropout(0.35)` $\rightarrow$ 1-layer **Bidirectional GRU** (`hidden_dim=32`, bidirectional output `64`) $\rightarrow$ **Temporal Attention Pooling + Mean Pooling** concatenation (`128` dims) $\rightarrow$ `Linear(128, 64) + GELU + Dropout(0.35) + Linear(64, 1)` $\rightarrow$ Sigmoid probability $p \in [0, 1]$ over a `16`-step (`~2.0 s`) context window.
   * **Why BiGRU + Frozen Embeddings:** Training a tiny `~60K`-parameter temporal classifier on frozen speech embeddings preserves broad phonetic generalization from pretraining while enabling fast CPU training and `<2 ms` streaming inference.

2. **Local ASR (`asr_engine.py`): `faster-whisper` (`base`, CTranslate2 `int8`)**
   * Encoder-decoder Transformer trained on multilingual speech (`Whisper`), quantized to `int8` on CPU via CTranslate2.
   * Paired with **Silero VAD** (`min_speech_duration_ms=250`, `min_silence_duration_ms=400`, `speech_pad_ms=300`), `beam_size=5`, `condition_on_previous_text=False`, and temperature fallback `[0.0, 0.2, 0.4]` to prevent autoregressive repetition loops during silent segments.

### 2.3 Model Limitations
* **Unseen-Speaker Variance Across Recording Mics:** Across 5-Fold LOSO, unseen-speaker recall varies by speaker mic gain and speaking style (e.g., `fadh` `98.8%` vs. `nasa` `86.9%` on low-gain mic `rms ~0.003` and `ken` `70.0%` streaming recall when trained on fewer clips (`20` positives) at strict threshold `0.890`).
* **Heavy Background Noise (`5 dB SNR`):** Strong broadband noise masks consonant boundaries (`/t/`, `/k/`, `/p/`), increasing wake-word False Rejection Rate (`39.1%` at `5 dB SNR`).
* **ASR Formatting & Homophones:** `Whisper base` can normalize spoken numbers (`"thirty second"` $\rightarrow$ `"30-second"`) or confuse phonetically close words (`"rolling"` $\rightarrow$ `"holding"`).

---

## 3. System Design

### 3.1 System Architecture & Data Flow

```mermaid
flowchart TD
    GUI[gui.py / LaunchBot.bat: Tkinter Launcher & .env Config] -->|--gui-managed| BOT[main.py Discord Bot]
    A[Discord Voice Channel: 48 kHz Opus/PCM] --> B[DAVE E2EE Decrypt & PacketRouter]
    B --> C[SynchronizedRollingSink: 3:1 Decimation -> 16 kHz Mono + tanh Mixing]
    C -->|Every 20 ms| D[(Configurable Circular Buffer: 10s-60m, Default 30s)]
    C -->|100 ms Streaming Chunks| E[WakeWordFeatureExtractor: melspectrogram + embedding_model]
    E -->|Rolling 16x96 Window| F[Trained BiGRU Classifier: bot_clip_that.onnx]
    F -->|Prob >= 0.89 x 3 Frames + 8s Cooldown| G[Atomic Buffer Snapshot Freeze]
    H[Manual Fallback: !clip] --> G
    G --> I[16-bit 16 kHz WAV Encoder]
    G --> J[faster-whisper int8 + Silero VAD]
    I --> K{Duration <= 30s?}
    J --> K
    K -->|Yes| L[Discord Embed + WAV Attachment + Optional Local Save]
    K -->|No >30s| M[Local Save .wav & .txt + Discord Embed + .txt Attachment]
```

### 3.2 Real-Time Streaming & Retroactive Capture Pipeline
* **Continuous Input Processing:** `SynchronizedRollingSink.write()` receives 20 ms Discord PCM frames, decimates 48 kHz stereo to 16 kHz mono, mixes active speakers, appends to `rolling_buffer` (dynamically resizable via `set_buffer_seconds()`), and dispatches 100 ms (`1600`-sample) chunks to `KeywordSpotter.process_chunk()`.
* **Streaming KWS Inference:** `StreamingFeatureBuffer` maintains a `480`-sample Mel overlap context and processes every `1280` samples (`80 ms`) into 8 Mel frames (`mean_diff = 0.000000` vs. offline full-clip extraction), producing a `(16, 96)` window in `1.646 ms` mean CPU time.
* **Trigger Confirmation:** Fires only after `patience_frames = 3` consecutive frames exceed `threshold = 0.890` and `cooldown_seconds = 8.0` has elapsed.
* **Non-Blocking ASR Dispatch & Upload-Limit Routing:** On trigger, `process_and_send_notula()` snapshots the buffer and runs `asr_engine.transcribe()` inside `asyncio.to_thread()`. For `<= 30s` clips, the `.wav` attachment is posted directly in Discord; for `> 30s` clips (e.g., 30-minute meeting mode), `.wav` + `.txt` are saved locally under `recordings/` and only the lightweight `.txt` transcript + truncated embed preview are sent to Discord.

### 3.3 Application Interface
* **Desktop Launcher GUI (`gui.py` + `LaunchBot.bat`):** Dark-slate `tkinter`/`ttk` interface (`920x620` min size) with masked `DISCORD_TOKEN` setup, duration (`30s`–`30m`), language (`en`/`id`/`auto`), and `Save Locally` settings written safely to `.env`, live status pill (`Stopped`, `Connecting...`, `Online (Idle)`, `Listening in VC`, `Transcribing...`, `Stopping...`), `Latest Captured Clip` panel, `Session Clip History`, and `System Log`.
* **Discord Text Commands:** `!join [duration]`, `!clip`, `!duration [sec|Xm]`, `!savelocal [on|off]`, `!lang [en|id|auto]`, `!leave`.
* *[Insert Screenshot: Desktop GUI (`gui.py`) & live Discord Embed + WAV/TXT attachment]*

---

## 4. Implementation

### 4.1 Development Environment & Tech Stack
* **OS:** Windows 11 (`Windows-11-10.0.26200-SP0`)
* **CPU / Hardware:** Intel x86_64 (`20` logical cores, CPU-only inference/training; `torch.cuda.is_available() == False`)
* **Python Runtime:** Python `3.12.10`
* **Key Libraries:** `discord.py >= 2.3.2`, `discord-ext-voice-recv >= 0.5.0`, `davey >= 0.1.7`, `pynacl >= 1.5.0`, `torch 2.14.1+cpu`, `onnxruntime 1.31.0`, `onnx 1.23.2`, `onnxscript 0.7.2`, `faster-whisper 1.2.1`, `scipy 1.18.1`, `numpy 2.5.4`, `jiwer 4.0.0`, `sounddevice 0.5.6`, `pytest 9.1.1`.

### 4.2 Module Breakdown
| Module | Responsibility |
|---|---|
| `audio_sink.py` | `SynchronizedRollingSink` 48 kHz $\rightarrow$ 16 kHz decimation, `np.tanh` mixing, live-resizable `set_buffer_seconds()` ring buffer, 100 ms chunk callback |
| `download_model.py` | Downloads `melspectrogram.onnx`, `embedding_model.onnx`, and `public_negative_features.npy` |
| `wakeword_features.py` | Shared offline & streaming ONNX Mel/embedding extraction (`WakeWordFeatureExtractor`, `StreamingFeatureBuffer`) |
| `tools/record_dataset.py` | Interactive 16 kHz mono WAV recorder with playback (`p`), redo (`r`), resume, and AppleDouble-safe `--rebuild-manifest` |
| `train_wakeword.py` | Waveform augmentations, sliding-window negative extraction, 2-stage hard-negative mining, 5-Fold LOSO CV, ONNX export |
| `wakeword_metrics.py` | Accuracy, Precision, Recall, F1, FRR, FAR, ROC-AUC, and threshold calibration |
| `evaluate_wakeword.py` | Automated KWS evaluation across Baseline, E1–E5, threshold sweep, and error analysis |
| `keyword_spotter.py` | Real-time ONNX wake-word detector with patience confirmation and 8s cooldown |
| `asr_engine.py` | Local `faster-whisper` (`base`, `int8`) with Silero VAD and anti-hallucination settings |
| `main.py` | Discord bot, DAVE E2EE & `OpusError` PacketRouter patch, `--gui-managed` graceful offline shutdown, local-save/upload routing |
| `gui.py` & `LaunchBot.bat` | Dark-slate Tkinter desktop launcher, `.env` manager, live clip/log monitor, and Windows process-tree lifecycle handler |
| `evaluate_wer.py` | Quantitative ASR WER, S/D/I, latency, and RTF benchmark |

### 4.3 Key Technical Decisions & Bug Fixes
1. **DAVE E2EE & PacketRouter Resilience (`main.py`):** Patched `PacketDecoder._decode_packet` with `dave_session.decrypt` and `OpusError` suppression so encrypted or corrupted RTP packets do not produce static noise or crash the voice receiver thread.
2. **Eliminating Train/Inference Windowing Skew (`train_wakeword.py`):** Initial training on only centered negative windows caused live false alarms (`18.37 FP/hr`) on speech-onset transitions and unseen phrases. Extracting all sliding negative windows (`stride=2`), adding silence-onset transitions, incorporating `12,000` background windows + Stage-2 mining over `30,000` windows from `public_negative_features.npy`, and calibrating `patience_frames=3` reduced false alarms to `0.00 FP/hr` on group negatives and `0.31 FP/hr` on 3.21h unseen audio.
3. **Dataset Extraction & 2-Stage Cleaning (`data/wakeword/`):** Extracted 4 teammate archives (`fadh.zip`, `jason.zip`, `nasa.zip`, `ken.rar`), skipped `84` macOS `__MACOSX/._*.wav` metadata entries, and audited all `379` WAVs via format/RMS checks and `faster-whisper` transcription (`vad_filter=False` verification on low-RMS/ambiguous clips). Quarantined `2` defective positive clips into `data/wakeword/_quarantine/`:
   * `marco_positive_embedded_1794911764232_01_02.wav` (`rms=0.00709`, empty transcript `''` — no intelligible speech).
   * `jason_positive_isolated_1794925192628_05_01.wav` (`rms=0.08700`, `0.5s` slice RMS `[0.213, 0.0065, ...]` truncated at `t=0`, transcript `"That's"` only).
   * Retained `6` valid soft/far-field takes (`rms 0.00136–0.00199`) verified via `faster-whisper` to contain `"bot clip that"` variants.
4. **Graceful GUI Shutdown (`gui.py` + `main.py`):** Hard-killing with `taskkill /F` initially left the bot ghosted online/in voice until gateway timeout; adding `--gui-managed` stdin `"STOP"` handling with `vc.disconnect(force=True)`, `bot.change_presence(status=discord.Status.offline)`, and `bot.close()` ensures clean immediate disconnect.

---

## 5. Technical Experiment

### 5.1 Wake-Word Dataset & Experimental Design
* **Final Cleaned Dataset (`data/wakeword/metadata.json`):** `377` real 16 kHz 16-bit mono WAV clips (`179` positive, `198` negative) across **5 speakers**:
  * `fadh`: `84` clips (`40` pos, `44` neg)
  * `jason`: `83` clips (`39` pos, `44` neg)
  * `ken`: `42` clips (`20` pos, `22` neg — `takes=1`)
  * `marco`: `84` clips (`40` pos, `44` neg)
  * `nasa`: `84` clips (`40` pos, `44` neg)
* **Open-Set Background Pool (`public_negative_features.npy`):** `481,345` frames (`~10.7` hours) split strictly disjointly: `0%–60%` for training & Stage-2 mining (`12,000` + `30,000` windows), `60%–70%` for validation (`2,000` windows), and `70%–100%` (`144,404` frames $\approx 3.21$ hours) reserved strictly for **E5** testing.
* **Wake-Word Conditions:** Baseline (clean), **E1** (5-Fold Leave-One-Speaker-Out unseen speakers), **E2** (additive ambient noise at `20 dB`, `10 dB`, `5 dB` SNR), **E3** (gain `0.35x`/`1.40x`, speed `0.88x`/`1.12x`), **E4** (streaming 100 ms chunk latency & group negatives), and **E5** (`3.21`-hour unseen open-set stream).

### 5.2 Wake-Word Quantitative Results (`evaluation_wakeword_report.md`)
* **Calibrated Decision Threshold:** `0.890` (`patience_frames = 3`, `cooldown = 8.0 s`, `PyTorch/ONNX max diff = 0.000000`)
* **Streaming Mean Chunk Latency (100 ms chunk):** **`1.646 ms`** (P95: **`3.192 ms`**, RTF: **`0.0165x`**)
* **Group Negative Stream (E4):** `0` false triggers over `882.0s` (**`0.00 FP/hr`**)
* **Unseen Open-Set Stream (E5):** `1` false trigger over `3.21 hours` (**`0.31 FP/hr`**, window FAR **`0.004%`**)
* **Streaming Positive Recall (All 5 Speakers):** `171/179` (**`95.5%`** — `fadh`: `40/40`, `nasa`: `40/40`, `marco`: `39/40`, `jason`: `38/39`, `ken`: `14/20`)

| Experiment | Condition | Accuracy | Precision | Recall | F1 | FRR | FAR | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | Clean Speech | 100.0% | 100.0% | 100.0% | 1.000 | 0.0% | 0.0% | 1.000 |
| E2 (Noise) | `SNR_20dB` | 98.4% | 100.0% | 96.7% | 0.983 | 3.4% | 0.0% | 0.999 |
| E2 (Noise) | `SNR_10dB` | 90.7% | 100.0% | 80.5% | 0.892 | 19.6% | 0.0% | 0.997 |
| E2 (Noise) | `SNR_5dB` | 81.4% | 100.0% | 60.9% | 0.757 | 39.1% | 0.0% | 0.959 |
| E3 (Acoustic) | `Quiet_0.35x` | 100.0% | 100.0% | 100.0% | 1.000 | 0.0% | 0.0% | 1.000 |
| E3 (Acoustic) | `Loud_1.40x` | 100.0% | 100.0% | 100.0% | 1.000 | 0.0% | 0.0% | 1.000 |
| E3 (Acoustic) | `Slow_0.88x` | 96.5% | 99.4% | 93.3% | 0.963 | 6.7% | 0.5% | 0.999 |
| E3 (Acoustic) | `Fast_1.12x` | 98.7% | 100.0% | 97.2% | 0.986 | 2.8% | 0.0% | 1.000 |

#### E1 — 5-Fold Leave-One-Speaker-Out (LOSO) Results (`loso_results.json`)
* **Mean Unseen-Speaker Accuracy:** **`93.3%`** | **Mean F1:** **`0.925`** | **Mean FRR:** **`11.6%`** | **Mean FAR:** **`2.3%`** | **Mean ROC-AUC:** **`0.983`**

| Fold | Held-Out Speaker | Samples | Accuracy | F1 | FRR | FAR | ROC-AUC |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `fadh` | 84 | 98.8% | 0.987 | 2.5% | 0.0% | 1.000 |
| 2 | `jason` | 83 | 90.4% | 0.889 | 17.9% | 2.3% | 0.977 |
| 3 | `ken` | 42 | 95.2% | 0.947 | 10.0% | 0.0% | 0.998 |
| 4 | `marco` | 84 | 95.2% | 0.949 | 7.5% | 2.3% | 0.986 |
| 5 | `nasa` | 84 | 86.9% | 0.853 | 20.0% | 6.8% | 0.955 |

### 5.3 ASR Quantitative Results (`evaluation_report.md`)
Evaluated on 10 English meeting benchmark WAVs (`data/test_dataset/sample_01.wav`–`sample_10.wav`) using `faster-whisper` (`base`, `cpu`, `int8`):
* **Average Word Error Rate (WER):** **`4.90%`**
* **Average Inference Latency:** **`0.43 s`**
* **Real-Time Factor (RTF):** **`0.073x`** (`8/10` samples achieved `0.0%` WER)

#### ASR Error Analysis (PDF Section 14)
| Sample | Reference | System Output | S | D | I | WER | Observed Error Pattern |
|---|---|---|---:|---:|---:|---:|---|
| `sample_01`–`05`, `07`, `09`–`10` | *(8 meeting sentences)* | *(Exact match ignoring case/punctuation)* | 0 | 0 | 0 | 0.0% | Correct recognition |
| `sample_06` | `please ensure all team members document the agreed discussion points` | `Please ensure our team members document the agreed discussion points.` | 1 | 0 | 0 | 10.0% | Substitution (`"all"` $\rightarrow$ `"our"`): vowel/liquid phonetic similarity |
| `sample_08` | `the thirty second rolling audio buffer was frozen and saved successfully` | `The 30-second holding audio buffer was frozen and safe successfully.` | 3 | 1 | 0 | 36.4% | Number formatting (`"thirty second"` $\rightarrow$ `"30-second"` causing 1S+1D after punctuation removal) + consonant substitutions (`"rolling"` $\rightarrow$ `"holding"`, `"saved"` $\rightarrow$ `"safe"`) |

### 5.4 Automated Regression Suite
* `.\venv\Scripts\python.exe -m pytest tests/ -v`: **`28/28` passed** (`20.61 s`), covering `LocalASREngine`, `SynchronizedRollingSink` (including `set_buffer_seconds`), `WERBenchmarkEvaluator`, `KeywordSpotter` streaming patience/cooldown, `PacketDecoder` resilience, `gui.py` `.env`/status/shutdown helpers, `!duration`/`!savelocal` dispatch routing, and end-to-end training/ONNX export/evaluation.

---

## 6. User Testing *(Template Ready for Live Testing)*

> **[PENDING — Must be executed with $\ge 5$ real target users (`U1`–`U5`) per PDF Section 6 & 21.7. Do not fill in until real Discord testing sessions are completed.]**

### 6.1 Testing Protocol
* **Target Users:** `5` university students (`U1`–`U5`) participating in a simulated technical project discussion inside a Discord voice channel.
* **Tasks:**
  1. Launch or summon the bot with `!join` and discuss a sprint topic naturally for 2 minutes (including distractor words like `"paper clip"`).
  2. Speak **`"bot clip that"`** to capture a 30-second decision and verify the `.wav` playback and transcription in chat.
  3. Trigger `!clip` manually and test `!lang auto` / `!duration 5m` / `!savelocal on`.
* **Feedback Method:** 5-point Likert questionnaire (`1 = Poor` to `5 = Excellent`) + short post-session interview notes.

### 6.2 User Evaluation Data Table
| User | Ease of Use (1–5) | Responsiveness (1–5) | Wake-Word Accuracy (1–5) | Transcription Quality (1–5) | Overall Satisfaction (1–5) | Key Observation / Feedback |
|---|---:|---:|---:|---:|---:|---|
| `U1` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `U2` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `U3` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `U4` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `U5` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |

---

## 7. Discussion

### 7.1 System Strengths
* **100% Local & Privacy-Preserving:** Zero external speech API calls; audio resides strictly in RAM except for triggered local saves under `recordings/` or Discord WAV attachments (`<= 30s`).
* **Real-Time Wake-Word Efficiency:** `1.646 ms` per 100 ms chunk (`0.0165x` RTF) leaves ample CPU headroom for `faster-whisper` (`0.43 s` average latency, `0.073x` RTF).
* **Speaker-Independent Generalization (E1 LOSO):** Trained across 5 diverse speakers (`377` clips), the model achieves **`93.3%` mean unseen-speaker accuracy** (`0.983` mean ROC-AUC) without needing a GPU.
* **Hard-Negative & Open-Set Reliability:** Combining sliding-window negative training, Stage-2 hard-negative mining over `30,000` background windows, and `patience_frames=3` kept false triggers at **`0.00 FP/hr`** across `882.0s` of group hard negatives and **`0.31 FP/hr`** (`1` trigger over `3.21 hours`) on unseen audio.

### 7.2 System Weaknesses & Limitations
* **Per-Speaker Recall Variation:** In LOSO and streaming recall, speakers with lower recording volume (`nasa` Fold 5: `86.9%` unseen acc) or fewer takes (`ken`: `14/20` = `70.0%` streaming recall at strict `threshold=0.890, patience=3`) show more missed triggers than `fadh` (`40/40`) or `marco` (`39/40`).
* **Severe Noise Sensitivity (`5 dB SNR`):** Wake-word recall drops to `60.9%` under `5 dB SNR` noise (though precision remains `100.0%` with `0.0%` FAR).
* **ASR Spoken-Number Normalization:** `WER` calculation penalizes legitimate numeric formatting (`"thirty second"` $\rightarrow$ `"30-second"`) unless number normalization is applied before `jiwer`.

### 7.3 Combined Interpretation & Improvement Plan
* Increasing `ken`'s training takes from `takes=1` (`20` pos) to `takes=2` (`40` pos) and slightly loosening `threshold` (`0.80` vs `0.89`) or `patience_frames` if needed during live `U1`–`U5` user testing would raise streaming recall while preserving near-zero false alarms (`0.0%` FAR at `0.80` in the threshold sweep).
* Combining the quantitative results above with `U1`–`U5` live user feedback in Section 6 will complete final validation.

---

## 8. Conclusion
This project delivers an end-to-end, offline Discord voice clipper and desktop launcher combining continuous local wake-word detection (`"bot clip that"`) with configurable retroactive WAV capture (`10s`–`60m`, default `30s`) and local `faster-whisper` transcription. Training a custom PyTorch BiGRU-Attention ONNX classifier across a cleaned 5-speaker group dataset (`377` clips) with sliding negatives and open-set hard-negative mining achieved `100.0%` baseline accuracy, `93.3%` mean unseen-speaker accuracy across 5-Fold LOSO (`0.983` ROC-AUC), `1.646 ms` mean streaming chunk latency, and `0.31 FP/hr` across `3.21 hours` of unseen speech/music/noise, alongside a `4.90%` ASR WER (`0.43 s` latency) and `28/28` passing automated tests. Conducting the 5-user live Discord evaluation (`Section 6`) and inserting live screenshots will finalize full academic submission.

---

## Appendix A: AI Usage Log & Declaration (PDF Section 21.2 & 21.8)

Full chronological log is maintained in [AI_USAGE_LOG.md](file:///d:/dev/discord-voice-clipper/AI_USAGE_LOG.md) (23 documented entries). Key milestones from the trainable wake-word, GUI, and 5-speaker LOSO overhaul:

| No | Date | AI Tool | Purpose & Prompt Summary | Output Used | Student Verification |
|---:|---|---|---|---|---|
| 14–15 | 2026-11-17 | Antigravity | Selected CPU-friendly Option B (`melspectrogram` + `embedding_model` + BiGRU ONNX) and built dataset/train/eval/KWS modules | `implementation_plan.md`, `download_model.py`, `wakeword_features.py`, `tools/record_dataset.py`, `train_wakeword.py`, `evaluate_wakeword.py`, `keyword_spotter.py` | Verified ONNX backbone downloads, streaming vs offline mel equivalence (`0.000000` diff), and `pytest` |
| 16–18 | 2026-11-17 | Antigravity | Diagnosed live Discord false positives; added sliding negative windows + 10.7h public negative mining + E5 benchmark | `train_wakeword.py`, `evaluate_wakeword.py`, `wakeword_metrics.py` | Recorded 85 clips, ran retraining & evaluation (`0.00 FP/hr` on `3.21h` E5 on single-speaker prototype) |
| 19–21 | 2026-11-17 | Antigravity | Added configurable duration (`10s`–`60m`), local `recordings/` save, `gui.py` + `LaunchBot.bat`, and graceful `--gui-managed` offline shutdown | `audio_sink.py`, `main.py`, `gui.py`, `LaunchBot.bat`, `tests/test_gui_config.py`, `README.md` | Verified live Discord `--gui-managed` stop (`Exit code: 0`) and `pytest` (`28/28` passed) |
| 22–23 | 2026-11-27 | Antigravity | Extracted 4 teammate archives, audited 379 WAVs with `faster-whisper`, quarantined 2 defective clips, and ran 5-Fold LOSO training & evaluation | `tools/record_dataset.py`, `data/wakeword/_quarantine/`, `loso_results.json`, `bot_clip_that.onnx`, `evaluation_wakeword_report.md`, `TECHNICAL_REPORT.md` | Verified `377` clean clips, `93.3%` LOSO mean acc (`0.983` AUC), `0.31 FP/hr` (`3.21h` E5), `95.5%` streaming recall, and `28/28` pytest |

### AI Usage Declaration
> I acknowledge that AI tools were used during the development of this project. I have disclosed the relevant AI tools and their purposes in the AI Usage Log. I remain responsible for the correctness of the application, experimental results, analysis, user testing, and conclusions presented in this report.
