# Architecture: ClassroomAI

## System Overview
ClassroomAI follows a modular architecture adhering to separation of concerns. The application is centered around `MainWindow` (`interface/window.py`), which coordinates background worker services via Qt signals and slots while keeping the GUI thread fully responsive.

---

## Component Details

### 1. Audio Pipeline & Capture Fan-Out (`audio/capture.py`, `audio/manager.py`)
- **`AudioCapture`**: Interfaces with `sounddevice` to capture microphone input at configured sample rates (e.g. 16,000 Hz).
- **`AudioManager`**: Manages start/stop lifecycle of input streams and provides a fan-out subscriber architecture (`subscribe_capture_chunks`). It publishes captured audio chunks concurrently to multiple subscriber queues (such as transcription, wake-word detection, and level meters) without opening competing microphone streams.

### 2. Local Wake-Word Detection & VAD (`audio/wake_word.py`)
- **`WakeWordService`**: Runs a background worker thread processing audio chunks from the shared capture subscriber queue.
- The GUI enables local wake-word detection by default after a microphone is discovered. Users can still disable it from the Local wake word section.
- **`LocalWakeWordDetector`**: Uses Vosk offline speech recognition to detect the exact wake phrase `"Gemini, speak."` with built-in cooldown suppression.
- **`QuestionVoiceActivityDetector`**: Once activated, monitors RMS levels and speech timing to capture a bounded user question until sustained silence (configurable timeout, default 1.2s) or max duration is reached.

### 3. Speech-to-Text Transcription (`audio/transcription.py`)
- **`TranscriptionService`**: Manages streaming audio to the Gemini Live API (`gemini-2.5-flash`) for real-time lecture transcription.
- **`TranscriptBuffer`**: Maintains a thread-safe, age-bounded and segment-bounded history of finalized lecture transcript segments.
- **`transcribe_question`**: Submits VAD-delimited question audio to Gemini Live in a background thread to obtain user question text.

### 4. Knowledge Base & PDF Indexing (`knowledge/`)
- **`DocumentLibrary` & `DocumentIndexer`**: Scans the `documents/` directory, extracts text using PyMuPDF (`pdf_reader.py`), processes scanned pages via Gemini vision (`vision.py`), caches chunks in a local SQLite database (`database.py`), and indexes passages for fast similarity search (`search.py`).

### 5. Gemini Assistant & Context (`ai/`)
- **`AssistantService`**: Background worker coordinating local document search and Gemini Q&A (`ai/assistant.py`).
- **`build_assistant_context`** (`ai/context.py`): Combines recent lecture transcript segments, top PDF passage matches, conversation history, language selection, and system instructions (`ai/instructions.py`) into a structured prompt for Gemini.

### 6. Text-to-Speech (`ai/speech.py`)
- **`GeminiSpeechService`**: Sends assistant answers to Gemini's speech generation API (`gemini-2.5-flash` / TTS models), streaming PCM audio chunks back to the GUI.
- **`PlaybackService` / `AudioManager`**: Streams generated speech PCM samples to the selected virtual audio output (e.g. VoiceMeeter Input) so downstream applications like Google Meet receive the assistant's voice.

### 7. Networking & SOCKS5 Proxy (`networking/gemini_proxy.py`)
- **`Socks5ProxySettings` & `configure_socks5_proxy`**: Configures global httpx / asyncio SOCKS5 proxy routing with optional username and password authentication. Credentials are securely stored via system keyring where available.

### 8. Performance Diagnostics (`diagnostics/performance.py`)
- **`PerformanceDiagnostics`**: Tracks queue depths, latencies, CPU/memory usage, and task execution durations in background monitoring, writing periodic summaries to `data/performance.log` and displaying real-time metrics in the GUI diagnostics panel.

### 9. GUI & Turn Interruption (`interface/window.py`)
- **`MainWindow`**: PySide6 user interface incorporating capture controls, document library status, live transcription view, assistant Q&A chat, wake-word settings, audio device selectors, and voice interaction state badges.
- **Persistent assistant preferences**: The PDF-context checkbox is stored per Windows user through Qt `QSettings`, so its enabled or disabled state is restored on restart.
- **Unified conversation area**: `transcription_view` and `assistant_conversation_view` reference the same scrollable text widget. Lecture transcript entries are labeled `Lecture`, typed or voice questions are labeled `Question`, and Gemini responses are labeled `Gemini`.
- **Collapsible settings**: `_make_collapsible_section` wraps the single `Settings` container in an expandable `QToolButton`. The conversation remains expanded and receives the available vertical space; Settings starts collapsed and contains audio devices, wake-word controls, documents, API preferences, and diagnostics.
- **Turn Interruption Lifecycle**: Voice turns use incrementing turn IDs (`turn_id`) and generation counters. Starting a new turn, clicking stop, or saying the wake word during processing automatically cancels in-flight background futures and discards stale transcription, assistant, or TTS callbacks.
