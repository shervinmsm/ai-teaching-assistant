# Development Log: ClassroomAI

## Overview of Completed Development Phases

### Phase 1 – Core Project Skeleton & Audio Capture (`audio/capture.py`, `audio/manager.py`, `audio/devices.py`)
- **Implemented**: Sounddevice-based audio capture supporting configurable input/output devices, sample rates, device enumeration, and thread-safe chunk callbacks.
- **Tests Performed**: Verified input device selection, callback fan-out, and queue distribution.

### Phase 2 – Audio Routing & VoiceMeeter Integration (`audio/playback.py`)
- **Implemented**: Audio output manager and playback streaming designed to route assistant speech through virtual audio outputs (such as VoiceMeeter virtual inputs) to integrate with platforms like Google Meet.
- **Tests Performed**: Verified device output selection, chunk queueing, and level monitoring.

### Phase 3 – Speech-to-Text Transcription (`audio/transcription.py`, `audio/transcription_whisper.py`)
- **Implemented**: Real-time streaming transcription using Gemini Live API (`gemini-2.5-flash` / live sessions) supporting English and Persian, bounded transcript buffering (`TranscriptBuffer`), and offline Whisper fallback.
- **Tests Performed**: Verified streaming transcription events, language detection, RTL layout handling for Persian/mixed text, and robust error recovery.

### Phase 4 – Local Knowledge Base & PDF Indexing (`knowledge/`)
- **Implemented**: PDF reading with PyMuPDF, SQLite-backed document caching (`data/document_cache.db`), text chunking, TF-IDF / embedding search (`knowledge/search.py`), and Gemini vision analysis for scanned PDF pages (`knowledge/vision.py`).
- **Tests Performed**: Verified document scanning, page progress reporting, passage matching, and citation generation.

### Phase 5 – Gemini Assistant Q&A (`ai/assistant.py`, `ai/gemini.py`, `ai/context.py`, `ai/instructions.py`)
- **Implemented**: Background Q&A worker combining recent lecture transcript context, local PDF search passages, and system instructions to produce verified answers with source citations.
- **Tests Performed**: Verified assistant question submission, conversational history management, reference resolving, and error handling.

### Phase 6 – Local Wake-Word Detection (`audio/wake_word.py`)
- **Implemented**: Offline Vosk-based wake-word detection for the phrase "Gemini, speak." operating on the shared audio capture subscriber queue, plus Voice Activity Detection (VAD) for question capture. Added manual activation fallback and enable/disable controls.
- **Tests Performed**: Verified exact wake phrase detection, cooldown suppression, VAD silence timeout behavior, and graceful recovery on microphone disconnection.

### Phase 7 – Complete Voice Interaction, Text-to-Speech, & Google Meet Integration (`ai/speech.py`, `networking/gemini_proxy.py`, `interface/window.py`)
- **Implemented**:
  - Gemini text-to-speech generation (`GeminiSpeechService`) streaming audio chunks to virtual outputs.
  - Complete voice conversation lifecycle (Idle/Wake-Listening $\rightarrow$ Question-Listening $\rightarrow$ Transcribing $\rightarrow$ Thinking $\rightarrow$ Speaking $\rightarrow$ Idle).
  - SOCKS5 proxy configuration and routing (`networking/gemini_proxy.py`).
  - Performance diagnostics instrumentation and UI monitoring panel (`diagnostics/performance.py`).
  - Turn-based interruption and stale-result cancellation across transcription, assistant Q&A, and TTS playback.

## Test Results
- All unit test suites in `tests/` (`test_wake_word.py`, `test_window_layout.py`, `test_speech.py`, `test_assistant.py`, `test_transcription.py`, `test_knowledge.py`, `test_performance_diagnostics.py`, `test_gemini_proxy.py`) pass cleanly.
- Static analysis via Pylance reports zero errors or signature mismatches across modified codebases.

## Known Issues and Unfinished Work
- **Network Dependency**: Live Gemini transcription, assistant Q&A, and TTS streaming require active internet connectivity and valid Gemini API credentials in `.env`.
- **Audio Device Locking**: On Windows, certain exclusive WASAPI/DirectSound device bindings can occasionally require manual device refreshing if audio hardware is disconnected during active streaming.
