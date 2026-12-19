# Project Context: ClassroomAI

## Purpose and Goals
ClassroomAI is a desktop AI teaching assistant application built with Python and PySide6. It is designed to run on a local machine (such as a lecture laptop) connected to an audio capture device (or virtual audio routing like VoiceMeeter) to assist instructors and students by:
- Capturing live lecture audio.
- Transcribing speech in real time (supporting English and Persian, using Gemini Live API).
- Indexing and searching local PDF lecture materials/textbooks.
- Answering questions using retrieved PDF passages and lecture context via Google Gemini models.
- Generating natural speech responses (TTS) and routing them through virtual audio outputs (e.g., to Google Meet or VoiceMeeter).
- Providing local wake-word detection ("Gemini, speak.") so the user can interact entirely hands-free.

## Technology Stack
- **Language**: Python 3.11+
- **GUI Framework**: PySide6 (Qt for Python), custom styled with a clean light-mode UI, responsive layout, status indicators, and embedded diagnostics panels.
- **AI & API**: Google GenAI SDK (`google-genai>=3.0.0`), supporting Gemini models for transcription, question answering, document vision analysis, and text-to-speech.
- **Audio Processing**: `sounddevice`, `numpy`, `scipy`, `vosk` (for local offline wake-word detection), and `faster-whisper`.
- **Document Processing**: PyMuPDF (`fitz`), custom SQLite-backed document chunking and indexing cache (`data/document_cache.db`), and TF-IDF/embedding search.
- **Networking & Proxy**: `httpx[socks]`, `python-socks[asyncio]`, supporting optional SOCKS5 proxy routing with authenticated credentials.
- **Testing & Tooling**: Python `unittest`, `unittest.mock`, Pylance code intelligence, and performance logging (`data/performance.log`).

## Current Project Structure
```
ClassroomAI/
│
├── app.py                 # Main application entry point
├── config.py              # Centralized settings and constants
├── requirements.txt       # Python dependency manifest
├── .env                   # Gemini API key (never commit)
├── .gitignore
│
├── audio/
│   ├── __init__.py
│   ├── capture.py         # Capture microphone/audio stream
│   ├── devices.py         # Audio device enumeration
│   ├── manager.py         # Unified audio manager & fan-out queues
│   ├── playback.py        # Audio output streaming & VoiceMeeter integration
│   ├── transcription.py   # Gemini Live audio streaming transcription
│   ├── transcription_whisper.py # Offline Whisper fallback transcription
│   └── wake_word.py       # Vosk local wake-word detection & question VAD
│
├── knowledge/
│   ├── __init__.py
│   ├── database.py        # SQLite document cache management
│   ├── indexer.py         # PDF text/vision chunking and indexing
│   ├── manager.py         # Document library coordinator
│   ├── pdf_reader.py      # PDF document reading (PyMuPDF)
│   ├── search.py          # Passage search and relevance scoring
│   └── vision.py          # Gemini vision analysis for scanned PDF pages
│
├── ai/
│   ├── __init__.py
│   ├── assistant.py       # Gemini Q&A with lecture context & PDF citations
│   ├── context.py         # Lecture transcript and conversation formatting
│   ├── gemini.py          # Gemini connection factory and client wrappers
│   ├── instructions.py    # AI system personality and response rules
│   └── speech.py          # Gemini text-to-speech generation and streaming
│
├── interface/
│   └── window.py          # Main PySide6 application window and UI controller
│
├── diagnostics/
│   └── performance.py     # Lightweight performance monitoring & metrics
│
├── networking/
│   └── gemini_proxy.py    # SOCKS5 proxy configuration and routing
│
├── documents/
│   ├── document1.pdf      # Sample textbook 1
│   └── document2.pdf      # Sample textbook 2
│
└── tests/                 # Comprehensive unit test suites
```

## Major Design Decisions and Constraints
1. **Shared Single Audio Stream**: All audio consumers (transcription, wake-word detection, level meters) subscribe to a single `AudioManager` capture stream via thread-safe queues. This eliminates competing microphone streams and audio conflicts.
2. **Off-GUI-Thread Processing**: All network requests (Gemini Live API, TTS generation, PDF vision extraction) and heavy background tasks run in background worker threads or thread pools (`ThreadPoolExecutor`), communicating back to the GUI exclusively through Qt signals to maintain UI responsiveness.
3. **Local Wake-Word Detection**: Wake-word detection ("Gemini, speak.") uses local offline Vosk recognition combined with local Root Mean Square (RMS) Voice Activity Detection (VAD) for question capture. Gemini API is never called for wake-word detection.
4. **Turn Interruption and Stale-Result Rejection**: Voice turns carry incremental turn IDs and generation counters. Starting a new turn or interrupting an in-flight response cancels pending background futures and drops outdated transcription, assistant, or TTS callbacks.
5. **Configurable SOCKS5 Proxy**: Optional SOCKS5 proxy support allows routing all outbound Gemini and API connections through specified proxy hosts, ports, and credentials with masked passwords.
6. **Strict Security**: API keys and credentials are strictly loaded via `.env` or system keyring and are never logged or committed.
