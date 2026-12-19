# Next Task: Wake-Word Interruption During Processing

## Current Status & Problem Statement
ClassroomAI supports continuous wake-word detection ("Gemini, speak.") during ordinary lecture transcription. However, when a user asks a question and Gemini is actively processing the answer or generating speech, subsequent wake-word utterances should instantly interrupt the active turn and start a new question capture immediately without waiting for the previous response to finish.

## Previous Investigation Findings
1. **Audio Routing**: Ordinary lecture transcription and wake-word detection successfully run concurrently because both subscribe to independent queues fed by the same underlying audio capture stream (`AudioManager`).
2. **Turn Isolation**: Turn identifiers (`turn_id`) and generation counters successfully prevent stale transcription, assistant replies, or TTS chunks from replacing newer turns.
3. **Interruption Flow**: The framework supports cancelling pending background tasks and restarting question capture, but robust testing of rapid consecutive wake-word interruptions during active AI thinking/speaking states requires ongoing verification.

## Intended Behavior
1. **Continuous Monitoring**: Wake-word detection remains active while lecture transcription, question transcription, Gemini answering, and background tasks run.
2. **Immediate Interruption**: If the user says "Gemini, speak." while Gemini is processing a question or speaking an answer:
   - Cancel the previous turn's pending background work (transcription, assistant request, TTS generation, audio playback).
   - Immediately discard outdated results.
   - Begin capturing the new question right away.
3. **TTS Suppression**: Wake-word detection remains suppressed during assistant speech playback to prevent self-triggering, and automatically resumes once playback completes or is stopped.

## Implementation Requirements & Testing Steps
1. **Verify State Machine**: Ensure turn transitions between `QUESTION_LISTENING`, `TRANSCRIBING`, `THINKING`, `SPEAKING`, and `WAKE_WORD_LISTENING` are thread-safe and prevent overlapping question captures.
2. **Run Regression Suites**:
   - Run wake-word interruption tests: `python -m unittest discover -s tests -p test_wake_word.py`
   - Run GUI voice-turn tests: `python -m unittest discover -s tests -p test_window_layout.py`
3. **Validate Audio Separation**: Confirm no competing microphone streams or duplicate wake workers are created during interruption.
