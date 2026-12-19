# GitHub Copilot Instructions for ClassroomAI

## Mandatory Rules for Future Coding Agents

1. **Read Documentation First**: Before making any code changes or planning new features, you MUST read the project handover documentation in [PROJECT_CONTEXT.md](./PROJECT_CONTEXT.md), [ARCHITECTURE.md](./ARCHITECTURE.md), [DEVELOPMENT_LOG.md](./DEVELOPMENT_LOG.md), and [NEXT_TASK.md](./NEXT_TASK.md).
2. **Preserve Existing Functionality**: Do not remove, disable, or modify existing working features (Phases 1–7) unless explicitly requested by the user prompt.
3. **Work Incrementally and Test**: Make precise, surgical changes. Always run the relevant unit test suites in `tests/` before and after modifying code to verify behavior.
4. **Never Modify Unrelated Components**: Do not touch independent modules (such as PDF scanning, performance diagnostics, or SOCKS5 proxy routing) when implementing changes in another subsystem.
5. **Protect Sensitive Information**: Never hardcode API keys, passwords, credentials, or secrets, and never commit `.env` or sensitive diagnostic logs.
6. **Use Existing Ecosystem**: Reuse existing architectural patterns (PySide6 signals/slots, background worker threads with `ThreadPoolExecutor`, shared audio capture fan-out queues, and turn-ID generation counters).
