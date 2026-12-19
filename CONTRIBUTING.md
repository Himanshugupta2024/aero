# Contributing to Aero

Thanks for helping improve **Aero**! Contributions of bug fixes, Hindi/Hinglish routing phrases, MCP adapters, docs, and tests are all welcome.

## Local Setup

```powershell
git clone https://github.com/Himanshugupta2024/aero.git
cd aero
.\install.ps1 -WithOffice
```

## Before Opening a Pull Request

1. **Keep personal data & secrets out of Git:**
   - Never commit `.env`, API keys, emails, phone numbers, resumes, SQLite databases, logs, or machine-specific paths (`C:\Users\...`, `E:\Downloads\...`).
   - Use `user.example.json` / `local_agent/user_config.py` for any user-specific settings.
   - Use clearly synthetic test keys (e.g., `gsk_DummyTestKey...`) only when testing secret redaction.

2. **Preserve safety guarantees:**
   - Never bypass human confirmation for sending messages/emails, submitting job applications, deleting files, or running destructive commands.
   - Always check `is_sensitive_window()` before sending screenshot/OCR content to cloud providers.
   - Treat `ask_user` as non-executable clarification metadata.
   - Fence visible screen and web text as untrusted data.

3. **Run local checks:**
   ```powershell
   $env:PYTHONUTF8 = "1"
   python -m local_agent.cli replay --json
   python -m local_agent.eval_suite --json
   python -m unittest discover -s local_agent -p "test_*.py"
   ```

## Good First Contributions
- Adding English / Hindi / Hinglish intent aliases with regression tests in `local_agent/hinglish_regression.json`.
- Expanding MCP server templates in `mcp.example.json`.
- Improving Windows microphone diagnostics and offline Ollama/Whisper setup docs.
- Tightening test isolation so every test runs cleanly in CI without live hardware or external credentials.
