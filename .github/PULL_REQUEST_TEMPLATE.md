## Summary
<!-- What changed and why? -->

## Type of Change
- [ ] Bug fix
- [ ] New feature / skill
- [ ] Hindi / Hinglish routing improvement
- [ ] Docs / CI / tooling

## Checklist
- [ ] No API keys, `.env`, personal emails, phone numbers, local paths, or resume files included.
- [ ] Safety gates preserved (no auto-send messages/emails, no auto-submit jobs, `is_sensitive_window()` before cloud OCR/screenshots, `ask_user` non-executable).
- [ ] Verified locally:
  - `python -m local_agent.cli replay --json`
  - `python -m local_agent.eval_suite --json`
  - Relevant `python -m unittest ...` tests
