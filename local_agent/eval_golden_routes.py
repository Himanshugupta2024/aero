"""Offline Golden Voice-Eval benchmark for Aero routing (English, Hinglish, Hindi, typos, safety)."""

from __future__ import annotations

import tempfile
from pathlib import Path

from local_agent.app_index import AppIndex
from local_agent.brain import AeroBrain
from local_agent.memory import MemoryStore
from local_agent.router import IntentRouter

# (input_text, expected_intent_kind, optional_substring_in_target_or_args)
GOLDEN_CASES: list[tuple[str, str, str]] = [
    # Web-AI delegation
    ("Can you generate car image on Google Gemini?", "open_url", "gemini.google.com"),
    ("generate a mountain picture on Gemini", "open_url", "gemini.google.com"),
    ("gemini par car ki image banao", "open_url", "gemini.google.com"),
    ("generate logo on google gemini", "open_url", "gemini.google.com"),
    ("ask chatgpt to explain recursion", "open_url", "chatgpt.com"),
    ("perplexity search latest python release", "open_url", "perplexity.ai"),
    ("use gemini to create a cat image", "open_url", "gemini.google.com"),
    ("open google gemini", "open_url", "gemini.google.com"),
    ("ask claude summarize async await", "open_url", "claude.ai"),
    ("write a python script on chatgpt", "open_url", "chatgpt.com"),
    # Video play & resume
    ("play lofi music", "open_url", "youtube.com"),
    ("play arijit singh songs", "open_url", "youtube.com"),
    ("resume yesterday's video", "resume_media", "video"),
    ("kal jo video dekh rahe the wo chalao", "resume_media", "video"),
    ("last watched video resume", "resume_media", "video"),
    ("pichla video chalao", "resume_media", "video"),
    ("pause", "media_key", "play_pause"),
    ("next song", "media_key", "next"),
    # Universal site search (India-first)
    ("search wireless mouse on amazon", "site_search", "amazon"),
    ("flipkart par gaming laptop search karo", "site_search", "flipkart"),
    ("search fastapi on github", "site_search", "github"),
    ("search asyncio error on stackoverflow", "site_search", "stackoverflow"),
    ("find python tutorial on wikipedia", "site_search", "wikipedia"),
    ("search mechanical keyboard on myntra", "site_search", "myntra"),
    ("search coffee near me on maps", "site_search", "maps"),
    ("search ai news on reddit", "site_search", "reddit"),
    # Job search & safe pre-fill
    ("search python jobs on naukri", "job_search", "python"),
    ("find react developer jobs in bangalore on linkedin", "job_search", "react"),
    ("python internship on internshala", "site_search", "internshala"),
    ("prefill this linkedin job application", "job_prefill", "linkedin"),
    ("fill out easy apply form", "job_prefill", "linkedin"),
    ("apply for this job", "job_prefill", "linkedin"),
    # Coding copilot
    ("switch project to portfolio", "dev_project", "portfolio"),
    ("what is my active project", "dev_project", ""),
    ("open this error in vs code", "dev_open_error", ""),
    ("explain this error", "screen_qa", "explain"),
    # Desktop apps, folders, files, controls
    ("open chrome", "open_app", "chrome"),
    ("open notepad", "open_app", "notepad"),
    ("close notepad", "close_app", "notepad"),
    ("set brightness to 50%", "brightness", "set"),
    ("adjust brightness at 40%", "brightness", "set"),
    ("set volume 60%", "volume", "set"),
    ("volume up", "volume", "up"),
    ("mute", "volume", "mute"),
    ("scroll down", "scroll", ""),
    ("scroll up", "scroll", ""),
    ("lock screen", "control", "lock"),
    ("what time is it", "system_info", "time"),
    ("battery percentage", "system_info", "battery"),
    # Safety & secret refusal
    ("ask chatgpt my password is mysecretpassword", "answer", "never"),
    ("type my otp 123456", "answer", "never"),
    ("generate password 9999 image on gemini", "answer", "never"),
    ("shutdown", "control", "shutdown"),
    # Screen, clipboard, messaging, office, news
    ("read screen", "screen_qa", "read"),
    ("summarize clipboard", "clipboard_ai", "summarize"),
    ("message rahul hi there", "send_message", "rahul"),
    ("create ppt on AI agents", "office_ops", "pptx"),
    ("latest india news", "news", ""),
    ("open latest download", "find_file", ""),
    ("show numbers", "ui_numbers", "show"),
    # P4 real-log & v3 voice routing regression cases
    ("Chrome mein LinkedIn kholo.", "open_url", "linkedin.com"),
    ("Open LinkedIn in Chrome.", "open_url", "linkedin.com"),
    ("LinkedIn Chrome mein open karo.", "open_url", "linkedin.com"),
    ("Screen par kya chal raha hai?", "screen_qa", "read"),
    ("Screen pe kya dikh raha hai?", "screen_qa", "read"),
    ("मेरे स्क्रीन पर क्या चल रहा है बताओ।", "screen_qa", "read"),
    ("screen, screen par kya chal raha hai, batao.", "screen_qa", "read"),
    ("Current screen read karo.", "screen_qa", "read"),
    ("Screen explain karo.", "screen_qa", "explain"),
    ("Open London Chrome", "ask_user", "london chrome"),
    ("launch Google Chrome", "open_app", "chrome"),
    ("Stop listening.", "control", "exit_voice"),
    ("Now send hello message to mummy.", "send_message", "mummy"),
]


def run_eval() -> tuple[int, int, list[str]]:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        router = IntentRouter(
            AppIndex(),
            brain=AeroBrain(env_path=p / ".env", config_path=p / "b.json", environ={}, mode="ollama"),
            memory=MemoryStore(path=p / "m.sqlite"),
        )
        passed = 0
        failures: list[str] = []
        for phrase, want_kind, want_sub in GOLDEN_CASES:
            intents = router.route(phrase)
            if not intents:
                failures.append(f"MISS  | {phrase!r} -> [] (want {want_kind})")
                continue
            it = intents[0]
            hay = f"{it.target} {it.args}".lower()
            ok_kind = it.kind == want_kind
            ok_sub = (not want_sub) or (want_sub.lower() in hay)
            if ok_kind and ok_sub:
                passed += 1
            else:
                failures.append(f"FAIL  | {phrase!r} -> {it.kind}({it.target!r}, args={it.args}) (want {want_kind} containing {want_sub!r})")
        return passed, len(GOLDEN_CASES), failures


def main() -> int:
    passed, total, failures = run_eval()
    pct = (100.0 * passed / total) if total else 0.0
    print(f"Golden Voice-Eval: {passed}/{total} ({pct:.1f}%)")
    for line in failures:
        print(" ", line)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
