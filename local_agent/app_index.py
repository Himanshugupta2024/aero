"""Windows installed application and website resolver with Whisper typo normalization."""

from __future__ import annotations

import difflib
import json
import os
import re
import shutil
from pathlib import Path

from .models import AppEntry

_UNSAFE_SHORTCUT_WORDS = (
    "uninstall",
    "remove",
    "reset",
    "repair",
    "documentation",
    "release notes",
    "manual",
    "website",
    "help",
    "readme",
    "troubleshooter",
)

# Common Whisper / Hinglish mis-transcriptions -> canonical app name.
APP_ALIASES: dict[str, str] = {
    "node pad": "notepad",
    "nodepad": "notepad",
    "note pad": "notepad",
    "not pad": "notepad",
    "notpad": "notepad",
    "notebad": "notepad",
    "note bad": "notepad",
    "node bad": "notepad",
    "notepads": "notepad",
    "nodepads": "notepad",
    "note pads": "notepad",
    "node pads": "notepad",
    "windows notepad": "notepad",
    "text editor": "notepad",
    "chrome": "google chrome",
    "chrome browser": "google chrome",
    "crome": "google chrome",
    "chrom": "google chrome",
    "krome": "google chrome",
    "khrom": "google chrome",
    "cro": "google chrome",
    "crow": "google chrome",
    "opencro": "google chrome",
    "opencrow": "google chrome",
    "google chrome browser": "google chrome",
    "google crome": "google chrome",
    "google chrom": "google chrome",
    "google krome": "google chrome",
    "bravebrowser": "brave",
    "brave-browser": "brave",
    "edge": "microsoft edge",
    "msedge": "microsoft edge",
    "ms edge": "microsoft edge",
    "edge browser": "microsoft edge",
    "edgebrowser": "microsoft edge",
    "mozilla": "firefox",
    "mozilla firefox": "firefox",
    "firefoxbrowser": "firefox",
    "fire fox": "firefox",
    "youtubemusic": "youtube music",
    "vs code": "visual studio code",
    "v s code": "visual studio code",
    "vscode": "visual studio code",
    "code": "visual studio code",
    "calc": "calculator",
    "calci": "calculator",
    "calcy": "calculator",
    "calk": "calculator",
    "calculator": "calculator",
    "calculater": "calculator",
    "calculators": "calculator",
    "windows calculator": "calculator",
    "files": "file explorer",
    "files explorer": "file explorer",
    "file explore": "file explorer",
    "file manager": "file explorer",
    "file browser": "file explorer",
    "windows explorer": "file explorer",
    "explorer": "file explorer",
    "my computer": "file explorer",
    "my files": "file explorer",
    "this pc": "file explorer",
    "folder": "file explorer",
    "folders": "file explorer",
    "terminal": "windows terminal",
    "wt": "windows terminal",
    "cmd": "command prompt",
    "cmd prompt": "command prompt",
    "command line": "command prompt",
    "dos prompt": "command prompt",
    "powershell": "windows powershell",
    "power shell": "windows powershell",
    "paint": "mspaint",
    "ms paint": "mspaint",
    "microsoft paint": "mspaint",
    "vlc": "vlc media player",
    "vlc player": "vlc media player",
    "blc": "vlc media player",
    "blc player": "vlc media player",
    "word": "word",
    "ms word": "word",
    "excel": "excel",
    "ms excel": "excel",
    "powerpoint": "powerpoint",
    "power point": "powerpoint",
    "ms powerpoint": "powerpoint",
    "task manager": "task manager",
    "taskmanager": "task manager",
    "taskmgr": "task manager",
    "task mgr": "task manager",
    "controlpanel": "control panel",
    "settings": "ms-settings:",
    "setting": "ms-settings:",
    "windows settings": "ms-settings:",
    "windows setting": "ms-settings:",
    "system settings": "ms-settings:",
    "system setting": "ms-settings:",
    "pc settings": "ms-settings:",
    "computer settings": "ms-settings:",
    "wifi": "wifi settings",
    "wi fi": "wifi settings",
    "wi-fi": "wifi settings",
    "wifi settings": "wifi settings",
    "bluetooth": "bluetooth settings",
    "bluetooth settings": "bluetooth settings",
    "display settings": "display settings",
    "sound settings": "sound settings",
    "audio settings": "sound settings",
    "battery settings": "battery settings",
    "windows update": "windows update",
    "update settings": "windows update",
    "spotify app": "spotify",
    "telegram": "telegram desktop",
    "webcam": "camera",
    "gallery": "photos",
    "microsoft store": "microsoft store",
    "app store": "microsoft store",
    "play store": "microsoft store",
    "store": "microsoft store",
    "alarm": "clock",
    "alarms": "clock",
    "timer": "clock",
    "snip": "snipping tool",
    "snipping": "snipping tool",
}

WEBSITE_SHORTCUTS: dict[str, str] = {
    "youtube": "https://www.youtube.com",
    "you tube": "https://www.youtube.com",
    "youtube music": "https://music.youtube.com",
    "yt music": "https://music.youtube.com",
    "google": "https://www.google.com",
    "gmail": "https://mail.google.com",
    "g mail": "https://mail.google.com",
    "github": "https://github.com",
    "git hub": "https://github.com",
    "chatgpt": "https://chatgpt.com",
    "chat gpt": "https://chatgpt.com",
    "chatgpt web": "https://chatgpt.com",
    "openai chatgpt": "https://chatgpt.com",
    "claude": "https://claude.ai",
    "claude ai": "https://claude.ai",
    "anthropic claude": "https://claude.ai",
    "gemini": "https://gemini.google.com",
    "google gemini": "https://gemini.google.com",
    "gemini ai": "https://gemini.google.com",
    "perplexity": "https://www.perplexity.ai",
    "perplexity ai": "https://www.perplexity.ai",
    "copilot": "https://copilot.microsoft.com",
    "bing copilot": "https://copilot.microsoft.com",
    "microsoft copilot": "https://copilot.microsoft.com",
    "grok": "https://grok.com",
    "meta ai": "https://www.meta.ai",
    "notebooklm": "https://notebooklm.google.com",
    "notebook lm": "https://notebooklm.google.com",
    "canva": "https://www.canva.com",
    "naukri": "https://www.naukri.com",
    "internshala": "https://internshala.com",
    "indeed": "https://in.indeed.com",
    "myntra": "https://www.myntra.com",
    "stackoverflow": "https://stackoverflow.com",
    "stack overflow": "https://stackoverflow.com",
    "maps": "https://maps.google.com",
    "google maps": "https://maps.google.com",
    "google drive": "https://drive.google.com",
    "google docs": "https://docs.google.com",
    "whatsapp web": "https://web.whatsapp.com",
    "linkedin": "https://www.linkedin.com",
    "instagram": "https://www.instagram.com",
    "insta": "https://www.instagram.com",
    "facebook": "https://www.facebook.com",
    "twitter": "https://x.com",
    "netflix": "https://www.netflix.com",
    "hotstar": "https://www.hotstar.com",
    "jiohotstar": "https://www.hotstar.com",
    "jio hotstar": "https://www.hotstar.com",
    "prime video": "https://www.primevideo.com",
    "amazon": "https://www.amazon.in",
    "flipkart": "https://www.flipkart.com",
    "reddit": "https://www.reddit.com",
    "wikipedia": "https://www.wikipedia.org",
}

_BUILTIN_APPS: dict[str, str] = {
    "notepad": "notepad.exe",
    "calculator": "calc.exe",
    "mspaint": "mspaint.exe",
    "file explorer": "explorer.exe",
    "command prompt": "cmd.exe",
    "windows terminal": "wt.exe",
    "windows powershell": "powershell.exe",
    "task manager": "taskmgr.exe",
    "ms-settings:": "ms-settings:",
    "wifi settings": "ms-settings:network-wifi",
    "bluetooth settings": "ms-settings:bluetooth",
    "display settings": "ms-settings:display",
    "sound settings": "ms-settings:sound",
    "battery settings": "ms-settings:batterysaver",
    "windows update": "ms-settings:windowsupdate",
    "whatsapp": "whatsapp:",
}

_APP_PROCESS_NAMES: dict[str, tuple[str, ...]] = {
    "google chrome": ("chrome.exe",),
    "brave": ("brave.exe",),
    "microsoft edge": ("msedge.exe",),
    "firefox": ("firefox.exe",),
    "notepad": ("notepad.exe",),
    "calculator": ("CalculatorApp.exe", "ApplicationFrameHost.exe", "calc.exe"),
    "mspaint": ("mspaint.exe",),
    "visual studio code": ("Code.exe",),
    "cursor": ("Cursor.exe",),
    "vlc media player": ("vlc.exe",),
    "spotify": ("Spotify.exe",),
    "whatsapp": ("WhatsApp.exe", "WhatsApp.Root.exe"),
    "telegram desktop": ("Telegram.exe",),
    "discord": ("Discord.exe",),
    "camera": ("WindowsCamera.exe",),
    "clock": ("Time.exe",),
    "snipping tool": ("SnippingTool.exe", "ScreenSketch.exe"),
    "word": ("WINWORD.EXE",),
    "excel": ("EXCEL.EXE",),
    "powerpoint": ("POWERPNT.EXE",),
    "windows terminal": ("WindowsTerminal.exe",),
    "command prompt": ("cmd.exe",),
    "windows powershell": ("powershell.exe",),
    "task manager": ("Taskmgr.exe",),
    "anydesk": ("AnyDesk.exe",),
}

_NON_WEB_SUFFIXES = (".exe", ".lnk", ".bat", ".cmd", ".msi", ".ps1", ".msc")
_MEDIA_EXTENSIONS = frozenset({".mp4", ".mkv", ".avi", ".mov", ".webm", ".m4v", ".mp3", ".wav", ".flac", ".m4a"})
_GENERIC_MEDIA_TERMS = frozenset(
    {"movie", "my movie", "this movie", "latest movie", "my video", "this video", "latest video"}
)
_SEASON_PHONETIC_RE = re.compile(
    r"\b(?:season|seizan|sezon|sizan|sizen|seezon|seasen|seison|sizon|seeson|szon|szn)\s*0?(\d{1,2})\b",
    re.I,
)
_SHORT_SEASON_RE = re.compile(r"\bs0?(\d{1,2})(?:e\d{1,3})?\b", re.I)
_FOLDER_STOP_WORDS = frozenset(
    {"the", "a", "an", "my", "this", "in", "on", "at", "of", "to", "for", "and", "or", "folder", "folders", "directory", "dir", "go", "open", "into", "from"}
)
_SKIP_SUBDIRS = frozenset({"node_modules", "__pycache__", ".git", ".venv", "venv", "$recycle.bin", "system volume information"})


def normalize_media_or_folder_text(text: str) -> str:
    """Normalize dots/hyphens/brackets/Whisper season variants (e.g. 'Seizan 3' -> 's03') for fuzzy matching."""
    s = (text or "").lower()
    s = _SEASON_PHONETIC_RE.sub(lambda m: f" s{int(m.group(1)):02d} ", s)
    s = _SHORT_SEASON_RE.sub(lambda m: f" s{int(m.group(1)):02d} ", s)
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s).split())


def extract_season_tag(text: str) -> str | None:
    """Extract normalized season tag like 's03' from 'Seizan 3', 'Season 3', or 'S03E01'."""
    s = (text or "").lower()
    m = _SEASON_PHONETIC_RE.search(s) or _SHORT_SEASON_RE.search(s)
    if not m:
        return None
    n = int(m.group(1))
    return f"s{n:02d}" if 1 <= n <= 50 else None


def _score_token_against_pool(qt: str, pool: list[str]) -> float:
    if qt in pool:
        return 1.0
    if len(qt) < 3:
        return 0.0
    best = 0.0
    for ct in pool:
        if len(ct) >= 4 and len(qt) >= 4 and (ct.startswith(qt) or qt.startswith(ct)):
            best = max(best, 0.85)
        elif len(ct) >= 4 and len(qt) >= 4:
            ratio = difflib.SequenceMatcher(None, qt, ct).ratio()
            if ratio >= 0.80:
                best = max(best, ratio)
    return best


def _score_folder_match(query: str, folder_name: str) -> float:
    """Score how well a folder name (or 'parent child') matches a spoken query."""
    q_season = extract_season_tag(query)
    f_season = extract_season_tag(folder_name)
    if q_season and f_season and q_season != f_season:
        return 0.0

    q_norm = normalize_media_or_folder_text(query)
    f_norm = normalize_media_or_folder_text(folder_name)
    if not q_norm or not f_norm:
        return 0.0
    if q_norm == f_norm:
        return 2.0

    q_tokens = [t for t in q_norm.split() if t not in _FOLDER_STOP_WORDS and (len(t) >= 2 or t.isdigit())]
    f_tokens = [t for t in f_norm.split() if t not in _FOLDER_STOP_WORDS and len(t) >= 2]
    if not q_tokens or not f_tokens:
        return 0.0
    # When user explicitly asks for a season, require matching season marker in folder.
    if q_season and f_season != q_season:
        return 0.0

    scores = [_score_token_against_pool(qt, f_tokens) for qt in q_tokens]
    coverage = sum(scores) / len(q_tokens)
    if coverage < 0.78:
        return 0.0
    # Single-token queries must match cleanly (avoid spurious partial hits on long release names).
    if len(q_tokens) == 1 and scores[0] < 0.86:
        return 0.0
    # Prefer direct shorter names on ties and reward exact season match.
    bonus = 0.25 if (q_season and f_season == q_season) else 0.0
    return coverage + bonus - min(0.05, len(f_tokens) * 0.002)

_VLC_PATHS = (
    Path(r"C:\Program Files\VideoLAN\VLC\vlc.exe"),
    Path(r"C:\Program Files (x86)\VideoLAN\VLC\vlc.exe"),
)

_CONTACTS_PATH = Path.home() / ".aero" / "contacts.json"


_BROWSER_SPECS: dict[str, tuple[str, str, tuple[tuple[str, str], ...]]] = {
    "google chrome": (
        "Google Chrome",
        "chrome.exe",
        (
            ("ProgramFiles", "Google/Chrome/Application/chrome.exe"),
            ("ProgramFiles(x86)", "Google/Chrome/Application/chrome.exe"),
            ("LOCALAPPDATA", "Google/Chrome/Application/chrome.exe"),
        ),
    ),
    "brave": (
        "Brave",
        "brave.exe",
        (
            ("ProgramFiles", "BraveSoftware/Brave-Browser/Application/brave.exe"),
            ("ProgramFiles(x86)", "BraveSoftware/Brave-Browser/Application/brave.exe"),
            ("LOCALAPPDATA", "BraveSoftware/Brave-Browser/Application/brave.exe"),
        ),
    ),
    "microsoft edge": (
        "Microsoft Edge",
        "msedge.exe",
        (
            ("ProgramFiles(x86)", "Microsoft/Edge/Application/msedge.exe"),
            ("ProgramFiles", "Microsoft/Edge/Application/msedge.exe"),
            ("LOCALAPPDATA", "Microsoft/Edge/Application/msedge.exe"),
        ),
    ),
    "firefox": (
        "Firefox",
        "firefox.exe",
        (
            ("ProgramFiles", "Mozilla Firefox/firefox.exe"),
            ("ProgramFiles(x86)", "Mozilla Firefox/firefox.exe"),
            ("LOCALAPPDATA", "Mozilla Firefox/firefox.exe"),
        ),
    ),
}
_EXE_TO_BROWSER: dict[str, str] = {exe: canon for canon, (_, exe, _) in _BROWSER_SPECS.items()}


def _find_browser_exe_on_disk(exe_name: str, rel_paths: tuple[tuple[str, str], ...]) -> str | None:
    which_hit = shutil.which(exe_name)
    if which_hit and Path(which_hit).suffix.lower() == ".exe" and Path(which_hit).is_file():
        return which_hit
    for env_key, rel in rel_paths:
        base = os.environ.get(env_key) or (
            r"C:\Program Files"
            if env_key == "ProgramFiles"
            else (r"C:\Program Files (x86)" if env_key == "ProgramFiles(x86)" else "")
        )
        if not base:
            continue
        candidate = Path(base) / rel
        if candidate.is_file():
            return str(candidate)
    return None


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9.:\- ]+", " ", text.lower()).split())


def _is_safe_shortcut(name: str) -> bool:
    low = name.lower()
    return not any(bad in low for bad in _UNSAFE_SHORTCUT_WORDS)


_VALID_PROFILE_DIR_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._-]{0,63}$")
_BROWSER_LOCAL_STATE_RELS: dict[str, tuple[str, ...]] = {
    "google chrome": ("Google", "Chrome", "User Data", "Local State"),
    "microsoft edge": ("Microsoft", "Edge", "User Data", "Local State"),
    "brave": ("BraveSoftware", "Brave-Browser", "User Data", "Local State"),
}


def _is_safe_profile_dir(pdir: str) -> bool:
    clean = (pdir or "").strip()
    if not clean or ".." in clean or "/" in clean or "\\" in clean:
        return False
    if clean.lower() == "system profile":
        return False
    return bool(_VALID_PROFILE_DIR_RE.match(clean))


class AppIndex:
    """Indexes Windows Start Menu shortcuts, PATH executables, and safe web targets."""

    def __init__(self) -> None:
        self.entries: dict[str, AppEntry] = {}
        self.refresh()

    def refresh(self) -> None:
        entries: dict[str, AppEntry] = {}
        for name, target in _BUILTIN_APPS.items():
            resolved = target if target.endswith(":") else (shutil.which(target) or target)
            entries[name] = AppEntry(name=name, launch_target=resolved, source="builtin")

        for root in (
            Path(os.environ.get("ProgramData", r"C:\ProgramData")) / "Microsoft/Windows/Start Menu/Programs",
            Path(os.environ.get("APPDATA", "")) / "Microsoft/Windows/Start Menu/Programs",
        ):
            if not root.exists():
                continue
            for lnk in root.rglob("*.lnk"):
                stem = _norm(lnk.stem)
                if not stem or not _is_safe_shortcut(stem):
                    continue
                entries.setdefault(stem, AppEntry(name=lnk.stem, launch_target=str(lnk), source="start_menu"))

        # Fallback browser .exe paths if Start Menu shortcuts are absent.
        for canonical, (display_name, exe_name, rel_paths) in _BROWSER_SPECS.items():
            if canonical in entries:
                continue
            resolved = _find_browser_exe_on_disk(exe_name, rel_paths)
            if resolved:
                entries[canonical] = AppEntry(name=display_name, launch_target=resolved, source="path")

        # Index Microsoft Store / UWP / StartApps (Spotify, Telegram, Camera, Snipping Tool, Photos, etc.).
        if os.environ.get("AERO_SKIP_STARTAPPS") != "1":
            try:
                import pythoncom  # type: ignore
                import win32com.client  # type: ignore

                pythoncom.CoInitialize()
                try:
                    folder = win32com.client.Dispatch("Shell.Application").NameSpace("shell:AppsFolder")
                    if folder is not None:
                        for item in folder.Items():
                            name = (getattr(item, "Name", None) or "").strip()
                            app_id = (getattr(item, "Path", None) or "").strip()
                            stem = _norm(name)
                            if not stem or not app_id or not _is_safe_shortcut(stem):
                                continue
                            if app_id.startswith("Microsoft.AutoGenerated."):
                                continue
                            entries.setdefault(
                                stem,
                                AppEntry(name=name, launch_target=f"shell:AppsFolder\\{app_id}", source="start_apps"),
                            )
                finally:
                    pythoncom.CoUninitialize()
            except Exception:
                pass

        self.entries = entries

    def canonical_browser(self, name_or_target: str) -> str | None:
        """Map a browser name, alias, shortcut path, or .exe path to its canonical key."""
        raw = (name_or_target or "").strip()
        if not raw:
            return None
        path = Path(raw)
        suffix = path.suffix.lower()
        if suffix == ".exe":
            return _EXE_TO_BROWSER.get(path.name.lower())
        if suffix == ".lnk":
            raw = path.stem

        q = re.sub(r"^(?:(?:up|the|my|a|an)\s+)+", "", _norm(raw)).strip()
        if not q:
            return None
        if q in _BROWSER_SPECS:
            return q
        aliased = APP_ALIASES.get(q)
        if aliased in _BROWSER_SPECS:
            return aliased
        stripped = re.sub(r"(?:\s+(?:app|application|program|software|browser|window))+$", "", q).strip()
        if stripped in _BROWSER_SPECS:
            return stripped
        aliased = APP_ALIASES.get(stripped)
        return aliased if aliased in _BROWSER_SPECS else None

    def resolve_browser_exe(self, name_or_target: str) -> str | None:
        """Return a verified on-disk .exe path for Chrome, Brave, Edge, or Firefox, or None."""
        raw = (name_or_target or "").strip()
        if not raw:
            return None
        canon = self.canonical_browser(raw)
        if canon is None:
            return None
        path = Path(raw)
        if path.suffix.lower() == ".exe" and path.is_file():
            return str(path)
        entry = self.entries.get(canon)
        if entry and Path(entry.launch_target).suffix.lower() == ".exe" and Path(entry.launch_target).is_file():
            return entry.launch_target
        _, exe_name, rel_paths = _BROWSER_SPECS[canon]
        return _find_browser_exe_on_disk(exe_name, rel_paths)

    def _browser_local_state(self, browser: str = "google chrome", local_state_path: Path | None = None) -> Path | None:
        if local_state_path is not None:
            return local_state_path
        canon = self.canonical_browser(browser) or browser.lower().strip()
        rel = _BROWSER_LOCAL_STATE_RELS.get(canon)
        if not rel:
            return None
        local_app = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(local_app).joinpath(*rel)

    def _chrome_local_state(self, local_state_path: Path | None = None) -> Path:
        if local_state_path is not None:
            return local_state_path
        local_app = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(local_app) / "Google" / "Chrome" / "User Data" / "Local State"

    def list_browser_profiles(
        self,
        browser: str = "google chrome",
        *,
        local_state_path: Path | None = None,
    ) -> list[tuple[str, str]]:
        """Return [(profile_dir, display_name)] from Chrome, Edge, or Brave Local State safely."""
        canon = self.canonical_browser(browser) or "google chrome"
        if local_state_path is not None:
            p: Path | None = local_state_path
        elif canon == "google chrome":
            p = self._chrome_local_state()
        else:
            p = self._browser_local_state(canon)
        if p is None or not p.is_file():
            return []
        try:
            data = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            return []
        cache = (data.get("profile") or {}).get("info_cache") or {}
        if not isinstance(cache, dict):
            return []
        out: list[tuple[str, str]] = []
        for pdir, info in cache.items():
            if not isinstance(pdir, str) or not isinstance(info, dict):
                continue
            clean_dir = pdir.strip()
            if not _is_safe_profile_dir(clean_dir):
                continue
            disp = str(info.get("name") or info.get("shortcut_name") or info.get("gaia_name") or clean_dir).strip()
            out.append((clean_dir, disp))
        return out

    def list_chrome_profiles(self, *, local_state_path: Path | None = None) -> list[tuple[str, str]]:
        """Return [(profile_dir, display_name)] from Chrome Local State safely."""
        return self.list_browser_profiles("google chrome", local_state_path=local_state_path)

    def resolve_browser_profile(
        self,
        raw_query: str,
        *,
        browser: str | None = None,
        local_state_path: Path | None = None,
    ) -> tuple[str, str] | None:
        """Resolve a Chrome/Edge/Brave profile name, Gaia name, email prefix, or custom dir."""
        q = _norm(raw_query)
        q = re.sub(
            r"^(?:(?:my|the|in|with|using|from|on|open|launch|chrome(?:\s+browser)?|google\s+chrome|edge|microsoft\s+edge|brave(?:\s+browser)?)\s+)+",
            "",
            q,
        ).strip()
        q = re.sub(r"(?:'s)?\s*(?:chrome|edge|brave)?\s*profile$", "", q).strip()
        if not q or len(q) < 2:
            return None

        browsers = [browser] if browser else ["google chrome", "microsoft edge", "brave"]
        if local_state_path is not None:
            browsers = [browser or "google chrome"]

        best: tuple[float, int, str, str] | None = None
        fuzzy_pool: list[tuple[str, str, str]] = []
        for bname in browsers:
            canon = self.canonical_browser(bname) or "google chrome"
            if local_state_path is not None:
                p: Path | None = local_state_path
            elif canon == "google chrome":
                p = self._chrome_local_state()
            else:
                p = self._browser_local_state(canon)
            if p is None or not p.is_file():
                continue
            try:
                data = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
            except Exception:
                continue
            cache = (data.get("profile") or {}).get("info_cache") or {}
            if not isinstance(cache, dict):
                continue

            for pdir, info in cache.items():
                if not isinstance(pdir, str) or not isinstance(info, dict):
                    continue
                clean_dir = pdir.strip()
                if not _is_safe_profile_dir(clean_dir):
                    continue
                p_name = str(info.get("name") or "").strip()
                s_name = str(info.get("shortcut_name") or "").strip()
                g_name = str(info.get("gaia_name") or "").strip()
                u_name = str(info.get("user_name") or "").split("@", 1)[0].strip()
                disp = p_name or g_name or s_name or clean_dir

                cands = [
                    (_norm(p_name), 1.00),
                    (_norm(clean_dir), 0.99),
                    (_norm(s_name), 0.96),
                    (_norm(g_name), 0.92),
                    (_norm(u_name), 0.90),
                ]
                score = 0.0
                for label, base in cands:
                    if not label:
                        continue
                    fuzzy_pool.append((label, clean_dir, disp))
                    if label == q:
                        score = max(score, base)
                    elif label.startswith(q + " ") or f" {q} " in f" {label} ":
                        score = max(score, base - 0.12)
                    elif len(q) >= 3 and q in label:
                        score = max(score, base - 0.18)
                if score > 0.0:
                    cand = (score, -len(disp), clean_dir, disp)
                    if best is None or cand > best:
                        best = cand
            if best is not None:
                return best[2], best[3]

        if len(q) >= 3 and fuzzy_pool:
            best_r = 0.0
            best_hit: tuple[str, str] | None = None
            for label, clean_dir, disp in fuzzy_pool:
                ratio = difflib.SequenceMatcher(None, q, label).ratio()
                if ratio >= 0.72 and ratio > best_r:
                    best_r = ratio
                    best_hit = (clean_dir, disp)
            return best_hit
        return None

    def resolve_chrome_profile(
        self,
        raw_query: str,
        *,
        local_state_path: Path | None = None,
    ) -> tuple[str, str] | None:
        """Resolve a Chrome profile name, Gaia name, email prefix, or custom dir."""
        return self.resolve_browser_profile(raw_query, browser="google chrome", local_state_path=local_state_path)

    def resolve_process_names(self, entry: AppEntry) -> list[str]:
        """Return candidate Windows process exe names for safely closing an app."""
        key = _norm(entry.name)
        if key in _APP_PROCESS_NAMES:
            return list(_APP_PROCESS_NAMES[key])
        target = Path(entry.launch_target)
        if target.suffix.lower() == ".exe":
            return [target.name]
        # Clean shortcut stem without spaces (e.g. "Zed" -> "Zed.exe") as fallback.
        compact = re.sub(r"[^a-z0-9]+", "", entry.name)
        return [f"{compact}.exe"] if compact else []

    def resolve_app(self, raw_query: str) -> AppEntry | None:
        q = _norm(raw_query)
        q = re.sub(r"^(?:(?:up|the|my|a|an)\s+)+", "", q).strip()
        q = re.sub(r"\.exe$", "", q).strip()
        if not q:
            return None

        if q in {"browser", "web browser", "internet browser"}:
            for candidate in ("google chrome", "microsoft edge", "firefox", "brave"):
                if candidate in self.entries:
                    return self.entries[candidate]

        if q in APP_ALIASES:
            q = APP_ALIASES[q]
        elif q not in self.entries:
            stripped = re.sub(r"(?:\s+(?:app|application|program|software|browser|window))+$", "", q).strip()
            if stripped:
                q = APP_ALIASES.get(stripped, stripped)

        if q in self.entries:
            return self.entries[q]

        if len(q) < 2:
            return None

        # Exact prefix or whole-word inclusion over safe discovered entries.
        word_matches = [
            entry
            for key, entry in self.entries.items()
            if key == q or key.startswith(q + " ") or f" {q} " in f" {key} "
        ]
        if word_matches:
            word_matches.sort(key=lambda e: len(e.name))
            return word_matches[0]

        # Space/punctuation-stripped compact matching (e.g. "anti gravity" -> "Antigravity", "what sapp" -> "WhatsApp").
        q_compact = re.sub(r"[^a-z0-9]", "", q)
        if len(q_compact) >= 3:
            compact_map: dict[str, AppEntry] = {}
            for key, entry in self.entries.items():
                ck = re.sub(r"[^a-z0-9]", "", key)
                if ck and ck not in compact_map:
                    compact_map[ck] = entry
            if q_compact in compact_map:
                return compact_map[q_compact]

        if len(q) >= 3:
            # Require tighter fuzzy ratio for short tokens (<=5 chars) so noise like "pero" never launches "Aero".
            fuzzy_cut = 0.82 if len(q) <= 5 else 0.72
            close = difflib.get_close_matches(q, list(self.entries.keys()), n=1, cutoff=fuzzy_cut)
            if close:
                return self.entries[close[0]]
        if len(q_compact) >= 5:
            compact_keys = [re.sub(r"[^a-z0-9]", "", k) for k in self.entries]
            close_c = difflib.get_close_matches(q_compact, [k for k in compact_keys if k], n=1, cutoff=0.80)
            if close_c:
                for key, entry in self.entries.items():
                    if re.sub(r"[^a-z0-9]", "", key) == close_c[0]:
                        return entry
        return None

    def resolve_url(self, raw_query: str) -> str | None:
        q = _norm(raw_query)
        q = re.sub(r"^(?:(?:the|my|a|an)\s+)+", "", q)
        q = re.sub(r"(?:\s+(?:site|website|page))+$", "", q).strip()
        q = re.sub(r"\s+dot\s+(com|org|net|io|in|co|ai|dev)\b", r".\1", q)
        if q not in WEBSITE_SHORTCUTS:
            q = APP_ALIASES.get(q, q)
        if q not in WEBSITE_SHORTCUTS:
            stripped = re.sub(r"^(?:google|openai|anthropic|microsoft)\s+", "", q).strip()
            if stripped in WEBSITE_SHORTCUTS:
                q = stripped
        if q in WEBSITE_SHORTCUTS:
            return WEBSITE_SHORTCUTS[q]
        if any(q.endswith(ext) for ext in _NON_WEB_SUFFIXES):
            return None
        if re.match(r"^(?:https?://)?[a-z0-9.-]+\.[a-z]{2,}(?:/.*)?$", q):
            return q if q.startswith(("http://", "https://")) else f"https://{q}"
        return None

    def resolve_vlc_exe(self) -> str | None:
        which = shutil.which("vlc")
        if which and os.path.isfile(which):
            return which
        for p in _VLC_PATHS:
            if p.is_file():
                return str(p)
        return None

    def _named_folders(self) -> dict[str, Path]:
        from .user_config import extra_media_dirs

        home = Path.home()
        extra = extra_media_dirs()
        candidates = {
            "downloads": home / "Downloads",
            "download": home / "Downloads",
            "videos": home / "Videos",
            "video": extra[0] if extra else home / "Videos",
            "documents": home / "Documents",
            "docs": home / "Documents",
            "desktop": home / "Desktop",
            "pictures": home / "Pictures",
            "photos": home / "Pictures",
            "music": home / "Music",
        }
        for idx, d in enumerate(extra):
            candidates[d.name.lower()] = d
            if idx == 0:
                candidates["extra media"] = d
        return {k: v for k, v in candidates.items() if v.is_dir()}

    def _folder_search_roots(self, base_dirs: list[Path | str] | None = None) -> list[tuple[Path, float]]:
        """Return deduplicated (root_dir, priority_bonus) search roots for subfolder matching."""
        from .user_config import extra_media_dirs

        home = Path.home()
        raw_roots: list[tuple[Path, float]] = []
        for bd in base_dirs or []:
            p = Path(bd)
            if p.is_dir():
                raw_roots.append((p, 0.15))
        for p in (
            *extra_media_dirs(),
            home / "Videos",
            home / "Downloads",
            home / "Documents",
            home / "Desktop",
            home / "Music",
        ):
            if p.is_dir():
                raw_roots.append((p, 0.0))
        seen: set[str] = set()
        out: list[tuple[Path, float]] = []
        for p, bonus in raw_roots:
            try:
                key = str(p.resolve()).lower()
            except OSError:
                key = str(p).lower()
            if key not in seen:
                seen.add(key)
                out.append((p, bonus))
        return out

    def explorer_dir_from_title(self, window_title: str) -> str | None:
        """Extract an existing directory path from a Windows File Explorer window title."""
        t = (window_title or "").strip()
        m = re.match(r"^(.+?)\s+[-–—]\s+File Explorer$", t)
        if not m:
            return None
        prefix = m.group(1).strip()
        if not prefix:
            return None
        if ":" in prefix or prefix.startswith("\\\\"):
            p = Path(prefix)
            return str(p) if p.is_dir() else None
        named = self._named_folders()
        q = _norm(prefix)
        hit = named.get(q)
        return str(hit) if hit is not None else None

    def resolve_folder(
        self,
        raw_query: str,
        *,
        search_subdirs: bool = True,
        base_dirs: list[Path | str] | None = None,
        include_default_roots: bool = True,
    ) -> str | None:
        raw = (raw_query or "").strip().strip('"').strip("'")
        raw = re.sub(r"^(?:this|the|my)\s+folders?\s+", "", raw, flags=re.I).strip()
        raw = re.sub(r"\s+folders?$", "", raw, flags=re.I).strip()
        if not raw:
            return None
        p = Path(raw)
        if (":" in raw or raw.startswith("\\\\")) and p.is_dir():
            return str(p)
        named = self._named_folders()
        q = _norm(raw)
        q = re.sub(r"^(?:the|my)\s+", "", q).strip()
        if q in named and include_default_roots:
            return str(named[q])
        if not search_subdirs:
            return None

        if include_default_roots:
            roots = self._folder_search_roots(base_dirs)
        else:
            roots = [(Path(d), 0.15) for d in (base_dirs or []) if Path(d).is_dir()]

        best_score = 0.0
        best_path: Path | None = None
        scanned = 0
        max_dirs = 400
        for root, bonus in roots:
            queue: list[tuple[Path, int, str]] = [(root, 0, "")]
            while queue and scanned < max_dirs:
                cur, depth, parent_label = queue.pop(0)
                if depth >= 2:
                    continue
                try:
                    children = sorted(cur.iterdir(), key=lambda x: x.name.lower())
                except OSError:
                    continue
                for item in children:
                    if scanned >= max_dirs:
                        break
                    try:
                        if not item.is_dir() or item.is_symlink():
                            continue
                    except OSError:
                        continue
                    name_low = item.name.lower()
                    if name_low.startswith((".", "$")) or name_low in _SKIP_SUBDIRS:
                        continue
                    scanned += 1
                    direct_score = _score_folder_match(raw, item.name)
                    combined_score = _score_folder_match(raw, f"{parent_label} {item.name}") if parent_label else 0.0
                    # Prefer direct folder match when tied, otherwise allow parent+child match (e.g. "Demon School/Season 3").
                    score = max(direct_score, combined_score - 0.01)
                    if score > 0.0:
                        total = score + bonus - (depth * 0.02)
                        if total > best_score:
                            best_score = total
                            best_path = item
                    if depth + 1 < 2:
                        next_label = f"{parent_label} {item.name}".strip()
                        queue.append((item, depth + 1, next_label))
        return str(best_path) if best_path is not None else None

    def resolve_media(self, raw_query: str, *, folder: str | None = None) -> str | None:
        q = normalize_media_or_folder_text(
            re.sub(r"^(?:this|the|my)\s+(?:movie|video|song|file)\s+", "", raw_query or "", flags=re.I)
        )
        q_clean = re.sub(r"^(?:the|my|this)\s+", "", normalize_media_or_folder_text(raw_query or "")).strip()
        if not q and not q_clean:
            return None
        q_season = extract_season_tag(raw_query or "")

        roots: list[Path] = []
        if folder and Path(folder).is_dir():
            roots.append(Path(folder))
        else:
            from .user_config import extra_media_dirs

            for p in (
                *extra_media_dirs(),
                Path.home() / "Videos",
                Path.home() / "Downloads",
                Path.home() / "Music",
            ):
                if p.is_dir() and p not in roots:
                    roots.append(p)

        files: list[Path] = []
        for root in roots:
            try:
                for item in root.iterdir():
                    if item.is_file() and item.suffix.lower() in _MEDIA_EXTENSIONS:
                        files.append(item)
                    elif item.is_dir():
                        for sub in item.iterdir():
                            if sub.is_file() and sub.suffix.lower() in _MEDIA_EXTENSIONS:
                                files.append(sub)
            except OSError:
                continue

        if not files:
            return None

        if q_clean in _GENERIC_MEDIA_TERMS or q in _GENERIC_MEDIA_TERMS:
            files.sort(key=lambda f: f.stat().st_mtime, reverse=True)
            return str(files[0])

        _stop = {
            "the", "of", "in", "on", "at", "to", "is", "it", "my", "this", "that",
            "for", "and", "or", "an", "by", "from", "with", "me", "ka", "ki", "ke",
        }
        seen_tok: set[str] = set()
        query_tokens: list[str] = []
        for t in q.split():
            if len(t) >= 2 and t not in _stop and t not in seen_tok:
                seen_tok.add(t)
                query_tokens.append(t)
        if not query_tokens:
            return None
        best_file: Path | None = None
        best_score = 0.0
        for f in files:
            f_season = extract_season_tag(f.stem)
            if q_season and f_season and q_season != f_season:
                continue
            stem_norm = normalize_media_or_folder_text(f.stem)
            stem_tokens = set(stem_norm.split())
            hits = sum(
                1 for t in query_tokens
                if (t in stem_tokens) or (len(t) >= 4 and any(st.startswith(t) for st in stem_tokens))
            )
            token_ratio = hits / len(query_tokens)
            seq_ratio = difflib.SequenceMatcher(None, q, stem_norm).ratio()
            score = max(token_ratio, seq_ratio)
            if token_ratio == 1.0:
                score = 1.0 + min(0.5, len(query_tokens) * 0.1)
            if score > best_score:
                best_score = score
                best_file = f
        return str(best_file) if best_file is not None and best_score >= 0.6 else None


class ContactStore:
    """Simple local JSON contact book (~/.aero/contacts.json) with Hinglish alias support."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or _CONTACTS_PATH

    def load_entries(self) -> dict[str, dict[str, object]]:
        """Load raw entries normalized to {canonical_name: {'value': str, 'aliases': list[str]}}."""
        if not self.path.is_file():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        if not isinstance(data, dict):
            return {}
        out: dict[str, dict[str, object]] = {}
        for raw_k, raw_v in data.items():
            key = " ".join(str(raw_k).lower().split())
            if not key:
                continue
            if isinstance(raw_v, str):
                val = raw_v.strip()
                aliases: list[str] = []
            elif isinstance(raw_v, dict):
                val = str(raw_v.get("value") or raw_v.get("phone") or raw_v.get("email") or "").strip()
                raw_al = raw_v.get("aliases") or []
                aliases = [
                    " ".join(str(a).lower().split())
                    for a in raw_al
                    if isinstance(a, str) and str(a).strip()
                ]
            else:
                continue
            if val:
                out[key] = {"value": val, "aliases": aliases}
        return out

    def load(self) -> dict[str, str]:
        return {k: str(v["value"]) for k, v in self.load_entries().items()}

    def _write_entries(self, entries: dict[str, dict[str, object]]) -> None:
        payload: dict[str, object] = {}
        for k, meta in entries.items():
            val = str(meta["value"])
            aliases = list(meta.get("aliases") or [])
            payload[k] = {"value": val, "aliases": aliases} if aliases else val
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def save_contact(self, name: str, value: str, *, aliases: list[str] | None = None) -> str:
        entries = self.load_entries()
        key = " ".join(name.lower().split())
        existing_aliases = list(entries.get(key, {}).get("aliases") or [])
        merged = list(existing_aliases)
        for a in aliases or []:
            na = " ".join(str(a).lower().split())
            if na and na != key and na not in merged:
                merged.append(na)
        entries[key] = {"value": value.strip(), "aliases": merged}
        self._write_entries(entries)
        return key

    def add_alias(self, name: str, alias: str) -> tuple[bool, str]:
        """Attach an alternate Hinglish spelling or nickname alias to an existing contact."""
        entries = self.load_entries()
        resolved = self.resolve(name)
        if resolved is None:
            return False, f"Contact '{name}' not found."
        canon = resolved[0]
        clean_alias = " ".join((alias or "").lower().split())
        if not clean_alias:
            return False, "Missing alias."
        cur = list(entries[canon].get("aliases") or [])
        if clean_alias != canon and clean_alias not in cur:
            cur.append(clean_alias)
            entries[canon]["aliases"] = cur
            self._write_entries(entries)
        return True, f"Added alias '{clean_alias}' -> '{canon}'"

    def resolve(self, name: str) -> tuple[str, str] | None:
        entries = self.load_entries()
        if not entries:
            return None
        key = " ".join((name or "").lower().split())
        if not key:
            return None
        if key in entries:
            return key, str(entries[key]["value"])

        # Build alias + compact lookup maps (Hinglish spelling variations like "rahl", "rahulbhai").
        lookup: dict[str, str] = {k: k for k in entries}
        compact_lookup: dict[str, str] = {}
        for canon, meta in entries.items():
            ck = re.sub(r"[^a-z0-9]", "", canon)
            if ck:
                compact_lookup.setdefault(ck, canon)
            for al in meta.get("aliases") or []:
                al_s = str(al)
                lookup.setdefault(al_s, canon)
                ca = re.sub(r"[^a-z0-9]", "", al_s)
                if ca:
                    compact_lookup.setdefault(ca, canon)

        if key in lookup:
            canon = lookup[key]
            return canon, str(entries[canon]["value"])

        key_compact = re.sub(r"[^a-z0-9]", "", key)
        if len(key_compact) >= 3 and key_compact in compact_lookup:
            canon = compact_lookup[key_compact]
            return canon, str(entries[canon]["value"])

        close = difflib.get_close_matches(key, list(lookup.keys()), n=1, cutoff=0.74)
        if close:
            canon = lookup[close[0]]
            return canon, str(entries[canon]["value"])
        if len(key_compact) >= 4:
            close_c = difflib.get_close_matches(key_compact, list(compact_lookup.keys()), n=1, cutoff=0.78)
            if close_c:
                canon = compact_lookup[close_c[0]]
                return canon, str(entries[canon]["value"])
        return None


def resolve_chrome_profile(raw_query: str, *, local_state_path: Path | None = None) -> tuple[str, str] | None:
    """Resolve Chrome profile directory + display name without re-indexing Start Menu shortcuts."""
    idx = AppIndex.__new__(AppIndex)
    idx.entries = {}
    return idx.resolve_chrome_profile(raw_query, local_state_path=local_state_path)
