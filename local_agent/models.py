"""Shared data contracts and modular worker specs for the local Windows agent."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


_SENSITIVE_ARG_KEYS = frozenset({"key", "api_key", "token", "secret", "password", "authorization", "header"})


@dataclass(frozen=True)
class Intent:
    """Structured command emitted by the Intent Router worker."""

    kind: str  # open_app | close_app | focus_app | open_folder | play_media | open_url | hotkey | type_text | scroll | click | click_target | fill_field | move | volume | media_key | brightness | send_message | email_draft | job_search | add_contact | system_info | answer | screen_qa | clipboard_ai | find_file | file_ops | news | ui_numbers | office_ops | learn | brain_config | memory | goal_task | schedule | wait_ms | control | vision_task | mcp_call
    target: str = ""
    args: dict[str, Any] = field(default_factory=dict)
    confirm: bool = False
    raw_text: str = ""

    def describe(self) -> str:
        base = f"{self.kind}({self.target})" if self.target else self.kind
        if self.args:
            safe = {k: ("***" if k.lower() in _SENSITIVE_ARG_KEYS else v) for k, v in self.args.items()}
            return f"{base} {safe}"
        return base


@dataclass(frozen=True)
class ExecutionResult:
    """Verified outcome returned by the Windows Executor worker."""

    ok: bool
    message: str
    verified: bool = True
    action_taken: str = ""
    data: dict[str, Any] | None = None


@dataclass(frozen=True)
class AppEntry:
    """Discovered Windows application launch target."""

    name: str
    launch_target: str
    source: str  # start_menu | path | registry | uwp_alias
