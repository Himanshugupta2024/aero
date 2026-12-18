"""Shared data contracts and modular worker specs for the local Windows agent."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Intent:
    """Structured command emitted by the Intent Router worker."""

    kind: str  # open_app | close_app | focus_app | open_folder | play_media | open_url | hotkey | type_text | scroll | click | click_target | fill_field | move | volume | media_key | brightness | send_message | add_contact | system_info | answer | schedule | wait_ms | control | vision_task
    target: str = ""
    args: dict[str, Any] = field(default_factory=dict)
    confirm: bool = False
    raw_text: str = ""

    def describe(self) -> str:
        base = f"{self.kind}({self.target})" if self.target else self.kind
        if self.args:
            return f"{base} {self.args}"
        return base


@dataclass(frozen=True)
class ExecutionResult:
    """Verified outcome returned by the Windows Executor worker."""

    ok: bool
    message: str
    verified: bool = True
    action_taken: str = ""


@dataclass(frozen=True)
class AppEntry:
    """Discovered Windows application launch target."""

    name: str
    launch_target: str
    source: str  # start_menu | path | registry | uwp_alias
