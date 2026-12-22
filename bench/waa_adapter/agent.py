"""Windows Agent Arena (WAA) BYOA adapter skeleton for Aero.

Status: UNVERIFIED / UNTESTED against a live WAA container.
Inspect `src/win-arena-container/client/mm_agents/navi/agent.py` in WAA first
to confirm the exact `predict()` return-tuple convention (`return_mode`).
"""

from __future__ import annotations

import re
from typing import Any

from local_agent.audit import fence_untrusted_text
from local_agent.visual_target import is_sensitive_window

VALID_RETURN_MODES = ("actions", "tuple2", "tuple3")
_SAFE_PYAUTOGUI_RE = re.compile(
    r"^(?:WAIT|DONE|FAIL|pyautogui\.(?:click|moveTo|write|press|hotkey|scroll)\([^;]*\))$"
)


class AeroWaaAgent:
    """Bring-Your-Own-Agent wrapper exposing `reset()` and `predict(instruction, obs)`."""

    def __init__(
        self,
        *,
        router: Any = None,
        return_mode: str = "tuple2",
        max_steps: int = 15,
    ) -> None:
        if return_mode not in VALID_RETURN_MODES:
            raise ValueError(f"Unsupported return_mode={return_mode!r}; expected one of {VALID_RETURN_MODES}")
        self.router = router
        self.return_mode = return_mode
        self.max_steps = max(1, int(max_steps))
        self.step_count = 0
        self.history: list[dict[str, Any]] = []

    def reset(self, runtime_logger: Any = None, **_kwargs: Any) -> None:
        """Reset episode state between Windows Agent Arena tasks."""
        self.step_count = 0
        self.history = []
        self._logger = runtime_logger

    def _extract_window_context(self, obs: dict[str, Any]) -> tuple[str, str]:
        title = str(obs.get("window_title") or obs.get("active_window") or "")
        proc = str(obs.get("process_name") or "")
        return title, proc

    def _format_return(self, response: str, actions: list[str], logs: dict[str, Any]) -> Any:
        safe_actions = [a for a in actions if _SAFE_PYAUTOGUI_RE.match(a)]
        if not safe_actions:
            safe_actions = ["WAIT"]
        if self.return_mode == "actions":
            return safe_actions
        if self.return_mode == "tuple3":
            return response, safe_actions, logs
        return response, safe_actions

    def predict(self, instruction: str, obs: dict[str, Any]) -> Any:
        """Produce safe next action(s) from WAA `instruction` and `obs` dict."""
        self.step_count += 1
        title, proc = self._extract_window_context(obs or {})
        raw_ax = str((obs or {}).get("accessibility_tree") or "")
        fenced_ax = fence_untrusted_text("WAA_UIA", raw_ax, max_chars=2000)

        if self.step_count > self.max_steps:
            logs = {"step": self.step_count, "reason": "max_steps_reached"}
            return self._format_return("Reached max_steps limit; stopping safely.", ["FAIL"], logs)

        if is_sensitive_window(title, proc):
            logs = {"step": self.step_count, "blocked": "sensitive_window", "window_title": title[:80]}
            return self._format_return(
                "Blocked action on sensitive/auth window.",
                ["FAIL"],
                logs,
            )

        actions: list[str] = ["WAIT"]
        response = "No router attached; returning WAIT."
        if self.router is not None:
            intents = self.router.route(str(instruction or ""))
            if intents:
                it = intents[0]
                if it.kind == "scroll":
                    dy = int((it.args or {}).get("dy", -3))
                    actions = [f"pyautogui.scroll({dy})"]
                    response = f"Routed scroll dy={dy}"
                elif it.kind == "hotkey":
                    keys = (it.args or {}).get("keys") or []
                    if isinstance(keys, list) and all(isinstance(k, str) and k.isalnum() for k in keys):
                        joined = ", ".join(repr(k) for k in keys)
                        actions = [f"pyautogui.hotkey({joined})"]
                        response = f"Routed hotkey {keys}"
                else:
                    response = f"Routed intent={it.kind} target={it.target}; awaiting WAA live executor hook."
            else:
                response = "No deterministic route matched; returning WAIT."

        logs = {
            "step": self.step_count,
            "ax_fenced_len": len(fenced_ax),
            "window_title": title[:80],
            "unverified_waa_tuple_mode": self.return_mode,
        }
        self.history.append({"instruction": str(instruction or "")[:120], "response": response, "actions": actions})
        return self._format_return(response, actions, logs)
