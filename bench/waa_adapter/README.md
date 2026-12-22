# Windows Agent Arena (WAA) BYOA Adapter

Clean Bring-Your-Own-Agent (BYOA) integration skeleton connecting Aero to
[Microsoft Windows Agent Arena](https://github.com/microsoft/WindowsAgentArena).

> **Current Status: UNVERIFIED / UNTESTED**
> No live Windows Agent Arena run has been executed yet on this repo.

## Required Pre-Flight Verification

Before mounting this adapter into a live WAA container, inspect
`src/win-arena-container/client/mm_agents/navi/agent.py` in your checkout of
Windows Agent Arena to verify:

1. **Exact `predict()` return-tuple shape** (`return_mode` parameter on `AeroWaaAgent`):
   - `"tuple2"` (default): `(response_text, actions)`
   - `"actions"`: `actions` (`list[str]`)
   - `"tuple3"`: `(response_text, actions, logs)`
2. **Exact `obs` dictionary keys** passed by the WAA environment (`screenshot`,
   `accessibility_tree`, `window_title`, `active_window`, `clipboard`, etc.).
3. **Exact `reset()` kwargs** invoked between episodes (`runtime_logger`, `vm_ip`, etc.).
4. **Action space syntax** (`pyautogui` code strings vs WAA helper tokens like `WAIT`, `DONE`, `FAIL`).

## Host & VM Requirements

Per Windows Agent Arena documentation:
- **Disk:** ~30 GB+ for the QEMU `storage_gold` base image + **Windows 11 Enterprise LTSC Evaluation ISO** (budget additional space for overlays and `traj.jsonl` logs).
- **Compute:** Default `run-local.sh` allocates **8 GB RAM, 8 CPU cores** (can override with `--ram-size 4G --cpu-cores 4`).
- **Virtualization:** Linux + KVM (`--device=/dev/kvm`) strongly recommended; Windows hosts require **Docker + WSL2** (`--use-kvm false` is significantly slower).
- **Reference WAA Baseline (for comparison only):** Navi + OmniParser/SoM = 19.5% SR vs 74.5% human across 154 tasks (source: WAA repo/paper; Aero's own WAA score is **untested**).

## Mounting Into WAA

1. Copy `bench/waa_adapter/agent.py` to:
   `src/win-arena-container/client/mm_agents/aero/agent.py`
   (alongside a copy or `PYTHONPATH` mount of `local_agent/` and `aero_core/`).
2. Add an entry in WAA's `run.py` / agent factory instantiating `AeroWaaAgent(return_mode=<verified_mode>)`.
3. Keep `dry_run=False` only inside the isolated disposable QEMU guest VM.
4. Safety defaults active inside `AeroWaaAgent`:
   - `audit.fence_untrusted_text()` fences `accessibility_tree` and untrusted text.
   - `visual_target.is_sensitive_window()` blocks cloud/VLM calls and mutating actions on auth/password/banking windows.
   - Only allowlisted PyAutoGUI calls (no `os.system`, `subprocess`, or arbitrary Python) may be emitted.
