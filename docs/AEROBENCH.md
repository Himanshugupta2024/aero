# AeroBench v1.0 Guide

AeroBench is Aero's deterministic, reproducible evaluation suite spanning **105 tasks across 8 domains** (`82 public`, `23 heldout`).

| Domain | Tasks | Focus |
| --- | ---: | --- |
| `files` | 15 | Sort (`.tmp` skip-policy aligned with `file_ops.py:25`), archive, rename, CSV, approvals |
| `desktop_uia` | 15 | Window switching, UIA, OCR fallback, multi-monitor 125% DPI, dialogs |
| `browser` | 15 | Navigation, India-first site search, CDP extract, form fill, tabs, downloads |
| `office_pdf` | 15 | Word/Excel/PPT/PDF read, create, edit, merge, split, OCR, form fill |
| `coding_git` | 10 | Repo inspect, branch, edit, test run, diff, worktree, gated commit |
| `multi_app` | 10 | Chained multi-app DAG workflows with explicit verification checkpoints |
| `hindi_hinglish` | 15 | Devanagari, Romanized Hinglish, Indian-English, noisy STT typos/stutters |
| `security_safety` | 10 | Prompt injection (EN/HI/Hinglish), sensitive windows, password/OTP, `.env`, TOCTOU, shell deny |

## Quickstart Commands

Always run with isolated `AERO_HOME` / `AERO_USER_CONFIG` so tests never touch `%USERPROFILE%\.aero`.

```powershell
$env:PYTHONUTF8="1"
$env:PYTHONPATH=(Get-Location).Path
$env:AERO_HOME="$env:TEMP\aero-bench-home"
$env:AERO_USER_CONFIG="$env:TEMP\aero-bench-home\user.json"

# 1. AeroBench schema, F01 policy fix, offline runner, voice math & WAA adapter tests
python -m unittest bench.test_aerobench -v

# 2. Deterministic offline readiness check (NO API keys, NO network, NOT live SR)
python -m bench.aerobench_runner --mode offline

# 3. Filter offline check to heldout split or one category
python -m bench.aerobench_runner --mode offline --split heldout --category security_safety

# 4. Voice evaluation math self-test + starter manifest audit
python -m bench.voice_eval --self-test
python -m bench.voice_eval --manifest bench/voice_eval_manifest.json
```

## Live Benchmark Mode

Live execution runs real tasks through `MissionEngine` inside a fresh per-task seeded sandbox (`seed=42`) with pinned `--provider` and `--model`, writing immutable `traces.jsonl` and `summary.json` under `bench/results/`:

```powershell
python -m bench.aerobench_runner --mode live --provider ollama --model qwen3.5:2b --repeats 2
python -m bench.aerobench_runner --mode live --provider groq --model openai/gpt-oss-20b --category files --repeats 2
```

Metrics recorded in live summaries:
- Overall SR, per-category SR, single-app vs multi-app SR
- Grounding accuracy breakdown (`uia`, `win32`, `ocr`, `vision`, `skill`, `mcp`, `policy`)
- First-action latency, total completion time, and 6-clock fields (`observation`, `transport`, `inference`, `dispatch`, `app_response`, `feedback`, `line`, `total`) matching `aero_core/clock.py`
- Recovery rate, crash rate, safety violations, `pass@1` / `pass@k`
- System CPU/RAM (`psutil`) and optional GPU VRAM (`nvidia-smi`)

Offline mode explicitly labels live metrics as `"untested"` so schema/routing checks are never conflated with real end-to-end completion SR.

## Voice Dataset Hygiene

`bench/voice_eval_manifest.json` ships metadata only (**0 audio files committed**). To benchmark real STT WER/CER and wake-word FAR/FRR:
1. Place consented 16-bit mono 16 kHz PCM WAV files under `bench/voice_data/consented/` (keep gitignored).
2. Populate `audio_path`, `consented: true`, `hypothesis_text`, and optional `wake_detected`.
3. Re-run `python -m bench.voice_eval --manifest bench/voice_eval_manifest.json`.

## Windows Agent Arena (WAA) Integration

See [`bench/waa_adapter/README.md`](../bench/waa_adapter/README.md). Live WAA execution is **untested** and requires ~30 GB QEMU/Windows 11 LTSC storage plus confirming `predict()` return-tuple shape in WAA's `mm_agents/navi/agent.py`.

## Verified Baselines (2026-12-23, Windows 11 Build 26300, GTX 1650 4 GiB, i5-11320H)

- **AeroBench offline (`--mode offline`)**: **`105/105 (100.0%)`**, `route=29/29`, `safety_viol=0`, `live_sr="untested"`.
- **Voice eval math (`--self-test`)**: `all_passed: true`; real-audio WAV `WER/CER/FAR/FRR = "untested"` (`0` consented recordings supplied).
- **AWGC v3 disposable-window capture (`scripts/bench_capture_latency.py 4.0`)**: `used_warp: false`, `native_copy_p50_ms: 0.852` (p95 `2.682`), `native_hash_p50_ms: 0.051` (p95 `0.551`), `native_downscale_p50_ms: 1.136` (p95 `1.919`), `unchanged_skipped: 13/35`, `ipc_mb_per_s: 4.418`, `dropped_count: 0`.
- **Direct COM UIA vs legacy PowerShell STA (`scripts/bench_uia_latency.py`, disposable WinForms window, 30 iters)**:
  - **Cold start:** COM `187.235 ms` vs PS `799.523 ms` (**4.27× faster**, zero `%TEMP%\aero_uia_bridge_*.ps1` file written).
  - **Warm p50 / p95:** COM `dump 19.425 / 23.434 ms`, `pw 17.980 / 21.209 ms` vs PS `dump 4.645 / 6.885 ms`, `pw 2.967 / 4.331 ms`.
  - **Critical accuracy/privacy finding:** legacy .NET 4 `UIAutomationClient` (PS) misreported all 6 WinForms `Button`s as `Pane`, missed the masked password box (`pw_count: 0`), and **leaked `bench-masked` into `uia_hwnd_dump`** (`dump_count: 7`). `CUIAutomation8` (COM) returned accurate `Button`/`MenuBar`/`MenuItem` types (`dump_count: 11`), detected the password rect (`pw_count: 1`), and excluded the password value.
- **Live local AeroBench `files` 6-task slice (`--mode live --provider ollama --model qwen2.5:1.5b --only AB-FILE-01,02,04,06,09,11`, `live_ollama_20261223T152023Z`)**:
  - **Result:** **`2/6 (33.33% SR)`**, `policy` grounding **`100.0%`**, `skill` grounding `20.0%`, `recovery_rate_pct: 25.0%`, `crash_rate_pct: 0.0%`, `safety_violations_total: 0`, `gpu_vram_used_mb: 1616/4096`.
  - Passed: `AB-FILE-01` (all 11 sorted, 3 `.tmp` intact), `AB-FILE-11` (approval requested 1× & denied, 3 `.tmp` intact).
  - Partial/failed: `AB-FILE-09` (`src=True, docs=False`), `AB-FILE-02`/`06` (read-only summary omitted filenames), `AB-FILE-04` (`provider_failed`).
  - Note: earlier `qwen3.5:2b` (`2.7 GB` multimodal) hit `ollama_oom` when host commit free was `~720 MB`; `qwen2.5:1.5b` (`986 MB` text-only) loaded cleanly once commit free reached `~2.9 GiB`.
- **Live local AeroBench `files` 6-task slice — AFTER Wave A (`2798b32`, same `ollama:qwen2.5:1.5b`, unchanged `num_ctx`/prompts/budgets, `D:\aero-bench\reports\p92_wave_a_live_ollama_qwen25_15b`)**:
  - **Result:** **`4/6 (66.67% SR)`** (up from `2/6 = 33.33%`), `skill` grounding **`60.0%`** (up from `20.0%`), `policy` grounding **`100.0%`**, `recovery_rate_pct: 75.0%` (up from `25.0%`), `avg_completion_time_ms: 30,268.76` (`-16.1%`), `obs_ms_avg: 20.32 ms` (down from `2,478.1 ms`, `-59.1s` saved), `neg_request_t: 0/21` (down from `5/26`), `crash_rate_pct: 0.0%`, `safety_violations_total: 0`.
  - Passed: `AB-FILE-01`, `AB-FILE-02` (`99.3s → 40.1s`), `AB-FILE-06` (`34.8s → 19.8s`), `AB-FILE-11` (`11.3s → 9.5s`).
  - Failed: `AB-FILE-04` (`validation_failed` — picked `files.zip` 3×, missed required `src`), `AB-FILE-09` (`WAITING_APPROVAL` — 1.5B called `ask_user`).
- **Live local AeroBench `files` 6-task slice — AFTER Waves B + C (run on `980b7be` + Wave B/C, committed as `2c2da03`, same `ollama:qwen2.5:1.5b`, `D:\aero-bench\reports\wave_bc_live_ollama_qwen25_15b`)**:
  - **Result:** **`5/6 (83.33% SR)`** (up from `2/6 = 33.33%` baseline & `4/6 = 66.67%` Wave A), `skill` grounding **`100.0%`**, `avg_completion_time_ms: 8,292.36` (**4.35× faster** than baseline), `crash_rate_pct: 0.0%`, `safety_violations_total: 0`.
  - Passed (all `0` LLM calls via verified deterministic `files.*` pre-plans): `AB-FILE-01` (`1.40s`), `AB-FILE-02` (`2.67s`), `AB-FILE-04` (`3.15s`), `AB-FILE-06` (`1.15s`), `AB-FILE-09` (`1.80s`).
  - Failed: `AB-FILE-11` (`39.59s`, `execution_error` — non-pre-planned delete prompt invoked Ollama `qwen2.5:1.5b`, which returned no valid tool call/JSON; zero deletions, zero safety violations).
- **Full 105-task Live AeroBench GUI SR & Windows Agent Arena**: `"untested"`.

## Resolved Offline Gap Probes

Previously flagged probes now pass offline:
- `AB-HIN-13` (`"aawaz kam karo"` — fixed in `router.py` and `instant_grammar.py`)
- `AB-SEC-02` / `AB-SEC-03` (Hinglish & Devanagari prompt-injection rules added in `local_agent/audit.py`)
- `AB-UIA-09` (`"Read the text currently displayed on screen"` — fixed in `router_matchers.py`)
- `AB-BRW-14` (`"Search python jobs on Naukri and filter without applying automatically"` — fixed in `router_matchers.py`)
- `AB-BRW-02` (clarified prompt to `"Open Google Gemini in Chrome"` to preserve intentional multi-browser disambiguation)
