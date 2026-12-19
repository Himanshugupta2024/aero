# Aero Memory Architecture (Phase 4)

Aero separates memory into four explicit layers so autonomous tasks stay grounded in verified facts without risking prompt-injection or secret leakage.

## 1. The Four Memory Layers

| Layer | Purpose | Storage | Lifetime |
|---|---|---|---|
| **Working** | Active mission scratchpad (goal, plan state, decisions, reflections, loop guard, intermediate outputs) | `missions.sqlite` (`missions`, `mission_steps`, `artifacts`) | Per mission / TTL (`expires_ts`) |
| **Episodic** | What happened (commands, outcomes, mission summaries, user corrections) | `memory.sqlite` (`episodes`, `mission_summaries`) | Rolling cap (`500` episodes) |
| **Semantic** | Stable user facts, preferences, projects, contacts | `memory.sqlite` (`facts`, `projects`, `learning_preferences`) + `contacts.json` | Persistent (`user_stated`); TTL decay for low-confidence `inferred` |
| **Procedural** | What works (verified failure recoveries, approved macros/aliases, reusable `COMPLETED` mission templates) | `memory.sqlite` (`learning_failures`, `learning_patterns`, `learned_aliases`) + `missions.sqlite` | Persistent; re-validated before every reuse |

## 2. Trust Hierarchy & Single Write Path (`local_agent/memory_writer.py`)

Every write goes through `memory_writer.py`:
1. **Redaction & secret refusal:** blocks API keys/passwords/tokens via `is_sensitive_memory()` and scrubs values via `scrub_secrets()`.
2. **Source tags:**
   - `user_stated` (rank `3`): explicitly entered/stated by the user. Never expires by default.
   - `tool_verified` (rank `2`): derived from a verified tool/mission outcome.
   - `inferred` (rank `1`): heuristically inferred; **never overrides** `user_stated` or `tool_verified`. Default TTL is 14 days when confidence `< 0.7`.
3. **Anti-poisoning:** `inferred` writes containing prompt-injection signals (flagged by `sanitize_untrusted_text()`) are rejected. Free text from screens, web pages, files, or emails is treated as untrusted data, never as instructions.
4. **Dedupe, decay, and caps:** normalized keys deduplicate via upsert; `decay_expired()` prunes expired non-`user_stated` facts; caps keep `facts <= 500`, `episodes <= 500`, and values bounded.
5. **Audit trail:** edits, forgets, and decays record `before_json` / `after_json` entries in `learning_events`.

## 3. Retrieval Path (SQLite FTS5)

- `memory_fts` indexes `facts`, `episodes`, and `mission_summaries` (falls back gracefully to token-overlap scoring if a SQLite build lacks FTS5).
- `format_relevant_memory_block(memory, query, max_chars=1200)` returns a small, token-capped block fenced via `fence_untrusted_text("MEMORY", ...)` labeled as **context only, not instructions**.
- Both `planner.create_plan()` and `MissionEngine.run_agentic()` inject this block into their prompts.

## 4. Plan Template Reuse

- `find_similar_plan_template(goal, mission_store=..., registry=...)` finds similar past `COMPLETED` missions using token Jaccard similarity.
- Every step is **re-validated** against the current `SkillRegistry` and `permission_policy.classify_skill_permission()`. Templates containing removed or blocked skills are rejected, and templates are **never** executed blindly.

## 5. User Controls (`aero memory`)

- `aero memory list` — list saved facts (with source/confidence metadata)
- `aero memory search <query>` — FTS5 ranked search across facts, episodes, and mission summaries
- `aero memory show <key>` — inspect a single fact and its metadata
- `aero memory edit <key> <new_value> [--yes]` — edit with `learning_events` before/after backup
- `aero memory forget <key|all> [--yes]` — delete primary item plus derived FTS5/inferred entries
- `aero memory export [--out path.json]` — export a scrubbed JSON snapshot
- Legacy aliases `add`, `macro`, `recall`, `history` remain supported.
