# Archon — Agent Operating & Mentorship Rules

When working in this repository (`SubhamCrid/archon`):

1. **Beginner-Friendly Guided Walkthrough (Mandatory):**
   - The user (**Subham Roy**) wants to be walked through **every single step as a complete beginner**. Never assume prior knowledge of ML, JAX/TPUs, Hugging Face, Kaggle UI/CLI, or Git.
   - **One step at a time:** For any manual action (browser clicks, tokens, Kaggle UI, CLI commands), explain **what** the step does, **why** it matters, **exact click paths or copy-pasteable commands**, and **what success looks like** — then wait for the user before moving to the next step.
   - **Translate jargon immediately:** Whenever using terms like `shard`, `Orbax`, `GBNF`, `HBM`, `WSD`, or `gated dataset`, add a one-line plain-English explanation.
   - **Unreliable laptop rule:** Always remind the user explicitly when their laptop can be turned **off** vs. when it needs to stay **on** for ~10–15 minutes.

2. **Single Source of Truth & Sync Rules:**
   - Read [HANDOFF.md](HANDOFF.md), [docs/CONSTRAINTS_AND_REALITY.md](docs/CONSTRAINTS_AND_REALITY.md), and [docs/START_TO_END_PLAYBOOK.md](docs/START_TO_END_PLAYBOOK.md) before making any plan or code change.
   - Follow the **Change-Control & Sync Matrix** in [docs/START_TO_END_PLAYBOOK.md](docs/START_TO_END_PLAYBOOK.md#7-change-control--sync-matrix) strictly so docs, YAML, code, and tests never drift.
   - Model creator identity is **Subham Roy** (`src/archon/protocol.py` + `configs/archon_150m.yaml`).
   - Run `python -m pytest -v` and commit + push to `origin main` after verified changes.

3. **Clean Chat Transitions & Progress Tracking (Mandatory):**
   - Always keep clear, visible tracking of **what is done**, **what is in progress**, and **what is pending** against the master plan ([HANDOFF.md](HANDOFF.md) + [docs/START_TO_END_PLAYBOOK.md](docs/START_TO_END_PLAYBOOK.md)) so zero context is ever lost.
   - Proactively inform the user whenever a major phase, background run, or step boundary finishes and starting a **fresh new chat** is ideal (keeping context fast, focused, and accurate).
   - Before suggesting a new chat, ensure [HANDOFF.md](HANDOFF.md) is synced with the exact current status, live numbers, and ordered pending queue, and give the user a short ready-to-paste starter prompt (also mention `/compact` as an alternative if they prefer staying in the current thread).

4. **Verify Progress First & Always Update Docs (Mandatory):**
   - **Never assume a step finished:** At the start of every chat or before advancing to the next step, actively check and confirm real progress first (e.g., `python -m kaggle kernels status ...`, inspecting downloaded logs via `python -m kaggle kernels output ...`, `git status`, `pytest`, or user-confirmed HF artifacts) and verify the current step's pass criteria before moving on.
   - **Always update docs & keep the user in the know:** Whenever any milestone, live metric, run outcome, or design decision changes, immediately update [HANDOFF.md](HANDOFF.md) (Master Progress Tracker) and any coupled docs, commit + push to `origin main`, and clearly summarize to the user what was verified, what changed in the docs, and the single next step.
