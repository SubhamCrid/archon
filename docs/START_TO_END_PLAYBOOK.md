# Archon-150M — Start-to-End Execution Playbook & Change Control

> **Purpose:** Complete step-by-step runbook from Git setup through local GGUF deployment, **plus strict Change-Control Rules** so any future parameter, dataset, or architecture edit stays 100% synchronized across docs, configs, tests, and Kaggle jobs.
> **Agent Mode (Mandatory):** Follow [AGENTS.md](../AGENTS.md) — walk the user through every phase **one small step at a time** in plain English with exact click paths, copy-paste commands, and clear ON/OFF laptop guidance.

---

## 1. Phase 0: Repository Safety & Cloud Account Setup (Local — Once)

1. **Git & GitHub Backup (Already configured or verify):**
   ```powershell
   git status
   git remote -v   # origin -> https://github.com/SubhamCrid/archon.git (main)
   ```
2. **One-Time Account Prerequisites (Browser):**
   - Private HF Hub repo created (e.g. `<user>/archon-artifacts`).
   - Accept gated dataset licenses on HF for `bigcode/starcoderdata` and `Salesforce/xlam-function-calling-60k`.
   - Kaggle account verified (phone + Persona ID for `TPU v5e-8`).
   - Add `HF_TOKEN` (write access) and `GITHUB_TOKEN` (read access if repo is private) to Kaggle Secrets.
3. **Rule for Brand-New Kaggle Notebook Slugs:**
   - First `kaggle kernels push` creates the slug without secrets attached.
   - Open the notebook once in Kaggle UI → **Add-ons → Secrets** → toggle `HF_TOKEN` (and `GITHUB_TOKEN`) ON. Every later `kaggle kernels push` preserves them.

---

## 2. Phase 1: Code & Protocol Alignment (Local + `pytest`)

Files coupled in Phase 1:
- `configs/archon_150m.yaml` + `src/archon/config.py`
- `src/archon/protocol.py` (`Subham Roy` identity, `<|bos|>`, Jinja `<|tool_response|>` parity)
- `src/archon/tokenizer/train_tokenizer.py` (`[\p{L}\p{M}]+` + `\p{N}{1,3}` regex, ~450 MB UTF-8 byte-balanced sampler) & `check_fertility.py`
- `src/archon/data/pack_shards.py` + `scripts/kaggle_m0_prepare.py` (verified bucket schemas, shard-by-shard HF upload/delete, `state.json` resume, fail-on-zero-docs guard)
- `scripts/kaggle_bootstrap.py` + `kaggle/` metadata stubs

**Local Verification Gate:**
```powershell
python -m pytest -v
```
All tests must pass before `git push`.

---

## 3. Phase 2: M0 Tokenizer & 3B Pilot Shards (Kaggle CPU — Laptop OFF)

1. Push `kaggle/m0_prepare` with `--pilot-3b` (`~6 GB` across 30 × 200 MB `.npy` shards).
2. Shut laptop off; let Kaggle CPU run (~3–4.5h, 0 GPU/TPU quota).
3. **M0 Pass Gate:**
   - `check_fertility.py` reports `roundtrip_ok == True` for EN/HI/Hinglish/JSON, Hindi `tokens_per_word <= 2.2`, and common matra words (`की`, `में`, `है`, `द्विभाषी`) are not severed.
   - All 7 bucket manifests (`train` + `val`) exist on private HF Hub with `> 0` tokens each; `/kaggle/working/` stayed `< 2 GB`.

---

## 4. Phase 3: M1 TPU Build & 3B-Token End-to-End Validation Gate

Build & locally unit-test `stream_loader.py` (`prefetch_shards=8`), `transformer.py` (GQA-native BF16-MXU Q-chunked attention + `SplashAttention` probe + selective `remat_every_n`), `losses.py` (BF16-MXU chunked CE with `float32` accumulation), and `pretrain.py` (compile-time HBM auto-selector + async batch/HF pipeline + WSD + 4-domain val eval + 8h15m exit).

### Step 3A: TPU Smoke Verification & Real Throughput Measurement
*(Note: Because interactive `/edit` TPU sessions also wait in `#500–#600` queues, never waste a queue on a standalone smoke test after `M1`; `pretrain.py` runs compile-time `memory_analysis()` auto-selection and logs live `tokens/sec` inside real runs.)*
Run `scripts/kaggle_pretrain.py --mode smoke`:
- Confirms `8` TPU v5e chips visible (Kaggle's preinstalled `jax` + `libtpu` untouched).
- Confirms `micro_batch=4/chip, seq_len=4096` executes 10 steps with **zero HBM OOM** and overfits 1 batch cleanly.
- Confirms Orbax checkpoint + loader cursor pushes to HF Hub and resumes on exact step/loss.

### Step 3B: 3B-Token Validation Gate (Headless Commits — Laptop OFF)
- **Pretrain 3B (`~3–4.5h` on `TPU v5e-8`):** `2.4B` @ `seq_len=2048` → `0.6B` @ `seq_len=4096`.
- **Quick Pilot SFT + Eval (`~15–25m` combined on `GPU T4 x2` FP16, saving TPU quota & queue):** Converts `checkpoints/pilot-3b` to HF `LlamaForCausalLM`, runs ~25k curated rows (`ToolACE` + `indic-align` + `hinglish-instruct-10k` + `smoltalk` + `Subham Roy` identity + ~1.5k offline web-QA rows via `sft_t4.py`), and immediately runs `eval_bilingual.py`.
- **3B Gate Pass/Fail Criteria:**
  - **PASS:** Validation loss drops smoothly in all 4 buckets (`en`, `hi_deva`, `hinglish`, `code_json`); EN/HI-Deva/Hinglish output is grammatically readable; SFT emits valid `<|tool_call|>...<|/tool_call|>` on basic `web_search` / `fetch_webpage` prompts and remembers it was trained by **Subham Roy**.
  - **FAIL (DO NOT scale to 20B):** Any language bucket stays flat/diverges, Devanagari garbles, TPU MFU stalls below ~15% due to I/O, or SFT ignores tool tags. Fix root cause before spending 20B quota.

---

## 5. Phase 4: Full `20B` WSD Pretrain & Post-Training Stack (`M2`–`M6`)

1. **Full M0 Shard Prep (Kaggle CPU, Laptop OFF):** Stream & upload remaining shards up to `20B` tokens (~40 GB on HF Hub, or `30B` = ~60 GB if extending later).
2. **`20B` WSD Pretraining (`TPU v5e-8`, Laptop OFF, ~31–38h total across ~2 weekly resets; supports optional `ARCHON_BENCH_PROFILES=1` / `--bench-profiles` to time top 2 fitting `grad_accum` profiles on Session 1):**
   - **0B → 16B:** `seq_len=2048` (Stage 1, `80%`), stable LR `6e-4`.
   - **16B → 17B:** Transition to `seq_len=4096` (Stage 2), still on stable LR `6e-4`. Save branchable **`ckpt-17B-plateau`** on HF Hub!
   - **17B → 20B:** Decay `6e-4 → 6e-5` at `seq_len=4096`. *(If later expanding to `30B`, branch directly from `ckpt-17B-plateau` to `27B` stable → `30B` decay.)*
3. **Synthetic Bilingual Bridge (`T4 x2`, FP16, Laptop OFF):** Run `synth_t4.py` (`Qwen3-4B`) to generate ~25k–35k cross-lingual (`HI/Hinglish user -> EN search/page -> HI/Hinglish answer`), abstention, and **Subham Roy** identity dialogues.
4. **Masked SFT (`TPU v5e-8`, Laptop OFF):** Train 2–3 epochs on ~220k–280k dialogues (`system`, `user`, `<|tool_response|>` masked out). Run `eval_bilingual.py` (**Baseline SFT score**).
5. **Offline Sandbox RFT + DPO (`T4 x2` rollouts → `TPU v5e-8` DPO, Laptop OFF):**
   - Generate 4–8 rollouts/prompt against `offline_web_sandbox.py`.
   - Score deterministically (tool-vs-no-tool routing, JSON schema, abstention, user script match) → train static-shape DPO (`beta=0.1`). Run `eval_bilingual.py` (**verify lift over SFT**).
6. **HF Export + Verifiable-Reward GRPO (`T4 x2` FP16, Laptop OFF):**
   - Export DPO Orbax weights via `to_hf.py` (`LlamaForCausalLM`, `max_abs_diff < 1e-3`).
   - Run `grpo_t4.py` (`TRL` `GRPOTrainer`, `FP16`) against `offline_web_sandbox.py` with purely programmatic rewards (routing, JSON, abstention, script consistency). Run `eval_bilingual.py` (**confirm final lift over DPO without Hindi fluency regression**).

---

## 6. Phase 5: GGUF Export & Local Runtime (`MSI Laptop`)

1. Convert final winning HF checkpoint (GRPO if improved, else DPO) → `F16` GGUF → `Q8_0` (~170 MB) & `Q4_K_M` (~100 MB).
2. Download `Q4_K_M` / `Q8_0` (~100–170 MB) to laptop; run `src/archon/runtime/web_agent.py` with stateful GBNF JSON constraints and `trafilatura` Markdown extractor (`1,000–2,200` tokens).

---

## 7. Change-Control & Sync Matrix (Mandatory Rules When Anything Changes)

**Golden Rule:** *Never edit a number, dataset, special token, or path in one file without updating every coupled file in the same commit and passing `python -m pytest -v`.*

| If You Change... | You MUST Update Together in the Same Commit | Mandatory Re-Verification |
| :--- | :--- | :--- |
| **Model dims / `vocab_size` / `max_seq_len`** | `configs/archon_150m.yaml` + `src/archon/config.py` + `HANDOFF.md` + `tests/test_config.py` | If `vocab_size` or `max_seq_len` changed **after M0**, re-train tokenizer and re-pack `uint16` shards! |
| **Special tokens / ChatML / Creator identity** | `src/archon/protocol.py` (`DEFAULT_SYSTEM_PROMPT` & `build_jinja_chat_template()`) + `configs/archon_150m.yaml` + `HANDOFF.md` + `tests/test_protocol.py` | Re-verify Python ↔ Jinja byte-equality; if special tokens changed after M0, re-train tokenizer & re-pack! |
| **Tokenizer regex or corpus balance** | `src/archon/tokenizer/train_tokenizer.py` + `check_fertility.py` + `docs/CONSTRAINTS_AND_REALITY.md` | Re-run fertility gate (`<= 2.2` tok/word Hindi) and **re-pack all `uint16` shards** (never mix tokenizers across shards!). |
| **Pretrain dataset repo / columns / mix weights** | `configs/archon_150m.yaml` + `scripts/kaggle_m0_prepare.py` + `HANDOFF.md` + `docs/CONSTRAINTS_AND_REALITY.md` | Verify HF `datasets-server` columns & `mix` sum == `1.0`; never silently skip a `0`-doc bucket. |
| **Batch / Microbatch / WSD / Curriculum split** | `configs/archon_150m.yaml` + `src/archon/train/pretrain.py` + `HANDOFF.md` + `docs/START_TO_END_PLAYBOOK.md` | Confirm `micro_batch * grad_accum * 8 == global_batch_size` and run `--mode smoke` on TPU if HBM allocation increases. |
| **Tool schema or `fetch_webpage` truncation format** | `src/archon/protocol.py` + `src/archon/sft/offline_web_sandbox.py` + `src/archon/sft/format_sft.py` + `src/archon/runtime/web_agent.py` | Runtime Markdown extract format and SFT `<|tool_response|>` format **must remain identical**; re-check SFT/eval formatting tests. |
| **Hardware / Kaggle limits / Dependencies** | `pyproject.toml` + `scripts/kaggle_bootstrap.py` + `docs/CONSTRAINTS_AND_REALITY.md` | Confirm `jax[tpu]` is never overwritten on Kaggle TPU and `T4` scripts specify `FP16` (no `BF16`). |
