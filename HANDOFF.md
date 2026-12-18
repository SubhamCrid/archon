# Archon — Project Handoff & Single Source of Truth

> **Identity:** Archon is a ground-up bilingual LLM **trained by Subham Roy**.
> **Agent Mode (Mandatory):** See [AGENTS.md](AGENTS.md) — act as a patient step-by-step guide (plain English, exact UI clicks/commands, one manual step at a time, always clarify when the laptop can stay OFF vs ON).
> **Rule:** Never update a decision here without also updating every coupled doc/config listed in [docs/START_TO_END_PLAYBOOK.md](docs/START_TO_END_PLAYBOOK.md#7-change-control--sync-matrix).

---

## 1. Locked Design Decisions

1. **Root Model & Gate:** Ground-up pretraining from random weights for **`Archon-150M`**, validated through a **3B-token end-to-end gate** (`Pretrain 3B -> Quick SFT -> Eval`) before full training. The `49,152` tokenizer and `uint16` shards remain 100% reusable if scaling to `Archon-350M` later.
2. **Architecture ([configs/archon_150m.yaml](configs/archon_150m.yaml)):**
   - Llama-style decoder-only Transformer: `18` layers, `d_model=768`, `12` query heads (`head_dim=64`), `4` KV heads (GQA 3:1), `d_ff=2048` (SwiGLU), `RMSNorm`, `RoPE` (`theta=100000.0`), tied embeddings, no biases, `max_seq_len=4096`.
   - Exact parameter count: **`151,023,360`** (`37,748,736` tied embeddings + `113,274,624` transformer blocks/final norm).
3. **Context Curriculum:** Two-stage pretraining over unified `4096`-row `uint16` shards:
   - **Stage 1 (`80%` tokens):** Reshape `(B, 4096)` → `(2B, 2048)` with `compute_segment_ids` + RoPE position reset.
   - **Stage 2 (`20%` tokens):** Full `(B, 4096)` context adaptation prior to SFT.
4. **Pretrain Scale & LR Schedule:**
   - **Pilot Gate:** `3B` tokens.
   - **Primary Full Run:** `20B` tokens using **WSD** (Warmup `2000` steps → Stable plateau `peak_lr=6e-4` to `17B` → Decay to `min_lr=6e-5` across `17B–20B`). Pre-decay `17B` checkpoint stays branchable to extend to `30B` if desired.
   - **16 GiB HBM-safe batching:** `global_batch_size=128` (`micro_batch_size_per_chip=4 × grad_accum_steps=4` baseline, auto-tuned up to `8 × 2` + `remat_every_n=0` + `ce_chunk=4096` via compile-time `memory_analysis() <= 14.5 GiB`), `bfloat16` MXU matmuls with `float32` accumulation, GQA-native attention / `SplashAttention` auto-probe, async `uint16` batch prefetching, and background HF uploads.
5. **Tokenizer & Protocol ([src/archon/protocol.py](src/archon/protocol.py)):**
   - Custom **`49,152`-vocab** `NFC` + explicit `Split` (`[\p{L}\p{M}]+` + `\p{N}{1,3}`) + `ByteLevel(use_regex=False)` BPE trained on a **~450 MB UTF-8 byte-balanced corpus**.
   - Atomic special tokens: `<|pad|>`, `<|bos|>`, `<|eos|>`, `<|im_start|>`, `<|im_end|>`, `<|tool_call|>`, `<|/tool_call|>`, `<|tool_response|>`, `<|/tool_response|>`, `<|reserved_0..3|>`.
   - Active `<|bos|>` prepended at doc/conversation start; `build_jinja_chat_template()` matches `format_conversation()` byte-for-byte including `<|tool_response|>` wrapping.
   - Canonical creator identity baked into `DEFAULT_SYSTEM_PROMPT`: `"You are Archon, a helpful bilingual assistant trained by Subham Roy."`
6. **Compute & Laptop-Off Ops:**
   - **Code Backup:** Private GitHub repo (`https://github.com/SubhamCrid/archon.git`, `main` branch).
   - **Headless Runs:** `kaggle kernels push -t 32400` (`CPU` 12h / `TPU v5e-8` 9h / `T4 x2` 12h). Laptop turns **off** after pushing.
   - **Checkpoint Sync:** Auto-push Orbax checkpoints (~1.6–2.1 GB) + loader cursors to a private **Hugging Face Hub** repo every **25 minutes / 1000 steps**, pruning older local checkpoints and exiting cleanly at **8h40m** (`520` min).
7. **Post-Training & Runtime:**
   - **Stage 2 (TPU):** Masked SFT (loss masked on `system`, `user`, `<|tool_response|>`) including creator-identity (`Subham Roy`), abstention, and cross-lingual web-QA dialogues.
   - **Stage 3 (TPU):** Offline Sandbox RFT + static-shape **DPO** (`beta=0.1`).
   - **Stage 4 (`T4 x2` FP16 after HF export):** Verifiable-reward **GRPO** (`TRL`) against `offline_web_sandbox.py` (uses 30h/wk GPU quota).
   - **Export & Local Runtime:** HF `LlamaForCausalLM` (`safetensors`) → GGUF (`Q8_0`, `Q4_K_M` ~100 MB) running on `llama.cpp` + stateful GBNF JSON + `trafilatura` Markdown extraction (`1,000–2,200` tokens).

---

## 2. Verified Dataset Plan (Zero-Placeholder Schemas)

### Stage 1: Pretraining (`20B` WSD Primary Mix, `uint16` Packed Shards)
- **44% English:**
  - `34%` `HuggingFaceFW/fineweb-edu` (`name="sample-10BT"`, `split="train"`, col `text`)
  - `10%` `HuggingFaceTB/smollm-corpus` (`name="cosmopedia-v2"`, `split="train"`, col `text`)
- **30% Hindi (Devanagari):**
  - `18%` `ai4bharat/sangraha` (`name="verified"`, `split="hin"`, col `text`)
  - `12%` `HuggingFaceFW/fineweb-2` (`name="hin_Deva"`, `split="train"`, col `text`)
- **6% Hinglish (capped repeats to prevent overfitting):**
  - `Abhishekcr448/Hinglish-Everyday-Conversations-1M` (cols `input` + `output`, ~1M short turns)
  - `Yugrathee28/Hinglish-dataset` (col `text`, 5k rows)
  - `ai4bharat/sangraha` (`name="synthetic"`, `split="hin_Latn"`, col `text`, 5.77M rows)
- **20% Code & JSON:**
  - `12%` `Avelina/python-edu-cleaned` (`split="train"`, col `text`, 7.67M rows)
  - `8%` `bigcode/starcoderdata` (`data_dir="json"`, col `content` — gated; fallback `bigcode/the-stack-smol-xl` filtered `ext == "json"`)

### Stage 2: SFT & Post-Training (`220k–280k` Dialogues, Assistant-Only Loss)
- **Dynamic Tool Calling:** `Team-ACE/ToolACE`, `Salesforce/xlam-function-calling-60k` (gated), `glaiveai/glaive-function-calling-v2`, `NousResearch/hermes-function-calling-v1`
- **Hindi & Hinglish Chat:** `ai4bharat/indic-align`, `MayurChawla/hinglish-instruct-dataset`, `DSMJ910/hinglish-instruct-10k`, `Sujalvc/hinglish-instruct-dataset`, `Abhishekcr448/Hinglish-Everyday-Conversations-1M`
- **English Chat:** `HuggingFaceTB/smoltalk`
- **Identity & Grounded Web QA + Abstention:** Mandatory **Subham Roy** identity Q&A (EN/HI/Hinglish) + offline BM25 web-QA trajectories (`web_search -> fetch_webpage -> grounded answer / abstention`)
- **Synthetic Bilingual Bridge (`T4 x2`, post-3B gate):** `Qwen3-4B` (`FP16`) synthesizing ~25k–35k cross-lingual tool + web-reading + abstention dialogues

### Stage 3: Held-Out Eval & Offline RL Sandbox
- Held-out `uint16` validation shards per domain (`en`, `hi_deva`, `hinglish`, `code_json`)
- `gorilla-llm/Berkeley-Function-Calling-Leaderboard` (BFCL) + bilingual Hindi/Hinglish tool subset
- Offline BM25 web sandbox (`rank-bm25` + cached clean Markdown pages + simulated empty/404 pages)

---

## 3. Current Repository State & Next Steps

### Completed & Verified
- Repository initialized with `.gitignore` and pushed to `https://github.com/SubhamCrid/archon.git` (`main`).
- Documentation synchronized (`README.md`, `HANDOFF.md`, `docs/CONSTRAINTS_AND_REALITY.md`, `docs/START_TO_END_PLAYBOOK.md`).
- `pyproject.toml` updated (removed `jax[tpu]` overwrite hazard on Kaggle TPU).
- `configs/archon_150m.yaml` and `src/archon/config.py` aligned to `20B WSD`, `6%` Hinglish, `2048 -> 4096` curriculum, `micro_batch=4/chip × 4 accum`, and `creator: "Subham Roy"`.
- `src/archon/protocol.py` fixed (`Subham Roy` identity, `<|bos|>`, Jinja `<|tool_response|>` parity).
- **Phase 1 & M1 Code + Throughput Upgrade Implemented (`24/24` local `pytest` passing):**
  - `src/archon/tokenizer/train_tokenizer.py` (`[\p{L}\p{M}]+` + `\p{N}{1,3}` + `ByteLevel(use_regex=False)`, ~450 MB UTF-8 byte-balanced corpus) & `check_fertility.py` (`--strict` M0 gate + matra integrity check).
  - `src/archon/data/pack_shards.py` (`BUCKET_SOURCES` verified schemas, `bos_id` + `eos_id` packing, `on_shard_flushed` callback, fail-on-zero-docs) & `scripts/kaggle_m0_prepare.py` (shard-by-shard HF upload/delete, `state.json` resume, `--pilot-3b`).
  - `scripts/kaggle_bootstrap.py` (pins Kaggle preinstalled `jax`/`libtpu`) & `kaggle/m0_prepare` + `kaggle/pretrain_tpu` metadata (`subhamcrid`, `SubhamCrid/archon-artifacts`).
  - `src/archon/data/stream_loader.py` (`prefetch_shards=8` pre-warmed across all 7 buckets + immediate delete + cursor resume), `src/archon/model/transformer.py` (GQA-native BF16-MXU attention + `SplashAttention` probe + selective `remat_every_n` + segment-reset RoPE), `src/archon/train/losses.py` (BF16-MXU chunked CE with `float32` accumulation), `src/archon/train/pretrain.py` + `scripts/kaggle_pretrain.py` (compile-time HBM auto-selector + TPU-side `uint16` segment IDs + async batch/HF pipeline + WSD + 4-domain val eval + `520`m clean exit).
- **Phase 0 (Accounts & CLI):** Private HF repo `SubhamCrid/archon-artifacts` created, gated datasets (`bigcode/starcoderdata`, `Salesforce/xlam-function-calling-60k`) accepted, `HF_TOKEN` attached in Kaggle UI Secrets, and Kaggle CLI (`>= 1.8.0`) authenticated via `~/.kaggle/access_token` (`subhamcrid`).
- **Phase 2 (`M0`) PASSED:** `subhamcrid/archon-m0-prepare` (`Version #5`) completed in ~3h53m; trained 440.5 MiB balanced `49,152` tokenizer + uploaded 3B pilot shards across all 7 buckets (`train` + `val`) to `SubhamCrid/archon-artifacts`.
- **Phase 3A (`M1` Smoke) PASSED:** `subhamcrid/archon-pretrain-tpu` (`--mode smoke`) completed cleanly on `TPU v5e-8` (`JAX 0.11.0`, `8` chips, zero HBM OOM, loss `10.9647 -> 7.9185`, Orbax step-5 checkpoint roundtrip verified).
- **Phase 3B Step 1 (`pilot-3b` Pretrain) PASSED:** Completed `step 5,723 / 5,723` (`3,000,500,224` tokens, final train loss `2.7697`) on `TPU v5e-8` using `fast_ga4_noremat` (`remat_n=0, ce=4096, ce_remat=True`).
  - Measured throughput: **`159,515 tok/s` (`3.29s/step`, `10.95 GiB/chip`)** at `seq=2048`, **`128,215 tok/s` (`4.09s/step`, `11.25 GiB/chip`)** at `seq=4096` (~`37.5–38h` projected for `20B`).
  - Final 4-domain val losses (`step 5723`): `en=2.9235`, `hi_deva=3.0416`, `hinglish=2.6825`, `code_json=1.5191` — all 4 domains dropped cleanly with zero divergence.
- **Phase 3B Step 2 Code Implemented & Locally Verified (`30/30` `pytest` passing):**
  - `src/archon/sft/offline_web_sandbox.py` (`OfflineWebSandbox` BM25 + 404/empty abstention + `trafilatura`-compatible `format_webpage_markdown`, `WEB_TOOLS`, cross-lingual web-QA generator).
  - `src/archon/sft/format_sft.py` (verified HF schema normalizers for `Team-ACE/ToolACE`, `ai4bharat/indic-align`, `DSMJ910/hinglish-instruct-10k`, `HuggingFaceTB/smoltalk`, `Subham Roy` identity dialogues, exact assistant-only loss masking, and EOS-isolated SFT sequence packing).
  - `src/archon/export/to_hf.py` (Flax/Orbax → HF `LlamaForCausalLM` `safetensors` exporter + `build_jinja_chat_template()` + pure-NumPy Llama reference verifier).
- **Phase 3B Step 2 (`pilot-3b-sft` Quick Pilot SFT + Eval on `T4 x2` `FP16`) PASSED (`gate_passed: true`):**
  - Exported `hf_exports/pilot-3b-sft` (`model.safetensors`, `float16`, ~302 MB) and `eval/pilot-3b-sft/eval_report.json` on `SubhamCrid/archon-artifacts`.
  - **BFCL Zero-Shot Tool Calling (`BFCL_v3_live_simple.json`, unseen):** **`18/20 = 90%`** valid `<|tool_call|>` syntax and function-name match.
  - **Creator Identity (`100%`):** Correctly identified as **Archon** trained by **Subham Roy** across EN, HI (Devanagari), and Hinglish.
  - **Fluency & Script Check:** Zero garbled Devanagari (`has_clean_devanagari == True`); minor greedy-decoding repetition and shallow knowledge depth at 3B tokens (expected before 20B), plus note for Phase 4D+ to split `offline_web_sandbox.py` into disjoint train vs held-out eval templates and add `repetition_penalty` to eval decoding.
- **Pre-Phase 4B TPU Speed & Compile Upgrade Implemented (`34/34` `pytest` passing):**
  - Audited `pilot-3b` TPU log: `SplashAttention` skipped by Kaggle `libtpu` age check (was probed twice), `ce_remat=False` OOMed (`24–48 GiB`), and `fast_ga4_noremat` left `3.25–3.55 GiB/chip` HBM free (`10.8m + 17.9m` compile).
  - Updated [transformer.py](src/archon/model/transformer.py) (precompute RoPE once, materialize mask inside `@jax.checkpoint`, `(G*Q)`-merged GQA matmul avoiding TPU `g=3` lane padding), [losses.py](src/archon/train/losses.py) (`optax.softmax_cross_entropy_with_integer_labels`), and [pretrain.py](src/archon/train/pretrain.py) (`remat_n=0`-first ladder up to `q_block=2048, ce=8192`, cached Splash probe, `/tmp/archon_jax_cache`, and Option B `--bench-profiles` support).

- **Phase 4A (`M0 3B -> 20B` Shard Expansion) PASSED:** All 4 exclusive-bucket Kaggle CPU workers (`archon-m0-prepare`, `archon-m0-worker-a`, `archon-m0-worker-b`, `archon-m0-worker-c`) completed cleanly (`KernelWorkerStatus.COMPLETE`, `0` GPU/TPU quota).
  - Verified on `SubhamCrid/archon-artifacts` (`shards/*/state.json` + manifests + `.npy` files): `all_completed=True`, `source_exhausted=False`, `missing=0` across all 7 buckets (`20,000,004,139` seen tokens = **`20.000B`**; **`206` train shards = `19,905,220,608` tokens (`19.905B`)** + **`14` val shards = `83,386,368` tokens (`0.0834B`)**).

### Master Progress Tracker (Done / In Progress / Pending)

- [x] **Phase 0:** GitHub backup (`main`), private HF repo `SubhamCrid/archon-artifacts`, gated licenses, Kaggle secrets + CLI.
- [x] **Phase 1 & M1:** Core config, protocol (`Subham Roy`), tokenizer, shard packer, transformer, chunked CE, stream loader, pretrain loop (`24/24` `pytest`).
- [x] **Phase 2 (`M0`):** `49,152` balanced tokenizer + `3B` pilot `uint16` shards (`train` + `val` across 7 buckets) on HF Hub.
- [x] **Phase 3A (`M1` Smoke):** TPU v5e-8 10-step smoke + Orbax save/restore roundtrip passed.
- [x] **Phase 3B (Step 1 — Pretrain `3B` Pilot):** Completed `step 5,723 / 5,723` (`3.00B` tokens, train loss `2.7697`, 4-domain val `en=2.9235 hi_deva=3.0416 hinglish=2.6825 code_json=1.5191`) and uploaded final checkpoint to `checkpoints/pilot-3b/`.
- [x] **Phase 3B (Step 2 — Quick Pilot SFT + Eval on `T4 x2`):** Passed (`gate_passed=True`, `BFCL=90%`, `identity=100%`, Devanagari matras intact); `hf_exports/pilot-3b-sft` + `eval_report.json` uploaded to HF Hub (`0` TPU quota spent).
- [x] **Phase 4A (Expand M0 `3B -> 20B`):** Completed across all 4 exclusive Kaggle CPU workers (`0` GPU/TPU quota); verified `20.000B` seen (`19.905B` packed train across `206` shards + `0.0834B` val across `14` shards, `0` missing) on `SubhamCrid/archon-artifacts`.
- [/] **Phase 4B (`20B` WSD Pretrain):**
  - **Session 1 Outcome (`4h50m`):** Trained smoothly to `step 3,340 / 38,147` (`1.751B` tokens, train loss `3.0621`, step-3000 val `en=3.3506 hi_deva=3.4152 hinglish=3.7288 code_json=1.8356`), then stopped at `17,442s` when HF Hub hit the `100 GB` free private storage limit (`Private storage limit reached for user SubhamCrid`). Last synced checkpoint: **`checkpoints/full-20b/step_0002688`** (`1,409,286,144` tokens = `1.409B`, `last_loss=3.1618`).
  - **Session 2 COMPLETE (`8h42m`, Clean `520m` Exit):** `subhamcrid/archon-pretrain-tpu` (`KernelWorkerStatus.COMPLETE`) resumed from `step 2,688` and finished cleanly at **`step 11,535 / 38,147`** (`6,047,662,080` tokens = **`6.048B`**, `last_loss=2.7030`, step-11500 val `en=3.1712 hi_deva=2.9442 hinglish=3.1267 code_json=1.4086`). `--bench-profiles` proved **`fast_ga4_noremat`** (`3.304s/step`, `10.98 GiB/chip`, steady `3.29s/step` = **`159,200 tok/s`**) beats `fast_ga2_noremat` (`4.059s/step`, `13.97 GiB/chip`) by 23%. HF Hub storage stayed locked at **`45.55 GB`** (`step_0011451`, `step_0011535`, `latest_meta.json`).
  - **Session 3 COMPLETE (`8h42m`, Clean `520m` Exit — `53.8%` Done):** `subhamcrid/archon-pretrain-tpu` (`Version 15`, `KernelWorkerStatus.COMPLETE`) resumed from `step 11,535`, compiled `fast_ga4_noremat` once (`~18.5m` total startup, `10.98 GiB/chip`, `159.2k tok/s`), and finished cleanly at **`step 20,529 / 38,147`** (`10,763,108,352` tokens = **`10.763B`**, `last_loss=2.6088`; step-20500 val `en=3.0760 hi_deva=2.8558 hinglish=3.0495 code_json=1.3530`, best dips `en=2.8504`, `hi_deva=2.8236`, `hinglish=2.3522`, `code_json=1.3364`). HF Hub storage remained locked at **`45.55 GB`** (`step_0020451`, `step_0020529`, `latest_meta.json`).
  - **Session 4 QUEUED (`Version 16`, `10.763B -> ~15.5B`):** `subhamcrid/archon-pretrain-tpu` (`KernelWorkerStatus.QUEUED`) resuming from `step 20,529 / 38,147` (`10.763B` tokens, `BENCH_PROFILES=0`, `fast_ga4_noremat` #1, `520m`). Remaining after Session 3 (`10.763B -> 20.000B`): **`~18h`** (`2` full `520m` sessions + `1` short ~`1h` final finish; weekly quota resets `2026-12-19 05:30 IST`).
- [ ] **Phase 4C (Synthetic Bilingual Bridge):** Implement & run `synth_t4.py` (`Qwen3-4B` FP16 on `T4 x2`) for ~25k–35k cross-lingual + abstention + **Subham Roy** identity dialogues.
- [ ] **Phase 4D (Full Masked SFT):** Implement & run full SFT (`220k–280k` dialogues on `TPU v5e-8`, assistant-only loss) + `eval_bilingual.py` baseline.
- [ ] **Phase 4E (Offline Sandbox RFT + DPO):** Implement `offline_web_sandbox.py` + `T4 x2` rollouts + static-shape `TPU v5e-8` DPO (`beta=0.1`) + verify eval lift.
- [ ] **Phase 4F (HF Export + Verifiable GRPO):** Implement `to_hf.py` (`max_abs_diff < 1e-3`) + `grpo_t4.py` (`TRL` `FP16` on `T4 x2`) + final eval lift check.
- [ ] **Phase 5 (GGUF + Local Runtime):** Export `F16` -> `Q8_0` / `Q4_K_M` GGUF and run `src/archon/runtime/web_agent.py` locally with GBNF + `trafilatura`.
