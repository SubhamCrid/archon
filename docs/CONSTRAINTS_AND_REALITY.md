# Archon: Constraints & Engineering Reality

Every hard constraint below was verified against hardware specs, Hugging Face schemas, and Kaggle platform limits so there are no surprises during training or deployment.

---

## 1. Local Laptop Constraints ("Unreliable Laptop")
- **Observed Machine:** MSI Pulse GL66 12UEK, Intel i9-12900H, **15.71 GB RAM**, RTX 3060 Laptop GPU (**6144 MiB VRAM**, ~56°C idle), Windows, **Python 3.14.7**.
- **Operational Consequences:**
  1. **Cannot stay on overnight / unattended:** Interactive Kaggle sessions time out after ~20–60 minutes if the laptop sleeps, crashes, overheats, or loses Wi‑Fi. All heavy runs MUST use headless **`kaggle kernels push`** / **`Save & Run All`** so the laptop can be powered off immediately after launching.
  2. **Never use laptop as data/compute host:** 6 GB VRAM + 16 GB RAM cannot pretrain, run 4B synthetic data generation, or hold large shard buffers. Heavy artifacts move **Cloud ↔ Cloud (HF Hub ↔ Kaggle)** only.
  3. **Python 3.14.7 wheel mismatch:** Local laptop runs pure-Python/NumPy/CPU tests (`python -m pytest -v`) only; Kaggle VMs run Python 3.10–3.12.
  4. **Mandatory GitHub Backup:** All source/config/doc edits must be committed and pushed to `https://github.com/SubhamCrid/archon.git` (`main`).

---

## 2. Kaggle Hardware, Quotas, Queues & Environment Rules
- **`TPU v5e-8` (Pretraining, Masked SFT, DPO):**
  - **8 chips × 16 GiB HBM = 128 GiB total HBM** (~197 TFLOPs BF16/chip = 1,576 TFLOPs total). Each chip only holds its own data-parallel slice in **16 GiB**!
  - **~20 hours/week** quota (requires phone + Persona identity verification).
  - **9 hours max** per session; scripts must save + upload + **exit cleanly at 8h40m (`520` min)**.
  - **Queue Reality:** Both `Save & Run All` / `kaggle kernels push` AND interactive `/edit` TPU sessions regularly wait in `#500–#600` queues during peak hours. Never waste a queue wait on a separate short test run; `pretrain.py` uses compile-time `memory_analysis()` HBM auto-selection and a startup `SplashAttention` probe so real training jobs self-verify safely before step 1.
  - **CRITICAL `pip` Rule:** **NEVER run `pip install jax[tpu]` on Kaggle TPU VMs.** Upgrading `jax` breaks Kaggle's preinstalled `libtpu` binding. Install only compatible pure-Python/Flax/Optax packages around preinstalled `jax`.
- **`GPU T4 x2` (Synthetic SFT Gen, Verifiable GRPO, Eval):**
  - **2 × 16 GB VRAM = 32 GB total** (~130 TFLOPs FP16 total). Turing (`sm_75`): **NO native BF16 tensor cores, NO FlashAttention-2**. Always run PyTorch/vLLM/TRL on T4 in **`FP16`**, never `BF16`.
  - **Observed account quota: `6.0 hours/week` (`21,600s`, resets Saturday `00:00 UTC` / `05:30 IST`)**, **12 hours max** per session, ~2 concurrent GPU sessions max. *(Never spend GPU quota benchmarking TPU JAX profiles — CUDA `T4` cannot measure `TPU v5e-8` BF16 MXU speed or HBM.)*
- **Kaggle CPU (Tokenizer & M0 Sharding):**
  - **0 GPU/TPU quota cost**, 12h max session, up to ~5 concurrent batch CPU sessions.
- **CLI Secret Attachment Rule:**
  - `kaggle kernels push` cannot bind secrets to a brand-new notebook slug (and Kaggle CLI pushes can drop UI secret toggles). Push with `--no-run` (or after pushing), open the kernel in the Kaggle UI (**Add-ons → Secrets**), toggle `HF_TOKEN` (and `GITHUB_TOKEN`) ON, and click **Save & Run All**.

---

## 3. 16 GiB/Chip HBM & Storage Math (Critical)
- **Why Naive Batching OOMs Immediately:**
  - At `global_batch_size=128` (`16` seqs/chip × `4096` = `65,536` tokens/chip), a `float32` logits tensor (`65,536 × 49,152 × 4 bytes`) is **12.0 GiB per chip** (plus softmax/grad copy = ~24 GiB > 16 GiB HBM), and naive attention scores (`16 × 12 × 4096 × 4096 × 4`) are **12.0 GiB per layer**.
  - **Mandatory Solutions:**
    1. **Auto-Probed `SplashAttention` + Pure-XLA GQA BF16-MXU Kernel:** Probes Pallas `SplashAttention` once at startup (`use_splash: "auto"`), caching `libtpu` version-gate failures across `seq_len` transitions so `seq=4096` skips duplicate probes. Pure-XLA GQA uses direct grouped `einsum("bqmgd,bkmd->bmgqk", ...)` without 5D transposes, precomputes RoPE `(cos, sin)` once per forward pass, and materializes causal/segment masks inside `@jax.checkpoint` (`q_block=1024`, `bfloat16` MXU inputs with `float32` accumulation, zero 3× KV copy).
    2. **Compile-Time HBM Auto-Selector (`<= 14.5 GiB/chip`) + Optional `--bench-profiles`:** Prioritizes `remat_every_n=0` with `q_block=1024, ce=4096` (`fast_ga2_noremat` → `fast_ga4_noremat`) strictly ahead of `q2k`/`ce8k` and `remat_n > 0` fallbacks (`q=2048, ce=8192` regressed speed to `4.31s/step` vs `3.29s/step` in `pilot-3b`), with optional `--bench-profiles` to time top 2 fitting `grad_accum` strategies. Uses `/tmp/archon_jax_cache` for persistent XLA caching.
    3. **Microbatch gradient accumulation:** `micro_batch_size_per_chip = 4` × `grad_accum_steps = 4` at `4096` (auto-scaled to `8 × 2` when HBM permits).
    4. **Fused BF16-MXU Chunked Cross-Entropy (`chunk_size=4096..8192`, `ce_remat=True`):** Accumulates `float32` logits via `lax.dot_general(preferred_element_type=float32)` and `optax.softmax_cross_entropy_with_integer_labels`, cutting peak logits HBM < 1.6 GiB/chip.
- **Disk & Shard Streaming Math:**
  - `20B` `uint16` tokens = **~40 GB** (`30B` = ~60 GB); Kaggle `/kaggle/working/` limit is **~20 GB**.
  - **M0 Rule:** Upload every ~200 MB (`100M`-token) `.npy` shard to private HF Hub immediately on flush, update `state.json`, and **delete the local `.npy`** so `/kaggle/working/` stays < 2 GB.
  - **Training Stream Rule:** `stream_loader.py` prefetches `8` shards (1 per bucket) into `/tmp/archon_cache/`, double-buffers `uint16` batches asynchronously to TPU (computing `segment_ids` on-device), and deletes each shard immediately after consumption.
  - **Orbax Checkpoint & HF Storage Rule:** Keep only 1–2 latest local checkpoints (~1.6–2.1 GB each), push to HF Hub asynchronously in a background thread every **25 min / 1000 steps**, prune older local **and remote HF Hub** checkpoints (`keep_last=2`, preserving `ckpt-17B-plateau`) + run `super_squash_history` so total private HF storage stays around `~42–45 GiB` well below HF's `100 GB` free private limit.

---

## 4. Tokenizer, Protocol & Dataset Realities
- **Devanagari `\p{M}` Splitting Hazard:** GPT-2's default `ByteLevel(use_regex=True)` splits `\p{L}+` without `\p{M}`, severing Devanagari consonants from matras (`ा, ि, ी, ्, ं`) before BPE runs. Always use an explicit `Split` regex binding `[\p{L}\p{M}]+` and `\p{N}{1,3}` before `ByteLevel(use_regex=False)`, trained on a **UTF-8 byte-balanced** (~450 MB) corpus.
- **Protocol Parity:** Both `format_conversation()` and HF `build_jinja_chat_template()` must prepend `<|bos|>`, wrap `tool` turns in `<|tool_response|>...<|/tool_response|>`, use consistent JSON formatting, and carry creator attribution (**Subham Roy**).
- **Verified Dataset Realities:**
  - `HuggingFaceTB/smollm-corpus` (`python-edu`) has only `blob_id` metadata (no `text` column) → replaced by `Avelina/python-edu-cleaned` (`text` col, 7.67M rows).
  - `L3Cube-HingCorpus` is invalid (HF 401), `Hinglish-Everyday-Conversations-1M` uses `input`/`output` (~15–25M tokens), and `Yugrathee28/Hinglish-dataset` is 5k rows (~150k tokens) → Hinglish capped at **`6%`** blending those with `ai4bharat/sangraha` (`synthetic`, `hin_Latn`).
  - `ai4bharat/sangraha` uses `name="verified", split="hin"` (not `split="train"`).
  - `bigcode/starcoderdata` and `Salesforce/xlam-function-calling-60k` are `gated: auto` (accept licenses on HF first).

---

## 5. Model Capacity, RL & Runtime Realities (`150M`)
- **Capacity Ceiling:** `113.27M` non-embedding parameters shared across 3 scripts + Python/JSON + tools + 4096 web QA will hallucinate on dense webpages and struggle on 10+ unseen overlapping tools.
- **Mandatory Mitigations:**
  1. Heavy **abstention** ("page does not state X") and **cross-lingual** (`Hindi/Hinglish user -> EN search/page -> Hindi/Hinglish reply`) SFT + DPO/GRPO data.
  2. **Stateful GBNF constrained decoding** inside `<|tool_call|>...<|/tool_call|>` (fixes syntax 100%, *not* tool routing or abstention — which DPO/GRPO handles).
  3. **Offline Web Sandbox for RL:** Live web calls inside RL trigger CAPTCHAs/IP bans and stall GPUs. All RFT/DPO/GRPO runs use `offline_web_sandbox.py` (local BM25 + cached Markdown).
  4. **Exact Format Lock:** Runtime `fetch_webpage` (`trafilatura` Markdown truncated to `1,000–2,200` tokens) must match SFT `<|tool_response|>` formatting byte-for-byte.
