# Archon (`Archon-150M`)

> **Resuming in a new chat or after a laptop crash?** Read [AGENTS.md](AGENTS.md), [HANDOFF.md](HANDOFF.md), [docs/CONSTRAINTS_AND_REALITY.md](docs/CONSTRAINTS_AND_REALITY.md), and [docs/START_TO_END_PLAYBOOK.md](docs/START_TO_END_PLAYBOOK.md) in that order. They form a single, non-conflicting source of truth.
>
> **Agent Guidance Mode:** Walk the user through every step as a hands-on guide (plain English, exact clicks/commands, one step at a time—no assumed prior ML/Kaggle/Git knowledge).

Ground-up bilingual (**English + Devanagari Hindi + Hinglish**) tool-calling and live web-reading LLM **trained by Subham Roy**, built specifically for **laptop-off headless execution on Kaggle free compute** (`TPU v5e-8` + `T4 x2` + CPU) backed by GitHub and Hugging Face Hub.

## Locked Summary (`Archon-150M`)
- **Creator Attribution:** Trained by **Subham Roy** (canonical system prompt + identity SFT set across EN/HI/Hinglish).
- **Architecture:** Llama-style decoder-only Transformer (`18` layers, `d_model=768`, `12` Q heads, `4` KV heads, `d_ff=2048`, SwiGLU, RMSNorm, `RoPE theta=100000.0`, tied embeddings, no bias) = **`151,023,360` parameters** (`configs/archon_150m.yaml`).
- **Context & Curriculum:** Native `4096` window trained as **`80%` tokens @ `2048` → `20%` @ `4096`** with document-isolated `segment_ids` + RoPE position resets.
- **Tokenizer:** Custom **`49,152`** Byte-Level BPE with `[\p{L}\p{M}]+` + `\p{N}{1,3}` pre-tokenization (prevents Devanagari matra splitting), active `<|bos|>`, and ChatML + `<|tool_call|>` / `<|tool_response|>` protocol.
- **Pretrain Budget & Mix:** **3B-token validation gate** → **20B WSD** (`17B` stable + `3B` decay, branchable to `30B`): **`44%` EN / `30%` HI-Deva / `6%` Hinglish / `20%` Code+JSON**.
- **Post-Training Stack:** Masked SFT (`TPU v5e-8`) → Offline Web Sandbox RFT + DPO (`TPU v5e-8`) → Verifiable-Reward GRPO (`T4 x2` `FP16` after HF export).
- **Target Runtime:** `llama.cpp` GGUF (`Q8_0` / `Q4_K_M`, ~100–170 MB) + GBNF constrained JSON + `trafilatura` Markdown extractor.

## Local Quickstart (Tests Only — Heavy Work Runs on Kaggle)
```powershell
python -m pytest -v
```
