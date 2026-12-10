"""PyTorch FP16-AMP masked SFT runner for Archon-150M on Kaggle GPU T4 (0 TPU quota)."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from archon.config import load_model_config, load_yaml_config
from archon.sft.format_sft import (
    TokenizedSFTExample,
    build_identity_dialogues,
    normalize_hinglish_instruct_row,
    normalize_indic_align_row,
    normalize_smoltalk_row,
    normalize_toolace_row,
    resolve_special_token_ids,
    tokenize_conversation_with_loss_mask,
)
from archon.sft.offline_web_sandbox import generate_offline_web_qa_dialogues
from archon.train.pretrain import _try_download_latest_checkpoint, _upload_dir_to_hf
from archon.train.sft import _resolve_tokenizer_path


def build_length_bucketed_batches(
    examples: list[TokenizedSFTExample],
    batch_size: int = 4,
    pad_id: int = 0,
    align_to: int = 16,
    max_seq_len: int = 2048,
    seed: int = 42,
) -> list[dict[str, np.ndarray]]:
    """Group SFT dialogues by similar length and dynamically pad each batch (zero cross-doc leak)."""
    if not examples:
        return []
    rng = np.random.default_rng(seed)
    # Add small jitter before sorting by length so batches vary across epochs.
    order = sorted(
        range(len(examples)),
        key=lambda i: int(examples[i].input_ids.shape[0]) + int(rng.integers(0, 32)),
    )
    batches: list[dict[str, np.ndarray]] = []
    for start in range(0, len(order), batch_size):
        chunk = [examples[i] for i in order[start : start + batch_size]]
        raw_max = max(int(ex.input_ids.shape[0]) for ex in chunk)
        seq_len = min(max_seq_len, max(align_to, ((raw_max + align_to - 1) // align_to) * align_to))
        bsz = len(chunk)
        input_ids = np.full((bsz, seq_len), pad_id, dtype=np.int64)
        attention_mask = np.zeros((bsz, seq_len), dtype=np.int64)
        labels = np.full((bsz, seq_len), -100, dtype=np.int64)

        for row_idx, ex in enumerate(chunk):
            n = min(seq_len, int(ex.input_ids.shape[0]))
            toks = ex.input_ids[:n].astype(np.int64)
            msk = ex.loss_mask[:n]
            input_ids[row_idx, :n] = toks
            attention_mask[row_idx, :n] = 1
            labels[row_idx, :n] = np.where(msk > 0, toks, -100)

        batches.append(
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
            }
        )

    perm = rng.permutation(len(batches))
    return [batches[int(i)] for i in perm]


def _stream_sft_dialogues(
    mix: dict[str, float],
    total_examples: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    from datasets import load_dataset

    def _stream(repo_id: str, fn: Any, target: int, cfg: str | None = None, s_seed: int = seed) -> list[dict[str, Any]]:
        kw: dict[str, Any] = {"split": "train", "streaming": True}
        if cfg:
            kw["name"] = cfg
        ds = load_dataset(repo_id, **kw).shuffle(seed=s_seed, buffer_size=5000)
        out: list[dict[str, Any]] = []
        for row in ds:
            norm = fn(row)
            if norm is not None:
                out.append(norm)
                if len(out) >= target:
                    break
        return out

    counts = {k: max(1, int(round(float(v) * total_examples))) for k, v in mix.items()}
    dialogues: list[dict[str, Any]] = []
    if "toolace" in counts:
        dialogues.extend(_stream("Team-ACE/ToolACE", normalize_toolace_row, counts["toolace"]))
    if "indic_align" in counts:
        n_ind = counts["indic_align"]
        n_deva = int(round(n_ind * 0.80))
        n_latn = max(1, n_ind - n_deva)
        d1 = max(1, n_deva // 2)
        dialogues.extend(_stream("ai4bharat/indic-align", lambda r: normalize_indic_align_row(r, "hin_Deva"), d1, "Dolly_T", seed))
        dialogues.extend(_stream("ai4bharat/indic-align", lambda r: normalize_indic_align_row(r, "hin_Deva"), max(1, n_deva - d1), "OpenAssistant_T", seed + 1))
        dialogues.extend(_stream("ai4bharat/indic-align", lambda r: normalize_indic_align_row(r, "hin_Latn"), n_latn, "Dolly_T", seed + 2))
    if "hinglish_instruct" in counts:
        n_h = counts["hinglish_instruct"]
        got = _stream("DSMJ910/hinglish-instruct-10k", normalize_hinglish_instruct_row, min(n_h, 9500))
        dialogues.extend(got)
        if len(got) < n_h:
            dialogues.extend(_stream("Abhishekcr448/Hinglish-Everyday-Conversations-1M", normalize_hinglish_instruct_row, n_h - len(got), None, seed + 3))
    if "smoltalk" in counts:
        dialogues.extend(_stream("HuggingFaceTB/smoltalk", normalize_smoltalk_row, counts["smoltalk"], "all"))
    if "web_sandbox" in counts:
        dialogues.extend(generate_offline_web_qa_dialogues(count=counts["web_sandbox"], seed=seed))
    if "identity" in counts:
        dialogues.extend(build_identity_dialogues(count=counts["identity"], seed=seed))
    return dialogues


def _ensure_base_hf_model(
    config_path: Path,
    base_ckpt_prefix: str,
    base_hf_prefix: str,
    tokenizer_path: Path,
    hf_repo: str | None,
    hf_token: str | None,
    work_dir: Path,
) -> Path:
    """Download `hf_exports/...` or convert Orbax `checkpoints/pilot-3b` on CPU subprocess."""
    base_hf_dir = work_dir / "base_hf"
    if (base_hf_dir / "model.safetensors").exists():
        return base_hf_dir

    if hf_repo:
        try:
            from huggingface_hub import snapshot_download

            dl_root = work_dir / "base_hf_dl"
            snapshot_download(
                repo_id=hf_repo,
                repo_type="dataset",
                allow_patterns=[f"{base_hf_prefix}/**"],
                local_dir=str(dl_root),
                token=hf_token,
            )
            cand = dl_root / base_hf_prefix
            if (cand / "model.safetensors").exists():
                shutil.copytree(cand, base_hf_dir, dirs_exist_ok=True)
                print(f"[sft-t4] Downloaded cached base HF model from {base_hf_prefix}", flush=True)
                return base_hf_dir
        except Exception:
            pass

    ckpt_dir = _try_download_latest_checkpoint(
        work_dir / "orbax_base", base_ckpt_prefix, hf_repo, hf_token
    )
    if ckpt_dir is None:
        raise FileNotFoundError(f"Could not find Orbax checkpoint at {base_ckpt_prefix}")

    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    env["CUDA_VISIBLE_DEVICES"] = ""
    subprocess.run(
        [
            sys.executable,
            "-m",
            "archon.export.to_hf",
            "--config",
            str(config_path),
            "--orbax-dir",
            str(ckpt_dir / "orbax"),
            "--tokenizer",
            str(tokenizer_path),
            "--output-dir",
            str(base_hf_dir),
            "--dtype",
            "float16",
        ],
        check=True,
        env=env,
    )
    if hf_repo:
        _upload_dir_to_hf(base_hf_dir, base_hf_prefix, hf_repo, hf_token)
        print(f"[sft-t4] Cached converted base HF model to {hf_repo}/{base_hf_prefix}", flush=True)
    return base_hf_dir


def run_pilot_sft_t4(
    config_path: Path,
    base_ckpt_prefix: str = "checkpoints/pilot-3b",
    base_hf_prefix: str = "hf_exports/pilot-3b-base",
    out_hf_prefix: str = "hf_exports/pilot-3b-sft",
    hf_repo: str | None = None,
    hf_token: str | None = None,
    work_dir: Path = Path("/tmp/archon_sft_t4"),
    tokenizer_path: Path | None = None,
    total_examples: int | None = None,
) -> dict[str, Any]:
    """Run Quick Pilot SFT on Kaggle GPU T4 using FP16 AMP + float32 master weights."""
    import torch
    import torch.nn.functional as F
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    raw_cfg = load_yaml_config(config_path)
    sft_cfg = raw_cfg["sft"]
    model_cfg = load_model_config(config_path)

    resolved_tok = _resolve_tokenizer_path(tokenizer_path, hf_repo, hf_token, work_dir)
    base_hf_dir = _ensure_base_hf_model(
        config_path=config_path,
        base_ckpt_prefix=base_ckpt_prefix,
        base_hf_prefix=base_hf_prefix,
        tokenizer_path=resolved_tok,
        hf_repo=hf_repo,
        hf_token=hf_token,
        work_dir=work_dir,
    )

    tok = Tokenizer.from_file(str(resolved_tok))
    special_ids = resolve_special_token_ids(tok)
    pad_id = special_ids["pad_id"]
    seq_len = int(sft_cfg["pilot_seq_len"])
    n_examples = int(total_examples or sft_cfg["pilot_examples"])

    print(f"[sft-t4] Streaming & tokenizing ~{n_examples} bilingual/tool dialogues...", flush=True)
    dialogues = _stream_sft_dialogues(
        mix={k: float(v) for k, v in sft_cfg["mix"].items()},
        total_examples=n_examples,
    )
    tokenized: list[TokenizedSFTExample] = []
    for dlg in dialogues:
        ex = tokenize_conversation_with_loss_mask(
            tokenizer=tok,
            messages=dlg["messages"],
            tools=dlg.get("tools"),
            max_seq_len=seq_len,
            append_eos=True,
        )
        if ex is not None:
            tokenized.append(ex)

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(tokenized))
    tokenized = [tokenized[int(i)] for i in perm]
    n_val = max(32, int(round(len(tokenized) * 0.04)))
    val_examples = tokenized[:n_val]
    train_examples = tokenized[n_val:]
    print(f"[sft-t4] Tokenized train={len(train_examples)} val={len(val_examples)}", flush=True)

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if use_cuda else "cpu")
    print(f"[sft-t4] Training on device={device} (FP16 AMP={use_cuda})", flush=True)

    model = AutoModelForCausalLM.from_pretrained(str(base_hf_dir), torch_dtype=torch.float32)
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    model.to(device)
    model.train()

    micro_bs = 4
    grad_accum = 8  # effective batch = 32 dialogues/step
    epochs = int(sft_cfg["epochs"])
    peak_lr = float(sft_cfg["peak_lr"])
    min_lr = float(sft_cfg["min_lr"])
    grad_clip = float(sft_cfg["grad_clip_norm"])

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=peak_lr,
        betas=(float(sft_cfg["beta1"]), float(sft_cfg["beta2"])),
        weight_decay=float(sft_cfg["weight_decay"]),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    batches_ep0 = build_length_bucketed_batches(train_examples, micro_bs, pad_id, max_seq_len=seq_len, seed=42)
    total_opt_steps = max(1, math.ceil(len(batches_ep0) / grad_accum) * epochs)
    warmup_steps = max(1, int(round(total_opt_steps * float(sft_cfg.get("warmup_fraction", 0.05)))))

    def _set_lr(opt_step: int) -> float:
        if opt_step < warmup_steps:
            lr = peak_lr * float(opt_step + 1) / float(warmup_steps)
        else:
            prog = min(1.0, float(opt_step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps)))
            lr = min_lr + (peak_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        return lr

    val_batches = build_length_bucketed_batches(val_examples, micro_bs, pad_id, max_seq_len=seq_len, seed=99)

    def _eval_val() -> float:
        model.eval()
        losses: list[float] = []
        with torch.no_grad():
            for vb in val_batches[:24]:
                inp = torch.tensor(vb["input_ids"], device=device)
                att = torch.tensor(vb["attention_mask"], device=device)
                lbl = torch.tensor(vb["labels"], device=device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                    logits = model(input_ids=inp, attention_mask=att).logits[:, :-1, :].contiguous()
                    loss = F.cross_entropy(logits.view(-1, model_cfg.vocab_size), lbl[:, 1:].contiguous().view(-1), ignore_index=-100)
                if torch.isfinite(loss):
                    losses.append(float(loss.item()))
        model.train()
        return float(np.mean(losses)) if losses else 0.0

    val_loss = _eval_val()
    print(f"[sft-t4] initial val_loss={val_loss:.4f} total_opt_steps={total_opt_steps}", flush=True)

    opt_step = 0
    accum_count = 0
    accum_loss = 0.0
    last_loss = 0.0
    optimizer.zero_grad(set_to_none=True)

    for ep in range(epochs):
        ep_batches = (
            batches_ep0
            if ep == 0
            else build_length_bucketed_batches(train_examples, micro_bs, pad_id, max_seq_len=seq_len, seed=42 + ep)
        )
        for batch in ep_batches:
            inp = torch.tensor(batch["input_ids"], device=device)
            att = torch.tensor(batch["attention_mask"], device=device)
            lbl = torch.tensor(batch["labels"], device=device)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                logits = model(input_ids=inp, attention_mask=att).logits[:, :-1, :].contiguous()
                loss = F.cross_entropy(
                    logits.view(-1, model_cfg.vocab_size),
                    lbl[:, 1:].contiguous().view(-1),
                    ignore_index=-100,
                )
            if torch.isfinite(loss):
                scaler.scale(loss / float(grad_accum)).backward()
                accum_loss += float(loss.item())
            accum_count += 1

            if accum_count >= grad_accum:
                lr_now = _set_lr(opt_step)
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                last_loss = accum_loss / float(max(1, accum_count))
                accum_count = 0
                accum_loss = 0.0
                if opt_step % 25 == 0 or opt_step == total_opt_steps:
                    print(f"[sft-t4 step {opt_step}/{total_opt_steps}] lr={lr_now:.2e} loss={last_loss:.4f}", flush=True)
                if opt_step % 100 == 0:
                    val_loss = _eval_val()
                    print(f"[sft-t4 eval step {opt_step}] val_loss={val_loss:.4f}", flush=True)

    if accum_count > 0:
        _set_lr(opt_step)
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        opt_step += 1
        last_loss = accum_loss / float(accum_count)

    val_loss = _eval_val()
    print(f"[sft-t4 final] step={opt_step} train_loss={last_loss:.4f} val_loss={val_loss:.4f}", flush=True)

    out_dir = work_dir / "sft_hf_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_to_save = model.to(torch.float16)
    model_to_save.save_pretrained(str(out_dir), safe_serialization=True)
    for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "generation_config.json"):
        src_f = base_hf_dir / fname
        if src_f.exists():
            shutil.copy2(src_f, out_dir / fname)

    if hf_repo:
        _upload_dir_to_hf(out_dir, out_hf_prefix, hf_repo, hf_token)
        print(f"[sft-t4] Uploaded SFT HF model to {hf_repo}/{out_hf_prefix}", flush=True)

    return {
        "opt_step": opt_step,
        "train_loss": last_loss,
        "val_loss": val_loss,
        "hf_export_dir": str(out_dir),
    }
