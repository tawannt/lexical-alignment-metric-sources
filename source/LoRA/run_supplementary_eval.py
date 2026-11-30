#!/usr/bin/env python3
"""
Standalone Full Benchmark — ViLexNorm Paper + Supplementary Metrics
===================================================================
Loads either a full fine-tuned checkpoint or a LoRA adapter checkpoint and runs all metrics.

Usage examples:
  python3 run_supplementary_eval.py \
    --model_path /kaggle/working/sailor2-1b-normalize-lora-ddp/final_lora \
    --base_model sail/Sailor2-1B \
    --load_mode lora \
    --tokenizer_path /kaggle/working/sailor2-1b-normalize-lora-ddp/final_lora \
    --vncorenlp_jar /kaggle/input/vncorenlp/VnCoreNLP-1.2.jar \
    --test_file /kaggle/input/datasets/nguyentranthienan/viteennorm/viteennorm/test_cleaned.csv

  python3 run_supplementary_eval.py \
    --model_path ./some_full_model_dir \
    --vncorenlp_jar ./VnCoreNLP-1.2.jar \
    --load_mode full \
    --test_file ./viteennorm/test_cleaned.csv

  accelerate launch --multi_gpu --num_processes=2 run_supplementary_eval.py \
    --model_path /kaggle/working/sailor2-1b-normalize-lora-ddp/final_lora \
    --base_model sail/Sailor2-1B \
    --load_mode lora \
    --tokenizer_path /kaggle/working/sailor2-1b-normalize-lora-ddp/final_lora \
    --vncorenlp_jar /kaggle/input/vncorenlp/VnCoreNLP-1.2.jar \
    --test_file /kaggle/input/datasets/nguyentranthienan/viteennorm/viteennorm/test_cleaned.csv
"""

import argparse
import glob
import os
import sys
import time

import numpy as np
import torch
from accelerate import Accelerator
from accelerate.utils import gather_object
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


class Tee:
    """Duplicate stdout to both terminal and a log file."""

    def __init__(self, filepath, mode="w"):
        os.makedirs(os.path.dirname(filepath), exist_ok=True) if os.path.dirname(filepath) else None
        self.file = open(filepath, mode, encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, data):
        self.stdout.write(data)
        self.file.write(data)
        self.file.flush()

    def flush(self):
        self.stdout.flush()
        self.file.flush()

    def close(self):
        self.file.close()
        sys.stdout = self.stdout


# ============================================================
# Args
# ============================================================

def parse_args():
    p = argparse.ArgumentParser(description="Full benchmark for full fine-tuned or LoRA checkpoints")
    p.add_argument("--model_path", type=str, required=True, help="Path to checkpoint folder (full model or adapter)")
    p.add_argument("--base_model", type=str, default=None,
                   help="Base model name/path for LoRA adapter loading (required if model_path is adapter-only)")
    p.add_argument(
        "--tokenizer_path",
        type=str,
        default=None,
        help="Optional tokenizer source path/name. If not set, try model_path first, then fallback to base_model.",
    )
    p.add_argument(
        "--load_mode",
        type=str,
        default="full",
        choices=["full", "lora", "auto"],
        help="full: load model_path as full checkpoint; lora: force base+adapter; auto: detect by adapter_config.json",
    )
    p.add_argument("--test_file", type=str, required=True, help="Path to test CSV file")
    p.add_argument("--max_samples", type=int, default=None, help="Limit to N samples")
    p.add_argument("--batch_size", type=int, default=8, help="Inference batch size")
    p.add_argument("--max_new_tokens", type=int, default=768)
    p.add_argument("--log_file", type=str, default=None,
                   help="Log file path (default: <model_path>/benchmark_log.txt)")
    p.add_argument(
        "--vncorenlp_jar",
        type=str,
        default=None,
        help="Path to VnCoreNLP .jar. If not set, try VNCORENLP_JAR then common Kaggle paths.",
    )
    p.add_argument(
        "--vncorenlp_heap_size",
        type=str,
        default="-Xmx2g",
        help="Java heap for VnCoreNLP, e.g. -Xmx2g",
    )
    p.add_argument(
        "--skip_word_level",
        action="store_true",
        help="Skip word-level metrics.",
    )
    return p.parse_args()


# ============================================================
# Inference
# ============================================================

def generate_single(model, tokenizer, text, max_new_tokens=768):
    """Single-sample inference."""
    prompt = f"<teencode>\n{text}\n<chuan>\n"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )
    decoded = tokenizer.decode(out[0], skip_special_tokens=False)
    if "<chuan>\n" in decoded:
        pred = decoded.split("<chuan>\n")[-1].split(tokenizer.eos_token)[0]
    else:
        pred = decoded
    return pred.strip()


def generate_batch(model, tokenizer, texts, max_new_tokens=768, batch_size=8, show_progress=True):
    """Batched inference with left-padding for decoder-only models."""
    all_preds = []
    eos_token = tokenizer.eos_token
    original_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    try:
        for start in tqdm(
            range(0, len(texts), batch_size),
            desc="Batched inference",
            total=(len(texts) + batch_size - 1) // batch_size,
            disable=not show_progress,
        ):
            batch = texts[start : start + batch_size]
            prompts = [f"<teencode>\n{t}\n<chuan>\n" for t in batch]
            inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(model.device)
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.eos_token_id,
                )
            for out_ids in outputs:
                decoded = tokenizer.decode(out_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                if "<chuan>\n" in decoded:
                    pred = decoded.split("<chuan>\n")[-1].split(eos_token)[0]
                else:
                    pred = decoded
                all_preds.append(pred.strip())
    finally:
        tokenizer.padding_side = original_padding_side

    return all_preds


# ============================================================
# ViLexNorm Paper Metrics (normEval.py methodology)
# ============================================================

def _levenshtein_align_tokens(src_tokens, tgt_tokens):
    """Align two token sequences using word-level Levenshtein DP."""
    n, m = len(src_tokens), len(tgt_tokens)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if src_tokens[i - 1] == tgt_tokens[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)

    alignment = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if src_tokens[i - 1] == tgt_tokens[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + cost:
                alignment.append((src_tokens[i - 1], tgt_tokens[j - 1]))
                i -= 1
                j -= 1
                continue
        if j > 0 and (i == 0 or dp[i][j] == dp[i][j - 1] + 1):
            alignment.append((None, tgt_tokens[j - 1]))
            j -= 1
        elif i > 0:
            alignment.append((src_tokens[i - 1], None))
            i -= 1
    alignment.reverse()
    return alignment


def _compute_vilexnorm_sentence(orig_str, ref_str, pred_str, tokenize_fn=None):
    """Compute token-level metrics for one sentence."""
    if tokenize_fn is None:
        tokenize_fn = str.split
    orig_toks = tokenize_fn(orig_str.strip())
    ref_toks = tokenize_fn(ref_str.strip())
    pred_toks = tokenize_fn(pred_str.strip())

    # Align original -> reference
    orig_ref_align = _levenshtein_align_tokens(orig_toks, ref_toks)
    ref_to_orig = {}
    ref_idx = 0
    for o, r in orig_ref_align:
        if r is not None:
            ref_to_orig[ref_idx] = o
            ref_idx += 1

    # Align prediction -> reference
    pred_ref_align = _levenshtein_align_tokens(pred_toks, ref_toks)
    ref_to_pred = {}
    ref_idx = 0
    extra_pred_tokens = 0
    for p, r in pred_ref_align:
        if r is not None:
            ref_to_pred[ref_idx] = p
            ref_idx += 1
        elif p is not None:
            extra_pred_tokens += 1

    total = len(ref_toks)
    correct = 0
    changed = 0
    tp = 0
    fp = extra_pred_tokens
    fn = 0

    for idx in range(total):
        orig_tok = ref_to_orig.get(idx)
        ref_tok = ref_toks[idx]
        pred_tok = ref_to_pred.get(idx)
        needs_norm = (orig_tok != ref_tok)
        if needs_norm:
            changed += 1
        pred_correct = (pred_tok == ref_tok)
        if pred_correct:
            correct += 1
        if needs_norm and pred_correct:
            tp += 1
        elif needs_norm and not pred_correct:
            fn += 1
        elif not needs_norm and not pred_correct:
            fp += 1

    return {
        "total": total,
        "correct": correct,
        "changed": changed,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _compute_vilexnorm_corpus(originals, references, predictions, tokenize_fn=None, level_name="Syllable"):
    """Aggregate token-level metrics across the corpus."""
    total_all = 0
    correct_all = 0
    changed_all = 0
    tp_all = 0
    fp_all = 0
    fn_all = 0

    for orig, ref, pred in zip(originals, references, predictions):
        m = _compute_vilexnorm_sentence(orig, ref, pred, tokenize_fn)
        total_all += m["total"]
        correct_all += m["correct"]
        changed_all += m["changed"]
        tp_all += m["tp"]
        fp_all += m["fp"]
        fn_all += m["fn"]

    accuracy = correct_all / total_all if total_all > 0 else 0
    lai = (total_all - changed_all) / total_all if total_all > 0 else 1
    err = (accuracy - lai) / (1 - lai) if lai < 1 else 0.0
    precision = tp_all / (tp_all + fp_all) if (tp_all + fp_all) > 0 else 0
    recall = tp_all / (tp_all + fn_all) if (tp_all + fn_all) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return {
        "accuracy": accuracy,
        "lai": lai,
        "err": err,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp_all,
        "fp": fp_all,
        "fn": fn_all,
        "total_tokens": total_all,
        "changed_tokens": changed_all,
    }


def _resolve_vncorenlp_jar(cli_path=None):
    """Resolve a VnCoreNLP jar path from CLI, env, or common Kaggle locations."""
    candidates = []
    if cli_path:
        candidates.append(cli_path)

    env_path = os.environ.get("VNCORENLP_JAR")
    if env_path:
        candidates.append(env_path)

    candidates.extend(
        [
            "/kaggle/input/vncorenlp/VnCoreNLP-1.2.jar",
            "/kaggle/input/vncorenlp/VnCoreNLP-1.1.1.jar",
            "/kaggle/input/datasets/vohuutridung/vncorenlp/VnCoreNLP-1.2.jar",
            "/kaggle/input/datasets/vohuutridung/vncorenlp/VnCoreNLP-1.1.1.jar",
        ]
    )

    for pattern in (
        "/kaggle/input/**/VnCoreNLP-1.2.jar",
        "/kaggle/input/**/VnCoreNLP-1.1.1.jar",
        "/kaggle/input/**/VnCoreNLP-*.jar",
    ):
        candidates.extend(sorted(glob.glob(pattern, recursive=True)))

    seen = set()
    for path in candidates:
        if not path or path in seen:
            continue
        seen.add(path)
        if os.path.isfile(path):
            return path

    raise FileNotFoundError(
        "Could not find a VnCoreNLP jar. Pass --vncorenlp_jar or set VNCORENLP_JAR. "
        "Example: /kaggle/input/vncorenlp/VnCoreNLP-1.2.jar"
    )


def _load_vncorenlp_tokenize_fn(vncorenlp_jar=None, max_heap_size="-Xmx2g"):
    """Create a VnCoreNLP tokenizer and return (tokenize_fn, segmenter, jar_path)."""
    try:
        from vncorenlp import VnCoreNLP
    except ImportError as exc:
        raise ImportError(
            "vncorenlp is not installed. In Kaggle, run: pip install vncorenlp"
        ) from exc

    jar_path = _resolve_vncorenlp_jar(vncorenlp_jar)
    segmenter = VnCoreNLP(
        jar_path,
        annotators="wseg",
        max_heap_size=max_heap_size,
    )

    def tokenize_fn(text):
        if not isinstance(text, str) or not text.strip():
            return []
        try:
            sentences = segmenter.tokenize(text.strip())
        except Exception:
            return text.strip().split()
        return [word for sent in sentences for word in sent]

    return tokenize_fn, segmenter, jar_path


def _make_subword_tokenize_fn(tokenizer):
    """Create tokenize function using model's BPE tokenizer."""

    def subword_tokenize(text):
        token_ids = tokenizer.encode(text.strip(), add_special_tokens=False)
        return [tokenizer.decode([tid]) for tid in token_ids]

    return subword_tokenize


def _flatten_gathered_objects(gathered):
    """Normalize accelerate gather_object output into a flat Python list."""
    if gathered and isinstance(gathered[0], list):
        return [item for chunk in gathered for item in chunk]
    return list(gathered)


def _ensure_prompt_tokens(tokenizer):
    """Ensure custom prompt tags exist in tokenizer."""
    added = tokenizer.add_tokens(["<teencode>", "<chuan>"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return added


def _load_tokenizer(model_path, base_model=None, tokenizer_path=None, verbose=True):
    """
    Best-effort tokenizer loading:
      1) tokenizer_path (if provided)
      2) model_path
      3) base_model (if provided)
    """
    errors = []
    candidates = []
    if tokenizer_path:
        candidates.append(("tokenizer_path", tokenizer_path))
    candidates.append(("model_path", model_path))
    if base_model:
        candidates.append(("base_model", base_model))

    for src_name, src in candidates:
        try:
            tok = AutoTokenizer.from_pretrained(src)
            added = _ensure_prompt_tokens(tok)
            if verbose:
                print(f"[Tokenizer] loaded from {src_name}={src} | vocab={len(tok)} | added_prompt_tokens={added}")
            return tok
        except Exception as exc:
            errors.append(f"{src_name}={src}: {repr(exc)}")

    joined = "\n  - ".join(errors)
    raise RuntimeError(f"Failed to load tokenizer from all candidates:\n  - {joined}")


def _resolve_log_path(model_path, log_file):
    """Avoid write errors when model_path is read-only (e.g. /kaggle/input)."""
    if log_file:
        return log_file

    candidate = os.path.join(model_path, "benchmark_log.txt")
    candidate_dir = os.path.dirname(candidate) or "."
    if os.path.isdir(candidate_dir) and os.access(candidate_dir, os.W_OK):
        return candidate

    fallback_dir = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
    return os.path.join(fallback_dir, "benchmark_log.txt")


def load_model_with_mode(
    model_path,
    base_model=None,
    load_mode="full",
    tokenizer_path=None,
    device=None,
    is_main_process=True,
):
    """Load checkpoint by mode: full model, LoRA adapter, or auto-detect."""
    tokenizer = _load_tokenizer(
        model_path=model_path,
        base_model=base_model,
        tokenizer_path=tokenizer_path,
        verbose=is_main_process,
    )

    # Adapter folders usually contain adapter_config.json + adapter_model.safetensors
    adapter_cfg = os.path.join(model_path, "adapter_config.json")
    has_adapter_files = os.path.exists(adapter_cfg)
    if load_mode == "full":
        is_adapter_only = False
    elif load_mode == "lora":
        is_adapter_only = True
    else:
        is_adapter_only = has_adapter_files

    if is_adapter_only:
        if base_model is None:
            raise ValueError(
                "Detected LoRA adapter folder but --base_model is missing. "
                "Please pass the base model, e.g. --base_model sail/Sailor2-1B"
            )
        from peft import PeftModel
        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else (
            torch.float16 if torch.cuda.is_available() else torch.float32
        )

        base = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=dtype,
        )
        # IMPORTANT: align embedding size to tokenizer saved with adapter
        base.resize_token_embeddings(len(tokenizer))
        model = PeftModel.from_pretrained(base, model_path)
    else:
        # keep same style as existing script
        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else (
            torch.float16 if torch.cuda.is_available() else torch.float32
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=dtype,
        )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if device is not None:
        model.to(device)

    model.eval()
    if is_main_process:
        print(f"[Model] mode={load_mode} | adapter_detected={has_adapter_files} | dtype={next(model.parameters()).dtype}")
        print(
            f"[Prompt token IDs] <teencode>={tokenizer.convert_tokens_to_ids('<teencode>')} "
            f"| <chuan>={tokenizer.convert_tokens_to_ids('<chuan>')}"
        )
    return model, tokenizer


# ============================================================
# Main
# ============================================================

def main():
    args = parse_args()
    mixed_precision = "fp16" if torch.cuda.is_available() else "no"
    accelerator = Accelerator(mixed_precision=mixed_precision)

    # --- Setup logging ---
    log_path = _resolve_log_path(args.model_path, args.log_file)
    tee = None
    if accelerator.is_main_process:
        tee = Tee(log_path)
        sys.stdout = tee
        print(f"Logging to: {log_path}")
        print(f"Accelerator processes: {accelerator.num_processes} | local device: {accelerator.device}")

    # --- Load model ---
    if accelerator.is_main_process:
        print(f"Loading model from {args.model_path}...")
    model, tokenizer = load_model_with_mode(
        args.model_path,
        args.base_model,
        args.load_mode,
        args.tokenizer_path,
        device=accelerator.device,
        is_main_process=accelerator.is_main_process,
    )

    # --- Load test data ---
    ds = load_dataset("csv", data_files={"test": args.test_file})["test"]
    originals = list(ds["original"])
    references = list(ds["normalized"])
    if args.max_samples:
        originals = originals[: args.max_samples]
        references = references[: args.max_samples]
    if accelerator.is_main_process:
        print(f"Test set: {len(originals)} samples")

    # --- Sanity check (first 10) ---
    if accelerator.is_main_process:
        print("\n--- Sanity Check (first 10) ---")
        for i in range(min(10, len(originals))):
            pred = generate_single(model, tokenizer, originals[i], max_new_tokens=args.max_new_tokens)
            status = "[OK]" if pred == references[i] else "[X]"
            print(f"  {status} [{i}] Input: {originals[i]}")
            print(f"        Pred:  {pred}")
            print(f"        GT:    {references[i]}")

    accelerator.wait_for_everyone()

    # --- Distributed batched inference ---
    num_samples = len(originals)
    per_process = (num_samples + accelerator.num_processes - 1) // accelerator.num_processes
    start_idx = accelerator.process_index * per_process
    end_idx = min(start_idx + per_process, num_samples)
    local_originals = originals[start_idx:end_idx]

    if accelerator.is_main_process:
        print(
            f"\n>>> Distributed batched inference (batch_size={args.batch_size}, "
            f"num_processes={accelerator.num_processes})..."
        )
    t0 = time.time()
    local_predictions = generate_batch(
        model,
        tokenizer,
        local_originals,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        show_progress=accelerator.is_main_process,
    )
    local_infer_time = time.time() - t0
    accelerator.wait_for_everyone()

    gathered_predictions = gather_object(local_predictions)
    # accelerate.gather_object expects an iterable payload per rank.
    gathered_times = gather_object([local_infer_time])

    if not accelerator.is_main_process:
        if tee is not None:
            tee.close()
        return

    predictions = _flatten_gathered_objects(gathered_predictions)
    predictions = predictions[:num_samples]

    gathered_times = _flatten_gathered_objects(gathered_times)
    total_infer_time = max(gathered_times) if gathered_times else local_infer_time
    avg_latency = total_infer_time / len(originals) if originals else 0.0

    # ==================================================================
    # A) ViLexNorm Paper Metrics
    # ==================================================================
    print("\n" + "=" * 70)
    print("[A] VILEXNORM PAPER METRICS (normEval.py methodology)")
    print("=" * 70)

    # Syllable-level
    syl_metrics = _compute_vilexnorm_corpus(originals, references, predictions, tokenize_fn=str.split, level_name="Syllable")
    print("\n[Syllable-Level]:")
    print(f"  Total tokens:       {syl_metrics['total_tokens']:,}")
    print(
        f"  Changed tokens:     {syl_metrics['changed_tokens']:,} "
        f"({syl_metrics['changed_tokens']/syl_metrics['total_tokens']*100:.1f}%)"
    )
    print(f"  Baseline Acc (LAI): {syl_metrics['lai']:.4f}")
    print(f"  System Accuracy:    {syl_metrics['accuracy']:.4f}")
    print(f"  ERR:                {syl_metrics['err']:.4f}")
    print(f"  Precision:          {syl_metrics['precision']:.4f}")
    print(f"  Recall:             {syl_metrics['recall']:.4f}")
    print(f"  F1:                 {syl_metrics['f1']:.4f}")
    print(f"  (TP={syl_metrics['tp']}, FP={syl_metrics['fp']}, FN={syl_metrics['fn']})")

    # Word-level
    if args.skip_word_level:
        print("\n[!] Word-level skipped (--skip_word_level)")
        word_metrics = None
    else:
        segmenter = None
        try:
            word_tokenize_fn, segmenter, jar_path = _load_vncorenlp_tokenize_fn(
                vncorenlp_jar=args.vncorenlp_jar,
                max_heap_size=args.vncorenlp_heap_size,
            )
            word_metrics = _compute_vilexnorm_corpus(
                originals,
                references,
                predictions,
                tokenize_fn=word_tokenize_fn,
                level_name="Word",
            )
            print(f"\n[Word-Level] (VnCoreNLP segmentation: {jar_path})")
            print(f"  Total tokens:       {word_metrics['total_tokens']:,}")
            print(
                f"  Changed tokens:     {word_metrics['changed_tokens']:,} "
                f"({word_metrics['changed_tokens']/word_metrics['total_tokens']*100:.1f}%)"
            )
            print(f"  Baseline Acc (LAI): {word_metrics['lai']:.4f}")
            print(f"  System Accuracy:    {word_metrics['accuracy']:.4f}")
            print(f"  ERR:                {word_metrics['err']:.4f}")
            print(f"  Precision:          {word_metrics['precision']:.4f}")
            print(f"  Recall:             {word_metrics['recall']:.4f}")
            print(f"  F1:                 {word_metrics['f1']:.4f}")
            print(f"  (TP={word_metrics['tp']}, FP={word_metrics['fp']}, FN={word_metrics['fn']})")
        except Exception as exc:
            print(f"\n[!] Word-level skipped ({exc})")
            word_metrics = None
        finally:
            if segmenter is not None:
                segmenter.close()

    # Summary table
    sep = "-" * 60
    print(f"\n{sep}")
    print(f"  {'Level':<12} {'ERR':>10} {'Precision':>12} {'Recall':>10} {'F1':>10}")
    print(f"{sep}")
    print(
        f"  {'Syllable':<12} {syl_metrics['err']:>10.4f} "
        f"{syl_metrics['precision']:>12.4f} {syl_metrics['recall']:>10.4f} "
        f"{syl_metrics['f1']:>10.4f}"
    )
    if word_metrics:
        print(
            f"  {'Word':<12} {word_metrics['err']:>10.4f} "
            f"{word_metrics['precision']:>12.4f} {word_metrics['recall']:>10.4f} "
            f"{word_metrics['f1']:>10.4f}"
        )
    print(f"{sep}")

    # ==================================================================
    # B) Supplementary & Diagnostic Metrics
    # ==================================================================
    import evaluate
    import Levenshtein
    import jiwer

    print(f"\n{'=' * 70}")
    print("[B] SUPPLEMENTARY METRICS")
    print("=" * 70)

    wer_metric = evaluate.load("wer")
    cer_metric = evaluate.load("cer")

    em = np.mean([p == r for p, r in zip(predictions, references)])
    relaxed_em = np.mean([p.strip().lower() == r.strip().lower() for p, r in zip(predictions, references)])
    _ = wer_metric.compute(predictions=predictions, references=references)
    cer = cer_metric.compute(predictions=predictions, references=references)
    lev_ratios = [Levenshtein.ratio(p, r) for p, r in zip(predictions, references)]

    baseline_wer = jiwer.wer(references, originals)
    model_wer = jiwer.wer(references, predictions)

    print("\n[Accuracy]:")
    print(f"  Exact Match (EM):     {em * 100:.2f}%")
    print(f"  Relaxed EM:           {relaxed_em * 100:.2f}%")
    print(f"  Levenshtein Ratio:    {np.mean(lev_ratios) * 100:.2f}%")

    print("\n[Error Rates]:")
    print(f"  WER (model):          {model_wer * 100:.2f}%")
    print(f"  WER (baseline/LAI):   {baseline_wer * 100:.2f}%")
    print(f"  CER:                  {cer * 100:.2f}%")

    # Subword diagnostic
    subword_fn = _make_subword_tokenize_fn(tokenizer)
    sw = _compute_vilexnorm_corpus(originals, references, predictions, tokenize_fn=subword_fn, level_name="Subword")
    print("\n[Subword-Level Diagnostic] (model BPE tokenizer):")
    print(f"  Total tokens:       {sw['total_tokens']:,}")
    print(f"  Changed tokens:     {sw['changed_tokens']:,} ({sw['changed_tokens']/sw['total_tokens']*100:.1f}%)")
    print(f"  Baseline Acc (LAI): {sw['lai']:.4f}")
    print(f"  System Accuracy:    {sw['accuracy']:.4f}")
    print(f"  ERR:                {sw['err']:.4f}")
    print(f"  Precision:          {sw['precision']:.4f}")
    print(f"  Recall:             {sw['recall']:.4f}")
    print(f"  F1:                 {sw['f1']:.4f}")
    print(f"  (TP={sw['tp']}, FP={sw['fp']}, FN={sw['fn']})")

    # Error distribution
    per_sample_cer = []
    for p, r in zip(predictions, references):
        try:
            per_sample_cer.append(cer_metric.compute(predictions=[p], references=[r]))
        except Exception:
            per_sample_cer.append(1.0)

    print("\n[Error Distribution (CER)]:")
    print(f"  Mean:       {np.mean(per_sample_cer)*100:.2f}%")
    print(f"  Median:     {np.median(per_sample_cer)*100:.2f}%")
    print(f"  Worst 10%:  {np.percentile(per_sample_cer, 90)*100:.2f}%")
    print(f"  Worst 5%:   {np.percentile(per_sample_cer, 95)*100:.2f}%")

    # Efficiency
    print("\n[Efficiency]:")
    print(f"  Avg latency:   {avg_latency:.4f}s/sample")
    print(f"  Throughput:    {1/avg_latency:.1f} samples/sec" if avg_latency > 0 else "  Throughput:    inf samples/sec")
    print(f"  Total time:    {total_infer_time:.1f}s")
    print(f"  Batch size:    {args.batch_size}")
    print(f"  Num GPUs:      {accelerator.num_processes}")

    print("=" * 70)

    # Top-20 worst
    indices = np.argsort(per_sample_cer)[::-1]
    print("\n===== TOP-20 WORST PREDICTIONS (by CER) =====")
    for rank, idx in enumerate(indices[:20]):
        print(f"\n[#{rank+1}] CER={per_sample_cer[idx]*100:.1f}%")
        print(f"  Input: {originals[idx]}")
        print(f"  Pred:  {predictions[idx]}")
        print(f"  GT:    {references[idx]}")

    print("\nBenchmark complete!")
    print(f"Log saved to: {log_path}")

    if tee is not None:
        tee.close()


if __name__ == "__main__":
    main()
