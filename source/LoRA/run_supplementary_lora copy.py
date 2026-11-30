#!/usr/bin/env python3
"""
Standalone Full Benchmark — ViLexNorm Paper + Supplementary Metrics (LoRA-aware)
===============================================================================
Loads a LoRA adapter folder (or a full merged model folder) and runs ALL benchmark metrics.

Usage examples:
  python3 run_supplementary_lora.py \
    --model_path /kaggle/working/sailor2-1b-normalize-lora-ddp/final_lora \
    --base_model sail/Sailor2-1B \
    --test_file /kaggle/input/datasets/nguyentranthienan/viteennorm/viteennorm/test_cleaned.csv

  python3 run_supplementary_lora.py \
    --model_path ./some_full_model_dir \
    --test_file ./viteennorm/test_cleaned.csv
"""

import argparse
import os
import sys
import time

import numpy as np
import torch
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
    p = argparse.ArgumentParser(description="Full Benchmark on trained LoRA/full model")
    p.add_argument("--model_path", type=str, required=True, help="Path to LoRA adapter folder or full model folder")
    p.add_argument("--base_model", type=str, default=None,
                   help="Base model name/path for LoRA adapter loading (required if model_path is adapter-only)")
    p.add_argument("--test_file", type=str, required=True, help="Path to test CSV file")
    p.add_argument("--max_samples", type=int, default=None, help="Limit to N samples")
    p.add_argument("--batch_size", type=int, default=8, help="Inference batch size")
    p.add_argument("--max_new_tokens", type=int, default=768)
    p.add_argument("--log_file", type=str, default=None,
                   help="Log file path (default: <model_path>/benchmark_log.txt)")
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


def generate_batch(model, tokenizer, texts, max_new_tokens=768, batch_size=8):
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


def _try_word_tokenize(text):
    """Vietnamese word-level tokenization via underthesea."""
    try:
        from underthesea import word_tokenize

        return word_tokenize(text.strip(), format="text").split()
    except ImportError:
        return text.strip().split()


def _make_subword_tokenize_fn(tokenizer):
    """Create tokenize function using model's BPE tokenizer."""

    def subword_tokenize(text):
        token_ids = tokenizer.encode(text.strip(), add_special_tokens=False)
        return [tokenizer.decode([tid]) for tid in token_ids]

    return subword_tokenize


def load_lora_or_full_model(model_path, base_model=None):
    """Load full model directly, or base model + PEFT adapter if adapter-only folder."""
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    # adapter-only folder typically has adapter_config.json + adapter_model.safetensors
    adapter_cfg = os.path.join(model_path, "adapter_config.json")
    is_adapter_only = os.path.exists(adapter_cfg)

    if is_adapter_only:
        if base_model is None:
            raise ValueError(
                "Detected LoRA adapter folder but --base_model is missing. "
                "Please pass the base model, e.g. --base_model sail/Sailor2-1B"
            )
        from peft import PeftModel

        base = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.float16,
            device_map="auto",
        )
        # IMPORTANT: align embedding size to tokenizer saved with adapter
        base.resize_token_embeddings(len(tokenizer))
        model = PeftModel.from_pretrained(base, model_path)
    else:
        # keep same style as existing script
        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=dtype,
            device_map="auto",
        )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.eval()
    return model, tokenizer


# ============================================================
# Main
# ============================================================

def main():
    args = parse_args()

    # --- Setup logging ---
    log_path = args.log_file or os.path.join(args.model_path, "benchmark_log.txt")
    tee = Tee(log_path)
    sys.stdout = tee
    print(f"Logging to: {log_path}")

    # --- Load model ---
    print(f"Loading model from {args.model_path}...")
    model, tokenizer = load_lora_or_full_model(args.model_path, args.base_model)

    # --- Load test data ---
    ds = load_dataset("csv", data_files={"test": args.test_file})["test"]
    originals = list(ds["original"])
    references = list(ds["normalized"])
    if args.max_samples:
        originals = originals[: args.max_samples]
        references = references[: args.max_samples]
    print(f"Test set: {len(originals)} samples")

    # --- Sanity check (first 10) ---
    print("\n--- Sanity Check (first 10) ---")
    for i in range(min(10, len(originals))):
        pred = generate_single(model, tokenizer, originals[i], max_new_tokens=args.max_new_tokens)
        status = "[OK]" if pred == references[i] else "[X]"
        print(f"  {status} [{i}] Input: {originals[i]}")
        print(f"        Pred:  {pred}")
        print(f"        GT:    {references[i]}")

    # --- Batched inference ---
    print(f"\n>>> Batched inference (batch_size={args.batch_size})...")
    t0 = time.time()
    predictions = generate_batch(
        model,
        tokenizer,
        originals,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
    )
    total_infer_time = time.time() - t0
    avg_latency = total_infer_time / len(originals)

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
    has_underthesea = False
    try:
        from underthesea import word_tokenize  # noqa: F401

        has_underthesea = True
    except ImportError:
        pass

    if has_underthesea:
        word_metrics = _compute_vilexnorm_corpus(originals, references, predictions, tokenize_fn=_try_word_tokenize, level_name="Word")
        print("\n[Word-Level] (underthesea segmentation):")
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
    else:
        print("\n[!] Word-level skipped (pip install underthesea)")
        word_metrics = None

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
    print(f"  Throughput:    {1/avg_latency:.1f} samples/sec")
    print(f"  Total time:    {total_infer_time:.1f}s")
    print(f"  Batch size:    {args.batch_size}")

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

    tee.close()


if __name__ == "__main__":
    main()
