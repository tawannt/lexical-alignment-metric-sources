cat << EOF > train05.py
#!/usr/bin/env python3
"""
Full Fine-Tuning Qwen2.5-0.5B (Base) - Vietnamese Text Normalization
=====================================================================
Hardware: H100 GPU | Framework: HF Transformers Native | Precision: BF16

Pipeline:
  1. Load Tokenizer & Model (BF16 + Flash Attention 2)
  2. Load & Format Dataset (Custom Tags + Label Masking)_
  3. Sanity Check: Verify Label Masking
  4. Training (Full Fine-Tune, no LoRA/QLoRA)
  5. Inference Test
  6. Full Benchmark (EM, WER, CER, Levenshtein, Latency)

Usage:
  python3 train05.py --data_dir ./vilexnorm_data --output_dir ./qwen-0.5b-normalized-vilexnorm
  python3 train05.py --max_steps 50  # Quick test run
"""

import argparse
import os
import sys
import time

import numpy as np
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)


# ============================================================
# 1. Configuration
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Full Fine-Tuning Qwen2.5-0.5B for Vietnamese Text Normalization"
    )
    # Model
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--max_length", type=int, default=768)
    parser.add_argument("--attn_implementation", type=str, default="flash_attention_2",
                        choices=["flash_attention_2", "eager", "sdpa"])

    # Data
    parser.add_argument("--data_dir", type=str, default=None,
                        help="Directory containing train_cleaned.csv, dev_cleaned.csv, test_cleaned.csv")
    parser.add_argument("--train_file", type=str, default=None)
    parser.add_argument("--dev_file", type=str, default=None)
    parser.add_argument("--test_file", type=str, default=None)

    # Training
    parser.add_argument("--output_dir", type=str, default="./qwen-0.5b-normalized")
    parser.add_argument("--logs_dir", type=str, default="./log")
    parser.add_argument("--num_train_epochs", type=int, default=4)
    parser.add_argument("--max_steps", type=int, default=-1,
                        help="If > 0, overrides num_train_epochs")
    parser.add_argument("--per_device_train_batch_size", type=int, default=16)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=16)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--lr_scheduler_type", type=str, default="cosine")
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--eval_steps", type=int, default=100)
    parser.add_argument("--save_steps", type=int, default=100)
    parser.add_argument("--save_total_limit", type=int, default=3)
    parser.add_argument("--dataloader_num_workers", type=int, default=4)
    # parser.add_argument("--gradient_checkpointing", action="store_true", default=False)
    # parser.add_argument("--optim", type=str, default="adamw_torch")
    # parser.add_argument("--gradient_checkpointing", action="store_true", default=False)
    parser.add_argument("--gradient_checkpointing", action="store_true", default=True)
    # parser.add_argument("--optim", type=str, default="adamw_torch")
    parser.add_argument("--optim", type=str, default="paged_adamw_8bit")

    # Precision
    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--no_bf16", action="store_true", default=False,
                        help="Disable BF16, use FP32 instead")

    # Benchmark
    parser.add_argument("--skip_benchmark", action="store_true", default=False)
    parser.add_argument("--benchmark_max_samples", type=int, default=None,
                        help="Limit benchmark to N samples (None = full test set)")

    # Logging
    parser.add_argument("--log_file", type=str, default="training_log.txt",
                        help="Path to log file for all print output")

    return parser.parse_args()


# ============================================================
# 2. Tokenizer & Model
# ============================================================

def load_tokenizer(model_name: str):
    """Load tokenizer and add custom tokens."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.add_tokens(["<teencode>", "<chuan>"])
    tokenizer.pad_token = tokenizer.eos_token

    print(f"Vocab size (after adding tokens): {len(tokenizer)}")
    print(f"EOS token: {repr(tokenizer.eos_token)}")
    print(f"<teencode> ID: {tokenizer.convert_tokens_to_ids('<teencode>')}")
    print(f"<chuan> ID: {tokenizer.convert_tokens_to_ids('<chuan>')}")

    return tokenizer


def load_model(model_name: str, tokenizer, attn_implementation: str, use_bf16: bool):
    """Load model with BF16 + Flash Attention 2."""
    dtype = torch.bfloat16 if use_bf16 else torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map="auto",
        attn_implementation=attn_implementation,
    )
    model.resize_token_embeddings(len(tokenizer))

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total_params:,}")
    print(f"Trainable params: {trainable_params:,} (100% - Full Fine-Tune)")

    return model


# ============================================================
# 3. Dataset Processing
# ============================================================

def make_format_fn(tokenizer, max_length: int):
    """Create a dataset formatting function with label masking."""
    eos_token = tokenizer.eos_token
    chuan_ids = tokenizer("<chuan>")["input_ids"]

    def find_sublist(lst, sublst):
        for i in range(len(lst) - len(sublst) + 1):
            if lst[i : i + len(sublst)] == sublst:
                return i
        return -1

    def format_dataset(example):
        """Format and tokenize 1 sample, mask labels for the input portion."""
        text = (
            f"<teencode>\n{example['original']}\n"
            f"<chuan>\n{example['normalized']}{eos_token}"
        )

        tokens = tokenizer(text, truncation=True, max_length=max_length)
        labels = tokens["input_ids"].copy()

        idx = find_sublist(labels, chuan_ids)

        if idx != -1:
            # Mask everything up to and including <chuan> token
            mask_end = idx + len(chuan_ids)
            labels[:mask_end] = [-100] * mask_end

        tokens["labels"] = labels
        return tokens

    return format_dataset


def load_and_tokenize_dataset(args, tokenizer):
    """Load CSV data and tokenize with label masking."""
    # Resolve file paths
    if args.data_dir:
        train_file = os.path.join(args.data_dir, "train_cleaned.csv")
        dev_file = os.path.join(args.data_dir, "dev_cleaned.csv")
        test_file = os.path.join(args.data_dir, "test_cleaned.csv")
    else:
        train_file = args.train_file
        dev_file = args.dev_file
        test_file = args.test_file

    if not train_file or not dev_file or not test_file:
        raise ValueError(
            "Must provide either --data_dir or all of --train_file, --dev_file, --test_file"
        )

    dataset = load_dataset(
        "csv",
        data_files={
            "train": train_file,
            "dev": dev_file,
            "test": test_file,
        },
    )

    print(f"Train: {len(dataset['train'])} | Dev: {len(dataset['dev'])} | Test: {len(dataset['test'])}")
    print(f"Columns: {dataset['train'].column_names}")
    print(f"\nSample: {dataset['train'][0]}")

    # Tokenize
    format_fn = make_format_fn(tokenizer, args.max_length)
    tokenized = dataset.map(
        format_fn,
        remove_columns=dataset["train"].column_names,
        num_proc=4,
        desc="Tokenizing",
    )

    print(f"Tokenized train sample keys: {list(tokenized['train'][0].keys())}")
    print(f"Sample length: {len(tokenized['train'][0]['input_ids'])} tokens")

    return dataset, tokenized


# ============================================================
# 4. Sanity Check
# ============================================================

def sanity_check_label_masking(tokenizer, max_length: int):
    """Verify label masking works correctly on a sample."""
    format_fn = make_format_fn(tokenizer, max_length)
    sample = {"original": "nay tui di chs", "normalized": "nay tôi đi chơi"}
    output = format_fn(sample)

    print(f"\nInput: {sample}")
    print("=" * 55)
    print(f"{'Token':<20} | {'ID':<10} | {'Label':<10}")
    print("-" * 55)

    for iid, lid in zip(output["input_ids"], output["labels"]):
        tok = repr(tokenizer.decode([iid]))
        label_str = str(lid) if lid != -100 else "🚫 -100"
        print(f"{tok:<20} | {iid:<10} | {label_str:<10}")

    print("=" * 55)
    masked = sum(1 for l in output["labels"] if l == -100)
    total = len(output["labels"])
    print(f"Masked: {masked}/{total} tokens")
    assert -100 in output["labels"], "❌ Label masking FAILED!"
    print("✅ Label masking OK!")


# ============================================================
# 5. Inference
# ============================================================

def generate_single(model, tokenizer, text: str, max_new_tokens: int = 768) -> str:
    """Generate normalized text from a single input."""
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
        pred = decoded.split("<chuan>\n")[-1]
        pred = pred.split(tokenizer.eos_token)[0]
    else:
        pred = decoded
    return pred.strip()


def generate_batch(model, tokenizer, texts, max_new_tokens=768, batch_size=32):
    """
    Batched inference for faster benchmark.

    Uses LEFT-padding (required for decoder-only models like Qwen/Gemma)
    to ensure results match single-sample inference.
    """
    all_preds = []
    eos_token = tokenizer.eos_token

    # Decoder-only models need left-padding for correct batched generation
    original_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    try:
        for start in tqdm(range(0, len(texts), batch_size),
                          desc="Batched inference",
                          total=(len(texts) + batch_size - 1) // batch_size):
            batch_texts = texts[start : start + batch_size]
            prompts = [f"<teencode>\n{t}\n<chuan>\n" for t in batch_texts]

            inputs = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
            ).to(model.device)

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.eos_token_id,
                )

            for out_ids in outputs:
                decoded = tokenizer.decode(
                    out_ids, skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
                if "<chuan>\n" in decoded:
                    pred = decoded.split("<chuan>\n")[-1]
                    pred = pred.split(eos_token)[0]
                else:
                    pred = decoded
                all_preds.append(pred.strip())
    finally:
        tokenizer.padding_side = original_padding_side

    return all_preds


def run_inference_test(model, tokenizer, title: str = "INFERENCE TEST"):
    """Run quick inference test on hardcoded samples."""
    test_inputs = [
        "nay tui di chs",
        "thích anh cá mập k",
        "bà Nghê xinh vậy mà t thấy k bằng bà ChiPu luôn chời",
        "Ê k khóc được làm thế nào má =))?",
        "cứ ngây thơ thế thoai :))",
    ]
    expected = [
        "nay tôi đi chơi",
        "thích anh cá mập không",
        "bà Nghê xinh vậy mà tôi thấy không bằng bà ChiPu luôn trời",
        "Ê không khóc được làm thế nào má =))?",
        "cứ ngây thơ thế thôi :))",
    ]

    print(f"\n===== {title} =====")
    model.eval()
    correct = 0
    for inp, exp in zip(test_inputs, expected):
        pred = generate_single(model, tokenizer, inp)
        status = "✅" if pred == exp else "❌"
        if pred == exp:
            correct += 1
        print(f"{status} Input:    {inp}")
        print(f"   Pred:     {pred}")
        print(f"   Expected: {exp}")
        print()
    print(f"Score: {correct}/{len(test_inputs)}")


# ============================================================
# 6. Benchmark — ViLexNorm Paper-Aligned Metrics
# ============================================================
# ERR, Precision, Recall follow the methodology from:
#   - normEval.py (MultiLexNorm, van der Goot 2019)
#   - ViLexNorm paper (Nguyen et al., EACL 2024)
# Supplementary metrics (WER, CER, Levenshtein ratio) are also reported.
# ============================================================


def _levenshtein_align_tokens(src_tokens, tgt_tokens):
    """
    Align two token sequences using word-level Levenshtein DP.

    Returns a list of (src_token_or_None, tgt_token_or_None) tuples.
    None indicates an insertion (token exists only on one side).
    This handles 1-N and N-1 mappings at the syllable/word level.
    """
    n, m = len(src_tokens), len(tgt_tokens)

    # DP cost matrix
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if src_tokens[i - 1] == tgt_tokens[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,       # delete from src
                dp[i][j - 1] + 1,       # insert from tgt
                dp[i - 1][j - 1] + cost  # match / substitute
            )

    # Backtrack to build alignment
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
    """
    Compute ViLexNorm-style token-level metrics for ONE sentence.

    Follows normEval.py logic:
      - Align orig↔ref to identify tokens that need normalization
      - Align pred↔ref to identify prediction correctness
      - Compute: total, correct, changed, TP, FP, FN

    Args:
        orig_str:    Original (teencode) sentence string.
        ref_str:     Reference (normalized) sentence string.
        pred_str:    Model prediction sentence string.
        tokenize_fn: Optional callable to tokenize strings into token lists.
                     Defaults to str.split() (syllable-level for Vietnamese).

    Returns:
        dict with keys: total, correct, changed, tp, fp, fn
    """
    if tokenize_fn is None:
        tokenize_fn = str.split

    orig_toks = tokenize_fn(orig_str.strip())
    ref_toks = tokenize_fn(ref_str.strip())
    pred_toks = tokenize_fn(pred_str.strip())

    # --- Align orig → ref: identify which ref positions need normalization ---
    orig_ref_align = _levenshtein_align_tokens(orig_toks, ref_toks)
    # Build a map: ref_token_index → corresponding orig_token (or None)
    ref_to_orig = {}
    ref_idx = 0
    for o, r in orig_ref_align:
        if r is not None:
            ref_to_orig[ref_idx] = o  # o can be None (insertion in ref)
            ref_idx += 1

    # --- Align pred → ref: identify prediction correctness ---
    pred_ref_align = _levenshtein_align_tokens(pred_toks, ref_toks)
    ref_to_pred = {}
    ref_idx = 0
    extra_pred_tokens = 0  # pred tokens not aligned to any ref token
    for p, r in pred_ref_align:
        if r is not None:
            ref_to_pred[ref_idx] = p
            ref_idx += 1
        elif p is not None:
            extra_pred_tokens += 1

    # --- Compute metrics over reference positions ---
    total = len(ref_toks)
    correct = 0
    changed = 0
    tp = 0
    fp = extra_pred_tokens  # hallucinated tokens count as FP
    fn = 0

    for idx in range(total):
        orig_tok = ref_to_orig.get(idx)   # None if ref token was inserted
        ref_tok = ref_toks[idx]
        pred_tok = ref_to_pred.get(idx)   # None if pred missed this position

        # Determine if this position needs normalization
        needs_norm = (orig_tok != ref_tok)  # None != ref_tok → True (inserted)
        if needs_norm:
            changed += 1

        # Determine if prediction is correct at this position
        pred_correct = (pred_tok == ref_tok)
        if pred_correct:
            correct += 1

        # TP / FP / FN classification
        if needs_norm and pred_correct:
            tp += 1        # correctly normalized
        elif needs_norm and not pred_correct:
            fn += 1        # failed to normalize
        elif not needs_norm and not pred_correct:
            fp += 1        # incorrectly changed a correct token

    return {
        "total": total,
        "correct": correct,
        "changed": changed,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _compute_vilexnorm_corpus(originals, references, predictions, tokenize_fn=None,
                               level_name="Syllable"):
    """
    Aggregate ViLexNorm metrics over an entire corpus.

    Returns dict with: accuracy, lai, err, precision, recall, f1
    """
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

    # ERR (van der Goot, 2019)
    accuracy = correct_all / total_all if total_all > 0 else 0.0
    lai = (total_all - changed_all) / total_all if total_all > 0 else 1.0
    if lai < 1.0:
        err = (accuracy - lai) / (1.0 - lai)
    else:
        err = 0.0

    # Precision / Recall / F1
    precision = tp_all / (tp_all + fp_all) if (tp_all + fp_all) > 0 else 0.0
    recall = tp_all / (tp_all + fn_all) if (tp_all + fn_all) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)
           if (precision + recall) > 0 else 0.0)

    return {
        "level": level_name,
        "total_tokens": total_all,
        "changed_tokens": changed_all,
        "correct_tokens": correct_all,
        "accuracy": accuracy,
        "lai": lai,
        "err": err,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp_all,
        "fp": fp_all,
        "fn": fn_all,
    }


def _try_word_tokenize(text):
    """
    Tokenize Vietnamese text at word level using underthesea.
    Falls back to syllable-level (str.split) if underthesea is not available.
    """
    try:
        from underthesea import word_tokenize
        # word_tokenize returns string with underscores for multi-syllable words
        # e.g. "Việt Nam" → "Việt_Nam"
        segmented = word_tokenize(text.strip(), format="text")
        return segmented.split()
    except ImportError:
        return text.strip().split()


def _make_subword_tokenize_fn(tokenizer):
    """
    Create a tokenize function that uses the model's BPE/SentencePiece tokenizer.

    Converts text → subword token strings (not IDs).
    E.g. with Qwen tokenizer: "không biết" → ["kh", "ông", " bi", "ết"]
    This gives a view of metrics at the model's native tokenization level.
    """
    def subword_tokenize(text):
        token_ids = tokenizer.encode(text.strip(), add_special_tokens=False)
        # Convert each ID back to its string representation
        return [tokenizer.decode([tid]) for tid in token_ids]
    return subword_tokenize


def run_benchmark(model, tokenizer, test_data, max_samples=None):
    """
    Run full benchmark on test set.

    Reports two categories of metrics:
      A) ViLexNorm Paper Metrics (ERR, Precision, Recall) at Syllable & Word level
      B) Supplementary Metrics (WER, CER, EM, Levenshtein ratio)
    """
    import evaluate
    import Levenshtein
    import jiwer

    wer_metric = evaluate.load("wer")
    cer_metric = evaluate.load("cer")

    model.eval()

    originals = test_data["original"]
    references = test_data["normalized"]
    if max_samples:
        originals = originals[:max_samples]
        references = references[:max_samples]

    # --- Sanity Check (first 10, single inference for display) ---
    print(f"\nRunning benchmark on {len(originals)} samples...")
    print("\n--- Sanity Check (first 10) ---")
    for i in range(min(10, len(originals))):
        pred = generate_single(model, tokenizer, originals[i], max_new_tokens=768)
        status = "✅" if pred == references[i] else "❌"
        print(f"  {status} [{i}] Input: {originals[i]}")
        print(f"        Pred:  {pred}")
        print(f"        GT:    {references[i]}")

    # --- Batched inference (main benchmark) ---
    infer_batch_size = 8  # Adjust based on GPU memory
    print(f"\n>>> Batched inference (batch_size={infer_batch_size})...")
    t0 = time.time()
    predictions = generate_batch(
        model, tokenizer, originals,
        max_new_tokens=768, batch_size=infer_batch_size,
    )
    total_infer_time = time.time() - t0
    avg_latency = total_infer_time / len(originals)

    # ==================================================================
    # A) ViLexNorm Paper Metrics (ERR, Precision, Recall)
    # ==================================================================
    print("\n" + "=" * 70)
    print("📊 VILEXNORM PAPER METRICS (normEval.py methodology)")
    print("=" * 70)

    # --- Syllable-level (split by whitespace) ---
    syl_metrics = _compute_vilexnorm_corpus(
        originals, references, predictions,
        tokenize_fn=str.split,
        level_name="Syllable",
    )

    print(f"\n📝 Syllable-Level:")
    print(f"  Total tokens:       {syl_metrics['total_tokens']:,}")
    print(f"  Changed tokens:     {syl_metrics['changed_tokens']:,} "
          f"({syl_metrics['changed_tokens']/syl_metrics['total_tokens']*100:.1f}%)")
    print(f"  Baseline Acc (LAI): {syl_metrics['lai']:.4f}")
    print(f"  System Accuracy:    {syl_metrics['accuracy']:.4f}")
    print(f"  ERR:                {syl_metrics['err']:.4f}")
    print(f"  Precision:          {syl_metrics['precision']:.4f}")
    print(f"  Recall:             {syl_metrics['recall']:.4f}")
    print(f"  F1:                 {syl_metrics['f1']:.4f}")
    print(f"  (TP={syl_metrics['tp']}, FP={syl_metrics['fp']}, FN={syl_metrics['fn']})")

    # --- Word-level (using underthesea word segmentation) ---
    has_underthesea = False
    try:
        from underthesea import word_tokenize  # noqa: F401
        has_underthesea = True
    except ImportError:
        pass

    if has_underthesea:
        word_metrics = _compute_vilexnorm_corpus(
            originals, references, predictions,
            tokenize_fn=_try_word_tokenize,
            level_name="Word",
        )

        print(f"\n📝 Word-Level (underthesea segmentation):")
        print(f"  Total tokens:       {word_metrics['total_tokens']:,}")
        print(f"  Changed tokens:     {word_metrics['changed_tokens']:,} "
              f"({word_metrics['changed_tokens']/word_metrics['total_tokens']*100:.1f}%)")
        print(f"  Baseline Acc (LAI): {word_metrics['lai']:.4f}")
        print(f"  System Accuracy:    {word_metrics['accuracy']:.4f}")
        print(f"  ERR:                {word_metrics['err']:.4f}")
        print(f"  Precision:          {word_metrics['precision']:.4f}")
        print(f"  Recall:             {word_metrics['recall']:.4f}")
        print(f"  F1:                 {word_metrics['f1']:.4f}")
        print(f"  (TP={word_metrics['tp']}, FP={word_metrics['fp']}, FN={word_metrics['fn']})")
    else:
        print("\n⚠️  Word-level evaluation skipped (pip install underthesea to enable)")
        word_metrics = None

    # --- Summary table (paper-style: Syllable + Word only) ---
    sep = "─" * 60
    print(f"\n{sep}")
    print(f"  {'Level':<12} {'ERR':>10} {'Precision':>12} {'Recall':>10} {'F1':>10}")
    print(f"{sep}")
    print(f"  {'Syllable':<12} {syl_metrics['err']:>10.4f} "
          f"{syl_metrics['precision']:>12.4f} {syl_metrics['recall']:>10.4f} "
          f"{syl_metrics['f1']:>10.4f}")
    if word_metrics:
        print(f"  {'Word':<12} {word_metrics['err']:>10.4f} "
              f"{word_metrics['precision']:>12.4f} {word_metrics['recall']:>10.4f} "
              f"{word_metrics['f1']:>10.4f}")
    print(f"{sep}")

    # ==================================================================
    # B) Supplementary & Diagnostic Metrics
    # ==================================================================
    print(f"\n{'=' * 70}")
    print("📊 SUPPLEMENTARY METRICS")
    print("=" * 70)

    em = np.mean([p == r for p, r in zip(predictions, references)])
    relaxed_em = np.mean(
        [p.strip().lower() == r.strip().lower() for p, r in zip(predictions, references)]
    )
    wer = wer_metric.compute(predictions=predictions, references=references)
    cer = cer_metric.compute(predictions=predictions, references=references)
    lev_ratios = [Levenshtein.ratio(p, r) for p, r in zip(predictions, references)]

    baseline_wer = jiwer.wer(list(references), list(originals))
    model_wer = jiwer.wer(list(references), list(predictions))

    print(f"\n🎯 Accuracy:")
    print(f"  Exact Match (EM):     {em * 100:.2f}%")
    print(f"  Relaxed EM:           {relaxed_em * 100:.2f}%")
    print(f"  Levenshtein Ratio:    {np.mean(lev_ratios) * 100:.2f}%")

    print(f"\n📉 Error Rates:")
    print(f"  WER (model):          {model_wer * 100:.2f}%")
    print(f"  WER (baseline/LAI):   {baseline_wer * 100:.2f}%")
    print(f"  CER:                  {cer * 100:.2f}%")

    # --- Subword-level diagnostic (model's native BPE tokenizer) ---
    # NOTE: This is NOT a paper-standard metric. It is included for
    #       diagnostic/error analysis at the model's native tokenization level.
    subword_tokenize_fn = _make_subword_tokenize_fn(tokenizer)
    subword_metrics = _compute_vilexnorm_corpus(
        originals, references, predictions,
        tokenize_fn=subword_tokenize_fn,
        level_name="Subword",
    )

    print(f"\n🔬 Subword-Level Diagnostic (model BPE tokenizer):")
    print(f"  Total tokens:       {subword_metrics['total_tokens']:,}")
    print(f"  Changed tokens:     {subword_metrics['changed_tokens']:,} "
          f"({subword_metrics['changed_tokens']/subword_metrics['total_tokens']*100:.1f}%)")
    print(f"  Baseline Acc (LAI): {subword_metrics['lai']:.4f}")
    print(f"  System Accuracy:    {subword_metrics['accuracy']:.4f}")
    print(f"  ERR:                {subword_metrics['err']:.4f}")
    print(f"  Precision:          {subword_metrics['precision']:.4f}")
    print(f"  Recall:             {subword_metrics['recall']:.4f}")
    print(f"  F1:                 {subword_metrics['f1']:.4f}")
    print(f"  (TP={subword_metrics['tp']}, FP={subword_metrics['fp']}, FN={subword_metrics['fn']})")

    # --- Error Distribution ---
    per_sample_cer = []
    for p, r in zip(predictions, references):
        try:
            c = cer_metric.compute(predictions=[p], references=[r])
            per_sample_cer.append(c)
        except Exception:
            per_sample_cer.append(1.0)

    print(f"\n📈 Error Distribution (CER):")
    print(f"  Mean:       {np.mean(per_sample_cer)*100:.2f}%")
    print(f"  Median:     {np.median(per_sample_cer)*100:.2f}%")
    print(f"  Worst 10%:  {np.percentile(per_sample_cer, 90)*100:.2f}%")
    print(f"  Worst 5%:   {np.percentile(per_sample_cer, 95)*100:.2f}%")

    # --- Efficiency ---
    print(f"\n⚡ Efficiency:")
    print(f"  Avg latency:   {avg_latency:.4f}s/sample")
    print(f"  Throughput:    {1/avg_latency:.1f} samples/sec")
    print(f"  Total time:    {total_infer_time:.1f}s")
    print(f"  Batch size:    {infer_batch_size}")

    print("=" * 70)

    # --- Error Analysis: Top-20 worst ---
    indices = np.argsort(per_sample_cer)[::-1]
    print("\n===== TOP-20 WORST PREDICTIONS (by CER) =====")
    for rank, idx in enumerate(indices[:20]):
        print(f"\n[#{rank+1}] CER={per_sample_cer[idx]*100:.1f}%")
        print(f"  Input: {originals[idx]}")
        print(f"  Pred:  {predictions[idx]}")
        print(f"  GT:    {references[idx]}")

    return predictions, per_sample_cer


# ============================================================
# 7. Training
# ============================================================

def create_trainer(model, tokenizer, tokenized, args):
    """Create Trainer with training arguments."""
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
    )

    use_bf16 = args.bf16 and not args.no_bf16

    training_args = TrainingArguments(
        output_dir=args.output_dir,

        # Precision
        bf16=use_bf16,
        fp16=False,

        # Batch
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,

        # Schedule
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type=args.lr_scheduler_type,

        # Logging
        logging_steps=args.logging_steps,
        logging_dir=args.logs_dir,
        report_to="tensorboard",

        # Eval & Save
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        # Misc
        dataloader_num_workers=args.dataloader_num_workers,
        gradient_checkpointing=args.gradient_checkpointing,
        optim=args.optim,
    )

    effective_batch = (
        training_args.per_device_train_batch_size
        * training_args.gradient_accumulation_steps
    )
    print(f"Effective batch size: {effective_batch}")

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["dev"],
        data_collator=data_collator,
    )

    return trainer


# ============================================================
# Main
# ============================================================

class Tee:
    """Duplicate stdout to both terminal and a log file."""

    def __init__(self, filepath, mode="w"):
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


def main():
    args = parse_args()

    # --- Redirect print() to log file + terminal ---
    log_path = args.log_file
    tee = Tee(log_path)
    sys.stdout = tee
    print(f"Logging to: {log_path}")

    # --- Environment Info ---
    print("=" * 60)
    print("Full Fine-Tuning Qwen2.5-0.5B - Vietnamese Text Normalization")
    print("=" * 60)
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"BF16 support: {torch.cuda.is_bf16_supported()}")
    print()

    # --- Load Tokenizer & Model ---
    print(">>> Loading tokenizer...")
    tokenizer = load_tokenizer(args.model_name)

    print("\n>>> Sanity check: label masking...")
    sanity_check_label_masking(tokenizer, args.max_length)

    use_bf16 = args.bf16 and not args.no_bf16
    print(f"\n>>> Loading model (bf16={use_bf16}, attn={args.attn_implementation})...")
    model = load_model(args.model_name, tokenizer, args.attn_implementation, use_bf16)

    # --- Load & Tokenize Dataset ---
    print("\n>>> Loading and tokenizing dataset...")
    dataset, tokenized = load_and_tokenize_dataset(args, tokenizer)

    # --- Zero-Shot Test (Before Training) ---
    run_inference_test(model, tokenizer, title="ZERO-SHOT TEST (Before Training)")

    # --- Train ---
    print("\n>>> Creating trainer...")
    trainer = create_trainer(model, tokenizer, tokenized, args)

    print("\n>>> Starting training...")
    train_result = trainer.train()

    print("\n===== TRAINING COMPLETE =====")
    print(f"Total steps: {train_result.global_step}")
    print(f"Train loss: {train_result.training_loss:.4f}")
    print(f"Train time: {train_result.metrics.get('train_runtime', 0):.1f}s")

    # --- Save ---
    final_dir = os.path.join(args.output_dir, "final")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"Model saved to {final_dir}")

    # --- Post-Training Inference Test ---
    run_inference_test(model, tokenizer, title="POST-TRAINING TEST")

    # --- Benchmark ---
    if not args.skip_benchmark:
        print("\n>>> Running full benchmark on test set...")
        test_data = dataset["test"]
        predictions, cer_scores = run_benchmark(
            model, tokenizer, test_data, max_samples=args.benchmark_max_samples
        )
    else:
        print("\n>>> Benchmark skipped (--skip_benchmark)")

    print("\n🎉 Pipeline complete!")
    print(f"Model saved at: {final_dir}")
    print(f"Full log saved at: {log_path}")

    # --- Restore stdout ---
    tee.close()


if __name__ == "__main__":
    main()
EOF