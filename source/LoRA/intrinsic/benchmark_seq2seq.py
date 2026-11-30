"""
Benchmark script for Seq2Seq text normalization model.
Compatible with: transformers>=5.0.0, accelerate (multi-GPU)

Usage in Kaggle notebook:
    Cell 1:
        %%writefile benchmark_seq2seq.py
        <paste this file>

    Cell 2:
        !accelerate launch --multi_gpu --num_processes=2 benchmark_seq2seq.py
"""

import os
import time
import unicodedata
import numpy as np
import pandas as pd
import torch
import evaluate
import Levenshtein
import jiwer
from accelerate import Accelerator
from accelerate.utils import gather_object
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ──────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────
MODEL_NAME = "google-t5/t5-base"
OUTPUT_DIR = "./t5-teencode-seq2seq"
TASK_PREFIX = "normalize: "
DATASET_SOURCE = "viteennorm"

VITEENNORM_TEST = "/kaggle/input/datasets/nguyentranthienan/viteennorm-cleaned/viteennorm/test_cleaned.csv"
VILEXNORM_TEST = "/kaggle/input/datasets/nguyentranthienan/vilextnorm/test.csv"

MAX_SOURCE_LENGTH = 512
MAX_NEW_TOKENS = 512
NUM_BEAMS = 3
EVAL_BATCH_SIZE = 8

LOG_FILE = "./benchmark_log.txt"  # ghi vao /kaggle/working/

# ──────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────

def _read_csv(path):
    df = pd.read_csv(path, index_col=False)
    if df.columns[0].startswith("Unnamed"):
        df = df.drop(df.columns[0], axis=1)
    df = df[["original", "normalized"]]
    return df


def normalize_text(text):
    return unicodedata.normalize("NFC", text.strip())


# ──────────────────────────────────────────────────────────────
# ViLexNorm evaluation metrics (normEval.py methodology)
# ──────────────────────────────────────────────────────────────

def _levenshtein_align_tokens(src_tokens, tgt_tokens):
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
    if tokenize_fn is None:
        tokenize_fn = str.split
    orig_toks = tokenize_fn(orig_str.strip())
    ref_toks = tokenize_fn(ref_str.strip())
    pred_toks = tokenize_fn(pred_str.strip())

    orig_ref_align = _levenshtein_align_tokens(orig_toks, ref_toks)
    ref_to_orig = {}
    ref_idx = 0
    for o, r in orig_ref_align:
        if r is not None:
            ref_to_orig[ref_idx] = o
            ref_idx += 1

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


def _compute_vilexnorm_corpus(originals, references, predictions, tokenize_fn=None):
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
    try:
        from underthesea import word_tokenize
        return word_tokenize(text.strip(), format="text").split()
    except ImportError:
        return text.strip().split()


def _make_subword_tokenize_fn(tokenizer):
    def subword_tokenize(text):
        token_ids = tokenizer.encode(text.strip(), add_special_tokens=False)
        return [tokenizer.decode([tid]) for tid in token_ids]
    return subword_tokenize


# ──────────────────────────────────────────────────────────────
# Batched inference (per-process shard)
# ──────────────────────────────────────────────────────────────

def generate_batch_seq2seq(model, tokenizer, texts, max_new_tokens=128, batch_size=8, num_beams=3):
    """Run inference on a list of texts (already sharded for this process)."""
    preds = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        batch = [f"{TASK_PREFIX}{x}" for x in batch]
        inputs = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_SOURCE_LENGTH,
        ).to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                do_sample=False,
            )
        decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        preds.extend([d.strip() for d in decoded])
    return preds


# ──────────────────────────────────────────────────────────────
# Full benchmark
# ──────────────────────────────────────────────────────────────

def run_full_benchmark(accelerator, model, tokenizer, df_test,
                       batch_size=8, max_new_tokens=128, num_beams=3, log_file=None):
    originals = df_test["original"].tolist()
    references = df_test["normalized"].tolist()

    is_main = accelerator.is_main_process

    log_f = None
    if is_main and log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        log_f = open(log_file, "w", encoding="utf-8")

    def _log(msg):
        if not is_main:
            return
        print(msg)
        if log_f:
            log_f.write(msg + "\n")
            log_f.flush()

    # ── Sanity check (rank 0 only) ──
    if is_main:
        _log("Loading done. Running sanity check...")
        for i in range(min(10, len(originals))):
            pred = generate_batch_seq2seq(
                model, tokenizer, [originals[i]],
                max_new_tokens=max_new_tokens, batch_size=1, num_beams=num_beams,
            )[0]
            status = "[OK]" if pred == references[i] else "[X]"
            _log(f"  {status} [{i}] Input: {originals[i]}")
            _log(f"        Pred:  {pred}")
            _log(f"        GT:    {references[i]}")

    accelerator.wait_for_everyone()

    # ── Distributed inference ──
    _log(f"\n>>> Distributed inference (batch_size={batch_size}, "
         f"num_processes={accelerator.num_processes})...")

    # Shard data across processes
    num_samples = len(originals)
    per_process = (num_samples + accelerator.num_processes - 1) // accelerator.num_processes
    start_idx = accelerator.process_index * per_process
    end_idx = min(start_idx + per_process, num_samples)
    local_originals = originals[start_idx:end_idx]

    t0 = time.time()
    local_predictions = generate_batch_seq2seq(
        model, tokenizer, local_originals,
        max_new_tokens=max_new_tokens, batch_size=batch_size, num_beams=num_beams,
    )
    accelerator.wait_for_everyone()
    total_infer_time = time.time() - t0

    # Gather predictions from all processes (list of strings)
    all_predictions_nested = gather_object(local_predictions)

    # Only rank 0 computes metrics
    if not is_main:
        return None

    # Flatten: gather_object returns a flat list already when given a list of strings
    predictions = all_predictions_nested[:num_samples]  # trim any padding from uneven split

    avg_latency = total_infer_time / num_samples

    _log("")
    _log("======================================================================")
    _log("[A] VILEXNORM PAPER METRICS (normEval.py methodology)")
    _log("======================================================================")

    syl_metrics = _compute_vilexnorm_corpus(originals, references, predictions, tokenize_fn=str.split)
    _log("\n[Syllable-Level]:")
    _log(f"  Total tokens:       {syl_metrics['total_tokens']:,}")
    _log(
        f"  Changed tokens:     {syl_metrics['changed_tokens']:,} ("
        f"{syl_metrics['changed_tokens']/syl_metrics['total_tokens']*100:.1f}%)"
    )
    _log(f"  Baseline Acc (LAI): {syl_metrics['lai']:.4f}")
    _log(f"  System Accuracy:    {syl_metrics['accuracy']:.4f}")
    _log(f"  ERR:                {syl_metrics['err']:.4f}")
    _log(f"  Precision:          {syl_metrics['precision']:.4f}")
    _log(f"  Recall:             {syl_metrics['recall']:.4f}")
    _log(f"  F1:                 {syl_metrics['f1']:.4f}")
    _log(f"  (TP={syl_metrics['tp']}, FP={syl_metrics['fp']}, FN={syl_metrics['fn']})")

    has_underthesea = True
    try:
        from underthesea import word_tokenize  # noqa: F401
    except Exception:
        has_underthesea = False

    if has_underthesea:
        word_metrics = _compute_vilexnorm_corpus(originals, references, predictions, tokenize_fn=_try_word_tokenize)
        _log("\n[Word-Level] (underthesea segmentation):")
        _log(f"  Total tokens:       {word_metrics['total_tokens']:,}")
        _log(
            f"  Changed tokens:     {word_metrics['changed_tokens']:,} ("
            f"{word_metrics['changed_tokens']/word_metrics['total_tokens']*100:.1f}%)"
        )
        _log(f"  Baseline Acc (LAI): {word_metrics['lai']:.4f}")
        _log(f"  System Accuracy:    {word_metrics['accuracy']:.4f}")
        _log(f"  ERR:                {word_metrics['err']:.4f}")
        _log(f"  Precision:          {word_metrics['precision']:.4f}")
        _log(f"  Recall:             {word_metrics['recall']:.4f}")
        _log(f"  F1:                 {word_metrics['f1']:.4f}")
        _log(f"  (TP={word_metrics['tp']}, FP={word_metrics['fp']}, FN={word_metrics['fn']})")
    else:
        _log("\n[!] Word-level skipped (pip install underthesea)")
        word_metrics = None

    sep = "-" * 60
    _log(f"\n{sep}")
    _log(f"  {'Level':<12} {'ERR':>10} {'Precision':>12} {'Recall':>10} {'F1':>10}")
    _log(f"{sep}")
    _log(
        f"  {'Syllable':<12} {syl_metrics['err']:>10.4f} "
        f"{syl_metrics['precision']:>12.4f} {syl_metrics['recall']:>10.4f} "
        f"{syl_metrics['f1']:>10.4f}"
    )
    if word_metrics:
        _log(
            f"  {'Word':<12} {word_metrics['err']:>10.4f} "
            f"{word_metrics['precision']:>12.4f} {word_metrics['recall']:>10.4f} "
            f"{word_metrics['f1']:>10.4f}"
        )
    _log(f"{sep}")

    _log(f"\n{'=' * 70}")
    _log("[B] SUPPLEMENTARY METRICS")
    _log("======================================================================")

    wer_metric = evaluate.load("wer")
    cer_metric = evaluate.load("cer")

    norm_predictions = [normalize_text(p) for p in predictions]
    norm_references = [normalize_text(r) for r in references]
    norm_originals = [normalize_text(o) for o in originals]

    em = np.mean([p == r for p, r in zip(norm_predictions, norm_references)])
    relaxed_em = np.mean([p.lower() == r.lower() for p, r in zip(norm_predictions, norm_references)])
    cer = cer_metric.compute(predictions=norm_predictions, references=norm_references)
    lev_ratios = [Levenshtein.ratio(p, r) for p, r in zip(norm_predictions, norm_references)]

    baseline_wer = jiwer.wer(norm_references, norm_originals)
    model_wer = jiwer.wer(norm_references, norm_predictions)

    _log("\n[Accuracy]:")
    _log(f"  Exact Match (EM):     {em * 100:.2f}%")
    _log(f"  Relaxed EM:           {relaxed_em * 100:.2f}%")
    _log(f"  Levenshtein Ratio:    {np.mean(lev_ratios) * 100:.2f}%")

    _log("\n[Error Rates]:")
    _log(f"  WER (model):          {model_wer * 100:.2f}%")
    _log(f"  WER (baseline/LAI):   {baseline_wer * 100:.2f}%")
    _log(f"  CER:                  {cer * 100:.2f}%")

    subword_fn = _make_subword_tokenize_fn(tokenizer)
    sw = _compute_vilexnorm_corpus(originals, references, predictions, tokenize_fn=subword_fn)
    _log("\n[Subword-Level Diagnostic] (model BPE tokenizer):")
    _log(f"  Total tokens:       {sw['total_tokens']:,}")
    _log(
        f"  Changed tokens:     {sw['changed_tokens']:,} ("
        f"{sw['changed_tokens']/sw['total_tokens']*100:.1f}%)"
    )
    _log(f"  Baseline Acc (LAI): {sw['lai']:.4f}")
    _log(f"  System Accuracy:    {sw['accuracy']:.4f}")
    _log(f"  ERR:                {sw['err']:.4f}")
    _log(f"  Precision:          {sw['precision']:.4f}")
    _log(f"  Recall:             {sw['recall']:.4f}")
    _log(f"  F1:                 {sw['f1']:.4f}")
    _log(f"  (TP={sw['tp']}, FP={sw['fp']}, FN={sw['fn']})")

    per_sample_cer = []
    for p, r in zip(predictions, references):
        try:
            per_sample_cer.append(cer_metric.compute(predictions=[p], references=[r]))
        except Exception:
            per_sample_cer.append(1.0)

    _log("\n[Error Distribution (CER)]:")
    _log(f"  Mean:       {np.mean(per_sample_cer)*100:.2f}%")
    _log(f"  Median:     {np.median(per_sample_cer)*100:.2f}%")
    _log(f"  Worst 10%:  {np.percentile(per_sample_cer, 90)*100:.2f}%")
    _log(f"  Worst 5%:   {np.percentile(per_sample_cer, 95)*100:.2f}%")

    _log("\n[Efficiency]:")
    _log(f"  Avg latency:   {avg_latency:.4f}s/sample")
    _log(f"  Throughput:    {1/avg_latency:.1f} samples/sec")
    _log(f"  Total time:    {total_infer_time:.1f}s")
    _log(f"  Batch size:    {batch_size}")
    _log(f"  Num GPUs:      {accelerator.num_processes}")
    _log("======================================================================")

    indices = np.argsort(per_sample_cer)[::-1]
    _log("\n===== TOP-20 WORST PREDICTIONS (by CER) =====")
    for rank, idx in enumerate(indices[:20]):
        _log(f"\n[#{rank+1}] CER={per_sample_cer[idx]*100:.1f}%")
        _log(f"  Input: {originals[idx]}")
        _log(f"  Pred:  {predictions[idx]}")
        _log(f"  GT:    {references[idx]}")

    if log_f:
        log_f.close()
    return {"predictions": predictions, "references": references, "originals": originals}


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────

def main():
    # Initialize accelerator — fp16 cho T4 Tesla
    accelerator = Accelerator(mixed_precision="fp16")

    # Load data (moi process doc rieng nhung data giong nhau)
    if DATASET_SOURCE == "viteennorm":
        df_test = _read_csv(VITEENNORM_TEST)
    else:
        df_test = _read_csv(VILEXNORM_TEST)

    accelerator.print(f"Test set shape: {df_test.shape}")

    # Load model & tokenizer tu checkpoint da train
    accelerator.print(f"Loading model from: {OUTPUT_DIR}")

    tokenizer = AutoTokenizer.from_pretrained(OUTPUT_DIR)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        OUTPUT_DIR,
        dtype=torch.float16,  # T4 ho tro fp16
    )
    model.to(accelerator.device)
    model.eval()

    accelerator.print(f"Model loaded on device: {accelerator.device}")

    # Run benchmark
    run_full_benchmark(
        accelerator, model, tokenizer, df_test,
        batch_size=EVAL_BATCH_SIZE,
        max_new_tokens=MAX_NEW_TOKENS,
        num_beams=NUM_BEAMS,
        log_file=LOG_FILE,
    )


if __name__ == "__main__":
    main()
