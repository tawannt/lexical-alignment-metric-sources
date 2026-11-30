# Lexical alignment and evaluation source bundle

This folder collects source files relevant to the lexical-alignment and metric questions. Files under `source/` are copies of the originals, kept in subfolders matching their original project paths. They have not been edited.

## Main alignment pipeline

- `source/labeling/3_ultimate_vocab.py` — `difflib.SequenceMatcher`, extraction of changed spans, and LLM handling of hard chunks.
- `source/labeling/ultimate_vocab.py` and `source/eda_vilexnorm/ultimate_vocab.py` — related/older vocabulary extraction implementations.
- `source/labeling/5_audit_llm.py` — alignment-related auditing helpers.

## Metric implementations and variants

- `source/finetune/train.py` — Levenshtein token alignment and ERR / Precision / Recall / F1 calculation.
- Other `source/finetune/`, `source/LoRA/`, and `source/evaluate_tokenizer/` files contain model-specific or supplementary versions of related metric code. They are included to make the variants easy to compare.

## Notes and paper description

- `notes/metric_analysis.md` — existing analysis of how the current metric code differs from the reference evaluation setup.
- `notes/report2_lexical_alignment_excerpt.tex` — the paper draft's lexical-alignment description, including its claim about recursive LLM splitting.

## Scope

This is a source-code bundle, not a runnable package. It does not include datasets, model weights, API credentials, or the full paper project. The paper excerpt describes recursive LLM splitting, while the copied `labeling/3_ultimate_vocab.py` implementation should be checked against that claim; the bundle is intended to support that review.
