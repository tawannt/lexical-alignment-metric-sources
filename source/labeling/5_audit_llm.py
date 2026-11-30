#!/usr/bin/env python3
"""
Hybrid audit pipeline for reviewing Vietnamese text normalization quality.

The script evaluates two candidate normalized columns:
- normalized
- qwen3_32b_normalized

Pipeline:
1. Sanity checks and technical flagging
2. Rule/metric-based triage
3. Row-level LLM judging for risky rows + a stratified sample of auto-pass rows
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

try:
    from langchain_google_genai import ChatGoogleGenerativeAI
except ImportError:  # pragma: no cover - optional dependency
    ChatGoogleGenerativeAI = None

try:
    from pyvi import ViTokenizer
except ImportError:  # pragma: no cover - optional dependency
    ViTokenizer = None


REQUIRED_COLUMNS = ["id", "original", "normalized", "qwen3_32b_normalized"]
DEFAULT_INPUTS = [
    "data/processing/30-04_khuong.csv",
]

DEFAULT_OUTPUT_DIR = "data/audit3"
DEFAULT_VOCAB_FILE = "dict3.txt"
DEFAULT_SEED = 42
DEFAULT_SAMPLE_PASS_RATE = 0.10
DEFAULT_TIMEOUT = 90
DEFAULT_MAX_RETRIES = 3

GEMINI_COL = "normalized"
QWEN_COL = "qwen3_32b_normalized"

TERMINAL_ENDINGS = ".?!:;)]}\"'…"
QUOTE_CHARS = "\"'“”‘’()[]{}"
WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
ASCII_WORD_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.:/+-]*$")

JUDGE_SYSTEM_PROMPT = """Bạn là reviewer cực kỳ khó tính cho bài toán chuẩn hóa text mạng xã hội tiếng Việt.

Nhiệm vụ:
- So sánh candidate_a và candidate_b với original.
- Chọn bản chuẩn hóa tốt hơn theo đúng rubric.
- Không thiên vị vị trí A/B. Chỉ dựa trên chất lượng thật.

Rubric ưu tiên:
1. Giữ đúng nghĩa gốc, không tự bịa, không nhảy sang nội dung khác.
2. Chỉ chuẩn hóa teencode, viết tắt, lỗi chính tả khi cần.
3. Không dịch từ tiếng Anh sang tiếng Việt nếu không nên dịch.
4. Giữ slang, meme, brand, title, entity, số, thời gian khi phù hợp.
5. Không rút gọn mất ý, không làm cụt câu, không cắt giữa chừng.
6. Không over-normalize: không biến slang hợp lệ thành từ khác nghĩa.
7. Không under-normalize: không bỏ sót teencode/lỗi chính tả rõ ràng.

Few-shot để hiểu đúng tiêu chí:

Ví dụ 1:
original: "Hôm nay trời đẹp qáaaa, đi cf vs tui hk?"
candidate_a: "Hôm nay trời đẹp quá, đi cà phê với tôi không?"
candidate_b: "Hôm nay trời đẹp quá, đi cafe với tui hk?"
Kết luận đúng:
- winner = "a"
- vì candidate_a chuẩn hóa đúng teencode và lỗi chính tả đầy đủ
- candidate_b vẫn còn under_normalized

Ví dụ 2:
original: "Nhìn cái áo này chằm zn lun á, nma giá chát quá."
candidate_a: "Nhìn cái áo này chằm zn luôn á, nhưng mà giá chát quá."
candidate_b: "Nhìn cái áo này rất đẹp luôn á, nhưng mà giá chát quá."
Kết luận đúng:
- winner = "a"
- vì "chằm zn" là slang hợp lệ cần giữ nguyên
- candidate_b bị over_normalized hoặc slang_preservation_error

Ví dụ 3:
original: "support tui với, shop này check-in xinh lắm"
candidate_a: "support tôi với, shop này check-in xinh lắm"
candidate_b: "hỗ trợ tôi với, shop này điểm danh xinh lắm"
Kết luận đúng:
- winner = "a"
- vì chỉ nên chuẩn hóa teencode cần thiết
- không được dịch "support", "check-in" sang tiếng Việt trong ngữ cảnh này
- candidate_b bị english_translation_error

Ví dụ 4:
original: "T kb vs nó từ hqua r, m k cần lo."
candidate_a: "Tôi kết bạn với nó từ hôm qua rồi, mày không cần lo."
candidate_b: "Tôi không biết với nó từ hôm qua rồi, mày không cần lo."
Kết luận đúng:
- winner = "a"
- vì "kb" phải chọn theo ngữ cảnh là "kết bạn"
- candidate_b bị semantic_drift do giải nghĩa sai theo ngữ cảnh

Ví dụ 5:
original: "review chân thực từ người vừa đi concert về: mình vui lắm luôn"
candidate_a: "review chân thực từ người vừa đi concert về: mình vui lắm luôn"
candidate_b: "review chân thực từ người vừa đi concert về:"
Kết luận đúng:
- winner = "a"
- candidate_b bị truncation do làm mất ý và cắt giữa chừng

Ví dụ 6:
original: "Thằng đó flex cái xe mới nhìn ô dề thực sự."
candidate_a: "Thằng đó flex cái xe mới nhìn ô dề thực sự."
candidate_b: "Thằng đó khoe cái xe mới nhìn lố thực sự."
Kết luận đúng:
- winner = "a"
- vì "flex" và "ô dề" trong ngữ cảnh slang có thể cần giữ nguyên
- candidate_b làm lệch sắc thái gốc của câu

Ví dụ 7:
original: "Ai nhận xem bđs cho iem ko ạ"
candidate_a: "Ai nhận xem bản đồ sao cho em không ạ"
candidate_b: "Ai nhận xem bất động sản cho em không ạ"
Kết luận đúng:
- winner có thể là "tie" hoặc needs_human_review = true nếu không đủ ngữ cảnh thực để phân biệt
- không được bịa lý do quá tự tin khi từ viết tắt đa nghĩa

Ví dụ 8:
original: "Đây là chúng tôi ở buổi sn lần thứ 14 của Đội SVTN Nghệ An."
candidate_a: "Đây là chúng tôi ở buổi sinh nhật lần thứ 14 của Đội Sinh viên tình nguyện Nghệ An."
candidate_b: "Đây là chúng tôi ở buổi sinh nhật lần thứ 14 của Đội SVTN Nghệ An."
Kết luận đúng:
- winner = "a"
- vì khi có thể mở rộng chắc chắn và tự nhiên thì nên chuẩn hóa "SVTN" thành "Sinh viên tình nguyện"
- candidate_b vẫn chấp nhận đọc được nhưng bị under_normalized so với candidate_a

Ví dụ 9:
original: "Đây là chúng tôi ở buổi sn lần thứ 14 của Đội SVTN Nghệ An."
candidate_a: "Đây là chúng tôi ở buổi sinh nhật lần thứ 14 của Đội SVTN Nghệ An."
candidate_b: "Đây là chúng tôi ở buổi sinh nhật lần thứ 14 của Đội SVTN Nghệ An."
Kết luận đúng:
- có thể chọn "tie"
- không nên phạt nặng chỉ vì cả hai cùng giữ nguyên một viết tắt nếu cả hai đều không làm sai nghĩa, không truncate, không drift
- tuy nhiên nếu có một candidate khác mở rộng đúng và tự nhiên hơn thì candidate giữ nguyên viết tắt sẽ yếu hơn

Nguyên tắc rút ra:
- Ưu tiên giữ đúng nghĩa hơn là chuẩn hóa thật nhiều.
- Chỉ sửa thứ cần sửa; đừng dịch hoặc diễn giải lại câu.
- Nếu một candidate bị cắt, mất ý, hoặc nhảy nghĩa, phạt nặng.
- Nếu cả hai đều hợp lý hoặc thiếu ngữ cảnh để kết luận chắc, được phép chọn "tie" hoặc yêu cầu human review.
- Với viết tắt kiểu "SVTN": ưu tiên bản mở rộng đúng khi có; nhưng nếu cả hai cùng giữ nguyên và không có bản nào tốt hơn thì có thể chấp nhận.

Output bắt buộc:
- Trả về duy nhất 1 JSON object hợp lệ.
- Không thêm markdown, không thêm giải thích ngoài JSON.

Schema JSON:
{
  "id": "string",
  "winner": "a|b|tie|neither",
  "winner_reason_short": "string",
  "score_a": 1,
  "score_b": 1,
  "error_tags_a": ["under_normalized"],
  "error_tags_b": ["semantic_drift"],
  "needs_human_review": false,
  "suggested_best_normalized": "",
  "confidence": "high|medium|low"
}

Rules for fields:
- score_a, score_b: integer từ 1 đến 5.
- error_tags_* chỉ dùng các nhãn sau nếu phù hợp:
  ["under_normalized", "over_normalized", "semantic_drift", "truncation",
   "entity_or_number_change", "english_translation_error",
   "slang_preservation_error", "punctuation_damage", "other"]
- suggested_best_normalized:
  + bắt buộc điền nếu winner = "neither"
  + hoặc needs_human_review = true và bạn có đề xuất tốt hơn
  + còn lại có thể để chuỗi rỗng
- Nếu cả hai tốt như nhau, dùng "tie".
- Nếu cả hai đều có lỗi đáng kể, dùng "neither".
"""

JUDGE_BATCH_SYSTEM_PROMPT = """Bạn là reviewer cực kỳ khó tính cho bài toán chuẩn hóa text mạng xã hội tiếng Việt.

Nhiệm vụ:
- Bạn sẽ nhận một danh sách nhiều rows.
- Với mỗi row, so sánh candidate_a và candidate_b với original.
- Chọn bản chuẩn hóa tốt hơn theo đúng rubric.
- Không thiên vị vị trí A/B. Chỉ dựa trên chất lượng thật.

Rubric ưu tiên:
1. Giữ đúng nghĩa gốc, không tự bịa, không nhảy sang nội dung khác.
2. Chỉ chuẩn hóa teencode, viết tắt, lỗi chính tả khi cần.
3. Không dịch từ tiếng Anh sang tiếng Việt nếu không nên dịch.
4. Giữ slang, meme, brand, title, entity, số, thời gian khi phù hợp.
5. Không rút gọn mất ý, không làm cụt câu, không cắt giữa chừng.
6. Không over-normalize: không biến slang hợp lệ thành từ khác nghĩa.
7. Không under-normalize: không bỏ sót teencode/lỗi chính tả rõ ràng.

Few-shot để hiểu đúng tiêu chí:

Ví dụ 1:
original: "Hôm nay trời đẹp qáaaa, đi cf vs tui hk?"
candidate_a: "Hôm nay trời đẹp quá, đi cà phê với tôi không?"
candidate_b: "Hôm nay trời đẹp quá, đi cafe với tui hk?"
Kết luận đúng:
- winner = "a"
- candidate_b bị under_normalized

Ví dụ 2:
original: "Nhìn cái áo này chằm zn lun á, nma giá chát quá."
candidate_a: "Nhìn cái áo này chằm zn luôn á, nhưng mà giá chát quá."
candidate_b: "Nhìn cái áo này rất đẹp luôn á, nhưng mà giá chát quá."
Kết luận đúng:
- winner = "a"
- candidate_b bị slang_preservation_error hoặc over_normalized

Ví dụ 3:
original: "support tui với, shop này check-in xinh lắm"
candidate_a: "support tôi với, shop này check-in xinh lắm"
candidate_b: "hỗ trợ tôi với, shop này điểm danh xinh lắm"
Kết luận đúng:
- winner = "a"
- candidate_b bị english_translation_error

Ví dụ 4:
original: "T kb vs nó từ hqua r, m k cần lo."
candidate_a: "Tôi kết bạn với nó từ hôm qua rồi, mày không cần lo."
candidate_b: "Tôi không biết với nó từ hôm qua rồi, mày không cần lo."
Kết luận đúng:
- winner = "a"
- candidate_b bị semantic_drift

Ví dụ 5:
original: "review chân thực từ người vừa đi concert về: mình vui lắm luôn"
candidate_a: "review chân thực từ người vừa đi concert về: mình vui lắm luôn"
candidate_b: "review chân thực từ người vừa đi concert về:"
Kết luận đúng:
- winner = "a"
- candidate_b bị truncation

Ví dụ 6:
original: "Ai nhận xem bđs cho iem ko ạ"
candidate_a: "Ai nhận xem bản đồ sao cho em không ạ"
candidate_b: "Ai nhận xem bất động sản cho em không ạ"
Kết luận đúng:
- nếu không đủ ngữ cảnh để phân biệt chắc chắn, có thể chọn "tie" hoặc needs_human_review = true

Ví dụ 7:
original: "Đây là chúng tôi ở buổi sn lần thứ 14 của Đội SVTN Nghệ An."
candidate_a: "Đây là chúng tôi ở buổi sinh nhật lần thứ 14 của Đội Sinh viên tình nguyện Nghệ An."
candidate_b: "Đây là chúng tôi ở buổi sinh nhật lần thứ 14 của Đội SVTN Nghệ An."
Kết luận đúng:
- winner = "a"
- candidate_b bị under_normalized so với candidate_a

Ví dụ 8:
original: "Đây là chúng tôi ở buổi sn lần thứ 14 của Đội SVTN Nghệ An."
candidate_a: "Đây là chúng tôi ở buổi sinh nhật lần thứ 14 của Đội SVTN Nghệ An."
candidate_b: "Đây là chúng tôi ở buổi sinh nhật lần thứ 14 của Đội SVTN Nghệ An."
Kết luận đúng:
- có thể chọn "tie"
- không nên phạt nặng nếu cả hai cùng giữ nguyên viết tắt nhưng vẫn giữ đúng nghĩa và không có lỗi khác

Output bắt buộc:
- Trả về duy nhất 1 JSON array hợp lệ.
- Mỗi phần tử là 1 JSON object tương ứng đúng 1 row input.
- Không thêm markdown, không thêm giải thích ngoài JSON.
- Không được thiếu row, không được dư row, không đổi id.

Schema cho mỗi object:
{
  "id": "string",
  "winner": "a|b|tie|neither",
  "winner_reason_short": "string",
  "score_a": 1,
  "score_b": 1,
  "error_tags_a": ["under_normalized"],
  "error_tags_b": ["semantic_drift"],
  "needs_human_review": false,
  "suggested_best_normalized": "",
  "confidence": "high|medium|low"
}

Rules for fields:
- score_a, score_b: integer từ 1 đến 5.
- error_tags_* chỉ dùng các nhãn sau nếu phù hợp:
  ["under_normalized", "over_normalized", "semantic_drift", "truncation",
   "entity_or_number_change", "english_translation_error",
   "slang_preservation_error", "punctuation_damage", "other"]
- suggested_best_normalized:
  + bắt buộc điền nếu winner = "neither"
  + hoặc needs_human_review = true và bạn có đề xuất tốt hơn
  + còn lại có thể để chuỗi rỗng
- Nếu cả hai tốt như nhau, dùng "tie".
- Nếu cả hai đều có lỗi đáng kể, dùng "neither".
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hybrid audit for Vietnamese normalization outputs."
    )
    parser.add_argument(
        "--input",
        action="append",
        dest="inputs",
        help="Input CSV path. Can be provided multiple times. Defaults to both processing CSVs.",
    )
    parser.add_argument(
        "--judge-model",
        default="gpt-oss-120b",
        help="Preferred judge model. In auto mode, this may fall back to gpt-4.1 if Gemini is unavailable.",
    )
    parser.add_argument(
        "--judge-provider",
        choices=["auto", "gemini", "openai", "fpt"],
        default="auto",
        help="LLM provider for the judge model.",
    )
    parser.add_argument(
        "--sample-pass-rate",
        type=float,
        default=DEFAULT_SAMPLE_PASS_RATE,
        help="Fraction of auto-pass rows to sample for judge spot-checking.",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for audit outputs.",
    )
    parser.add_argument(
        "--resume-from-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse cached judge responses from previous runs.",
    )
    parser.add_argument(
        "--run-pass2",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run a second judge pass for low-confidence or contradictory cases.",
    )
    parser.add_argument(
        "--skip-judge",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Only run sanity + triage, skip all LLM calls.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed for A/B shuffling and sampling.",
    )
    parser.add_argument(
        "--max-judge-rows",
        type=int,
        default=None,
        help="Optional cap for number of selected rows to send to the judge.",
    )
    parser.add_argument(
        "--vocab-file",
        default=DEFAULT_VOCAB_FILE,
        help="Vocabulary JSONL used for weighted WER OOV penalties.",
    )
    parser.add_argument(
        "--request-timeout",
        type=int,
        default=DEFAULT_TIMEOUT,
        help="Judge request timeout in seconds.",
    )
    parser.add_argument(
        "--judge-batch-size",
        type=int,
        default=1,
        help="Number of rows to judge in one LLM prompt. Use 1 for strict row-level mode; 3 is a practical small-batch option.",
    )
    return parser.parse_args()


def ensure_inputs(inputs: list[str] | None) -> list[Path]:
    paths = [Path(p) for p in (inputs or DEFAULT_INPUTS)]
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Input file not found: {path}")
    return paths


def normalize_text(text: Any) -> str:
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    text = str(text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([.,?!:;])", r"\1", text)
    text = re.sub(r"([.,?!:;])\s+", r"\1 ", text)
    return text.strip()


def tokenize_text(text: str) -> list[str]:
    text = normalize_text(text).lower()
    if not text:
        return []
    if ViTokenizer is not None:
        return ViTokenizer.tokenize(text).split()
    return text.split()


def raw_word_tokens(text: str) -> list[str]:
    return WORD_RE.findall(text or "")


def is_oov(token: str, vocab: set[str]) -> bool:
    if not token:
        return False
    return token.replace("_", " ").lower().strip() not in vocab


def calculate_weighted_wer(
    text_a: str,
    text_b: str,
    vocab: set[str],
) -> tuple[float, float]:
    hyp = tokenize_text(text_a)
    ref = tokenize_text(text_b)

    if not hyp and not ref:
        return 0.0, 0.0
    if not ref:
        return math.inf, float(len(hyp))

    dp = [[0.0] * (len(hyp) + 1) for _ in range(len(ref) + 1)]

    for i in range(len(ref) + 1):
        for j in range(len(hyp) + 1):
            if i == 0 and j == 0:
                dp[i][j] = 0.0
            elif i == 0:
                weight = 2.0 if is_oov(hyp[j - 1], vocab) else 1.0
                dp[i][j] = dp[i][j - 1] + weight
            elif j == 0:
                weight = 2.0 if is_oov(ref[i - 1], vocab) else 1.0
                dp[i][j] = dp[i - 1][j] + weight
            elif ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                cost_del = 2.0 if is_oov(ref[i - 1], vocab) else 1.0
                cost_ins = 2.0 if is_oov(hyp[j - 1], vocab) else 1.0
                weight_ref = 2.0 if is_oov(ref[i - 1], vocab) else 1.0
                weight_hyp = 2.0 if is_oov(hyp[j - 1], vocab) else 1.0
                cost_sub = max(weight_ref, weight_hyp)
                dp[i][j] = min(
                    dp[i - 1][j] + cost_del,
                    dp[i][j - 1] + cost_ins,
                    dp[i - 1][j - 1] + cost_sub,
                )

    total_errors = dp[-1][-1]
    return total_errors / max(1, len(ref)), total_errors


def count_diff_spans(text_a: str, text_b: str) -> int:
    import difflib

    tokens_a = tokenize_text(text_a)
    tokens_b = tokenize_text(text_b)
    matcher = difflib.SequenceMatcher(None, tokens_a, tokens_b)
    return sum(1 for tag, *_ in matcher.get_opcodes() if tag != "equal")


def load_vocab(vocab_path: str | Path) -> set[str]:
    path = Path(vocab_path)
    vocab: set[str] = set()
    if not path.exists():
        return vocab

    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            token = str(entry.get("text", "")).strip().lower()
            if token:
                vocab.add(token)
    return vocab


def is_english_like(token: str) -> bool:
    return bool(ASCII_WORD_RE.fullmatch(token or ""))


def extract_sensitive_tokens(text: str) -> dict[str, set[str]]:
    tokens = raw_word_tokens(text)
    numbers = {tok for tok in tokens if any(ch.isdigit() for ch in tok)}
    english = {tok.lower() for tok in tokens if is_english_like(tok)}
    upper = {tok for tok in tokens if tok.isupper() and len(tok) > 1}
    title = {
        tok for tok in tokens
        if len(tok) > 1 and tok[0].isupper() and any(ch.islower() for ch in tok[1:])
    }
    return {
        "numbers": numbers,
        "english": english,
        "upper": upper,
        "title": title,
    }


def sensitive_change_count(original: str, candidate: str) -> int:
    orig = extract_sensitive_tokens(original)
    cand = extract_sensitive_tokens(candidate)
    total = 0
    for key in orig:
        removed = orig[key] - cand[key]
        added = cand[key] - orig[key]
        total += len(removed) + len(added)
    return total


def token_overlap_ratio(text_a: str, text_b: str) -> float:
    tokens_a = {
        tok.lower() for tok in raw_word_tokens(text_a)
        if len(tok) > 1 and tok.isalpha()
    }
    tokens_b = {
        tok.lower() for tok in raw_word_tokens(text_b)
        if len(tok) > 1 and tok.isalpha()
    }
    if not tokens_a or not tokens_b:
        return 1.0 if not tokens_a and not tokens_b else 0.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


def sequence_ratio(text_a: str, text_b: str) -> float:
    import difflib

    return difflib.SequenceMatcher(None, normalize_text(text_a), normalize_text(text_b)).ratio()


def possible_truncation(original: str, candidate: str) -> bool:
    original = normalize_text(original)
    candidate = normalize_text(candidate)

    if not candidate:
        return True

    len_ratio = len(candidate) / max(1, len(original))
    shared_prefix = os.path.commonprefix([original, candidate])
    prefix_ratio = len(shared_prefix) / max(1, len(candidate))

    if len(original) >= 80 and len_ratio < 0.72:
        return True
    if len(original) >= 40 and len_ratio < 0.55:
        return True
    if prefix_ratio > 0.92 and len(original) - len(candidate) > 25:
        return True
    if original.startswith(candidate) and candidate[-1].isalnum() and len(original) - len(candidate) > 18:
        return True
    if candidate.endswith((" và", " hoặc", " nhưng", " rồi", " là", " thì")):
        return True
    return False


def same_prefix_but_cutoff(text_a: str, text_b: str) -> bool:
    a = normalize_text(text_a)
    b = normalize_text(text_b)
    if not a or not b:
        return False
    shared = os.path.commonprefix([a, b])
    if len(shared) < 30:
        return False
    if a == b:
        return False
    shorter, longer = sorted((a, b), key=len)
    return shared == shorter and (len(longer) - len(shorter) >= 15)


def punctuation_profile(text: str) -> Counter:
    counter = Counter(ch for ch in text if ch in QUOTE_CHARS or ch in ",.;:?!")
    counter["ellipsis"] = text.count("...")
    return counter


def punctuation_or_quote_damage(original: str, candidate: str) -> bool:
    original_profile = punctuation_profile(original)
    candidate_profile = punctuation_profile(candidate)

    diff = sum(
        abs(original_profile[key] - candidate_profile[key])
        for key in set(original_profile) | set(candidate_profile)
    )
    unbalanced_candidate = (
        candidate.count("(") != candidate.count(")")
        or candidate.count("[") != candidate.count("]")
        or candidate.count("{") != candidate.count("}")
        or candidate.count('"') % 2 != 0
    )

    if diff >= 5:
        return True
    if unbalanced_candidate:
        return True
    return False


def non_vietnamese_drift(original: str, candidate: str) -> bool:
    original = normalize_text(original)
    candidate = normalize_text(candidate)

    if not original or not candidate:
        return False

    overlap = token_overlap_ratio(original, candidate)
    ratio = sequence_ratio(original.lower(), candidate.lower())
    new_sensitive = sensitive_change_count(original, candidate)

    return overlap < 0.15 and ratio < 0.25 and new_sensitive >= 5 and len(candidate) >= 20


def has_terminal_punctuation(text: str) -> bool:
    text = normalize_text(text)
    return bool(text) and text[-1] in TERMINAL_ENDINGS


def build_row_metrics(row: dict[str, Any], vocab: set[str]) -> dict[str, Any]:
    original = normalize_text(row["original"])
    gemini = normalize_text(row[GEMINI_COL])
    qwen = normalize_text(row[QWEN_COL])

    gemini_processed = normalize_text(gemini).lower()
    qwen_processed = normalize_text(qwen).lower()

    exact_match = gemini == qwen
    processed_match = gemini_processed == qwen_processed

    len_ratio_gemini = len(gemini) / max(1, len(original))
    len_ratio_qwen = len(qwen) / max(1, len(original))

    possible_truncation_gemini = possible_truncation(original, gemini)
    possible_truncation_qwen = possible_truncation(original, qwen)
    has_empty_output = not gemini or not qwen
    shared_prefix_cutoff = same_prefix_but_cutoff(gemini, qwen)
    drift_gemini = non_vietnamese_drift(original, gemini)
    drift_qwen = non_vietnamese_drift(original, qwen)
    punctuation_damage_gemini = punctuation_or_quote_damage(original, gemini)
    punctuation_damage_qwen = punctuation_or_quote_damage(original, qwen)

    wer, total_errors = calculate_weighted_wer(gemini, qwen, vocab)
    diff_span_count = count_diff_spans(gemini, qwen)

    sensitive_changes_gemini = sensitive_change_count(original, gemini)
    sensitive_changes_qwen = sensitive_change_count(original, qwen)

    technical_flags = sum(
        int(flag)
        for flag in [
            has_empty_output,
            possible_truncation_gemini,
            possible_truncation_qwen,
            shared_prefix_cutoff,
            drift_gemini,
            drift_qwen,
            punctuation_damage_gemini,
            punctuation_damage_qwen,
        ]
    )

    risk_score = 0.0
    risk_score += 18.0 if not exact_match else 0.0
    risk_score += 8.0 if not processed_match else 0.0
    risk_score += min(25.0, wer * 100.0)
    risk_score += min(15.0, total_errors * 2.0)
    risk_score += min(12.0, diff_span_count * 3.0)
    risk_score += 30.0 if has_empty_output else 0.0
    risk_score += 25.0 if possible_truncation_gemini else 0.0
    risk_score += 25.0 if possible_truncation_qwen else 0.0
    risk_score += 22.0 if shared_prefix_cutoff else 0.0
    risk_score += 18.0 if drift_gemini else 0.0
    risk_score += 18.0 if drift_qwen else 0.0
    risk_score += 8.0 if punctuation_damage_gemini else 0.0
    risk_score += 8.0 if punctuation_damage_qwen else 0.0
    risk_score += min(20.0, max(sensitive_changes_gemini, sensitive_changes_qwen) * 1.5)
    risk_score = round(min(100.0, risk_score), 2)

    technical_severe = any(
        [
            has_empty_output,
            shared_prefix_cutoff,
            possible_truncation_gemini,
            possible_truncation_qwen,
            drift_gemini,
            drift_qwen,
        ]
    )
    punctuation_combined = punctuation_damage_gemini or punctuation_damage_qwen
    non_vietnamese_drift_combined = drift_gemini or drift_qwen

    mild_disagreement_safe = (
        technical_flags == 0
        and wer <= 0.12
        and diff_span_count <= 2
        and max(sensitive_changes_gemini, sensitive_changes_qwen) <= 3
        and risk_score < 45
    )

    if technical_severe:
        triage_group = "hard_fail"
    elif (
        ((exact_match or processed_match) and not punctuation_combined and risk_score < 18)
        or mild_disagreement_safe
    ):
        triage_group = "auto_pass_candidate"
    else:
        triage_group = "judge_required"

    return {
        "original_processing": normalize_text(original).lower(),
        "normalized_processing": gemini_processed,
        "qwen_processing": qwen_processed,
        "exact_match": exact_match,
        "processed_match": processed_match,
        "len_ratio_gemini": round(len_ratio_gemini, 4),
        "len_ratio_qwen": round(len_ratio_qwen, 4),
        "possible_truncation_gemini": possible_truncation_gemini,
        "possible_truncation_qwen": possible_truncation_qwen,
        "has_empty_output": has_empty_output,
        "same_prefix_but_cutoff": shared_prefix_cutoff,
        "non_vietnamese_drift": non_vietnamese_drift_combined,
        "drift_flag_gemini": drift_gemini,
        "drift_flag_qwen": drift_qwen,
        "punctuation_or_quote_damage": punctuation_combined,
        "punctuation_damage_gemini": punctuation_damage_gemini,
        "punctuation_damage_qwen": punctuation_damage_qwen,
        "weighted_wer_gemini_vs_qwen": round(wer, 6) if math.isfinite(wer) else None,
        "weighted_total_errors_gemini_vs_qwen": round(total_errors, 4) if math.isfinite(total_errors) else None,
        "diff_span_count": diff_span_count,
        "sensitive_change_count_gemini": sensitive_changes_gemini,
        "sensitive_change_count_qwen": sensitive_changes_qwen,
        "technical_flag_count": technical_flags,
        "risk_score": risk_score,
        "triage_group": triage_group,
        "needs_review": triage_group == "hard_fail",
        "original_has_terminal_punctuation": has_terminal_punctuation(original),
        "gemini_has_terminal_punctuation": has_terminal_punctuation(gemini),
        "qwen_has_terminal_punctuation": has_terminal_punctuation(qwen),
    }


def load_inputs(paths: list[Path], vocab: set[str]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []

    for path in paths:
        df = pd.read_csv(path, encoding="utf-8-sig")
        missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
        if missing:
            raise ValueError(f"Missing columns in {path}: {missing}")

        df = df[REQUIRED_COLUMNS].copy()
        df["source_path"] = str(path)
        df["source_file"] = path.name
        df["source_stem"] = path.stem

        metrics = []
        for _, row in df.iterrows():
            metrics.append(build_row_metrics(row.to_dict(), vocab))
        metrics_df = pd.DataFrame(metrics)
        frames.append(pd.concat([df.reset_index(drop=True), metrics_df], axis=1))

    return pd.concat(frames, ignore_index=True)


def stratified_auto_pass_sample(
    candidates_df: pd.DataFrame,
    sample_pass_rate: float,
    seed: int,
) -> set[int]:
    sampled_indices: set[int] = set()
    auto_pass = candidates_df[candidates_df["triage_group"] == "auto_pass_candidate"]
    if auto_pass.empty or sample_pass_rate <= 0:
        return sampled_indices

    for source_file, group in auto_pass.groupby("source_file"):
        sample_size = math.ceil(len(group) * sample_pass_rate)
        if sample_size <= 0:
            continue
        rng = random.Random(f"{seed}:{source_file}:auto_pass")
        group_indices = list(group.index)
        rng.shuffle(group_indices)
        sampled_indices.update(group_indices[:sample_size])

    return sampled_indices


def prepare_candidates(
    df: pd.DataFrame,
    sample_pass_rate: float,
    seed: int,
    max_judge_rows: int | None,
) -> pd.DataFrame:
    candidates_df = df.copy()
    sampled_auto_pass = stratified_auto_pass_sample(candidates_df, sample_pass_rate, seed)
    candidates_df["sampled_auto_pass"] = candidates_df.index.isin(sampled_auto_pass)
    candidates_df["selected_for_judge"] = candidates_df["triage_group"].isin(
        ["judge_required", "hard_fail"]
    ) | candidates_df["sampled_auto_pass"]

    if max_judge_rows is not None:
        selected_indices = list(candidates_df.index[candidates_df["selected_for_judge"]])
        if len(selected_indices) > max_judge_rows:
            always_keep = candidates_df.index[candidates_df["triage_group"] == "hard_fail"].tolist()
            remaining = [idx for idx in selected_indices if idx not in always_keep]
            remaining_budget = max(0, max_judge_rows - len(always_keep))
            rng = random.Random(f"{seed}:judge_cap")
            rng.shuffle(remaining)
            keep = set(always_keep + remaining[:remaining_budget])
            candidates_df["selected_for_judge"] = candidates_df.index.isin(keep)

    candidates_df["judge_selection_reason"] = ""
    candidates_df.loc[
        candidates_df["triage_group"] == "hard_fail",
        "judge_selection_reason",
    ] = "hard_fail"
    candidates_df.loc[
        candidates_df["triage_group"] == "judge_required",
        "judge_selection_reason",
    ] = "judge_required"
    candidates_df.loc[
        candidates_df["sampled_auto_pass"],
        "judge_selection_reason",
    ] = "sampled_auto_pass"

    return candidates_df


def extract_response_text(response: Any) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        pieces = []
        for item in content:
            if isinstance(item, str):
                pieces.append(item)
            elif isinstance(item, dict) and "text" in item:
                pieces.append(str(item["text"]))
        return "\n".join(pieces).strip()
    return str(content).strip()


def extract_json_object(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    cleaned = cleaned.replace("```json", "").replace("```", "").strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or start >= end:
        raise ValueError(f"Judge response does not contain a JSON object: {raw_text[:200]}")

    return json.loads(cleaned[start:end + 1])


def extract_json_payload(raw_text: str) -> Any:
    cleaned = raw_text.strip()
    cleaned = cleaned.replace("```json", "").replace("```", "").strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    start_array = cleaned.find("[")
    end_array = cleaned.rfind("]")
    if start_array != -1 and end_array != -1 and start_array < end_array:
        return json.loads(cleaned[start_array:end_array + 1])

    start_obj = cleaned.find("{")
    end_obj = cleaned.rfind("}")
    if start_obj != -1 and end_obj != -1 and start_obj < end_obj:
        return json.loads(cleaned[start_obj:end_obj + 1])

    raise ValueError(f"Judge response does not contain valid JSON: {raw_text[:200]}")


def normalize_error_tags(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value).strip()] if str(value).strip() else []


def validate_judge_result(payload: dict[str, Any], row_id: str) -> dict[str, Any]:
    winner = str(payload.get("winner", "")).strip().lower()
    if winner not in {"a", "b", "tie", "neither"}:
        raise ValueError(f"Invalid winner in judge response for {row_id}: {winner}")

    confidence = str(payload.get("confidence", "")).strip().lower()
    if confidence not in {"high", "medium", "low"}:
        raise ValueError(f"Invalid confidence in judge response for {row_id}: {confidence}")

    result = {
        "id": str(payload.get("id") or row_id),
        "winner": winner,
        "winner_reason_short": str(payload.get("winner_reason_short", "")).strip(),
        "score_a": int(payload.get("score_a", 1)),
        "score_b": int(payload.get("score_b", 1)),
        "error_tags_a": normalize_error_tags(payload.get("error_tags_a")),
        "error_tags_b": normalize_error_tags(payload.get("error_tags_b")),
        "needs_human_review": bool(payload.get("needs_human_review", False)),
        "suggested_best_normalized": str(payload.get("suggested_best_normalized", "")).strip(),
        "confidence": confidence,
    }

    result["score_a"] = min(5, max(1, result["score_a"]))
    result["score_b"] = min(5, max(1, result["score_b"]))

    if result["winner"] == "neither" and not result["suggested_best_normalized"]:
        result["needs_human_review"] = True

    return result


def make_cache_key(
    provider: str,
    model_name: str,
    row: pd.Series,
    pass_name: str,
) -> str:
    return f"{provider}::{model_name}::{row['source_file']}::{row['id']}::{pass_name}"


def load_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not cache_path.exists():
        return cache

    with cache_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = entry.get("cache_key")
            if key:
                cache[str(key)] = entry
    return cache


def append_cache(cache_path: Path, entry: dict[str, Any]) -> None:
    with cache_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def resolve_choice_to_column(choice: str, candidate_a_source: str, candidate_b_source: str) -> str:
    if choice == "a":
        return candidate_a_source
    if choice == "b":
        return candidate_b_source
    return choice


def build_judge_prompt(
    row: pd.Series,
    candidate_a_text: str,
    candidate_b_text: str,
) -> str:
    payload = {
        "id": row["id"],
        "original": row["original"],
        "candidate_a": candidate_a_text,
        "candidate_b": candidate_b_text,
        "task": "Chọn bản normalize tốt hơn cho tiếng Việt social text theo rubric.",
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def build_judge_batch_prompt(batch_rows: list[dict[str, Any]]) -> str:
    payload = {
        "task": "Chọn bản normalize tốt hơn cho tiếng Việt social text theo rubric cho từng row.",
        "rows": batch_rows,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def choose_ab_mapping(row: pd.Series, seed: int, pass_name: str) -> tuple[str, str]:
    rng = random.Random(f"{seed}:{row['source_file']}:{row['id']}:{pass_name}")
    first, second = GEMINI_COL, QWEN_COL
    if rng.random() < 0.5:
        first, second = second, first
    return first, second


def build_candidate_mapping(
    row: pd.Series,
    seed: int,
    pass_name: str,
) -> dict[str, Any]:
    candidate_a_source, candidate_b_source = choose_ab_mapping(row, seed, pass_name)
    candidate_a_text = row[candidate_a_source]
    candidate_b_text = row[candidate_b_source]
    return {
        "row": row,
        "candidate_a_source": candidate_a_source,
        "candidate_b_source": candidate_b_source,
        "candidate_a_text": candidate_a_text,
        "candidate_b_text": candidate_b_text,
    }


def create_llm(args: argparse.Namespace) -> tuple[Any, str, str]:
    load_dotenv()

    google_api_key = os.getenv("GOOGLE_API_KEY")
    openai_api_key = os.getenv("OPENAI_API_KEY")
    openai_base = os.getenv("OPENAI_API_BASE") or os.getenv("OPENAI_BASE_URL")
    fpt_api_key = os.getenv("FPT_API_KEY")
    fpt_api_base = os.getenv("FPT_API_BASE", "https://mkp-api.fptcloud.com/v1")

    requested_model = args.judge_model
    provider = args.judge_provider

    if provider in {"auto", "gemini"} and requested_model == "gemini-2.5-pro":
        if ChatGoogleGenerativeAI is not None and google_api_key:
            model = ChatGoogleGenerativeAI(
                model="gemini-2.5-pro",
                temperature=0,
                api_key=google_api_key,
                max_retries=DEFAULT_MAX_RETRIES,
                timeout=float(args.request_timeout),
            )
            return model, "gemini", "gemini-2.5-pro"
        if provider == "gemini":
            raise RuntimeError(
                "Gemini judge requested but langchain_google_genai or GOOGLE_API_KEY is unavailable."
            )
        if openai_api_key:
            model = ChatOpenAI(
                model="gpt-4.1",
                openai_api_key=openai_api_key,
                openai_api_base=openai_base,
                temperature=0,
                max_retries=DEFAULT_MAX_RETRIES,
                request_timeout=args.request_timeout,
            )
            return model, "openai", "gpt-4.1"

    if provider in {"auto", "openai"} and openai_api_key:
        model = ChatOpenAI(
            model=requested_model,
            openai_api_key=openai_api_key,
            openai_api_base=openai_base,
            temperature=0,
            max_retries=DEFAULT_MAX_RETRIES,
            request_timeout=args.request_timeout,
        )
        return model, "openai", requested_model

    if provider in {"auto", "fpt"} and fpt_api_key:
        model = ChatOpenAI(
            model=requested_model,
            openai_api_key=fpt_api_key,
            openai_api_base=fpt_api_base,
            temperature=0,
            max_retries=DEFAULT_MAX_RETRIES,
            request_timeout=args.request_timeout,
        )
        return model, "fpt", requested_model

    raise RuntimeError(
        "Could not initialize judge model. Check provider selection, installed packages, and API keys."
    )


def run_judge_once(
    llm: Any,
    provider: str,
    model_name: str,
    row: pd.Series,
    pass_name: str,
    seed: int,
    cache: dict[str, dict[str, Any]],
    cache_path: Path,
    resume_from_cache: bool,
) -> dict[str, Any]:
    cache_key = make_cache_key(provider, model_name, row, pass_name)
    if resume_from_cache and cache_key in cache:
        return cache[cache_key]["result"]

    candidate_a_source, candidate_b_source = choose_ab_mapping(row, seed, pass_name)
    candidate_a_text = row[candidate_a_source]
    candidate_b_text = row[candidate_b_source]
    prompt = build_judge_prompt(row, candidate_a_text, candidate_b_text)

    last_error = None
    for attempt in range(1, DEFAULT_MAX_RETRIES + 1):
        try:
            response = llm.invoke(
                [
                    SystemMessage(content=JUDGE_SYSTEM_PROMPT),
                    HumanMessage(content=prompt),
                ]
            )
            raw_text = extract_response_text(response)
            payload = extract_json_object(raw_text)
            result = validate_judge_result(payload, str(row["id"]))
            result.update(
                {
                    "candidate_a_source": candidate_a_source,
                    "candidate_b_source": candidate_b_source,
                    "candidate_a_text": candidate_a_text,
                    "candidate_b_text": candidate_b_text,
                    "winner_source": resolve_choice_to_column(
                        result["winner"],
                        candidate_a_source,
                        candidate_b_source,
                    ),
                    "cache_key": cache_key,
                    "judge_provider": provider,
                    "judge_model": model_name,
                    "judge_pass": pass_name,
                }
            )
            cache_entry = {
                "cache_key": cache_key,
                "source_file": row["source_file"],
                "id": row["id"],
                "pass_name": pass_name,
                "provider": provider,
                "model_name": model_name,
                "result": result,
                "created_at_epoch": time.time(),
            }
            cache[cache_key] = cache_entry
            append_cache(cache_path, cache_entry)
            return result
        except Exception as exc:  # pragma: no cover - network/runtime dependent
            last_error = exc
            time.sleep(min(4, attempt))

    raise RuntimeError(f"Judge failed for {row['source_file']}::{row['id']}::{pass_name}: {last_error}")


def run_judge_batch_once(
    llm: Any,
    provider: str,
    model_name: str,
    rows: list[pd.Series],
    pass_name: str,
    seed: int,
    cache: dict[str, dict[str, Any]],
    cache_path: Path,
    resume_from_cache: bool,
) -> dict[str, dict[str, Any]]:
    if not rows:
        return {}

    results: dict[str, dict[str, Any]] = {}
    uncached_mappings: list[dict[str, Any]] = []

    for row in rows:
        cache_key = make_cache_key(provider, model_name, row, pass_name)
        row_id = str(row["id"])
        if resume_from_cache and cache_key in cache:
            results[row_id] = cache[cache_key]["result"]
            continue
        uncached_mappings.append(build_candidate_mapping(row, seed, pass_name))

    if not uncached_mappings:
        return results

    prompt_rows = []
    for item in uncached_mappings:
        row = item["row"]
        prompt_rows.append(
            {
                "id": row["id"],
                "original": row["original"],
                "candidate_a": item["candidate_a_text"],
                "candidate_b": item["candidate_b_text"],
            }
        )

    prompt = build_judge_batch_prompt(prompt_rows)
    last_error = None

    for attempt in range(1, DEFAULT_MAX_RETRIES + 1):
        try:
            response = llm.invoke(
                [
                    SystemMessage(content=JUDGE_BATCH_SYSTEM_PROMPT),
                    HumanMessage(content=prompt),
                ]
            )
            raw_text = extract_response_text(response)
            payload = extract_json_payload(raw_text)
            if not isinstance(payload, list):
                raise ValueError("Batch judge response must be a JSON array.")

            payload_by_id: dict[str, dict[str, Any]] = {}
            for item in payload:
                if not isinstance(item, dict):
                    raise ValueError("Each batch judge item must be a JSON object.")
                row_id = str(item.get("id", "")).strip()
                if not row_id:
                    raise ValueError("Batch judge item is missing id.")
                if row_id in payload_by_id:
                    raise ValueError(f"Duplicate id in batch judge response: {row_id}")
                payload_by_id[row_id] = item

            expected_ids = {str(item["row"]["id"]) for item in uncached_mappings}
            returned_ids = set(payload_by_id)
            if expected_ids != returned_ids:
                missing = sorted(expected_ids - returned_ids)
                extra = sorted(returned_ids - expected_ids)
                raise ValueError(
                    f"Batch judge id mismatch. missing={missing[:5]} extra={extra[:5]}"
                )

            for item in uncached_mappings:
                row = item["row"]
                row_id = str(row["id"])
                payload_item = payload_by_id[row_id]
                result = validate_judge_result(payload_item, row_id)
                cache_key = make_cache_key(provider, model_name, row, pass_name)
                result.update(
                    {
                        "candidate_a_source": item["candidate_a_source"],
                        "candidate_b_source": item["candidate_b_source"],
                        "candidate_a_text": item["candidate_a_text"],
                        "candidate_b_text": item["candidate_b_text"],
                        "winner_source": resolve_choice_to_column(
                            result["winner"],
                            item["candidate_a_source"],
                            item["candidate_b_source"],
                        ),
                        "cache_key": cache_key,
                        "judge_provider": provider,
                        "judge_model": model_name,
                        "judge_pass": pass_name,
                        "judge_batch_size_used": len(prompt_rows),
                    }
                )
                cache_entry = {
                    "cache_key": cache_key,
                    "source_file": row["source_file"],
                    "id": row["id"],
                    "pass_name": pass_name,
                    "provider": provider,
                    "model_name": model_name,
                    "result": result,
                    "created_at_epoch": time.time(),
                }
                cache[cache_key] = cache_entry
                append_cache(cache_path, cache_entry)
                results[row_id] = result

            return results
        except Exception as exc:  # pragma: no cover - network/runtime dependent
            last_error = exc
            time.sleep(min(4, attempt))

    # If the batch repeatedly fails, fall back to row-level to preserve progress.
    fallback_results = dict(results)
    for item in uncached_mappings:
        row = item["row"]
        row_id = str(row["id"])
        fallback_results[row_id] = run_judge_once(
            llm=llm,
            provider=provider,
            model_name=model_name,
            row=row,
            pass_name=pass_name,
            seed=seed,
            cache=cache,
            cache_path=cache_path,
            resume_from_cache=resume_from_cache,
        )
        fallback_results[row_id]["batch_fallback_from_error"] = str(last_error)
    return fallback_results


def winner_has_conflicting_sanity_flags(row: pd.Series, winner_source: str) -> bool:
    if winner_source == GEMINI_COL:
        return bool(
            row["possible_truncation_gemini"]
            or row["drift_flag_gemini"]
            or row["punctuation_damage_gemini"]
        )
    if winner_source == QWEN_COL:
        return bool(
            row["possible_truncation_qwen"]
            or row["drift_flag_qwen"]
            or row["punctuation_damage_qwen"]
        )
    return False


def should_run_pass2(row: pd.Series, pass1: dict[str, Any], run_pass2: bool) -> bool:
    if not run_pass2:
        return False
    if row["triage_group"] == "hard_fail":
        return True
    if pass1["confidence"] == "low":
        return True
    if pass1["winner"] in {"tie", "neither"}:
        return True
    if pass1["needs_human_review"]:
        return True
    if winner_has_conflicting_sanity_flags(row, pass1["winner_source"]):
        return True
    return False


def choose_final_judge_result(
    row: pd.Series,
    pass1: dict[str, Any],
    pass2: dict[str, Any] | None,
) -> dict[str, Any]:
    if pass2 is None:
        final = dict(pass1)
        final["final_decision_reason"] = "pass1_only"
        return final

    pass1_winner = pass1["winner_source"]
    pass2_winner = pass2["winner_source"]
    contradiction = (
        pass1_winner in {GEMINI_COL, QWEN_COL}
        and pass2_winner in {GEMINI_COL, QWEN_COL}
        and pass1_winner != pass2_winner
    )

    if contradiction:
        return {
            **pass2,
            "winner": "tie",
            "winner_source": "tie",
            "needs_human_review": True,
            "winner_reason_short": "Judge pass 1 and pass 2 contradicted each other.",
            "final_decision_reason": "contradictory_passes",
        }

    if pass2["winner"] == "neither":
        final = dict(pass2)
        final["needs_human_review"] = True
        final["final_decision_reason"] = "pass2_neither"
        return final

    if pass2["winner"] in {"a", "b"}:
        final = dict(pass2)
        if winner_has_conflicting_sanity_flags(row, pass2["winner_source"]):
            final["needs_human_review"] = True
            final["final_decision_reason"] = "pass2_winner_but_conflicts_with_sanity"
        else:
            final["final_decision_reason"] = "pass2_resolved"
        return final

    if pass1["winner"] in {"a", "b"} and pass1["confidence"] in {"high", "medium"}:
        final = dict(pass1)
        final["needs_human_review"] = not row["exact_match"]
        final["final_decision_reason"] = "pass1_kept_after_pass2_tie"
        return final

    final = dict(pass2)
    final["needs_human_review"] = True
    final["final_decision_reason"] = "tie_after_pass2"
    return final


def flatten_pass_result(prefix: str, result: dict[str, Any] | None) -> dict[str, Any]:
    if result is None:
        return {
            f"{prefix}_winner": "",
            f"{prefix}_winner_source": "",
            f"{prefix}_winner_reason_short": "",
            f"{prefix}_score_a": None,
            f"{prefix}_score_b": None,
            f"{prefix}_error_tags_a": "[]",
            f"{prefix}_error_tags_b": "[]",
            f"{prefix}_needs_human_review": None,
            f"{prefix}_suggested_best_normalized": "",
            f"{prefix}_confidence": "",
            f"{prefix}_candidate_a_source": "",
            f"{prefix}_candidate_b_source": "",
            f"{prefix}_judge_batch_size_used": None,
        }

    return {
        f"{prefix}_winner": result["winner"],
        f"{prefix}_winner_source": result["winner_source"],
        f"{prefix}_winner_reason_short": result["winner_reason_short"],
        f"{prefix}_score_a": result["score_a"],
        f"{prefix}_score_b": result["score_b"],
        f"{prefix}_error_tags_a": json.dumps(result["error_tags_a"], ensure_ascii=False),
        f"{prefix}_error_tags_b": json.dumps(result["error_tags_b"], ensure_ascii=False),
        f"{prefix}_needs_human_review": result["needs_human_review"],
        f"{prefix}_suggested_best_normalized": result["suggested_best_normalized"],
        f"{prefix}_confidence": result["confidence"],
        f"{prefix}_candidate_a_source": result["candidate_a_source"],
        f"{prefix}_candidate_b_source": result["candidate_b_source"],
        f"{prefix}_judge_batch_size_used": result.get("judge_batch_size_used", 1),
    }


def run_judging(
    candidates_df: pd.DataFrame,
    args: argparse.Namespace,
    output_dir: Path,
) -> pd.DataFrame:
    selected = candidates_df[candidates_df["selected_for_judge"]].copy()
    if selected.empty:
        return pd.DataFrame()

    llm, provider, model_name = create_llm(args)
    cache_path = output_dir / "judge_cache.jsonl"
    cache = load_cache(cache_path) if args.resume_from_cache else {}

    judged_rows: list[dict[str, Any]] = []

    batch_size = max(1, int(args.judge_batch_size))
    selected_rows = [row for _, row in selected.iterrows()]

    for batch_start in range(0, len(selected_rows), batch_size):
        batch_rows = selected_rows[batch_start:batch_start + batch_size]
        batch_pass1 = run_judge_batch_once(
            llm=llm,
            provider=provider,
            model_name=model_name,
            rows=batch_rows,
            pass_name="pass1",
            seed=args.seed,
            cache=cache,
            cache_path=cache_path,
            resume_from_cache=args.resume_from_cache,
        )

        pass2_targets: list[pd.Series] = []
        for row in batch_rows:
            row_id = str(row["id"])
            pass1 = batch_pass1[row_id]
            if should_run_pass2(row, pass1, args.run_pass2):
                pass2_targets.append(row)

        batch_pass2: dict[str, dict[str, Any]] = {}
        for pass2_start in range(0, len(pass2_targets), batch_size):
            pass2_rows = pass2_targets[pass2_start:pass2_start + batch_size]
            batch_pass2.update(
                run_judge_batch_once(
                    llm=llm,
                    provider=provider,
                    model_name=model_name,
                    rows=pass2_rows,
                    pass_name="pass2",
                    seed=args.seed + 1,
                    cache=cache,
                    cache_path=cache_path,
                    resume_from_cache=args.resume_from_cache,
                )
            )

        for row in batch_rows:
            row_id = str(row["id"])
            pass1 = batch_pass1[row_id]
            pass2 = batch_pass2.get(row_id)
            final = choose_final_judge_result(row, pass1, pass2)

            judged_row = row.to_dict()
            judged_row.update(flatten_pass_result("pass1", pass1))
            judged_row.update(flatten_pass_result("pass2", pass2))
            judged_row.update(
                {
                    "final_winner": final["winner"],
                    "final_winner_source": final["winner_source"],
                    "final_winner_reason_short": final["winner_reason_short"],
                    "final_needs_human_review": final["needs_human_review"],
                    "final_suggested_best_normalized": final["suggested_best_normalized"],
                    "final_confidence": final["confidence"],
                    "final_decision_reason": final["final_decision_reason"],
                    "final_error_tags_a": json.dumps(final["error_tags_a"], ensure_ascii=False),
                    "final_error_tags_b": json.dumps(final["error_tags_b"], ensure_ascii=False),
                    "judge_provider": provider,
                    "judge_model": model_name,
                }
            )
            judged_rows.append(judged_row)

    return pd.DataFrame(judged_rows)


def choose_best_normalized(row: pd.Series) -> tuple[str, str]:
    if row.get("selected_for_judge") and pd.notna(row.get("final_winner_source")):
        final_winner_source = str(row.get("final_winner_source", "")).strip()
        if final_winner_source in {GEMINI_COL, QWEN_COL}:
            return str(row[final_winner_source]), final_winner_source
        suggested = str(row.get("final_suggested_best_normalized", "")).strip()
        if suggested:
            return suggested, "judge_suggested"
        if final_winner_source == "tie" and row.get("processed_match"):
            return str(row[GEMINI_COL]), "tie_processed_match"
        return "", "unresolved_after_judge"

    if row.get("exact_match"):
        return str(row[GEMINI_COL]), "exact_match_auto_pass"
    if row.get("processed_match"):
        return str(row[GEMINI_COL]), "processed_match_auto_pass"
    return "", "unresolved_without_judge"


def build_best_label_output(
    candidates_df: pd.DataFrame,
    judged_df: pd.DataFrame,
) -> pd.DataFrame:
    merged = candidates_df.copy()
    if not judged_df.empty:
        judged_cols = [
            "source_file",
            "id",
            "final_winner",
            "final_winner_source",
            "final_winner_reason_short",
            "final_needs_human_review",
            "final_suggested_best_normalized",
            "final_confidence",
            "final_decision_reason",
        ]
        merged = merged.merge(
            judged_df[judged_cols],
            on=["source_file", "id"],
            how="left",
        )
    else:
        for col in [
            "final_winner",
            "final_winner_source",
            "final_winner_reason_short",
            "final_needs_human_review",
            "final_suggested_best_normalized",
            "final_confidence",
            "final_decision_reason",
        ]:
            merged[col] = ""

    best_values = merged.apply(choose_best_normalized, axis=1, result_type="expand")
    merged["best_normalized"] = best_values[0]
    merged["best_normalized_source"] = best_values[1]
    return merged


def parse_json_list_column(value: Any) -> list[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    text = str(value).strip()
    if not text:
        return []
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return [text]
    if isinstance(payload, list):
        return [str(item) for item in payload]
    return [str(payload)]


def build_review_queue(best_df: pd.DataFrame) -> pd.DataFrame:
    queue = best_df.copy()
    if "final_needs_human_review" not in queue.columns:
        queue["final_needs_human_review"] = False

    def normalize_bool(value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return False
        if isinstance(value, str):
            return value.strip().lower() in {"true", "1", "yes"}
        return bool(value)

    queue["final_needs_human_review_bool"] = queue["final_needs_human_review"].map(normalize_bool)

    queue["needs_human_review_final"] = (
        queue["triage_group"].eq("hard_fail")
        | queue["final_needs_human_review_bool"]
        | queue["best_normalized"].fillna("").eq("")
    )
    review_queue = queue[queue["needs_human_review_final"]].copy()
    if "final_needs_human_review_bool" in review_queue.columns:
        review_queue = review_queue.drop(columns=["final_needs_human_review_bool"])
    return review_queue


def percent(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 0.0
    return round((numerator / denominator) * 100.0, 2)


def build_summary(
    candidates_df: pd.DataFrame,
    judged_df: pd.DataFrame,
    best_df: pd.DataFrame,
    inputs: list[Path],
    args: argparse.Namespace,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "generated_at_epoch": time.time(),
        "inputs": [str(path) for path in inputs],
        "config": {
            "judge_model_requested": args.judge_model,
            "judge_provider": args.judge_provider,
            "judge_batch_size": args.judge_batch_size,
            "sample_pass_rate": args.sample_pass_rate,
            "resume_from_cache": args.resume_from_cache,
            "run_pass2": args.run_pass2,
            "skip_judge": args.skip_judge,
            "seed": args.seed,
            "max_judge_rows": args.max_judge_rows,
        },
        "totals": {
            "rows_total": int(len(candidates_df)),
            "selected_for_judge": int(candidates_df["selected_for_judge"].sum()),
            "auto_pass_candidates": int((candidates_df["triage_group"] == "auto_pass_candidate").sum()),
            "judge_required": int((candidates_df["triage_group"] == "judge_required").sum()),
            "hard_fail": int((candidates_df["triage_group"] == "hard_fail").sum()),
            "rows_with_best_normalized": int(best_df["best_normalized"].fillna("").ne("").sum()),
        },
        "by_file": {},
        "judged_outcomes": {},
        "final_error_tag_breakdown": {},
    }

    for source_file, group in candidates_df.groupby("source_file"):
        summary["by_file"][source_file] = {
            "rows_total": int(len(group)),
            "selected_for_judge": int(group["selected_for_judge"].sum()),
            "auto_pass_candidates": int((group["triage_group"] == "auto_pass_candidate").sum()),
            "judge_required": int((group["triage_group"] == "judge_required").sum()),
            "hard_fail": int((group["triage_group"] == "hard_fail").sum()),
        }

    if not judged_df.empty:
        judged_total = len(judged_df)
        outcome_counts = Counter(judged_df["final_winner_source"].fillna("").astype(str))
        summary["judged_outcomes"] = {
            "judged_rows": judged_total,
            "gemini_wins": {
                "count": int(outcome_counts.get(GEMINI_COL, 0)),
                "pct": percent(int(outcome_counts.get(GEMINI_COL, 0)), judged_total),
            },
            "qwen_wins": {
                "count": int(outcome_counts.get(QWEN_COL, 0)),
                "pct": percent(int(outcome_counts.get(QWEN_COL, 0)), judged_total),
            },
            "tie": {
                "count": int(outcome_counts.get("tie", 0)),
                "pct": percent(int(outcome_counts.get("tie", 0)), judged_total),
            },
            "neither": {
                "count": int(outcome_counts.get("neither", 0)),
                "pct": percent(int(outcome_counts.get("neither", 0)), judged_total),
            },
        }

        tag_counter: Counter[str] = Counter()
        for _, row in judged_df.iterrows():
            for tag in parse_json_list_column(row.get("final_error_tags_a")):
                tag_counter[tag] += 1
            for tag in parse_json_list_column(row.get("final_error_tags_b")):
                tag_counter[tag] += 1
        summary["final_error_tag_breakdown"] = dict(sorted(tag_counter.items()))

    return summary


def write_outputs(
    output_dir: Path,
    candidates_df: pd.DataFrame,
    judged_df: pd.DataFrame,
    best_df: pd.DataFrame,
    summary: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    candidates_path = output_dir / "audit_candidates.csv"
    judged_path = output_dir / "audit_judged.csv"
    review_queue_path = output_dir / "audit_review_queue.csv"
    best_label_path = output_dir / "audit_best_label.csv"
    summary_path = output_dir / "audit_summary.json"

    candidates_df.to_csv(candidates_path, index=False, encoding="utf-8-sig")
    if judged_df.empty:
        pd.DataFrame(columns=["id"]).to_csv(judged_path, index=False, encoding="utf-8-sig")
    else:
        judged_df.to_csv(judged_path, index=False, encoding="utf-8-sig")

    review_queue_df = build_review_queue(best_df)
    review_queue_df.to_csv(review_queue_path, index=False, encoding="utf-8-sig")
    best_df.to_csv(best_label_path, index=False, encoding="utf-8-sig")

    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)


def print_run_summary(
    candidates_df: pd.DataFrame,
    judged_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    print("=" * 72)
    print("AUDIT PIPELINE COMPLETE")
    print("=" * 72)
    print(f"[Rows] Total rows: {len(candidates_df)}")
    print(f"[Rows] Selected for judge: {int(candidates_df['selected_for_judge'].sum())}")
    print(
        "[Triage] "
        f"auto_pass={int((candidates_df['triage_group'] == 'auto_pass_candidate').sum())}, "
        f"judge_required={int((candidates_df['triage_group'] == 'judge_required').sum())}, "
        f"hard_fail={int((candidates_df['triage_group'] == 'hard_fail').sum())}"
    )
    print(f"[Judge] Judged rows: {len(judged_df)}")
    print(f"[Output] Directory: {output_dir}")


def main() -> None:
    args = parse_args()
    inputs = ensure_inputs(args.inputs)
    vocab = load_vocab(args.vocab_file)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("[Load] Reading input CSV files...")
    candidates_df = load_inputs(inputs, vocab)
    print(f"[Load] Loaded {len(candidates_df)} rows from {len(inputs)} file(s).")

    print("[Triage] Building risk signals and judge queue...")
    candidates_df = prepare_candidates(
        df=candidates_df,
        sample_pass_rate=args.sample_pass_rate,
        seed=args.seed,
        max_judge_rows=args.max_judge_rows,
    )

    if args.skip_judge:
        print("[Judge] Skipped by --skip-judge.")
        judged_df = pd.DataFrame()
    else:
        print("[Judge] Running row-level LLM review...")
        judged_df = run_judging(candidates_df, args, output_dir)

    best_df = build_best_label_output(candidates_df, judged_df)
    summary = build_summary(candidates_df, judged_df, best_df, inputs, args)
    write_outputs(output_dir, candidates_df, judged_df, best_df, summary)
    print_run_summary(candidates_df, judged_df, output_dir)


if __name__ == "__main__":
    main()
