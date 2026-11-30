# Phân tích Metric: `train.py` vs Paper ViLexNorm

## TL;DR — Phân tích bạn đưa ra **đúng về hướng, nhưng cần làm rõ một số chi tiết quan trọng**.

---

## 🔑 Source Chính Thức: `normEval.py` từ MultiLexNorm

Tôi đã truy cập trực tiếp [repo Bitbucket của van der Goot](https://bitbucket.org/robvanderg/multilexnorm/src/master/scripts/normEval.py) — đây chính là script đánh giá mà paper ViLexNorm (EACL 2024) tham chiếu. Code gốc:

```python
def evaluate(raw, gold, pred, ignCaps=False, verbose=False):
    cor = 0      # Số token dự đoán đúng
    changed = 0  # Số token cần chuẩn hóa (raw ≠ gold)
    total = 0    # Tổng số token

    for sentRaw, sentGold, sentPred in zip(raw, gold, pred):
        for wordRaw, wordGold, wordPred in zip(sentRaw, sentGold, sentPred):
            if wordRaw != wordGold:
                changed += 1
            if wordGold == wordPred:
                cor += 1
            total += 1

    accuracy = cor / total
    lai = (total - changed) / total  # Baseline: Leave-As-Is
    err = (accuracy - lai) / (1 - lai)
    return lai, accuracy, err
```

---

## 1. ERR — Phân tích bạn **đúng nhưng cần bổ sung context**

### Bạn nói đúng:
- Công thức trong paper: `ERR = (Accuracy_system - Accuracy_baseline) / (1 - Accuracy_baseline)`
- Code hiện tại dùng WER-based: `(baseline_wer - model_wer) / baseline_wer`

### Về đại số:
Nếu `Accuracy = 1 - WER`, thì:
```
(baseline_wer - model_wer) / baseline_wer
= ((1 - Acc_b) - (1 - Acc_s)) / (1 - Acc_b)
= (Acc_s - Acc_b) / (1 - Acc_b)
```
→ **Tương đương về công thức khi WER ≤ 1**.

### **Nhưng vấn đề thực sự KHÔNG phải WER > 1:**

Vấn đề sâu hơn là **cách tính accuracy hoàn toàn khác nhau:**

| | Official `normEval.py` | Code `train.py` |
|---|---|---|
| **Đơn vị so sánh** | Token-level (word-by-word) | Sentence-level (dùng `jiwer.wer`) |
| **Alignment** | Dữ liệu đã align sẵn (1-1 mapping qua format tab-separated) | `jiwer` tự align bằng dynamic programming |
| **Baseline (LAI)** | Đếm % token KHÔNG cần chuẩn hóa (raw == gold) | WER giữa reference và original sentences |
| **3 input** | `raw`, `gold`, `pred` (cần cả 3) | Chỉ dùng `references` và `originals`/`predictions` |

> [!IMPORTANT]
> Script gốc **yêu cầu 3 input** (raw/original, gold/normalized, prediction) và so sánh **từng token riêng lẻ** dựa trên alignment có sẵn từ format dữ liệu. Code `train.py` đang dùng `jiwer.wer()` trên **toàn bộ câu**, tạo ra alignment khác hoàn toàn.

### Ví dụ cụ thể:

```
Raw:    "nay tui  di  chs"      (4 tokens)
Gold:   "nay tôi  đi  chơi"     (4 tokens)  
Pred:   "nay tôi  đi  chơi"     (4 tokens)

Official: accuracy = 4/4 = 100%, changed = 3, lai = 1/4 = 25%
→ ERR = (1.0 - 0.25) / (1 - 0.25) = 100%

jiwer.wer("nay tôi đi chơi", "nay tôi đi chơi") = 0.0  
→ model_wer = 0.0, baseline_wer = 0.75
→ ERR = (0.75 - 0.0) / 0.75 = 100%  ← Trùng trong trường hợp đơn giản
```

**Nhưng khi có 1-N mapping:**
```
Raw:    "ko"           (1 token)
Gold:   "không"        (1 token, theo format gốc)

Nhưng nếu dùng sentence-level:
Raw sentence:  "ko biet"
Gold sentence: "không biết"
→ jiwer sẽ align khác với token-by-token comparison
```

> [!WARNING]
> **Kết luận ERR**: Vấn đề chính không phải WER > 1 (hiếm khi xảy ra với model tốt), mà là **đơn vị tính accuracy khác nhau** (token-level aligned vs sentence-level WER). Với dữ liệu CSV sentence-level hiện tại, không thể reproduce chính xác ERR của paper vì thiếu token alignment info.

---

## 2. Precision/Recall/F1 — Phân tích bạn **ĐÚNG 100%**

Đoạn code hiện tại:
```python
common = collections.Counter(p_tok) & collections.Counter(r_tok)
num_same = sum(common.values())
```

> [!CAUTION]
> **Bag-of-Words Counter bỏ qua thứ tự hoàn toàn.** Ví dụ:
> - Pred: `"chơi đi tôi"` → Counter: `{chơi: 1, đi: 1, tôi: 1}`
> - Gold: `"tôi đi chơi"` → Counter: `{tôi: 1, đi: 1, chơi: 1}`
> - Intersection = 3/3 → **P=100%, R=100%** — SAI HOÀN TOÀN cho sequence task

### Paper tính P/R/F1 thế nào?

Paper ViLexNorm **không mô tả chi tiết** cách tính P/R/F1 trong bài (chỉ report ERR là primary metric). Tuy nhiên, trong MultiLexNorm shared task, P/R/F1 được tính dựa trên:
- **True Positive (TP)**: Token cần chuẩn hóa (raw ≠ gold) VÀ model chuẩn hóa đúng (pred == gold)
- **False Positive (FP)**: Token KHÔNG cần chuẩn hóa (raw == gold) nhưng model thay đổi (pred ≠ gold)
- **False Negative (FN)**: Token cần chuẩn hóa (raw ≠ gold) nhưng model không sửa đúng (pred ≠ gold)

```
Precision = TP / (TP + FP)
Recall = TP / (TP + FN)
```

→ Cách này **yêu cầu token alignment** giữa raw, gold, và pred.

---

## 3. Vấn đề gốc rễ: **Data Format Mismatch**

Script gốc `normEval.py` yêu cầu dữ liệu dạng **tab-separated token-level**:
```
ko	không
biet	biết
<blank line = sentence boundary>
```

Trong khi `train.py` dùng CSV **sentence-level**:
```csv
original,normalized
"ko biet","không biết"
```

→ Không có token-level alignment → không thể tính chính xác:
- Đâu là token cần chuẩn hóa (raw ≠ gold)
- Đâu là token model đã sửa đúng/sai

---

## 4. Đánh giá từng luận điểm của bạn

| Luận điểm | Đúng? | Chi tiết |
|---|---|---|
| ERR sử dụng token-level accuracy, không phải WER | ✅ Đúng | Official script đếm `cor/total` ở token-level |
| WER > 1 phá vỡ công thức | ⚠️ Một phần | Đúng về lý thuyết, nhưng vấn đề chính là alignment method khác nhau |
| Dùng Levenshtein alignment để gióng hàng 1-N | ⚠️ Không chính xác | Official script **KHÔNG dùng Levenshtein**. Nó yêu cầu dữ liệu đã align sẵn trong format tab-separated. |
| Counter phá hủy thứ tự từ → P/R/F1 sai | ✅ Đúng 100% | Bag-of-Words cho kết quả inflated |
| P/R/F1 nên dùng Levenshtein ops | ⚠️ Một cách tiếp cận | Official cách là dùng token alignment (raw≠gold → TP/FP/FN), không phải edit distance |
| Nên tham khảo evaluate.py gốc | ✅ Đúng | `normEval.py` từ MultiLexNorm repo là source chuẩn |

---

## 5. Hướng khắc phục khả thi

Vì dữ liệu CSV sentence-level **không có token alignment**, có 2 hướng:

### Hướng A: Chuyển đổi dữ liệu về token-level format
1. Dùng Levenshtein word-level alignment để tạo mapping token-by-token giữa `original` và `normalized`
2. Sau đó áp dụng chính xác logic của `normEval.py`
3. **Ưu điểm**: Matching 100% với paper
4. **Nhược điểm**: Alignment có thể sai với các trường hợp 1-N phức tạp

### Hướng B: Adapt metrics cho sentence-level (pragmatic approach)
1. **ERR**: Dùng word-level alignment (Levenshtein trên danh sách từ) để tính token accuracy, sau đó áp công thức ERR
2. **P/R/F1**: Dùng LCS (Longest Common Subsequence) thay vì Counter để giữ thứ tự
3. **Ưu điểm**: Không cần thay đổi format dữ liệu
4. **Nhược điểm**: Giá trị có thể lệch nhẹ so với paper

> [!TIP]
> **Khuyến nghị**: Nếu mục tiêu là reproduce kết quả paper chính xác, hãy dùng **Hướng A** và tận dụng trực tiếp logic từ `normEval.py`. Nếu chỉ cần metrics hợp lý để so sánh giữa các model của bạn, **Hướng B** là đủ tốt.
