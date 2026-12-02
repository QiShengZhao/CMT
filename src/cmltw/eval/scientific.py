import re
from typing import List, Sequence


_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?%?")


def extract_numbers(text: str) -> List[str]:
    return _NUM_RE.findall(text)


def numerical_factual_accuracy(pred_text: str, ref_numbers: Sequence[str]) -> float:
    """Fraction of reference numbers/percentages preserved verbatim in generated text."""
    if not ref_numbers:
        return 1.0
    pred_nums = set(extract_numbers(pred_text))
    hits = sum(1 for n in ref_numbers if n in pred_nums)
    return float(hits) / float(len(ref_numbers))


def char_error_rate(pred: str, ref: str) -> float:
    """Levenshtein edit distance normalized by reference length."""
    if not ref:
        return 0.0 if not pred else 1.0
    n, m = len(ref), len(pred)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if ref[i - 1] == pred[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return float(dp[m]) / float(n)
