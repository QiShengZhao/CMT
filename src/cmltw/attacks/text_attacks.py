import random
import re
from typing import List, Optional


_SYNONYMS = {
    "shows": "illustrates",
    "demonstrates": "reveals",
    "achieved": "reached",
    "significant": "notable",
    "increase": "rise",
    "decrease": "drop",
    "approximately": "roughly",
    "method": "approach",
    "results": "findings",
    "model": "system",
    "accuracy": "precision",
    "figure": "chart",
    "higher": "greater",
    "lower": "smaller",
}


def heuristic_paraphrase(text: str, ratio: float = 0.4, seed: int = 42) -> str:
    """Lightweight fallback lexical/clause paraphrase when local LLM attacker is not loaded."""
    rng = random.Random(seed)
    words = text.split()
    out: List[str] = []
    for w in words:
        key = re.sub(r"[^a-zA-Z]", "", w).lower()
        if key in _SYNONYMS and rng.random() < ratio:
            rep = _SYNONYMS[key]
            if w[0].isupper():
                rep = rep.capitalize()
            out.append(w.lower().replace(key, rep) if key in w.lower() else rep)
        else:
            out.append(w)
            # Occasionally insert transitional filler to shift n-gram green-list context
            if rng.random() < ratio * 0.15 and w.endswith(","):
                out.append("notably")
    return " ".join(out)


def truncate_text(text: str, keep_ratio: float = 0.5) -> str:
    words = text.split()
    keep_n = max(1, int(len(words) * keep_ratio))
    return " ".join(words[:keep_n])
