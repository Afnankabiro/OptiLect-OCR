"""Segmented OCR evaluation metrics for Bangla, mixed ben+eng, and STEM slices."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

_STEM_CHARS = set("±∑√θλπωΩ²³ⁿ≥≤≠≈∞°×÷∫∂∆∇∈∉⊂⊆∪∩+-=*/^%()[]{}<>")


def edit_distance(a: str, b: str) -> int:
    """Compute Levenshtein edit distance between two strings."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def norm_edit_dis(pred: str, gt: str) -> float:
    """Normalized edit distance in [0.0, 1.0] (0.0 = exact match)."""
    denom = max(len(pred), len(gt), 1)
    return edit_distance(pred, gt) / denom


def classify_sample_slice(text: str) -> str:
    """Classify a ground-truth line into a benchmark slice."""
    has_bangla = any("\u0980" <= ch <= "\u09ff" for ch in text)
    has_ascii_alpha = any(("a" <= ch <= "z") or ("A" <= ch <= "Z") for ch in text)
    has_stem = any(ch in _STEM_CHARS for ch in text)
    has_digit = any(ch.isdigit() or ("\u09e6" <= ch <= "\u09ef") for ch in text)

    if has_stem or (has_digit and not has_bangla):
        return "stem_numeric"
    if has_bangla and has_ascii_alpha:
        return "mixed_ben_eng"
    if has_bangla:
        return "clean_bangla"
    return "other"


@dataclass
class SliceMetrics:
    count: int
    exact_acc: float
    avg_norm_edit_dis: float


def evaluate_segmented(
    preds: Iterable[str],
    gts: Iterable[str],
) -> dict[str, SliceMetrics]:
    """Compute exact-match accuracy and average normalized edit distance overall and per slice."""
    buckets: dict[str, list[tuple[str, str]]] = {
        "overall": [],
        "clean_bangla": [],
        "mixed_ben_eng": [],
        "stem_numeric": [],
        "other": [],
    }
    for pred, gt in zip(preds, gts):
        buckets["overall"].append((pred, gt))
        buckets[classify_sample_slice(gt)].append((pred, gt))

    results: dict[str, SliceMetrics] = {}
    for name, pairs in buckets.items():
        if not pairs:
            continue
        exact = sum(1 for p, g in pairs if p == g)
        ned = sum(norm_edit_dis(p, g) for p, g in pairs) / len(pairs)
        results[name] = SliceMetrics(
            count=len(pairs),
            exact_acc=exact / len(pairs),
            avg_norm_edit_dis=ned,
        )
    return results
