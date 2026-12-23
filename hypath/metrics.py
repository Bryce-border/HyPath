"""Evaluation metrics and significance helpers."""
from __future__ import annotations

import math
from typing import Dict, List, Sequence

import numpy as np


def path_rank(pred: Dict, gold_path: Sequence[str]) -> int:
    """1-based rank of the gold skeleton among returned candidates, 0 if absent."""
    gold = tuple(gold_path)
    for i, c in enumerate(pred.get("candidates", [])):
        if tuple(c["path"]) == gold:
            return i + 1
    if tuple(pred.get("pred_path") or []) == gold:
        return 1
    return 0


def question_metrics(pred: Dict) -> Dict:
    gold = set(pred.get("gold_answers") or [])
    got = set(pred.get("pred_answers") or [])
    abstain = bool(pred.get("abstain", False))
    if not gold:
        cov = 0.0
        f1 = 0.0
    elif abstain:
        cov = 0.0
        f1 = 0.0
    else:
        cov = 1.0 if gold.issubset(got) else 0.0
        tp = len(gold & got)
        p = tp / len(got) if got else 0.0
        r = tp / len(gold)
        f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0
    gold_path = pred.get("gold_path")
    if gold_path is None:
        gold_path = []
    rank = path_rank(pred, gold_path)
    stats = pred.get("stats", {})
    feats = pred.get("features", {})
    return {
        "coverage": cov,
        "set_f1": f1,
        "path_hit": 1.0 if (not abstain and tuple(pred.get("pred_path") or []) == tuple(gold_path)) else 0.0,
        "mrr": (1.0 / rank) if rank > 0 else 0.0,
        "path_top3": 1.0 if 0 < rank <= 3 else 0.0,
        "abstain": 1.0 if abstain else 0.0,
        "latency_ms": float(stats.get("latency_ms", 0.0)),
        "unique_evals": float(stats.get("unique_evals", 0.0)),
        "confidence": float(pred.get("confidence", 0.0)),
        "confidence_raw": float(pred.get("confidence_raw", 0.0)),
    }


def aggregate(rows: List[Dict]) -> Dict:
    keys = ["coverage", "set_f1", "path_hit", "mrr", "path_top3", "abstain", "latency_ms", "unique_evals"]
    out = {"n": len(rows)}
    for k in keys:
        vals = [r[k] for r in rows]
        out[k] = float(np.mean(vals)) if vals else 0.0
    return out


def bootstrap_ci(values: Sequence[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(means.mean()), float(lo), float(hi)


def mcnemar_pvalue(a: Sequence[int], b: Sequence[int]) -> float:
    """Exact McNemar test p-value for two paired binary outcome vectors."""
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    n01 = int(np.sum((a == 0) & (b == 1)))
    n10 = int(np.sum((a == 1) & (b == 0)))
    n = n01 + n10
    if n == 0:
        return 1.0
    # exact two-sided binomial test with p=0.5
    k = min(n01, n10)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return float(min(1.0, 2 * tail))
