"""Small-sample confidence calibration and abstention thresholding."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

FEATURE_NAMES = [
    "top_score",
    "score_margin",
    "top_base_score",
    "ev_sim",
    "ev_contrast",
    "hop",
    "log_answers",
    "step_entropy",
    "hop_entropy",
    "log_candidates",
    "score_std",
    "top_step_prob",
    "type_match",
]


def features_from_result(res: Dict) -> List[float]:
    return [float(res["features"][k]) for k in FEATURE_NAMES]


def ece_score(y_true: Sequence[int], y_prob: Sequence[float], n_bins: int = 10) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-8, 1 - 1e-8)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            m = (p >= bins[i]) & (p <= bins[i + 1])
        else:
            m = (p >= bins[i]) & (p < bins[i + 1])
        if m.sum() == 0:
            continue
        ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


@dataclass
class Calibrator:
    mean: List[float]
    scale: List[float]
    coef: List[float]
    intercept: float
    threshold: float = 0.5
    n_train: int = 0

    def _standardize(self, X) -> np.ndarray:
        x = np.asarray(X, dtype=np.float64)
        return (x - np.asarray(self.mean)) / np.asarray(self.scale)

    def predict_proba(self, X) -> np.ndarray:
        z = self._standardize(X) @ np.asarray(self.coef) + self.intercept
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def predict_one(self, feats: Sequence[float]) -> float:
        return float(self.predict_proba([feats])[0])

    def should_abstain(self, prob: float) -> bool:
        return prob < self.threshold

    def to_dict(self) -> dict:
        return {
            "feature_names": FEATURE_NAMES,
            "mean": [float(x) for x in self.mean],
            "scale": [float(x) for x in self.scale],
            "coef": [float(x) for x in self.coef],
            "intercept": float(self.intercept),
            "threshold": float(self.threshold),
            "n_train": int(self.n_train),
        }

    def save(self, path: str | Path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def from_dict(cls, d: dict) -> "Calibrator":
        assert d["feature_names"] == FEATURE_NAMES, "feature schema mismatch"
        return cls(d["mean"], d["scale"], d["coef"], d["intercept"], d.get("threshold", 0.5), d.get("n_train", 0))

    @classmethod
    def load(cls, path: str | Path) -> "Calibrator":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def fit_calibrator(X: Sequence[Sequence[float]], y: Sequence[int], C: float = 1.0) -> Calibrator:
    from sklearn.linear_model import LogisticRegression

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale[scale < 1e-8] = 1.0
    Xs = (X - mean) / scale
    clf = LogisticRegression(C=C, max_iter=2000, solver="lbfgs")
    clf.fit(Xs, y)
    return Calibrator(
        mean=mean.tolist(),
        scale=scale.tolist(),
        coef=clf.coef_[0].tolist(),
        intercept=float(clf.intercept_[0]),
        threshold=0.5,
        n_train=int(len(y)),
    )


def tune_threshold(pos_probs: Sequence[float], neg_probs: Sequence[float]) -> float:
    """Pick an abstention threshold maximising balanced accuracy."""
    best_t, best_ba = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 181):
        tpr = float(np.mean(np.asarray(pos_probs) >= t))
        tnr = float(np.mean(np.asarray(neg_probs) < t))
        ba = 0.5 * (tpr + tnr)
        if ba > best_ba + 1e-9:
            best_ba, best_t = ba, float(t)
    return best_t
