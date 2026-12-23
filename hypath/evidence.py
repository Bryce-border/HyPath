"""Contrastive retrieval-augmented evidence scoring.

Each relation skeleton is verbalised into a natural-language evidence
statement.  The question and all candidate statements are embedded, and a
skeleton receives (i) its absolute question-evidence similarity and
(ii) a contrastive margin against the strongest competing skeleton.  The
margin is used both for reranking and as a feature for abstention.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .semantics import REL_GLOSS, RELATIONS


def skeleton_sentence(path: Sequence[str]) -> str:
    parts = [f"Step {i + 1}: {REL_GLOSS.get(r, r)}" for i, r in enumerate(path)]
    return "Then ".join(parts)


class _TfidfEmbedder:
    name = "tfidf"

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        corpus = [REL_GLOSS[r] for r in RELATIONS] + [" ".join(REL_GLOSS[r] for r in RELATIONS)]
        self.vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, sublinear_tf=True)
        self.vec.fit(corpus)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        m = self.vec.transform([t.lower() for t in texts]).toarray().astype(np.float64)
        n = np.linalg.norm(m, axis=1, keepdims=True)
        n[n == 0] = 1.0
        return m / n


class _BGEEmbedder:
    name = "bge-small-en-v1.5"

    def __init__(self, model_dir: str):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModel.from_pretrained(model_dir, local_files_only=True)
        self.model.eval()

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        torch = self.torch
        enc = self.tok(list(texts), padding=True, truncation=True, max_length=256, return_tensors="pt")
        with torch.no_grad():
            out = self.model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        pooled = torch.nn.functional.normalize(pooled, dim=-1)
        return pooled.cpu().numpy().astype(np.float64)


class EvidenceScorer:
    def __init__(self, embedder=None, dense_dir: Optional[str] = None):
        self.embedder = embedder
        self.dense_dir = dense_dir
        self._path_cache: Dict[Tuple[str, ...], np.ndarray] = {}
        self._query_cache: Dict[str, np.ndarray] = {}
        if self.embedder is None:
            d = dense_dir or os.environ.get("HYPATH_BGE_DIR", "")
            if d and Path(d).exists():
                try:
                    self.embedder = _BGEEmbedder(d)
                except Exception as exc:  # pragma: no cover - optional dependency
                    print("[evidence] BGE unavailable, falling back to TF-IDF:", exc)
                    self.embedder = _TfidfEmbedder()
            else:
                self.embedder = _TfidfEmbedder()

    # ------------------------------------------------------------------
    def _encode_query(self, template: str) -> np.ndarray:
        q = template.replace("<E>", "the topic entity")
        if q not in self._query_cache:
            self._query_cache[q] = self.embedder.encode([q])[0]
        return self._query_cache[q]

    def _encode_paths(self, paths: Sequence[Tuple[str, ...]]) -> List[np.ndarray]:
        todo = [p for p in dict.fromkeys(paths) if p not in self._path_cache]
        if todo:
            vecs = self.embedder.encode([skeleton_sentence(p) for p in todo])
            for p, v in zip(todo, vecs):
                self._path_cache[p] = v
        return [self._path_cache[p] for p in paths]

    def score(self, template: str, paths: Sequence[Tuple[str, ...]]) -> Dict[Tuple[str, ...], dict]:
        if not paths:
            return {}
        q = self._encode_query(template)
        pvecs = self._encode_paths(paths)
        sims = np.array([float(q @ v) for v in pvecs])
        res = {}
        for i, p in enumerate(paths):
            others = [sims[j] for j in range(len(paths)) if j != i and paths[j] != p]
            best_other = max(others) if others else 0.0
            res[p] = {
                "sim": float(sims[i]),
                "contrast": float(sims[i] - best_other),
                "rank": int(1 + sum(1 for j in range(len(paths)) if sims[j] > sims[i])),
            }
        return res

    @property
    def name(self) -> str:
        return getattr(self.embedder, "name", "unknown")
