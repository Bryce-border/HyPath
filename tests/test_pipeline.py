"""Smoke tests for HyPath-KG core components."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pytest

from hypath.calibration import Calibrator, ece_score, fit_calibrator
from hypath.evidence import EvidenceScorer
from hypath.kg import KnowledgeGraph
from hypath.metrics import mcnemar_pvalue, question_metrics
from hypath.pipeline import HyPathPipeline, make_config
from hypath.semantics import PriorCache, SurfacePrior, infer_answer_type

DATA = ROOT / "data" / "metaqa"


@pytest.fixture(scope="module")
def kb():
    return KnowledgeGraph.from_kb_file(DATA / "kb.txt")


@pytest.fixture(scope="module")
def priors():
    path = DATA / "llm_priors.json"
    return PriorCache.load(path if path.exists() else "", SurfacePrior())


def _item(hop=1, idx=0):
    with open(DATA / f"test_{hop}hop.jsonl", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i == idx:
                return json.loads(line)
    raise IndexError


def test_kb_stats(kb):
    d = kb.describe()
    assert d["triples"] == 134741
    assert d["entities"] == 43234
    assert d["directed_relations"] == 18
    # reverse traversal is consistent with forward edges
    assert "Paul Greengrass" in kb.neighbors("United 93", "directed_by")
    assert "United 93" in kb.neighbors("Paul Greengrass", "directed_by_reverse")


def test_answer_type_heuristic():
    assert infer_answer_type("who is the director of <E>") == "person"
    assert infer_answer_type("what is the genre for the film <E>") == "genre"
    assert infer_answer_type("when did the movies acted by <E> release") == "year"
    assert infer_answer_type("what languages are spoken in the films directed by <E>") == "language"
    assert infer_answer_type("which movies share the same director of <E>") == "movie"


@pytest.mark.parametrize("method", ["surface_beam", "llm_beam", "astar", "mcts", "ga", "hybrid_no_llm", "hybrid"])
def test_search_methods_return_valid_paths(kb, priors, method):
    pipe = HyPathPipeline(kb, priors, make_config(method), EvidenceScorer())
    item = _item(1, 11)
    pred = pipe.predict(item)
    assert pred["pred_path"], method
    assert pred["pred_answers"]
    # every returned answer is reachable along the selected skeleton
    assert set(pred["pred_answers"]) == set(kb.answers(item["topic"], pred["pred_path"]))
    m = question_metrics(pred)
    assert 0.0 <= m["coverage"] <= 1.0
    assert m["coverage"] == 1.0  # the first 1-hop example is easy


def test_full_pipeline_without_calibrator(kb, priors):
    cfg = make_config("full")
    pipe = HyPathPipeline(kb, priors, cfg, EvidenceScorer(), None)
    pred = pipe.predict(_item(3, 0))
    assert pred["pred_path"]
    assert pred["confidence"] == pred["confidence_raw"]
    assert pred["stats"]["latency_ms"] > 0


def test_calibrator_roundtrip(tmp_path):
    X = [[float(i % 7), float(i / 10), 1.0] for i in range(60)]
    y = [1 if i % 3 else 0 for i in range(60)]
    cal = fit_calibrator([[x[0], x[1]] for x in X], y)
    cal.threshold = 0.37
    p = tmp_path / "cal.json"
    cal.save(p)
    cal2 = Calibrator.load(p)
    assert cal2.threshold == pytest.approx(0.37)
    probs = cal2.predict_proba([[x[0], x[1]] for x in X])
    assert probs.shape == (60,)
    assert 0.0 <= ece_score(y, probs) <= 1.0


def test_mcnemar():
    a = [1, 1, 1, 1, 0, 0]
    b = [1, 0, 0, 0, 1, 1]
    p = mcnemar_pvalue(a, b)
    assert 0.0 <= p <= 1.0
