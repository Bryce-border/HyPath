"""Fit the small-sample confidence calibrator and abstention threshold.

Label 1: the full search pipeline reaches the complete gold answer set on an
answerable calibration question.
Label 0: either it misses the gold answer on an answerable calibration
question, or the query is a paired evidence-masked unanswerable variant
(obtained by suppressing the first gold relation from the topic entity).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hypath.calibration import (Calibrator, FEATURE_NAMES, ece_score,
                                fit_calibrator, tune_threshold)
from hypath.evidence import EvidenceScorer
from hypath.kg import KnowledgeGraph
from hypath.pipeline import HyPathPipeline, evaluate_prediction, make_config
from hypath.semantics import PriorCache, SurfacePrior


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=str(ROOT / "data" / "metaqa"))
    ap.add_argument("--priors", default=str(ROOT / "data" / "metaqa" / "llm_priors.json"))
    ap.add_argument("--bge_dir", default="")
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "calibrator.json"))
    ap.add_argument("--report", default=str(ROOT / "results" / "calibration_fit_report.json"))
    ap.add_argument("--C", type=float, default=1.0)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    kg = KnowledgeGraph.from_kb_file(data_dir / "kb.txt")
    priors = PriorCache.load(args.priors, SurfacePrior(), allow_llm=False)
    evidence = EvidenceScorer(dense_dir=args.bge_dir or None)
    cfg = make_config("full_no_calibration")
    pipe = HyPathPipeline(kg, priors, cfg, evidence, None)

    calib = []
    for fn in ("calib.jsonl", "calib_3hop.jsonl"):
        p = data_dir / fn
        if p.exists():
            calib += [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    print("calibration examples:", len(calib), flush=True)
    X, y, meta = [], [], []
    ece_pairs = []
    for i, it in enumerate(calib):
        pred = pipe.predict(it)
        ev = evaluate_prediction(pred)
        feats = pred["features"]
        X.append([float(feats[k]) for k in FEATURE_NAMES])
        y.append(1 if ev["coverage"] >= 1.0 else 0)
        meta.append({"id": it["id"], "kind": "answerable", "correct": int(ev["coverage"] >= 1.0),
                     "raw_conf": pred["confidence_raw"]})
        if i < 100:
            ece_pairs.append((y[-1], pred["confidence_raw"]))
        # paired masked unanswerable variant
        rel = it["gold_path"][0]
        masked = dict(it)
        masked["blocked"] = [[it["topic"], rel]]
        pred_n = pipe.predict(masked)
        fn = pred_n["features"]
        X.append([float(fn[k]) for k in FEATURE_NAMES])
        y.append(0)
        meta.append({"id": it["id"], "kind": "masked", "correct": 0, "raw_conf": pred_n["confidence_raw"]})

    cal = fit_calibrator(X, y, C=args.C)
    probs = cal.predict_proba(X)
    pos_probs = [float(p) for p, lab, m in zip(probs, y, meta) if m["kind"] == "answerable"]
    neg_probs = [float(p) for p, m in zip(probs, meta) if m["kind"] == "masked"]
    thr = tune_threshold(pos_probs, neg_probs)
    cal.threshold = thr
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    cal.save(args.out)

    # diagnostics
    y_arr = y
    ece_before = ece_score(y_arr, [m["raw_conf"] for m in meta])
    ece_after = ece_score(y_arr, probs)
    ans = [i for i, m in enumerate(meta) if m["kind"] == "answerable"]
    masks = [i for i, m in enumerate(meta) if m["kind"] == "masked"]
    corr = sum(y[i] for i in ans)
    report = {
        "n_answerable": len(ans),
        "n_masked": len(masks),
        "answerable_coverage": round(corr / len(ans), 4),
        "threshold": round(thr, 4),
        "balanced_acc_at_threshold": round(0.5 * (sum(1 for i in ans if probs[i] >= thr) / len(ans)
                                                  + sum(1 for i in masks if probs[i] < thr) / len(masks)), 4),
        "ece_before": round(ece_before, 4),
        "ece_after": round(ece_after, 4),
        "brier_before": round(sum((m["raw_conf"] - yy) ** 2 for m, yy in zip(meta, y_arr)) / len(y_arr), 4),
        "brier_after": round(sum((float(p) - yy) ** 2 for p, yy in zip(probs, y_arr)) / len(y_arr), 4),
        "coef": {k: round(v, 4) for k, v in zip(cal.to_dict()["feature_names"], cal.coef)},
        "intercept": round(cal.intercept, 4),
    }
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    json.dump(report, open(args.report, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
