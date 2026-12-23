"""Evaluate hallucination / abstention on evidence-masked and type-mismatch sets."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hypath.calibration import Calibrator
from hypath.evidence import EvidenceScorer
from hypath.kg import KnowledgeGraph
from hypath.pipeline import HyPathPipeline, make_config
from hypath.semantics import PriorCache, SurfacePrior

_STATE = {}


def _init(data_dir: str, priors: str, bge_dir: str, calibrator: str):
    _STATE["kg"] = KnowledgeGraph.from_kb_file(Path(data_dir) / "kb.txt")
    _STATE["priors"] = PriorCache.load(priors, SurfacePrior())
    _STATE["ev"] = EvidenceScorer(dense_dir=bge_dir or None)
    _STATE["cal"] = Calibrator.load(calibrator) if calibrator and Path(calibrator).exists() else None
    _STATE["pipes"] = {}


def _run(task):
    method, item, kind = task
    pipe = _STATE["pipes"].get(method)
    if pipe is None:
        cfg = make_config(method)
        if cfg.use_calibration and _STATE["cal"] is None:
            cfg.use_calibration = False
        pipe = HyPathPipeline(_STATE["kg"], _STATE["priors"], cfg, _STATE["ev"], _STATE["cal"])
        _STATE["pipes"][method] = pipe
    pred = pipe.predict(item)
    return {
        "method": method, "kind": kind, "hop": item.get("hop"), "id": item.get("id"),
        "question": item.get("question", ""), "gold_path": item.get("gold_path", []),
        "pred_path": pred.get("pred_path", []), "pred_answers": pred.get("pred_answers", [])[:10],
        "abstain": bool(pred.get("abstain", False)),
        "hallucinated": 0 if pred.get("abstain") else 1,
        "confidence": pred.get("confidence"), "confidence_raw": pred.get("confidence_raw"),
        "features": pred.get("features"), "stats": pred.get("stats"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=str(ROOT / "data" / "metaqa"))
    ap.add_argument("--priors", default=str(ROOT / "data" / "metaqa" / "llm_priors.json"))
    ap.add_argument("--bge_dir", default=os.environ.get("HYPATH_BGE_DIR", ""))
    ap.add_argument("--calibrator", default=str(ROOT / "artifacts" / "calibrator.json"))
    ap.add_argument("--methods", default="full,full_no_evidence,full_no_calibration,hybrid")
    ap.add_argument("--hops", default="1,2,3")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--tag", default="hallu")
    ap.add_argument("--out_dir", default=str(ROOT / "results"))
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    (out_dir / "predictions").mkdir(parents=True, exist_ok=True)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    hops = [int(h) for h in args.hops.split(",") if h.strip()]
    tasks = []
    for kind in ("masked", "type"):
        for hop in hops:
            items = [json.loads(l) for l in open(data_dir / f"unans_{kind}_{hop}hop.jsonl", encoding="utf-8") if l.strip()]
            for m in methods:
                for it in items:
                    tasks.append((m, it, kind))
    print("tasks", len(tasks), "methods", methods, flush=True)
    recs = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init,
                             initargs=(str(data_dir), args.priors, args.bge_dir, args.calibrator)) as ex:
        for r in ex.map(_run, tasks, chunksize=16):
            recs.append(r)

    by = {}
    for r in recs:
        by.setdefault((r["method"], r["kind"], r["hop"]), []).append(r)
    rows = []
    for (m, kind, hop), rs in sorted(by.items()):
        with open(out_dir / "predictions" / f"{args.tag}_{m}_{kind}_{hop}hop.jsonl", "w", encoding="utf-8") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        n = len(rs)
        hall = sum(r["hallucinated"] for r in rs) / n
        abst = sum(r["abstain"] for r in rs) / n
        conf = sum(float(r["confidence"] or 0) for r in rs) / n
        rows.append({"method": m, "kind": kind, "hop": hop, "n": n,
                     "hallucination_rate": hall, "abstention_rate": abst, "mean_confidence": conf})
        print(f"{m:20s} {kind:6s} hop{hop} n={n} halluc={hall:.3f} abstain={abst:.3f} conf={conf:.3f}", flush=True)
    out_csv = out_dir / f"hallucination_{args.tag}.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["method", "kind", "hop", "n", "hallucination_rate", "abstention_rate", "mean_confidence"])
        w.writeheader()
        w.writerows(rows)
    print("saved", out_csv)


if __name__ == "__main__":
    main()
