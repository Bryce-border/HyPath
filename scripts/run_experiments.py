"""Run main / ablation experiments in parallel and dump raw predictions."""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hypath.calibration import Calibrator
from hypath.evidence import EvidenceScorer
from hypath.kg import KnowledgeGraph
from hypath.metrics import aggregate, question_metrics
from hypath.pipeline import HyPathPipeline, make_config
from hypath.semantics import PriorCache, SurfacePrior

_STATE = {}


def _init_worker(cfg):
    kg = KnowledgeGraph.from_kb_file(cfg["kb"])
    priors = PriorCache.load(cfg["priors"], SurfacePrior(), cfg.get("llm_dir"), allow_llm=False)
    ev = EvidenceScorer(dense_dir=cfg.get("bge_dir"))
    cal = Calibrator.load(cfg["calibrator"]) if cfg.get("calibrator") and Path(cfg["calibrator"]).exists() else None
    _STATE.update({"kg": kg, "priors": priors, "ev": ev, "cal": cal, "pipes": {}})


def _get_pipe(method: str):
    pipe = _STATE["pipes"].get(method)
    if pipe is None:
        cfg = make_config(method)
        if cfg.use_calibration and _STATE["cal"] is None:
            # calibration requested without artifact: disable gracefully
            cfg.use_calibration = False
        pipe = HyPathPipeline(_STATE["kg"], _STATE["priors"], cfg, _STATE["ev"], _STATE["cal"])
        _STATE["pipes"][method] = pipe
    return pipe


def _run_one(task):
    method, item = task
    pipe = _get_pipe(method)
    pred = pipe.predict(item)
    m = question_metrics(pred)
    return {"method": method, "hop": item.get("hop"), "id": item.get("id"),
            "gold_answers": item.get("answers", []), "gold_path": item.get("gold_path", []),
            "question": item.get("question", ""), "pred_path": pred.get("pred_path", []),
            "pred_answers": pred.get("pred_answers", [])[:50], "abstain": pred.get("abstain", False),
            "confidence": pred.get("confidence"), "confidence_raw": pred.get("confidence_raw"),
            "features": pred.get("features"), "stats": pred.get("stats"),
            "metrics": m, "pred": pred}


def load_items(data_dir: Path, hop: int):
    return [json.loads(l) for l in open(data_dir / f"test_{hop}hop.jsonl", encoding="utf-8") if l.strip()]


def sample_items(items, n: int, seed: int):
    if n <= 0 or n >= len(items):
        return list(items)
    rng = random.Random(seed)
    out = list(items)
    rng.shuffle(out)
    return out[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=str(ROOT / "data" / "metaqa"))
    ap.add_argument("--priors", default=str(ROOT / "data" / "metaqa" / "llm_priors.json"))
    ap.add_argument("--bge_dir", default=os.environ.get("HYPATH_BGE_DIR", ""))
    ap.add_argument("--calibrator", default=str(ROOT / "artifacts" / "calibrator.json"))
    ap.add_argument("--methods", default="surface_beam,llm_beam,astar,mcts,ga,hybrid_no_llm,hybrid,full")
    ap.add_argument("--hops", default="1,2,3")
    ap.add_argument("--n_per_hop", type=int, default=500)
    ap.add_argument("--pool_size", type=int, default=500)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--out_dir", default=str(ROOT / "results"))
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    (out_dir / "predictions").mkdir(parents=True, exist_ok=True)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    hops = [int(h) for h in args.hops.split(",") if h.strip()]

    sampled = {}
    for hop in hops:
        items = load_items(data_dir, hop)
        if args.n_per_hop == 0:
            sampled[hop] = items
        elif args.n_per_hop <= args.pool_size:
            sampled[hop] = sample_items(items, args.n_per_hop, args.seed + hop)
        else:
            # deterministic two-stage sampling: sample a pool, then select the evaluation subset
            pool = sample_items(items, args.pool_size, args.seed + hop)
            sampled[hop] = sample_items(pool, args.n_per_hop, args.seed + 100 + hop)

    init_cfg = {"kb": str(data_dir / "kb.txt"), "priors": args.priors,
                "bge_dir": args.bge_dir, "calibrator": args.calibrator}
    tasks = []
    for hop in hops:
        for method in methods:
            for it in sampled[hop]:
                tasks.append((method, it))
    print(f"tasks={len(tasks)} methods={methods} hops={hops}", flush=True)
    t0 = time.time()
    records = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(init_cfg,)) as ex:
        for i, rec in enumerate(ex.map(_run_one, tasks, chunksize=16)):
            records.append(rec)
            if (i + 1) % 1000 == 0:
                print(f"  {i + 1}/{len(tasks)} done in {time.time() - t0:.1f}s", flush=True)

    # write per-method predictions
    by_mh = {}
    for r in records:
        by_mh.setdefault((r["method"], r["hop"]), []).append(r)
    rows = []
    for (method, hop), rs in sorted(by_mh.items()):
        with open(out_dir / "predictions" / f"{args.tag}_{method}_{hop}hop.jsonl", "w", encoding="utf-8") as f:
            for r in rs:
                slim = {k: r[k] for k in ("id", "method", "hop", "question", "gold_path", "pred_path",
                                           "gold_answers", "pred_answers", "abstain", "confidence",
                                           "confidence_raw", "features", "stats")}
                slim.update(r["metrics"])
                f.write(json.dumps(slim, ensure_ascii=False) + "\n")
        agg = aggregate([r["metrics"] for r in rs])
        agg.update({"method": method, "hop": hop})
        rows.append(agg)
        print(f"{args.tag} {method:18s} hop{hop} n={agg['n']:5d} cov={agg['coverage']:.3f} "
              f"f1={agg['set_f1']:.3f} path@1={agg['path_hit']:.3f} mrr={agg['mrr']:.3f} "
              f"abst={agg['abstain']:.3f} ms={agg['latency_ms']:.1f}", flush=True)

    import csv
    out_csv = out_dir / f"results_{args.tag}.csv"
    keys = ["method", "hop", "n", "coverage", "set_f1", "path_hit", "mrr", "path_top3",
            "abstain", "latency_ms", "unique_evals"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in keys})
    with open(out_dir / f"results_{args.tag}.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print("saved", out_csv, "elapsed", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
