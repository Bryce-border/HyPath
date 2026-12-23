"""Hyper-parameter sensitivity sweep (search scoring and search budget)."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hypath.evidence import EvidenceScorer
from hypath.kg import KnowledgeGraph
from hypath.pipeline import HyPathPipeline, make_config
from hypath.semantics import PriorCache, SurfacePrior

_STATE = {}


def _init(data_dir, priors, bge_dir):
    _STATE["kg"] = KnowledgeGraph.from_kb_file(Path(data_dir) / "kb.txt")
    _STATE["priors"] = PriorCache.load(priors, SurfacePrior())
    _STATE["ev"] = EvidenceScorer(dense_dir=bge_dir or None)
    _STATE["pipes"] = {}


def _run(task):
    idx, overrides, item = task
    pipe = _STATE["pipes"].get(idx)
    if pipe is None:
        cfg = replace(make_config("hybrid"), **overrides)
        pipe = HyPathPipeline(_STATE["kg"], _STATE["priors"], cfg, _STATE["ev"], None)
        _STATE["pipes"][idx] = pipe
    pred = pipe.predict(item)
    gold = set(item.get("answers") or [])
    cov = 1.0 if gold and gold.issubset(set(pred.get("pred_answers") or [])) else 0.0
    stats = pred.get("stats", {})
    return idx, cov, float(stats.get("unique_evals", 0)), float(stats.get("latency_ms", 0))


GRID = {
    "len_penalty": [0.1, 0.22, 0.35, 0.5, 0.7],
    "w_terminal_bonus": [0.3, 0.6, 0.9, 1.2, 1.5],
    "w_type": [1.0, 1.4, 1.7, 2.1, 2.5],
    "hop_weight": [0.3, 0.5, 0.8, 1.0, 1.3],
    "top_r": [3, 4, 6, 8],
    "astar_budget": [8, 16, 24, 48, 64],
    "ga_pop": [8, 16, 24, 32],
    "mcts_sims": [16, 24, 40, 56],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=str(ROOT / "data" / "metaqa"))
    ap.add_argument("--priors", default=str(ROOT / "data" / "metaqa" / "llm_priors.json"))
    ap.add_argument("--bge_dir", default=os.environ.get("HYPATH_BGE_DIR", ""))
    ap.add_argument("--n_per_hop", type=int, default=150)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    items = []
    for hop in (1, 2, 3):
        rows = [json.loads(l) for l in open(Path(args.data_dir) / f"test_{hop}hop.jsonl", encoding="utf-8") if l.strip()]
        items += rows[: args.n_per_hop]
    configs = []
    for param, vals in GRID.items():
        for v in vals:
            configs.append((param, v, {param: v}))
    tasks = [(i, ov, it) for i, (p, v, ov) in enumerate(configs) for it in items]
    print("configs", len(configs), "tasks", len(tasks), flush=True)
    sums = [[0.0, 0.0, 0.0] for _ in configs]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init,
                             initargs=(args.data_dir, args.priors, args.bge_dir)) as ex:
        for idx, cov, ev, ms in ex.map(_run, tasks, chunksize=16):
            sums[idx][0] += cov
            sums[idx][1] += ev
            sums[idx][2] += ms
    rows = []
    for i, (p, v, _) in enumerate(configs):
        rows.append({"param": p, "value": v, "coverage": sums[i][0] / len(items),
                     "unique_evals": sums[i][1] / len(items), "latency_ms": sums[i][2] / len(items)})
        print(f"{p}={v} cov={rows[-1]['coverage']:.3f} evals={rows[-1]['unique_evals']:.1f} ms={rows[-1]['latency_ms']:.1f}", flush=True)
    with open(ROOT / "results" / "sensitivity.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["param", "value", "coverage", "unique_evals", "latency_ms"])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
