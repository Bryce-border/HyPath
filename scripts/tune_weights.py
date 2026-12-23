"""Grid search over scoring weights on the 600-question calibration split."""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hypath.calibration import FEATURE_NAMES  # noqa: F401
from hypath.evidence import EvidenceScorer
from hypath.kg import KnowledgeGraph
from hypath.pipeline import HyPathPipeline, make_config
from hypath.semantics import PriorCache, SurfacePrior

_STATE = {}


def _init(data_dir: str, priors: str, bge_dir: str):
    _STATE["kg"] = KnowledgeGraph.from_kb_file(Path(data_dir) / "kb.txt")
    _STATE["priors"] = PriorCache.load(priors, SurfacePrior())
    _STATE["ev"] = EvidenceScorer(dense_dir=bge_dir or None)
    _STATE["pipes"] = {}


def _run(task):
    idx, base_name, overrides, item = task
    key = (idx, base_name)
    pipe = _STATE["pipes"].get(key)
    if pipe is None:
        cfg = replace(make_config(base_name), **overrides)
        pipe = HyPathPipeline(_STATE["kg"], _STATE["priors"], cfg, _STATE["ev"], None)
        _STATE["pipes"][key] = pipe
    pred = pipe.predict(item)
    gold = set(item.get("answers") or [])
    cov = 1.0 if gold and gold.issubset(set(pred.get("pred_answers") or [])) else 0.0
    return idx, cov


def build_configs(stage: str):
    cfgs = []
    if stage == "search1":
        for lp in (0.08, 0.22, 0.4):
            for wt in (0.6, 0.9, 1.2):
                for wtype in (1.5, 2.0, 2.5):
                    cfgs.append((f"lp{lp}_wt{wt}_ty{wtype}", "hybrid",
                                 {"len_penalty": lp, "w_terminal_bonus": wt, "w_type": wtype}))
    elif stage == "search2":
        for hw in (0.4, 0.8, 1.2):
            for temp in (0.4, 0.55, 0.75):
                for ws in (0.8, 1.0, 1.2):
                    cfgs.append((f"hw{hw}_T{temp}_ws{ws}", "hybrid",
                                 {"hop_weight": hw, "surf_temperature": temp, "w_surf": ws}))
    elif stage == "evidence":
        for w in (0.0, 0.15, 0.3, 0.5, 0.8):
            cfgs.append((f"ev{w}", "full_no_calibration", {"evidence_weight": w}))
    return cfgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="search1", choices=["search1", "search2", "evidence"])
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--data_dir", default=str(ROOT / "data" / "metaqa"))
    ap.add_argument("--priors", default=str(ROOT / "data" / "metaqa" / "llm_priors.json"))
    ap.add_argument("--bge_dir", default=os.environ.get("HYPATH_BGE_DIR", ""))
    args = ap.parse_args()

    items = [json.loads(l) for l in open(Path(args.data_dir) / "calib.jsonl", encoding="utf-8") if l.strip()][: args.n]
    cfgs = build_configs(args.stage)
    tasks = [(i, base, ov, it) for i, (name, base, ov) in enumerate(cfgs) for it in items]
    print("configs", len(cfgs), "tasks", len(tasks), flush=True)
    sums = [0.0] * len(cfgs)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init,
                             initargs=(args.data_dir, args.priors, args.bge_dir)) as ex:
        for idx, cov in ex.map(_run, tasks, chunksize=8):
            sums[idx] += cov
    res = [(cfgs[i][0], sums[i] / len(items)) for i in range(len(cfgs))]
    res.sort(key=lambda x: -x[1])
    print(f"[{args.stage}] n={len(items)}")
    for name, acc in res:
        print(f"  {name:36s} cov={acc:.4f}")
    out = ROOT / "results" / f"tune_{args.stage}.json"
    out.parent.mkdir(exist_ok=True)
    json.dump([{"config": n, "coverage": a} for n, a in res], open(out, "w"), indent=2)


if __name__ == "__main__":
    main()
