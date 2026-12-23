"""Aggregate experiment outputs into paper tables, statistics and diagnostics."""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hypath.calibration import Calibrator, FEATURE_NAMES, ece_score
from hypath.metrics import bootstrap_ci, mcnemar_pvalue
from hypath.semantics import (BASE_RELATIONS, PriorCache, SurfacePrior,
                              adjust_target_probs, infer_hop_prior)

RES = ROOT / "results"
DATA = ROOT / "data" / "metaqa"


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def load_results_csv(name):
    rows = {}
    with open(RES / name, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for k in ("hop", "n"):
                r[k] = int(float(r[k]))
            for k in list(r):
                if k not in ("method", "hop", "n"):
                    try:
                        r[k] = float(r[k])
                    except (TypeError, ValueError):
                        pass
            rows[(r["method"], r["hop"])] = r
    return rows


def main():
    main = load_results_csv("results_main.csv")
    abl = load_results_csv("results_ablation.csv")
    hall = load_results_csv("hallucination_main.csv")
    cal = Calibrator.load(ROOT / "artifacts" / "calibrator.json")

    methods = ["surface_beam", "llm_beam", "mcts", "ga", "astar", "hybrid_no_llm", "hybrid",
               "full_no_calibration", "full"]
    label = {
        "surface_beam": "Surface-Beam", "llm_beam": "LLM-Beam", "mcts": "MCTS",
        "ga": "GA", "astar": "A*", "hybrid_no_llm": "Hybrid w/o LLM", "hybrid": "HyPath (search)",
        "full_no_calibration": "HyPath w/o Calib.", "full": "HyPath (Full)",
    }
    combined = {}
    for m in methods:
        src = main if (m, 1) in main else abl
        if (m, 1) not in src:
            continue
        vals = []
        out = {"method": m, "name": label[m]}
        for hop in (1, 2, 3):
            r = src.get((m, hop))
            if r:
                out[f"cov{hop}"] = r["coverage"]
                out[f"f1_{hop}"] = r["set_f1"]
                out[f"path{hop}"] = r["path_hit"]
                out[f"mrr{hop}"] = r["mrr"]
                out[f"abst{hop}"] = r["abstain"]
                out[f"ms{hop}"] = r["latency_ms"]
                out[f"evals{hop}"] = r["unique_evals"]
                vals.append(r["coverage"])
        out["cov_avg"] = float(np.mean(vals)) if vals else None
        combined[m] = out
    json.dump(combined, open(RES / "table_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    # ---------------- hallucination summary ----------------
    hall_summary = {}
    for (m, hop), r in hall.items():
        hall_summary.setdefault(m, {}).setdefault(hop, {})[(r["kind"] if "kind" in r else "?")] = r
    # load from csv with kind field missing? hallucination csv has no kind; re-read raw predictions instead
    hsum = {}
    for kind in ("masked", "type"):
        for hop in (1, 2, 3):
            for m in ("full", "full_no_evidence", "full_no_calibration", "hybrid"):
                p = RES / "predictions" / f"main_{m}_{kind}_{hop}hop.jsonl"
                if not p.exists():
                    p = RES / "predictions" / f"hallu_main_{m}_{kind}_{hop}hop.jsonl"
                if not p.exists():
                    continue
                rows = load_jsonl(p)
                h = float(np.mean([r["hallucinated"] for r in rows]))
                ab = float(np.mean([r["abstain"] for r in rows]))
                hsum.setdefault(m, {}).setdefault(kind, {})[hop] = {"halluc": h, "abstain": ab}
    for m in hsum:
        for kind in hsum[m]:
            vals = [hsum[m][kind][h]["halluc"] for h in (1, 2, 3) if h in hsum[m][kind]]
            hsum[m][kind]["avg"] = float(np.mean(vals))
        allv = [hsum[m][k][h]["halluc"] for k in ("masked", "type") for h in (1, 2, 3) if h in hsum[m][k]]
        hsum[m]["overall"] = float(np.mean(allv))
    json.dump(hsum, open(RES / "hallucination_summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    # ---------------- ECE / reliability on full system ----------------
    all_y, all_raw, all_cal = [], [], []
    ece_by_hop = {}
    bins = np.linspace(0, 1, 11)
    reliability = {"raw": [], "cal": []}
    for hop in (1, 2, 3):
        rows = load_jsonl(RES / "predictions" / f"main_full_{hop}hop.jsonl")
        y = [1.0 if r["coverage"] >= 1.0 else 0.0 for r in rows]
        raw = [r["confidence_raw"] for r in rows]
        c = [r["confidence"] for r in rows]
        all_y += y; all_raw += raw; all_cal += c
        ece_by_hop[hop] = {"raw": ece_score(y, raw), "cal": ece_score(y, c),
                           "n": len(rows), "answered": float(np.mean([not r["abstain"] for r in rows]))}
    y = np.array(all_y); raw = np.array(all_raw); c = np.array(all_cal)
    for mode, p in (("raw", raw), ("cal", c)):
        for i in range(10):
            m = (p >= bins[i]) & (p <= bins[i + 1] if i == 9 else p < bins[i + 1])
            if m.sum() > 0:
                reliability[mode].append({"bin": i, "lo": float(bins[i]), "hi": float(bins[i + 1]),
                                          "count": int(m.sum()), "conf": float(p[m].mean()),
                                          "acc": float(y[m].mean())})
    ece = {"overall": {"raw": ece_score(y, raw), "cal": ece_score(y, c)},
           "by_hop": ece_by_hop,
           "brier": {"raw": float(np.mean((raw - y) ** 2)), "cal": float(np.mean((c - y) ** 2))},
           "consistency": {"n": int(len(y)), "raw_acc": float(np.mean(raw >= 0.5) * 0 + y.mean())}}
    # selective accuracy for full
    sel = {}
    for hop in (1, 2, 3):
        rows = load_jsonl(RES / "predictions" / f"main_full_{hop}hop.jsonl")
        answered = [r for r in rows if not r["abstain"]]
        sel[hop] = {"answer_rate": len(answered) / len(rows),
                    "selective_acc": float(np.mean([r["coverage"] for r in answered])) if answered else 0.0}
    ece["selective"] = sel
    json.dump({"ece": ece, "reliability": reliability}, open(RES / "calibration_analysis.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    # ---------------- significance tests ----------------
    def load_pred_map(method, hop, tag="main"):
        p = RES / "predictions" / f"{tag}_{method}_{hop}hop.jsonl"
        rows = load_jsonl(p)
        return {r["id"]: r for r in rows}

    sig = []
    for hop in (1, 2, 3):
        base = load_pred_map("full_no_calibration", hop, "ablation")
        for other in ("surface_beam", "llm_beam", "mcts", "ga", "astar", "hybrid_no_llm", "hybrid"):
            cmp = load_pred_map(other, hop, "main")
            ids = [i for i in base if i in cmp]
            a = np.array([base[i]["coverage"] for i in ids])
            b = np.array([cmp[i]["coverage"] for i in ids])
            diff = a - b
            mean, lo, hi = bootstrap_ci(diff, seed=hop)
            sig.append({"hop": hop, "method": "full_no_calibration", "baseline": other,
                        "diff": float(mean), "ci_lo": float(lo), "ci_hi": float(hi),
                        "p_mcnemar": mcnemar_pvalue(a.astype(int), b.astype(int)), "n": len(ids)})
        # evidence effect: full_no_calibration vs hybrid
    json.dump(sig, open(RES / "significance.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    # ---------------- threshold sweep ----------------
    pos = []
    for hop in (1, 2, 3):
        rows = load_jsonl(RES / "predictions" / f"ablation_full_no_calibration_{hop}hop.jsonl")
        for r in rows:
            f = [r["features"][k] for k in FEATURE_NAMES]
            p = float(cal.predict_proba([f])[0])
            pos.append((p, 1.0 if r["coverage"] >= 1.0 else 0.0, hop))
    neg = []
    for kind in ("masked", "type"):
        for hop in (1, 2, 3):
            rows = load_jsonl(RES / "predictions" / f"main_full_no_calibration_{kind}_{hop}hop.jsonl")
            for r in rows:
                f = [r["features"][k] for k in FEATURE_NAMES]
                p = float(cal.predict_proba([f])[0])
                neg.append((p, kind, hop))
    sweep = []
    for t in np.linspace(0.05, 0.95, 19):
        retain = float(np.mean([p >= t for p, _, _ in pos]))
        cov = float(np.mean([p >= t and y == 1 for p, y, _ in pos]))
        hm = float(np.mean([p >= t for p, k, _ in neg if k == "masked"]))
        ht = float(np.mean([p >= t for p, k, _ in neg if k == "type"]))
        sweep.append({"threshold": float(round(t, 3)), "retain": retain, "coverage": cov,
                      "halluc_masked": hm, "halluc_type": ht})
    json.dump(sweep, open(RES / "threshold_sweep.json", "w", encoding="utf-8"), indent=2)

    # ---------------- prior diagnostics on calibration set ----------------
    pri = PriorCache.load(DATA / "llm_priors.json", SurfacePrior())
    calib = []
    for fn in ("calib.jsonl", "calib_3hop.jsonl"):
        p = DATA / fn
        if p.exists():
            calib += load_jsonl(p)
    diag = {"n": len(calib), "by_hop": {}}
    raw_hits = adj_hits = hop_hits = 0
    raw_rr = adj_rr = 0.0
    for hop in (1, 2, 3):
        xs = [x for x in calib if x["hop"] == hop]
        rh = ah = hh = 0
        rrr_ = arr_ = 0.0
        for it in xs:
            gold_base = it["gold_path"][-1].replace("_reverse", "")
            rec = pri.get(it["template"])
            rp = np.asarray(rec["target_probs"], float)
            rp = rp / rp.sum()
            gr = BASE_RELATIONS.index(gold_base)
            r_order = np.argsort(-rp)
            r_rank = int(np.where(r_order == gr)[0][0]) + 1
            rh += int(r_rank == 1); rrr_ += 1.0 / r_rank
            ap = adjust_target_probs(it["template"], rp)
            a_order = np.argsort(-ap)
            a_rank = int(np.where(a_order == gr)[0][0]) + 1
            ah += int(a_rank == 1); arr_ += 1.0 / a_rank
            ph, _ = infer_hop_prior(it["template"], ap)
            hh += int(ph == it["hop"])
        diag["by_hop"][hop] = {"n": len(xs), "llm_top1": rh / len(xs), "fused_top1": ah / len(xs),
                                "llm_mrr": rrr_ / len(xs), "fused_mrr": arr_ / len(xs),
                                "hop_acc": hh / len(xs)}
        raw_hits += rh; adj_hits += ah; hop_hits += hh; raw_rr += rrr_; adj_rr += arr_
    diag.update({"llm_top1": raw_hits / len(calib), "fused_top1": adj_hits / len(calib),
                 "llm_mrr": raw_rr / len(calib), "fused_mrr": adj_rr / len(calib),
                 "hop_acc": hop_hits / len(calib)})
    json.dump(diag, open(RES / "prior_diagnostics.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print("MAIN TABLE")
    for m in methods:
        if m in combined:
            o = combined[m]
            print(f"  {o['name']:18s} cov {o.get('cov1',0):.3f}/{o.get('cov2',0):.3f}/{o.get('cov3',0):.3f} "
                  f"avg {o['cov_avg']:.3f} f1 {o.get('f1_1',0):.3f}/{o.get('f1_2',0):.3f}/{o.get('f1_3',0):.3f}")
    print("HALLUCINATION", json.dumps({m: {k: round(v, 3) if isinstance(v, float) else v for k, v in hsum[m].items() if k in ("avg", "overall")} for m in hsum}, ensure_ascii=False))
    print("ECE", json.dumps(ece, ensure_ascii=False)[:600])
    print("PRIOR DIAG", json.dumps(diag, ensure_ascii=False)[:600])
    print("SIG", json.dumps(sig[:3], ensure_ascii=False))


if __name__ == "__main__":
    main()
