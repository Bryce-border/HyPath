"""End-to-end HyPath-KG inference pipeline and method presets."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .calibration import Calibrator, features_from_result
from .evidence import EvidenceScorer
from .search import (Candidate, QueryState, astar_search, beam_search, ga_search,
                     hybrid_search, mcts_search)
from .semantics import (BASE_INDEX, BASE_RELATIONS, REL_INDEX, REL_TO_BASE, RELATIONS,
                        PriorCache, adjust_target_probs, infer_answer_type,
                        infer_hop_prior, shared_family_from_cues, softmax)


@dataclass
class PipelineConfig:
    name: str = "full"
    use_llm: bool = True
    use_hop_prior: bool = False
    w_llm: float = 0.35
    w_surf: float = 1.0
    w_terminal_bonus: float = 0.9
    w_type: float = 1.7
    surf_temperature: float = 0.55
    hop_weight: float = 0.8
    len_penalty: float = 0.35
    max_hops: int = 3
    top_r: int = 6
    search: str = "hybrid"        # direct | beam | astar | mcts | ga | hybrid
    beam_width: int = 4
    astar_budget: int = 64
    mcts_sims: int = 40
    ga_pop: int = 24
    ga_gen: int = 5
    hybrid_astar: bool = True
    hybrid_mcts: bool = True
    hybrid_ga: bool = True
    use_evidence: bool = True
    evidence_weight: float = 0.5
    evidence_top: int = 10
    use_calibration: bool = True
    seed: int = 0


def make_config(name: str) -> PipelineConfig:
    cfg = PipelineConfig(name=name)
    if name == "surface_beam":
        cfg.use_llm = False
        cfg.w_llm, cfg.w_surf, cfg.w_terminal_bonus = 0.0, 1.0, 0.0
        cfg.search = "beam"
        cfg.beam_width = 5
        cfg.top_r = 5
        cfg.len_penalty = 0.42
        cfg.use_evidence = cfg.use_calibration = False
    elif name == "llm_beam":
        cfg.w_llm, cfg.w_surf, cfg.w_terminal_bonus = 1.0, 0.0, 1.0
        cfg.search = "beam"
        cfg.beam_width = 5
        cfg.top_r = 5
        cfg.use_evidence = cfg.use_calibration = False
    elif name == "astar":
        cfg.search = "astar"
        cfg.astar_budget = 72
        cfg.use_evidence = cfg.use_calibration = False
    elif name == "mcts":
        cfg.search = "mcts"
        cfg.mcts_sims = 48
        cfg.use_evidence = cfg.use_calibration = False
    elif name == "ga":
        cfg.search = "ga"
        cfg.ga_pop, cfg.ga_gen = 24, 6
        cfg.use_evidence = cfg.use_calibration = False
    elif name == "hybrid_no_llm":
        cfg.use_llm = False
        cfg.w_llm, cfg.w_surf, cfg.w_terminal_bonus = 0.0, 1.0, 0.0
        cfg.search = "hybrid"
        cfg.len_penalty = 0.36
        cfg.use_evidence = cfg.use_calibration = False
    elif name == "hybrid":
        cfg.search = "hybrid"
        cfg.use_evidence = cfg.use_calibration = False
    elif name == "full":
        cfg.search = "hybrid"
    elif name == "full_no_llm":
        cfg.use_llm = False
        cfg.w_llm, cfg.w_surf, cfg.w_terminal_bonus = 0.0, 1.0, 0.0
        cfg.len_penalty = 0.36
    elif name == "full_no_evidence":
        cfg.use_evidence = False
    elif name == "full_no_calibration":
        cfg.use_calibration = False
    elif name == "full_no_astar":
        cfg.search = "hybrid"
        cfg.hybrid_astar = False
    elif name == "full_no_mcts":
        cfg.search = "hybrid"
        cfg.hybrid_mcts = False
    elif name == "full_no_ga":
        cfg.search = "hybrid"
        cfg.hybrid_ga = False
    elif name == "llm_direct":
        cfg.search = "direct"
        cfg.top_r = 3
        cfg.use_evidence = cfg.use_calibration = False
    else:
        raise KeyError("unknown config: " + name)
    return cfg


def _entropy(p: np.ndarray) -> float:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
    p = p / p.sum()
    return float(-(p * np.log(p)).sum())


class HyPathPipeline:
    def __init__(self, kg, prior_cache: PriorCache, config: PipelineConfig,
                 evidence_scorer: Optional[EvidenceScorer] = None,
                 calibrator: Optional[Calibrator] = None):
        self.kg = kg
        self.priors = prior_cache
        self.cfg = config
        self.evidence = evidence_scorer
        self.calibrator = calibrator

    # ------------------------------------------------------------------
    def _context(self, template: str):
        cfg = self.cfg
        rec = self.priors.get(template)
        target_p = np.clip(np.asarray(rec["target_probs"], dtype=np.float64), 1e-8, 1.0)
        target_p = adjust_target_probs(template, target_p)
        target_logp = np.log(target_p)
        surf_text = template.replace("<E>", "entity")
        surf_probs = np.clip(self.priors.surface.probs(surf_text, temperature=cfg.surf_temperature), 1e-8, 1.0)
        # centre log-probabilities by subtracting the uniform log-probability, i.e.
        # use log-likelihood ratios so that adding a hop does not pay a constant
        # entropy tax across the 18/9 option vocabularies.
        surf_logp = np.log(surf_probs) + math.log(len(RELATIONS))
        target_logp = target_logp + math.log(len(BASE_RELATIONS))
        llm18 = np.array([target_logp[BASE_INDEX[REL_TO_BASE[i]]] for i in range(len(RELATIONS))], dtype=np.float64)
        if cfg.use_llm:
            # The LLM target-relation prior applies to the *last* relation of a
            # path (via the terminal bonus in QueryState), never to the
            # intermediate hops; intermediate hops are driven by the surface
            # cue prior and the schema/answer-type constraints.
            step_scores = cfg.w_surf * surf_logp
            step_scores = np.tile(step_scores, (cfg.max_hops, 1))
            terminal_bonus = llm18
        else:
            step_scores = cfg.w_surf * surf_logp
            step_scores = np.tile(step_scores, (cfg.max_hops, 1))
            terminal_bonus = None
        _, hop_p = infer_hop_prior(template, target_p)
        hop_logp = np.log(hop_p)
        expected_type = infer_answer_type(template)
        shared_family = shared_family_from_cues(template)
        return step_scores, hop_logp, target_p, surf_probs, hop_p, terminal_bonus, expected_type, shared_family

    @staticmethod
    def _step_distribution(step_scores: np.ndarray) -> np.ndarray:
        probs = []
        for t in range(step_scores.shape[0]):
            probs.append(softmax(step_scores[t]))
        return np.asarray(probs)

    # ------------------------------------------------------------------
    def predict(self, item: Dict, cfg_override: Optional[PipelineConfig] = None) -> Dict:
        cfg = cfg_override or self.cfg
        t0 = time.perf_counter()
        template = item["template"]
        head = item["topic"]
        blocked = frozenset(tuple(x) for x in item.get("blocked", []))
        (step_scores, hop_logp, target_p, surf_probs, hop_p,
         terminal_bonus, expected_type, shared_family) = self._context(template)

        state = QueryState(self.kg, head, step_scores, hop_logp,
                           hop_weight=cfg.hop_weight, len_penalty=cfg.len_penalty,
                           max_hops=cfg.max_hops, blocked=blocked, top_r=cfg.top_r,
                           terminal_bonus=terminal_bonus,
                           w_terminal_bonus=cfg.w_terminal_bonus if cfg.use_llm else 0.0,
                           expected_type=expected_type, w_type=cfg.w_type,
                           shared_family=shared_family)

        stats = {}
        if cfg.search == "direct":
            k = 1
            path = tuple(RELATIONS[int(np.argmax(step_scores[0]))] for t in range(k))
            cands = []
            max_prefix = path
            while max_prefix and not state.ensure_prefix(max_prefix):
                max_prefix = max_prefix[:-1]
            if max_prefix:
                c = state.candidate(max_prefix)
                if c:
                    cands = [c]
            stats = {"expansions": state.n_expansions, "unique_evals": len(cands)}
        elif cfg.search == "beam":
            cands, stats = beam_search(state, width=cfg.beam_width, top_r=cfg.top_r)
        elif cfg.search == "astar":
            cands, stats = astar_search(state, budget=cfg.astar_budget, top_k=20, top_r=cfg.top_r)
        elif cfg.search == "mcts":
            cands, stats = mcts_search(state, simulations=cfg.mcts_sims, top_k=20, seed=cfg.seed, top_r=cfg.top_r)
        elif cfg.search == "ga":
            cands, stats = ga_search(state, pop_size=cfg.ga_pop, generations=cfg.ga_gen, top_k=20, seed=cfg.seed, top_r=cfg.top_r)
        elif cfg.search == "hybrid":
            cands, stats = hybrid_search(state,
                                         astar_budget=cfg.astar_budget, mcts_sims=cfg.mcts_sims,
                                         ga_pop=cfg.ga_pop, ga_gen=cfg.ga_gen, top_k=20,
                                         seed=cfg.seed, top_r=cfg.top_r,
                                         use_astar=cfg.hybrid_astar, use_mcts=cfg.hybrid_mcts,
                                         use_ga=cfg.hybrid_ga)
        else:
            raise ValueError(cfg.search)

        # --------------------------------------------------------------
        # optional evidence reranking
        entries = {}
        for c in cands:
            entries[c.path] = {"path": c.path, "base_score": c.score, "final_score": c.score,
                               "n_answers": c.n_answers, "ev_sim": 0.0, "ev_contrast": 0.0}
        if cfg.use_evidence and self.evidence is not None and entries:
            top_paths = [e["path"] for e in sorted(entries.values(), key=lambda x: -x["base_score"])[: cfg.evidence_top]]
            ev = self.evidence.score(template, top_paths)
            for p, s in ev.items():
                entries[p]["ev_sim"] = s["sim"]
                entries[p]["ev_contrast"] = s["contrast"]
                entries[p]["final_score"] = entries[p]["base_score"] + cfg.evidence_weight * (
                    3.0 * s["contrast"] + 0.5 * s["sim"]
                )
        ranked = sorted(entries.values(), key=lambda x: (x["final_score"], x["base_score"]), reverse=True)
        if not ranked:
            stats["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            return {
                "id": item.get("id"), "hop": item.get("hop"), "question": item.get("question"),
                "template": template, "topic": head, "pred_path": [], "pred_answers": [],
                "gold_answers": item.get("answers", []), "gold_path": item.get("gold_path", []),
                "abstain": True,
                "confidence_raw": 0.0, "confidence": 0.0,
                "features": {k: 0.0 for k in [
                    "top_score", "score_margin", "top_base_score", "ev_sim", "ev_contrast",
                    "hop", "log_answers", "step_entropy", "hop_entropy", "log_candidates",
                    "score_std", "top_step_prob", "type_match"]},
                "candidates": [], "stats": stats,
            }

        top = ranked[0]
        top_path = top["path"]
        if not top_path:
            raise RuntimeError("empty skeleton selected")
        second_score = ranked[1]["final_score"] if len(ranked) > 1 else top["final_score"] - 1.0
        # raw confidence: posterior mass of top candidate among top-8 candidate scores
        pool = ranked[:8]
        sc = np.asarray([e["final_score"] for e in pool], dtype=np.float64)
        sc = sc - sc.max()
        raw_conf = float(np.exp(sc[0]) / np.exp(sc).sum())
        # features
        step_probs = self._step_distribution(step_scores)
        step_ent = float(np.mean([_entropy(step_probs[t]) for t in range(cfg.max_hops)]))
        top_step_prob = float(np.mean([step_probs[t, REL_INDEX[r]] for t, r in enumerate(top_path)]))
        hop_ent = _entropy(hop_p)
        feats = {
            "top_score": float(top["final_score"]),
            "score_margin": float(top["final_score"] - second_score),
            "top_base_score": float(top["base_score"]),
            "ev_sim": float(top["ev_sim"]),
            "ev_contrast": float(top["ev_contrast"]),
            "hop": float(len(top_path)),
            "log_answers": float(math.log1p(top["n_answers"])),
            "step_entropy": step_ent,
            "hop_entropy": hop_ent,
            "log_candidates": float(math.log1p(len(ranked))),
            "score_std": float(np.std([e["final_score"] for e in pool])) if len(pool) > 1 else 0.0,
            "top_step_prob": top_step_prob,
            "type_match": float(self.kg.type_match_fraction(state.get_frontier(top_path) or set(), expected_type))
            if expected_type else 0.0,
        }
        pred_answers = state.all_answers(top_path)
        # calibration / abstention
        conf_cal = None
        abstain = False
        if cfg.use_calibration and self.calibrator is not None:
            feat_vec = features_from_result({"features": feats})
            conf_cal = self.calibrator.predict_one(feat_vec)
            abstain = self.calibrator.should_abstain(conf_cal)
        if abstain:
            final_answers = []
        else:
            final_answers = pred_answers
        stats["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        cand_out = []
        for e in ranked[:8]:
            cand_out.append({
                "path": list(e["path"]),
                "base_score": round(float(e["base_score"]), 4),
                "final_score": round(float(e["final_score"]), 4),
                "n_answers": int(e["n_answers"]),
                "ev_sim": round(float(e["ev_sim"]), 4),
                "ev_contrast": round(float(e["ev_contrast"]), 4),
                "answers_preview": state.all_answers(e["path"])[:8],
            })
        return {
            "id": item.get("id"), "hop": item.get("hop"), "question": item.get("question"),
            "template": template, "topic": head,
            "pred_path": list(top_path), "pred_answers": final_answers,
            "raw_answers": pred_answers,
            "gold_answers": item.get("answers", []), "gold_path": item.get("gold_path", []),
            "abstain": bool(abstain),
            "confidence_raw": round(raw_conf, 4),
            "confidence": round(conf_cal if conf_cal is not None else raw_conf, 4),
            "features": feats,
            "candidates": cand_out,
            "stats": stats,
        }


def evaluate_prediction(pred: Dict) -> Dict:
    gold = set(pred.get("gold_answers") or [])
    got = set(pred.get("pred_answers") or [])
    if not gold:
        return {"coverage": 0.0, "set_f1": 0.0, "path_hit": 0.0, "abstain": pred.get("abstain", False)}
    cov = 1.0 if gold.issubset(got) else 0.0
    tp = len(gold & got)
    prec = tp / len(got) if got else 0.0
    rec = tp / len(gold) if gold else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {"coverage": cov, "set_f1": f1, "precision": prec, "recall": rec,
            "abstain": bool(pred.get("abstain", False))}
