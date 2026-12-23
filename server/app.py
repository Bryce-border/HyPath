"""FastAPI backend for the HyPath-KG interactive reasoning console."""
from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from hypath.calibration import Calibrator
from hypath.evidence import EvidenceScorer
from hypath.kg import KnowledgeGraph
from hypath.pipeline import HyPathPipeline, make_config
from hypath.semantics import (BASE_RELATIONS, RELATIONS, REL_GLOSS, PriorCache,
                              SurfacePrior, adjust_target_probs)

DATA_DIR = Path(os.environ.get("HYPATH_DATA_DIR", ROOT / "data" / "metaqa"))
ARTIFACT_DIR = Path(os.environ.get("HYPATH_ARTIFACT_DIR", ROOT / "artifacts"))
LLM_DIR = os.environ.get("HYPATH_LLM_DIR", str(ROOT / "models" / "Qwen2.5-1.5B-Instruct"))
BGE_DIR = os.environ.get("HYPATH_BGE_DIR", str(ROOT / "models" / "bge-small-en-v1.5"))
ONLINE_LLM = os.environ.get("HYPATH_ONLINE_LLM", "1") == "1"
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="HyPath-KG", version="1.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

STATE: Dict = {}


def _load_state():
    if STATE:
        return STATE
    kg = KnowledgeGraph.from_kb_file(DATA_DIR / "kb.txt")
    priors_path = DATA_DIR / "llm_priors.json"
    priors = PriorCache.load(priors_path, SurfacePrior(), LLM_DIR, allow_llm=False)
    evidence = EvidenceScorer(dense_dir=BGE_DIR if Path(BGE_DIR).exists() else None)
    cal_path = ARTIFACT_DIR / "calibrator.json"
    calibrator = Calibrator.load(cal_path) if cal_path.exists() else None
    examples = []
    ex_path = ROOT / "data" / "demo_examples.json"
    if ex_path.exists():
        examples = json.loads(ex_path.read_text(encoding="utf-8"))
    STATE.update({
        "kg": kg, "priors": priors, "evidence": evidence, "calibrator": calibrator,
        "examples": examples, "pipes": {}, "llm_started": False, "llm_status": "disabled",
        "entity_lower": {e.lower(): e for e in kg.entities},
    })
    return STATE


class LLMBackground:
    """Lazy, non-blocking loader for the online LLM prior model."""

    def __init__(self):
        self.thread = None
        self.lock = threading.Lock()

    def start(self):
        st = _load_state()
        if not ONLINE_LLM or st["llm_started"]:
            return
        st["llm_started"] = True
        st["llm_status"] = "loading"
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        st = _load_state()
        try:
            if not Path(LLM_DIR).exists():
                st["llm_status"] = "unavailable"
                return
            from hypath.semantics import LLMPrior
            t0 = time.time()
            llm = LLMPrior(LLM_DIR)
            st["priors"].llm = llm
            st["llm_status"] = f"ready ({time.time() - t0:.1f}s)"
        except Exception as exc:  # pragma: no cover
            st["llm_status"] = f"error: {exc}"


LLM_BG = LLMBackground()


@app.on_event("startup")
def _startup():
    _load_state()
    LLM_BG.start()


def _pipe(mode: str) -> HyPathPipeline:
    st = _load_state()
    name = {"full": "full", "no_evidence": "full_no_evidence",
            "no_calibration": "full_no_calibration", "hybrid": "hybrid"}.get(mode, "full")
    pipe = st["pipes"].get(name)
    if pipe is None:
        cfg = make_config(name)
        if cfg.use_calibration and st["calibrator"] is None:
            cfg.use_calibration = False
        pipe = HyPathPipeline(st["kg"], st["priors"], cfg, st["evidence"], st["calibrator"])
        st["pipes"][name] = pipe
    return pipe


def _link_question(question: str):
    """Resolve the topic entity (bracketed or longest KG entity mention)."""
    st = _load_state()
    kg: KnowledgeGraph = st["kg"]
    m = re.search(r"\[(.+?)\]", question)
    if m:
        raw = m.group(1).strip()
        topic = raw if raw in kg.entities else st["entity_lower"].get(raw.lower())
        if topic is None:
            raise HTTPException(status_code=400, detail=f"实体 “{raw}” 不在知识图谱中")
        template = re.sub(r"\[(.+?)\]", "<E>", question, count=1)
        text = re.sub(r"\[(.+?)\]", r"\1", question, count=1)
        return topic, template, text
    qlow = question.lower()
    best = None
    for low, canonical in st["entity_lower"].items():
        if len(low) >= 3 and low in qlow:
            if best is None or len(low) > len(best[0]):
                best = (low, canonical)
    if best is None:
        raise HTTPException(status_code=400, detail="未能识别主题实体，请用方括号标注，例如 who directed [United 93]")
    low, canonical = best
    idx = qlow.find(low)
    original = question[idx: idx + len(low)]
    template = question[:idx] + "<E>" + question[idx + len(low):]
    return canonical, template, question.replace(original, canonical, 1)


def _reconstruct_paths(kg: KnowledgeGraph, head: str, rels: List[str], blocked: set, targets: List[str]):
    frontier = {head}
    parents = []
    for r in rels:
        par = {}
        nxt = set()
        for e in frontier:
            if (e, r) in blocked:
                continue
            for nb in kg.neighbors(e, r):
                if nb not in par:
                    par[nb] = e
                nxt.add(nb)
        parents.append(par)
        frontier = nxt
        if not frontier:
            break
    paths = []
    seen = set()
    if not targets and frontier:
        targets = sorted(frontier)[:3]
    for t in targets:
        if t not in frontier:
            continue
        seq = [t]
        cur = t
        ok = True
        for par in reversed(parents):
            if cur not in par:
                ok = False
                break
            cur = par[cur]
            seq.append(cur)
        if not ok or seq[-1] != head:
            continue
        seq.reverse()
        key = tuple(seq)
        if key in seen:
            continue
        seen.add(key)
        paths.append(seq)
    return paths


def _prior_top(template: str, k: int = 9):
    st = _load_state()
    if template in st["priors"].llm_priors:
        source = "cache"
    elif st["priors"].llm is not None:
        source = "llm"
    else:
        source = "surface"
    rec = st["priors"].get(template)
    p_raw = rec.get("target_probs", [1.0 / len(BASE_RELATIONS)] * len(BASE_RELATIONS))
    p = adjust_target_probs(template, p_raw)
    order = sorted(range(len(BASE_RELATIONS)), key=lambda i: -p[i])[:k]
    out = [{"relation": BASE_RELATIONS[i], "prob": round(float(p[i]), 4)} for i in order]
    return out, source, BASE_RELATIONS[order[0]]


class QueryRequest(BaseModel):
    question: str
    mode: str = "full"
    example_id: Optional[str] = None


@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/status")
def status():
    st = _load_state()
    kg: KnowledgeGraph = st["kg"]
    priors = st["priors"]
    cal = st["calibrator"]
    cal_enabled = cal is not None
    return {
        "name": "HyPath-KG",
        "kb": kg.describe(),
        "evidence": st["evidence"].name,
        "llm_templates": len(priors.llm_priors),
        "llm_status": st["llm_status"],
        "llm_dir": LLM_DIR if Path(LLM_DIR).exists() else None,
        "calibrated": cal is not None,
        "threshold": round(cal.threshold, 4) if cal_enabled else None,
        "calibration_enabled": cal_enabled,
        "calib_train": cal.n_train if cal else None,
        "examples": len(st["examples"]),
    }


@app.get("/api/examples")
def examples():
    return _load_state()["examples"]


@app.post("/api/query")
def query(req: QueryRequest):
    st = _load_state()
    t0 = time.perf_counter()
    item = None
    # resolve from stored example when possible so that gold labels/blocks travel with it
    for ex in st["examples"]:
        if req.example_id and ex.get("id") == req.example_id:
            item = dict(ex)
            break
    if item is None:
        topic, template, text = _link_question(req.question.strip())
        item = {"id": "adhoc", "hop": None, "question": text, "template": template,
                "topic": topic, "answers": [], "gold_path": [], "blocked": []}
    else:
        item["question"] = item.get("question", item.get("display_question", req.question))
    # if the user edited the question text, re-link
    if req.question.strip() and req.example_id is None:
        topic, template, text = _link_question(req.question.strip())
        item.update({"topic": topic, "template": template, "question": text})

    pipe = _pipe(req.mode)
    # make sure a prior exists for ad-hoc templates
    prior_top, source, target_type = _prior_top(item["template"])
    if source == "surface" and req.example_id is None and ONLINE_LLM and Path(LLM_DIR).exists() and st["priors"].llm is None:
        LLM_BG.start()

    pred = pipe.predict(item)
    kg: KnowledgeGraph = st["kg"]
    blocked = set(tuple(x) for x in item.get("blocked", []))
    pred_targets = pred.get("pred_answers", [])[:3]
    entity_paths = _reconstruct_paths(kg, item["topic"], pred["pred_path"], blocked, pred_targets)
    candidates = pred.get("candidates", [])[:8]
    for c in candidates:
        c["entity_paths"] = _reconstruct_paths(kg, item["topic"], c["path"], blocked,
                                               c.get("answers_preview", [])[:2])
    # also reconstruct for top alternate candidate if different
    if not entity_paths and pred.get("pred_path"):
        entity_paths = _reconstruct_paths(kg, item["topic"], pred["pred_path"], blocked, [])
    steps = []
    for i, r in enumerate(pred["pred_path"]):
        steps.append({"index": i + 1, "relation": r, "gloss": REL_GLOSS.get(r, r)})
    features = pred.get("features", {})
    cal = st["calibrator"]
    cal_enabled = bool(pipe.cfg.use_calibration and cal is not None)
    resp = {
        "question": req.question or item.get("display_question", item["question"]),
        "topic": item["topic"],
        "template": item["template"],
        "mode": req.mode,
        "status": "abstained" if pred.get("abstain") else "answered",
        "abstain": bool(pred.get("abstain")),
        "pred_path": pred["pred_path"],
        "steps": steps,
        "answers": pred.get("pred_answers", [])[:40],
        "answer_count": len(pred.get("raw_answers", pred.get("pred_answers", []))),
        "entity_paths": entity_paths,
        "candidates": candidates,
        "confidence": pred.get("confidence"),
        "confidence_raw": pred.get("confidence_raw"),
        "threshold": round(cal.threshold, 4) if cal_enabled else None,
        "calibration_enabled": cal_enabled,
        "features": features,
        "stats": pred.get("stats", {}),
        "prior_top": prior_top,
        "target_type": target_type,
        "prior_source": source,
        "llm_status": st["llm_status"],
        "gold_answers": item.get("answers", []),
        "gold_path": item.get("gold_path", []),
        "is_example": bool(req.example_id),
        "is_unanswerable": bool(item.get("unanswerable_type")),
        "evidence_name": st["evidence"].name,
        "threshold_available": cal_enabled,
        "server_ms": round((time.perf_counter() - t0) * 1000, 1),
    }
    return resp


@app.get("/api/health")
def health():
    return {"ok": True}
