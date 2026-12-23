"""Pre-compute template-level LLM semantic priors (Qwen2.5-0.5B-Instruct).

The resulting JSON is shipped with the repository so that all experiments
are reproducible on CPU without loading a large model.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hypath.semantics import LLMPrior, REL_INDEX, RELATIONS


def collect_templates(data_dir: Path):
    templates = []
    for p in sorted(data_dir.glob("*.jsonl")):
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    templates.append(json.loads(line)["template"])
    return list(dict.fromkeys(templates))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=str(ROOT / "data" / "metaqa"))
    ap.add_argument("--model_dir", default="")
    ap.add_argument("--out", default=str(ROOT / "data" / "metaqa" / "llm_priors.json"))
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()

    templates = collect_templates(Path(args.data_dir))
    print("unique templates:", len(templates), flush=True)
    t0 = time.time()
    llm = LLMPrior(args.model_dir, threads=args.threads)
    print("model loaded in", round(time.time() - t0, 1), "s", flush=True)
    priors = llm.score_targets(templates, batch_size=args.batch_size)
    print("scored", len(priors), "templates in", round(time.time() - t0, 1), "s", flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(priors, f, ensure_ascii=False)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
