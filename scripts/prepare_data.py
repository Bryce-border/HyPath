"""Build the MetaQA evaluation splits used by HyPath-KG.

Inputs (raw MetaQA files, see data/README.md for provenance):
  --raw_dir/kb.txt
  --raw_dir/qa_train_1hop_path.txt     (official 1-hop train split)
  --raw_dir/qa_train_2hop_path.txt     (official 2-hop train split)
  --raw_dir/qa_test_3hop_full_path.txt (official 3-hop test split)

Outputs are written to --out_dir as JSONL files.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

TOPIC_RE = re.compile(r"\[(.+?)\]")

# relation -> (subject type, object type), derived from the MetaQA schema
REL_TYPES = {
    "directed_by": ("movie", "person"),
    "written_by": ("movie", "person"),
    "starred_actors": ("movie", "person"),
    "release_year": ("movie", "year"),
    "in_language": ("movie", "language"),
    "has_tags": ("movie", "tag"),
    "has_genre": ("movie", "genre"),
    "has_imdb_votes": ("movie", "votes"),
    "has_imdb_rating": ("movie", "rating"),
}


def read_rows(path: Path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            q, a, p = line.split("\t")
            rows.append((q, a, p))
    return rows


def parse_row(q: str, a: str, p: str, qid: str, hop: int):
    m = TOPIC_RE.search(q)
    if not m:
        raise ValueError("no topic marker: " + q)
    topic = m.group(1)
    template = TOPIC_RE.sub("<E>", q)
    text = TOPIC_RE.sub(r"\1", q)
    return {
        "id": qid,
        "hop": hop,
        "question": text,
        "template": template,
        "topic": topic,
        "answers": [x for x in a.split("|") if x],
        "gold_path": p.split("|"),
    }


def entity_types(kb_path: Path):
    """Infer a coarse entity type from relation roles (majority vote)."""
    votes = defaultdict(Counter)
    with open(kb_path, "r", encoding="utf-8") as f:
        for line in f:
            h, r, t = line.rstrip("\n").split("|")
            st, ot = REL_TYPES[r]
            votes[h][st] += 1
            votes[t][ot] += 1
    etype = {}
    for e, c in votes.items():
        etype[e] = c.most_common(1)[0][0]
    return etype


def make_unanswerable_masked(items, hop: int):
    out = []
    for it in items:
        rel = it["gold_path"][0]
        rec = dict(it)
        rec["id"] = it["id"].replace(f"hop{hop}_", f"unans_mask{hop}_")
        rec["answers"] = []
        rec["unanswerable_type"] = "masked_evidence"
        rec["base_id"] = it["id"]
        rec["blocked"] = [[it["topic"], rel]]
        out.append(rec)
    return out


def build_raw_index(kb_path: Path):
    out_map = defaultdict(lambda: defaultdict(set))
    in_map = defaultdict(lambda: defaultdict(set))
    with open(kb_path, "r", encoding="utf-8") as f:
        for line in f:
            h, r, t = line.rstrip("\n").split("|")
            out_map[h][r].add(t)
            in_map[t][r].add(h)

    def traverse(head, rels):
        cur = {head}
        for rel in rels:
            nxt = set()
            if rel.endswith("_reverse"):
                base = rel[:-8]
                for e in cur:
                    nxt |= in_map[e].get(base, set())
            else:
                for e in cur:
                    nxt |= out_map[e].get(rel, set())
            cur = nxt
            if not cur:
                return set()
        return cur

    return traverse


def make_unanswerable_type(items, hop: int, etype, rng: random.Random, traverse_fn, n_target: int):
    pools = defaultdict(list)
    for e, t in etype.items():
        if 2 <= len(e) <= 28 and not any(ch in e for ch in "|[]\t"):
            pools[t].append(e)
    for t in pools:
        pools[t].sort()

    out = []
    for it in items:
        if len(out) >= n_target:
            break
        head = it["topic"]
        htype = etype.get(head, "movie")
        candidate_types = [t for t in ("language", "genre", "year", "tag", "rating", "person") if t != htype]
        for _ in range(30):
            t = rng.choice(candidate_types)
            e = rng.choice(pools[t])
            if e == head or e in it["answers"]:
                continue
            # the replacement must make the original relation path impossible
            if traverse_fn(e, it["gold_path"]):
                continue
            rec = dict(it)
            rec["id"] = f"unans_type{hop}_{len(out):04d}"
            rec["question"] = it["question"].replace(head, e)
            rec["topic"] = e
            rec["original_topic"] = head
            rec["answers"] = []
            rec["unanswerable_type"] = "type_mismatch"
            rec["base_id"] = it["id"]
            out.append(rec)
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", default="data/raw_metaqa")
    ap.add_argument("--out_dir", default="data/metaqa")
    ap.add_argument("--n_1hop_test", type=int, default=9947)
    ap.add_argument("--n_2hop_test", type=int, default=14872)
    ap.add_argument("--n_calib", type=int, default=300)
    ap.add_argument("--n_unans_each", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw = Path(args.raw_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    # ---- knowledge base
    kb_src = raw / "kb.txt"
    (out / "kb.txt").write_bytes(kb_src.read_bytes())
    etype = entity_types(kb_src)
    traverse_raw = build_raw_index(kb_src)

    stats = {}
    calib_all = []
    unans_pools = {}
    test_counts = {}

    for hop, fname, n_test in (
        (1, "qa_train_1hop_path.txt", args.n_1hop_test),
        (2, "qa_train_2hop_path.txt", args.n_2hop_test),
    ):
        rows = read_rows(raw / fname)
        rng.shuffle(rows)
        test_rows = rows[:n_test]
        calib_rows = rows[n_test:n_test + args.n_calib]
        unans_rows = rows[n_test + args.n_calib:n_test + args.n_calib + args.n_unans_each * 3]
        test_items = [parse_row(q, a, p, f"hop{hop}_{i:06d}", hop) for i, (q, a, p) in enumerate(test_rows)]
        calib_items = [parse_row(q, a, p, f"calib{hop}_{i:04d}", hop) for i, (q, a, p) in enumerate(calib_rows)]
        unans_items = [parse_row(q, a, p, f"unansbase{hop}_{i:04d}", hop) for i, (q, a, p) in enumerate(unans_rows)]
        calib_all.extend(calib_items)
        unans_pools[hop] = unans_items

        with open(out / f"test_{hop}hop.jsonl", "w", encoding="utf-8") as f:
            for it in test_items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        test_counts[hop] = len(test_items)

    # ---- 3-hop official test
    rows3 = read_rows(raw / "qa_test_3hop_full_path.txt")
    test3 = [parse_row(q, a, p, f"hop3_{i:06d}", 3) for i, (q, a, p) in enumerate(rows3)]
    with open(out / "test_3hop.jsonl", "w", encoding="utf-8") as f:
        for it in test3:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    test_counts[3] = len(test3)
    rng.shuffle(test3)
    unans_pools[3] = [dict(it, id=it["id"].replace("hop3_", "unansbase3_")) for it in test3[: args.n_unans_each * 3]]

    # ---- calibration set (600 examples from 1/2-hop official train splits)
    rng.shuffle(calib_all)
    with open(out / "calib.jsonl", "w", encoding="utf-8") as f:
        for it in calib_all:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    # ---- unanswerable sets
    unans_stats = {}
    for hop in (1, 2, 3):
        base = unans_pools[hop][: args.n_unans_each * 3]
        masked = make_unanswerable_masked(base[: args.n_unans_each], hop)
        typed = make_unanswerable_type(base[args.n_unans_each:], hop, etype, rng, traverse_raw, args.n_unans_each)
        for name, items in (("masked", masked), ("type", typed)):
            with open(out / f"unans_{name}_{hop}hop.jsonl", "w", encoding="utf-8") as f:
                for it in items:
                    f.write(json.dumps(it, ensure_ascii=False) + "\n")
        unans_stats[hop] = {"masked": len(masked), "type_mismatch": len(typed)}

    # ---- statistics
    for hop in (1, 2, 3):
        items = [json.loads(l) for l in open(out / f"test_{hop}hop.jsonl", encoding="utf-8")]
        paths = Counter("|".join(it["gold_path"]) for it in items)
        templates = Counter(it["template"] for it in items)
        multi = sum(1 for it in items if len(it["answers"]) > 1)
        answers = sum(len(it["answers"]) for it in items)
        stats[f"test_{hop}hop"] = {
            "questions": len(items),
            "unique_templates": len(templates),
            "unique_gold_paths": len(paths),
            "multi_answer_pct": round(100 * multi / len(items), 1),
            "avg_answers": round(answers / len(items), 2),
            "top_paths": [[p, c] for p, c in paths.most_common(8)],
        }
    stats["calib"] = len(calib_all)
    stats["unanswerable"] = unans_stats
    stats["kb"] = {"triples": 134741, "entities": len(etype), "base_relations": len(REL_TYPES)}
    with open(out / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2)[:2000])


if __name__ == "__main__":
    main()
