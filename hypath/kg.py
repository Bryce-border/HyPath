"""Knowledge-graph store for HyPath-KG.

The store keeps both forward and reverse adjacency so that a directed
relation name (``rel`` or ``rel_reverse``) can be traversed uniformly.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple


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


class KnowledgeGraph:
    def __init__(self, triples: Iterable[Tuple[str, str, str]]):
        self.out_fwd: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
        self.in_fwd: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
        self.entities: Set[str] = set()
        self.base_relations: Set[str] = set()
        self._rel_cache: Dict[str, List[str]] = {}
        self._n_triples = 0
        for h, r, t in triples:
            self.out_fwd[h][r].append(t)
            self.in_fwd[t][r].append(h)
            self.entities.add(h)
            self.entities.add(t)
            self.base_relations.add(r)
            self._n_triples += 1

    # ------------------------------------------------------------------
    @classmethod
    def from_kb_file(cls, path: str | Path) -> "KnowledgeGraph":
        triples = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line:
                    continue
                h, r, t = line.split("|")
                triples.append((h, r, t))
        return cls(triples)

    # ------------------------------------------------------------------
    @property
    def n_triples(self) -> int:
        return self._n_triples

    @property
    def n_entities(self) -> int:
        return len(self.entities)

    @property
    def directed_relations(self) -> List[str]:
        rels = []
        for r in sorted(self.base_relations):
            rels.append(r)
            rels.append(r + "_reverse")
        return rels

    # ------------------------------------------------------------------
    def neighbors(self, entity: str, rel: str) -> List[str]:
        key = entity + "\u0001" + rel
        cached = self._rel_cache.get(key)
        if cached is not None:
            return cached
        if rel.endswith("_reverse"):
            base = rel[:-8]
            res = self.in_fwd.get(entity, {}).get(base, [])
        else:
            res = self.out_fwd.get(entity, {}).get(rel, [])
        self._rel_cache[key] = res
        return res

    def available_relations(self, entity: str) -> List[str]:
        rels: Set[str] = set()
        for r, ts in self.out_fwd.get(entity, {}).items():
            if ts:
                rels.add(r)
        for r, hs in self.in_fwd.get(entity, {}).items():
            if hs:
                rels.add(r + "_reverse")
        return sorted(rels)

    # ------------------------------------------------------------------
    def step(self, frontier: Set[str], rel: str, blocked: Optional[Set[Tuple[str, str]]] = None) -> Set[str]:
        """Advance a frontier set through one directed relation.

        ``blocked`` contains ``(entity, directed_relation)`` pairs that are
        suppressed for this query (used to build evidence-masked
        unanswerable examples).
        """
        nxt: Set[str] = set()
        if blocked:
            for e in frontier:
                if (e, rel) in blocked:
                    continue
                nxt.update(self.neighbors(e, rel))
        else:
            for e in frontier:
                nxt.update(self.neighbors(e, rel))
        return nxt

    def traverse(self, head: str, rels: Sequence[str], blocked: Optional[Set[Tuple[str, str]]] = None) -> Optional[List[Set[str]]]:
        """Return the frontier after each hop, or ``None`` if any hop is empty."""
        frontier: Set[str] = {head}
        frontiers: List[Set[str]] = []
        for r in rels:
            frontier = self.step(frontier, r, blocked)
            if not frontier:
                return None
            frontiers.append(frontier)
        return frontiers

    def answers(self, head: str, rels: Sequence[str], blocked: Optional[Set[Tuple[str, str]]] = None) -> List[str]:
        fr = self.traverse(head, rels, blocked)
        if fr is None:
            return []
        return sorted(fr[-1])

    # ------------------------------------------------------------------
    def infer_entity_types(self) -> Dict[str, Set[str]]:
        """Infer coarse entity types from the roles they play in triples."""
        if getattr(self, "_entity_types", None) is not None:
            return self._entity_types
        from collections import Counter

        votes: Dict[str, Counter] = defaultdict(Counter)
        for h, rels in self.out_fwd.items():
            for r, ts in rels.items():
                st, ot = REL_TYPES.get(r, (None, None))
                if st is None:
                    continue
                votes[h][st] += len(ts)
                for t in ts:
                    votes[t][ot] += 1
        types: Dict[str, Set[str]] = {}
        for e, cnt in votes.items():
            mx = max(cnt.values())
            types[e] = {t for t, c in cnt.items() if c >= 0.25 * mx}
        self._entity_types = types
        return types

    def type_match_fraction(self, frontier: Set[str], expected_type: Optional[str],
                            types: Optional[Dict[str, Set[str]]] = None) -> float:
        if not expected_type or not frontier:
            return 0.0
        if types is None:
            types = self.infer_entity_types()
        hit = sum(1 for e in frontier if expected_type in types.get(e, set()))
        return hit / len(frontier)

    # ------------------------------------------------------------------
    def describe(self) -> dict:
        return {
            "triples": self.n_triples,
            "entities": self.n_entities,
            "base_relations": len(self.base_relations),
            "directed_relations": len(self.directed_relations),
        }


def load_jsonl(path: str | Path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)
