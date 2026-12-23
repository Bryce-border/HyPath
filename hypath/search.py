"""Relation-skeleton search algorithms for HyPath-KG.

All algorithms share a ``QueryState`` that performs exact entity propagation
(set-based traversal) for every relation prefix and caches the resulting
frontier.  A prefix is a tuple of directed relation names (length <= 3).
"""
from __future__ import annotations

import heapq
import math
import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .semantics import RELATIONS, REL_INDEX, softmax


@dataclass
class Candidate:
    path: Tuple[str, ...]
    score: float
    n_answers: int = 0

    def to_dict(self):
        return {"path": list(self.path), "score": float(self.score), "n_answers": int(self.n_answers)}


class QueryState:
    """Shared traversal / scoring state for one query."""

    def __init__(self, kg, head: str, step_scores: np.ndarray, hop_logp: np.ndarray,
                 hop_weight: float = 0.0, len_penalty: float = 0.35, max_hops: int = 3,
                 blocked: Optional[Set[Tuple[str, str]]] = None, top_r: int = 6,
                 terminal_bonus: Optional[np.ndarray] = None, w_terminal_bonus: float = 0.0,
                 expected_type: Optional[str] = None, w_type: float = 0.0,
                 shared_family: Optional[str] = None, w_pair: float = 0.55, w_shared: float = 1.1):
        self.kg = kg
        self.head = head
        self.step_scores = np.asarray(step_scores, dtype=np.float64)  # (max_hops, 18)
        self.hop_logp = np.asarray(hop_logp, dtype=np.float64)
        self.hop_weight = hop_weight
        self.len_penalty = len_penalty
        self.max_hops = max_hops
        self.blocked = blocked or set()
        self.top_r = top_r
        self.terminal_bonus = None if terminal_bonus is None else np.asarray(terminal_bonus, dtype=np.float64)
        self.w_terminal_bonus = w_terminal_bonus
        self.expected_type = expected_type
        self.w_type = w_type
        self.shared_family = shared_family
        self.w_pair = w_pair
        self.w_shared = w_shared
        self.frontiers: Dict[Tuple[str, ...], Set[str]] = {(): {head}}
        self.terminal_cache: Dict[Tuple[str, ...], float] = {}
        self.failed: Set[Tuple[str, ...]] = set()
        self.n_expansions = 0
        self.n_unique_evals = 0
        self.n_traversals = 0
        self._rel_order = [np.argsort(-self.step_scores[d]) for d in range(max_hops)]

    # ------------------------------------------------------------------
    def terminal_score(self, prefix: Tuple[str, ...]) -> float:
        v = self.terminal_cache.get(prefix)
        if v is not None:
            return v
        k = len(prefix)
        if k == 0:
            return -1e9
        s = 0.0
        for t, r in enumerate(prefix):
            s += float(self.step_scores[t, REL_INDEX[r]])
        s += self.hop_weight * float(self.hop_logp[k - 1])
        s -= self.len_penalty * (k - 1)
        if self.terminal_bonus is not None and self.w_terminal_bonus:
            s += self.w_terminal_bonus * float(self.terminal_bonus[REL_INDEX[prefix[-1]]])
        if self.expected_type and self.w_type:
            fr = self.get_frontier(prefix)
            if fr:
                frac = self.kg.type_match_fraction(fr, self.expected_type)
                # reward frontiers dominated by the expected answer type and
                # penalise type-incompatible endpoints (the 0.45 pivot makes a
                # fully compatible frontier worth about +1.1 and a mismatched
                # frontier about -0.9 at the default weight of 2.0)
                s += self.w_type * (frac - 0.45)
        if k >= 2:
            r1, r2 = prefix[0], prefix[1]
            rev1 = r1[:-8] if r1.endswith("_reverse") else r1 + "_reverse"
            b1 = r1[:-8] if r1.endswith("_reverse") else r1
            if r2 == rev1:
                s += self.w_pair
                if self.shared_family and b1 == self.shared_family:
                    s += self.w_shared
            elif k >= 3:
                # three-hop paths that do not go out-and-back on the first two
                # steps are rarely coherent in the movie KG schema
                s -= 0.5 * self.w_pair
            if self.shared_family and b1 != self.shared_family:
                # the question explicitly shares an intermediate family (e.g.
                # "share actors"); a path starting with another family is
                # unlikely to answer it and should not receive high confidence
                s -= 0.6 * self.w_shared
        self.terminal_cache[prefix] = s
        return s

    def get_frontier(self, prefix: Tuple[str, ...]) -> Optional[Set[str]]:
        if prefix in self.frontiers:
            return self.frontiers[prefix]
        if prefix in self.failed:
            return None
        if not prefix:
            return {self.head}
        parent = prefix[:-1]
        pfront = self.get_frontier(parent)
        if pfront is None:
            self.failed.add(prefix)
            return None
        nxt = self.kg.step(pfront, prefix[-1], self.blocked)
        self.n_traversals += 1
        if not nxt:
            self.failed.add(prefix)
            return None
        self.frontiers[prefix] = nxt
        return nxt

    def feasible_children(self, prefix: Tuple[str, ...], top_r: Optional[int] = None,
                          allowed: Optional[Sequence[int]] = None) -> List[Tuple[str, Tuple[str, ...], Set[str], float]]:
        depth = len(prefix)
        if depth >= self.max_hops:
            return []
        pfront = self.get_frontier(prefix)
        if pfront is None:
            return []
        top_r = top_r or self.top_r
        order = self._rel_order[depth]
        if allowed is not None:
            order = [i for i in order if i in allowed]
        out = []
        for ri in order:
            r = RELATIONS[int(ri)]
            nxt = self.kg.step(pfront, r, self.blocked)
            if not nxt:
                continue
            child = prefix + (r,)
            # note: if this prefix was already created, reuse the stored frontier
            self.frontiers.setdefault(child, nxt)
            out.append((r, child, nxt, float(self.step_scores[depth, int(ri)])))
            if len(out) >= top_r:
                break
        self.n_expansions += 1
        return out

    def ensure_prefix(self, prefix: Tuple[str, ...]) -> bool:
        if prefix in self.failed:
            return False
        if prefix in self.frontiers:
            return True
        if self.get_frontier(prefix) is not None:
            return True
        return False

    def candidate(self, prefix: Tuple[str, ...]) -> Optional[Candidate]:
        if not prefix:
            return None
        fr = self.get_frontier(prefix)
        if fr is None:
            return None
        self.n_unique_evals += 1
        return Candidate(path=prefix, score=self.terminal_score(prefix), n_answers=len(fr))

    def all_answers(self, prefix: Tuple[str, ...]) -> List[str]:
        fr = self.get_frontier(prefix)
        if fr is None:
            return []
        return sorted(fr)

    def sample_skeleton(self, rng: random.Random, temperature: float = 0.7, top_r: Optional[int] = None) -> Tuple[str, ...]:
        top_r = top_r or self.top_r
        probs = np.exp(softmax(self.hop_logp))
        probs = probs / probs.sum()
        k = int(rng.choices(range(1, self.max_hops + 1), weights=probs, k=1)[0])
        prefix: Tuple[str, ...] = ()
        for d in range(k):
            pfront = self.get_frontier(prefix)
            if pfront is None:
                break
            cand = self.feasible_children(prefix, top_r=top_r)
            if not cand:
                break
            weights = softmax(np.array([c[3] for c in cand]) / temperature)
            choice = cand[int(rng.choices(range(len(cand)), weights=weights, k=1)[0])]
            prefix = choice[1]
        return prefix


# ---------------------------------------------------------------------------
def beam_search(state: QueryState, width: int = 4, top_r: Optional[int] = None) -> Tuple[List[Candidate], dict]:
    """Beam search over relation prefixes; returns best terminal candidates."""
    cands: Dict[Tuple[str, ...], Candidate] = {}
    root = ()
    frontier = [root]
    for depth in range(state.max_hops):
        nxt_nodes = []
        for prefix in frontier:
            for _, child, _, _ in state.feasible_children(prefix, top_r=top_r):
                nxt_nodes.append(child)
                c = state.candidate(child)
                if c is not None:
                    cands[child] = c
        if not nxt_nodes:
            break
        # keep the best prefixes under the current accumulated score
        nxt_nodes = sorted(set(nxt_nodes), key=lambda p: _prefix_score(state, p), reverse=True)[:width]
        frontier = nxt_nodes
    ranked = sorted(cands.values(), key=lambda c: c.score, reverse=True)
    return ranked, {"expansions": state.n_expansions, "unique_evals": len(cands)}


def _prefix_score(state: QueryState, prefix: Tuple[str, ...]) -> float:
    return sum(float(state.step_scores[t, REL_INDEX[r]]) for t, r in enumerate(prefix)) - state.len_penalty * (len(prefix) - 1)


# ---------------------------------------------------------------------------
def astar_search(state: QueryState, budget: int = 80, top_k: int = 8,
                 top_r: Optional[int] = None) -> Tuple[List[Candidate], dict]:
    """A*-style best-first search with an optimistic semantic heuristic.

    Node priority is ``g + h`` with ``g`` the accumulated step score and
    ``h`` the optimistic sum of the best remaining step scores.  Every popped
    prefix is a valid terminal skeleton; search stops after ``budget``
    expansions or when the queue is exhausted.
    """
    max_hops = state.max_hops
    # optimistic suffix values
    best_step = state.step_scores.max(axis=1)  # (H,)
    suffix = [0.0] * (max_hops + 1)
    for d in range(max_hops - 1, -1, -1):
        suffix[d] = suffix[d + 1] + float(best_step[d])

    root = ()
    h0 = suffix[0]
    pq = [(-h0, 0, root)]
    counter = 1
    popped: Dict[Tuple[str, ...], Candidate] = {}
    closed: Set[Tuple[str, ...]] = set()
    while pq and len(closed) < budget:
        neg_f, _, prefix = heapq.heappop(pq)
        if prefix in closed:
            continue
        if not state.ensure_prefix(prefix):
            continue
        closed.add(prefix)
        c = state.candidate(prefix)
        if c is not None:
            popped[prefix] = c
        depth = len(prefix)
        if depth >= max_hops:
            continue
        g = sum(float(state.step_scores[t, REL_INDEX[r]]) for t, r in enumerate(prefix))
        for _, child, _, sc in state.feasible_children(prefix, top_r=top_r):
            if child in closed:
                continue
            g_child = g + sc
            h_child = suffix[depth + 1]
            heapq.heappush(pq, (-(g_child + h_child), counter, child))
            counter += 1
    ranked = sorted(popped.values(), key=lambda c: c.score, reverse=True)[:top_k]
    return ranked, {"expansions": state.n_expansions, "unique_evals": len(popped), "closed": len(closed)}


# ---------------------------------------------------------------------------
class _MCTSNode:
    __slots__ = ("prefix", "parent", "children", "n", "w", "prior", "depth")

    def __init__(self, prefix, parent=None, prior=1.0):
        self.prefix = prefix
        self.parent = parent
        self.children: Dict[str, _MCTSNode] = {}
        self.n = 0
        self.w = 0.0
        self.prior = prior
        self.depth = len(prefix)


def mcts_search(state: QueryState, simulations: int = 48, top_k: int = 8,
                c_puct: float = 1.4, rollout_temp: float = 0.8, seed: int = 0,
                top_r: Optional[int] = None) -> Tuple[List[Candidate], dict]:
    rng = random.Random(seed)
    root = _MCTSNode(())
    seen: Dict[Tuple[str, ...], float] = {}
    state.n_expansions = 0

    def add_seen(prefix: Tuple[str, ...]):
        if prefix not in seen:
            c = state.candidate(prefix)
            if c is not None:
                seen[prefix] = c.score
            else:
                seen[prefix] = -1e9

    def expandable(node: _MCTSNode):
        kids = state.feasible_children(node.prefix, top_r=top_r)
        out = []
        logits = np.array([k[3] for k in kids], dtype=np.float64) if kids else np.array([])
        if len(kids):
            pr = softmax(logits)
        else:
            pr = []
        for k, p in zip(kids, pr):
            r, child, _, _ = k
            if r not in node.children:
                out.append((r, child, float(p)))
        return out, kids, pr

    for sim in range(simulations):
        node = root
        path_nodes = [node]
        # selection / expansion
        while node.depth < state.max_hops:
            untried, kids, pr = expandable(node)
            if untried:
                # try the highest-prior untried child first
                untried.sort(key=lambda x: -x[2])
                r, child, p = untried[0]
                child_node = _MCTSNode(child, parent=node, prior=p)
                node.children[r] = child_node
                add_seen(child)
                node = child_node
                path_nodes.append(node)
                break
            if not node.children:
                break
            total_n = sum(c.n for c in node.children.values())
            sqrt_n = math.sqrt(total_n + 1)
            best, best_v = None, -1e18
            for ch in node.children.values():
                q = (ch.w / ch.n) if ch.n > 0 else 0.0
                u = c_puct * ch.prior * sqrt_n / (1 + ch.n)
                v = q + u
                if v > best_v:
                    best, best_v = ch, v
            node = best
            path_nodes.append(node)

        # simulation / rollout from the frontier node
        rollout_state = state
        k = node.depth
        # sample a target hop length from hop prior, at least current depth
        hop_probs = np.exp(softmax(rollout_state.hop_logp))
        hop_probs = hop_probs / hop_probs.sum()
        target_k = int(rng.choices(range(1, state.max_hops + 1), weights=hop_probs, k=1)[0])
        target_k = max(target_k, k)
        prefix = node.prefix
        ok = True
        while len(prefix) < target_k:
            cand = state.feasible_children(prefix, top_r=top_r)
            if not cand:
                ok = False
                break
            weights = softmax(np.array([c[3] for c in cand]) / rollout_temp)
            choice = cand[int(rng.choices(range(len(cand)), weights=weights, k=1)[0])]
            prefix = choice[1]
        if not prefix:
            reward = -20.0
        else:
            add_seen(prefix)
            reward = state.terminal_score(prefix) if ok else -20.0
        # back-propagation
        for nd in path_nodes:
            nd.n += 1
            nd.w += reward

    ranked = [Candidate(path=p, score=sc, n_answers=len(state.get_frontier(p) or ()))
              for p, sc in sorted(seen.items(), key=lambda kv: kv[1], reverse=True)[:top_k]]
    return ranked, {"expansions": state.n_expansions, "unique_evals": len(seen), "simulations": simulations}


# ---------------------------------------------------------------------------
def _eval_population(state: QueryState, pop: List[Tuple[str, ...]], cache: Dict[Tuple[str, ...], float]):
    fit = []
    for prefix in pop:
        if prefix in cache:
            fit.append(cache[prefix])
        elif state.ensure_prefix(prefix):
            f = state.terminal_score(prefix)
            cache[prefix] = f
            fit.append(f)
        else:
            cache[prefix] = -1e9
            fit.append(-1e9)
    return fit


def ga_search(state: QueryState, seeds: Optional[Sequence[Tuple[str, ...]]] = None,
              pop_size: int = 24, generations: int = 6, elite: int = 2,
              crossover_prob: float = 0.9, mutation_prob: float = 0.35,
              top_k: int = 8, seed: int = 0, top_r: Optional[int] = None,
              random_fill: bool = True) -> Tuple[List[Candidate], dict]:
    rng = random.Random(seed + 7919)
    cache: Dict[Tuple[str, ...], float] = {}
    population: List[Tuple[str, ...]] = []
    if seeds:
        for s in seeds:
            if s and s not in population and state.ensure_prefix(s):
                population.append(s)
    if random_fill:
        attempts = 0
        while len(population) < pop_size and attempts < pop_size * 8:
            attempts += 1
            s = state.sample_skeleton(rng, temperature=0.7, top_r=top_r)
            if s and s not in population and state.ensure_prefix(s):
                population.append(s)
    population = population[:max(pop_size, elite + 2)]
    if not population:
        return [], {"expansions": state.n_expansions, "unique_evals": 0, "generations": 0}

    def tournament(fit):
        ids = rng.sample(range(len(population)), k=min(3, len(population)))
        return population[max(ids, key=lambda i: fit[i])]

    def crossover(p1, p2):
        if len(p1) == 1 and len(p2) == 1:
            return p1
        max_cut = min(len(p1), len(p2))
        cut = rng.randint(1, max_cut)
        if cut == len(p2):
            return p1
        return p1[:cut] + p2[cut:]

    def mutate(ch):
        ch = list(ch)
        depth = len(ch)
        if not ch:
            return None
        for t in range(depth):
            if rng.random() < mutation_prob:
                cand = state.feasible_children(tuple(ch[:t]), top_r=top_r)
                cand = [c for c in cand if c[0] != ch[t]]
                if not cand:
                    continue
                weights = softmax(np.array([c[3] for c in cand]) / 0.6)
                choice = cand[int(rng.choices(range(len(cand)), weights=weights, k=1)[0])]
                ch[t] = choice[0]
                if not state.ensure_prefix(tuple(ch[: t + 1])):
                    ch[t] = ch[t]  # keep; next iteration will be penalised as invalid
        return tuple(ch)

    for gen in range(generations):
        fit = _eval_population(state, population, cache)
        order = sorted(range(len(population)), key=lambda i: fit[i], reverse=True)
        new_pop = [population[i] for i in order[:elite]]
        while len(new_pop) < pop_size:
            p1 = tournament(fit)
            p2 = tournament(fit)
            child = crossover(p1, p2) if rng.random() < crossover_prob else p1
            child = mutate(child)
            if child is None or not state.ensure_prefix(child):
                child = p1
            new_pop.append(child)
        population = new_pop

    fit = _eval_population(state, population, cache)
    order = sorted(range(len(population)), key=lambda i: fit[i], reverse=True)
    ranked = []
    seen = set()
    for i in order:
        p = population[i]
        if p in seen:
            continue
        seen.add(p)
        ranked.append(Candidate(path=p, score=fit[i], n_answers=len(state.get_frontier(p) or ())))
        if len(ranked) >= top_k:
            break
    return ranked, {"expansions": state.n_expansions, "unique_evals": len(cache), "generations": generations, "population": len(population)}


# ---------------------------------------------------------------------------
def hybrid_search(state: QueryState, astar_budget: int = 64, mcts_sims: int = 40,
                  ga_pop: int = 24, ga_gen: int = 5, top_k: int = 8,
                  seed: int = 0, top_r: Optional[int] = None,
                  use_astar: bool = True, use_mcts: bool = True, use_ga: bool = True):
    """HyPath search: A* -> MCTS -> GA refinement, sharing the traversal cache."""
    cands: Dict[Tuple[str, ...], float] = {}
    stats = {"astar": {}, "mcts": {}, "ga": {}}

    if use_astar:
        a_res, a_stats = astar_search(state, budget=astar_budget, top_k=20, top_r=top_r)
        stats["astar"] = a_stats
        for c in a_res:
            cands[c.path] = max(cands.get(c.path, -1e9), c.score)
    if use_mcts:
        m_res, m_stats = mcts_search(state, simulations=mcts_sims, top_k=20, seed=seed, top_r=top_r)
        stats["mcts"] = m_stats
        for c in m_res:
            cands[c.path] = max(cands.get(c.path, -1e9), c.score)
    if use_ga:
        seeds = sorted(cands.keys(), key=lambda p: cands[p], reverse=True)[:12]
        g_res, g_stats = ga_search(state, seeds=seeds, pop_size=ga_pop, generations=ga_gen,
                                   top_k=20, seed=seed, top_r=top_r, random_fill=True)
        stats["ga"] = g_stats
        for c in g_res:
            cands[c.path] = max(cands.get(c.path, -1e9), c.score)

    ranked = sorted(cands.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    out = [Candidate(path=p, score=sc, n_answers=len(state.get_frontier(p) or ())) for p, sc in ranked]
    stats["expansions"] = state.n_expansions
    stats["unique_evals"] = state.n_unique_evals
    return out, stats
