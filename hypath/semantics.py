"""Semantic priors over directed KG relations.

Two complementary signals are combined:

* ``SurfacePrior``  : sense-level lexical/TF-IDF matching between the question
  and a natural-language gloss of every directed relation.  It is fast and
  fully local.
* ``LLMPrior``      : zero-shot option probabilities produced by a small
  instruction-tuned LLM (Qwen2.5-0.5B-Instruct).  Scores are computed on
  de-entity-fied question templates and cached, so the cost is paid once per
  template instead of once per question.
"""
from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np

RELATIONS: List[str] = [
    "directed_by", "directed_by_reverse",
    "written_by", "written_by_reverse",
    "starred_actors", "starred_actors_reverse",
    "release_year", "release_year_reverse",
    "in_language", "in_language_reverse",
    "has_tags", "has_tags_reverse",
    "has_genre", "has_genre_reverse",
    "has_imdb_votes", "has_imdb_votes_reverse",
    "has_imdb_rating", "has_imdb_rating_reverse",
]
REL_INDEX = {r: i for i, r in enumerate(RELATIONS)}

# The nine undirected relation *types* used by the LLM target-relation prior.
# A directed relation maps to its base type by dropping the ``_reverse`` suffix.
BASE_RELATIONS: List[str] = [
    "directed_by", "written_by", "starred_actors", "release_year", "in_language",
    "has_tags", "has_genre", "has_imdb_votes", "has_imdb_rating",
]
BASE_INDEX = {r: i for i, r in enumerate(BASE_RELATIONS)}
REL_TO_BASE = [(r[:-8] if r.endswith("_reverse") else r) for r in RELATIONS]

TARGET_DESC = {
    "directed_by": "the director of a movie",
    "written_by": "the writer or screenwriter of a movie",
    "starred_actors": "the actors who starred in a movie",
    "release_year": "the release year or release date of a movie",
    "in_language": "the language of a movie",
    "has_tags": "tags or keywords describing a movie",
    "has_genre": "the genre or type of a movie",
    "has_imdb_votes": "the IMDb vote count of a movie",
    "has_imdb_rating": "the IMDb rating of a movie",
}

# short, generic few-shot demonstrations for the target-relation classifier
TARGET_FEWSHOT = (
    "Q: Who directed <E>?\nA: A (directed_by)\n\n"
    "Q: Which actors starred in <E>?\nA: C (starred_actors)\n\n"
    "Q: The actors who starred in the films directed by <E> were also in which movies?\n"
    "A: C (starred_actors) — the final answer is a set of actors.\n\n"
    "Q: What are the release dates of the movies written by the writer of <E>?\n"
    "A: D (release_year) — the final answer is a year; written_by only appears in the middle.\n\n"
    "Q: Which movies are about <E>?\nA: F (has_tags)\n\n"
)


def build_target_prompt(template: str) -> str:
    options = "\n".join(
        f"{OPTION_LETTERS[i]}. {BASE_RELATIONS[i]} — {TARGET_DESC[BASE_RELATIONS[i]]}"
        for i in range(len(BASE_RELATIONS))
    )
    return (
        "Movie knowledge-graph questions. The topic entity is <E>; choose the relation type "
        "that produces the FINAL ANSWER. Do not choose a relation that only appears in the middle "
        "of the question.\n\n"
        f"Relation types:\n{options}\n\n{TARGET_FEWSHOT}"
        f"Q: {template}\nA:"
    )


# ---------------------------------------------------------------------------
# linguistic hop prior (uses the LLM target relation type when available)
# ---------------------------------------------------------------------------
FAMILY_PATTERNS = {
    "directed_by": r"\b(director|directors|directed|directing|direct|directs)\b",
    "written_by": r"\b(writer|writers|written|wrote|write|writes|screenwriter|screenwriters|screenplay)\b",
    "starred_actors": r"\b(actor|actors|acted|acting|starred|star|stars|starring|cast|co-star|co-stars|appear|appears|appeared|appearance)\b",
    "release_year": r"\b(release|released|year|years|date|dates)\b",
    "in_language": r"\b(language|languages)\b",
    "has_genre": r"\b(genre|genres|type|types|kind|kinds)\b",
    "has_tags": r"\b(tag|tags|describe|described|describes|about|words describing)\b",
    "has_imdb_rating": r"\b(rating|ratings)\b",
    "has_imdb_votes": r"\b(vote|votes)\b",
}
SHARE_PATTERN = (r"\b(share|shares|shared|sharing|same|also|together|"
                 r"co-?(?:wrote|write|directed|direct|starred|star|stars?|writers?|directors?)|co-?stars?)\b")
NESTED_PATTERNS = [
    r"\b(actors?|directors?|writers?|screenwriters?)\s+(in|of|at|from)\s+(the\s+)?(film\s+|movie\s+)?(<e>|its|their|his|her)\b",
    r"<e>\s+(actors?|directors?|writers?|screenwriters?)",
    r"\bthe\s+<e>\s+(director|actor|writer|screenwriter)\b",
    r"\b(actors?|directors?|writers?|screenwriters?)\s+(that|who|whose)\b[^.]*?\balso\b",
    r"\b(films?|movies?)\s+(?:starred|acted|directed|written)\s+by\s+(?:the\s+)?<e>\s+(actors?|directors?|writers?)\b",
    r"\b(actors?|directors?|writers?|screenwriters?)\s+(?:in|of)\s+(?:the\s+)?<e>",
]
# two-hop source patterns such as "<E> starred movies" / "director of <E> acted films"
SOURCE_OF_PATTERN = r"\b<e>\s+(acted|starred|written|directed|appeared)\s+(films?|movies?|in)\b"


def relation_families(template: str) -> set:
    q = (template or "").lower()
    return {f for f, pat in FAMILY_PATTERNS.items() if re.search(pat, q)}


SHARED_WORD_PATTERNS = [
    (r"\bshare[sd]?\s+(?:the\s+)?(?:same\s+)?(?:actors?|stars?|cast)\b", "starred_actors"),
    (r"\bshare[sd]?\s+(?:the\s+)?(?:same\s+)?(?:directors?)\b", "directed_by"),
    (r"\bshare[sd]?\s+(?:the\s+)?(?:same\s+)?(?:writers?|screenwriters?)\b", "written_by"),
    (r"\bsame\s+(?:actors?|stars?)\b", "starred_actors"),
    (r"\bsame\s+(?:directors?)\b", "directed_by"),
    (r"\bsame\s+(?:writers?|screenwriters?)\b", "written_by"),
    (r"\bco-?star(?:red|ring|s)?\b", "starred_actors"),
    (r"\bco-?(?:actors?|cast)\b", "starred_actors"),
    (r"\b(?:acted|starred|appeared|co-starred)\s+together\b", "starred_actors"),
    (r"\bco-?(?:directors?|directed|directing)\b", "directed_by"),
    (r"\bco-?(?:writers?|wrote|written)\b", "written_by"),
    (r"\balso\s+(?:starred|acted|appeared|appears?|co-starred)\b", "starred_actors"),
    (r"\balso\s+(?:directed)\b", "directed_by"),
    (r"\balso\s+(?:wrote|written|co-wrote)\b", "written_by"),
]


def shared_family_from_cues(template: str) -> Optional[str]:
    """Extract the relation family that is shared / co-mentioned, if any."""
    q = (template or "").lower()
    for pat, fam in SHARED_WORD_PATTERNS:
        if re.search(pat, q):
            return fam
    return None


def adjust_target_probs(template: str, probs: Sequence[float]) -> np.ndarray:
    """Fuse the LLM target-relation distribution with wording cues.

    Rules (in priority order):
    1. If a sharing cue names an intermediate family and exactly one other
       family is mentioned, the *other* family is the target (e.g. "films
       that share actors ... are directed by who" -> directed_by).
    2. If the sharing cue is the only family mentioned, it is the target
       (symmetric 2-hop sharing questions).
    3. If exactly one family is mentioned at all, it is the target.
    """
    p = np.asarray(probs, dtype=np.float64).copy()
    p = np.clip(p, 1e-8, 1.0)
    p = p / p.sum()
    present = relation_families(template)
    shared = shared_family_from_cues(template)
    target = None
    if shared:
        others = [f for f in present if f != shared]
        if len(others) == 1:
            target = others[0]
    if target is None and len(present) == 1:
        target = next(iter(present))
    if target is None and shared and shared in present and len(present) <= 1:
        target = shared
    if target is not None:
        out = 0.18 * p
        out[BASE_INDEX[target]] += 0.82
        p = out / out.sum()
    return p


def infer_hop_prior(template: str, target_probs: Optional[Sequence[float]] = None) -> tuple:
    """Return ``(hop, probs)`` for the linguistic hop prior.

    The rule looks at (i) which relation families are mentioned, (ii) whether
    a sharing/co-occurrence cue is present, and (iii) nested person-of-entity
    constructions.  It is a soft prior: the predicted hop gets 90% mass and
    the other lengths share 10%.
    """
    q = (template or "").lower()
    if target_probs is None:
        probs = np.ones(len(BASE_RELATIONS)) / len(BASE_RELATIONS)
    else:
        probs = np.asarray(target_probs, dtype=np.float64)
        probs = probs / probs.sum()
    present = relation_families(q)
    # the fused target family
    if len(present) == 1:
        target = next(iter(present))
    else:
        target = BASE_RELATIONS[int(np.argmax(probs))]
    others = present - {target}
    share = bool(re.search(SHARE_PATTERN, q))
    nested = any(re.search(p, q) for p in NESTED_PATTERNS)
    source_of = bool(re.search(SOURCE_OF_PATTERN, q))
    if not others:
        hop = 2 if share else 1
    elif share:
        hop = 3
    elif source_of:
        hop = 2
    else:
        hop = 3 if nested else 2
    p = np.full(3, 0.10 / 2)
    p[hop - 1] = 0.90
    return hop, p


def infer_answer_type(question_or_template: str) -> Optional[str]:
    """Surface heuristic for the expected answer entity type.

    Returns one of ``movie, person, year, language, genre, tag, rating, votes``
    or ``None`` when the wording is ambiguous.
    """
    ql = (question_or_template or "").lower()
    if "language" in ql:
        return "language"
    if "genre" in ql or "kind of" in ql or "what type" in ql or "what types" in ql or "types are" in ql:
        return "genre"
    if ("release" in ql or "what year" in ql or "what was the year" in ql or "when did" in ql
            or "when were" in ql or "when was" in ql or "when do" in ql):
        return "year"
    if "rating" in ql:
        return "rating"
    if "votes" in ql:
        return "votes"
    if "describe" in ql or "about" in ql or "tags" in ql:
        return "tag"
    if re.search(r"\b(who|whom|which person|which actor|which director|which writer|which screenwriter)\b", ql):
        return "person"
    if re.search(r"\b(movie|movies|film|films)\b", ql):
        return "movie"
    if ql.startswith("which ") or ql.startswith("what "):
        return "movie"
    return None

REL_GLOSS: Dict[str, str] = {
    "directed_by": "the director of the movie, who directed the film, directed by",
    "directed_by_reverse": "movies directed by this person, films the director made, directed films",
    "written_by": "the writer or screenwriter of the film, who wrote the movie, written by",
    "written_by_reverse": "movies written by this person, films the writer wrote, screenwriter wrote movies",
    "starred_actors": "actors who starred in the movie, cast of the film, acted in, starring",
    "starred_actors_reverse": "movies the actor starred in, films acted by this person, actor appears in movies",
    "release_year": "release year or release date of the film, when the movie was released",
    "release_year_reverse": "films released in this year, movies from the year",
    "in_language": "language of the movie, which language the film is in",
    "in_language_reverse": "films in this language, movies of the language",
    "has_tags": "tags describing the film, plot keywords, what the movie is about",
    "has_tags_reverse": "films described by this tag, movies about this topic",
    "has_genre": "genre of the movie, film genre, type of the movie",
    "has_genre_reverse": "films of this genre, movies in the genre, type",
    "has_imdb_votes": "IMDb votes of the movie, number of votes, vote count",
    "has_imdb_votes_reverse": "films with this IMDb vote count, movies with these votes",
    "has_imdb_rating": "IMDb rating of the movie, film score, rated",
    "has_imdb_rating_reverse": "films with this IMDb rating, movies with this score",
}

REL_SHORT: Dict[str, str] = {
    "directed_by": "from a movie to the person who directed it",
    "directed_by_reverse": "from a person to the movies they directed",
    "written_by": "from a movie to its writer or screenwriter",
    "written_by_reverse": "from a person to the movies they wrote",
    "starred_actors": "from a movie to the actors who starred in it",
    "starred_actors_reverse": "from an actor to the movies they starred in",
    "release_year": "from a movie to its release year",
    "release_year_reverse": "from a year to the movies released in that year",
    "in_language": "from a movie to its language",
    "in_language_reverse": "from a language to the movies in that language",
    "has_tags": "from a movie to a descriptive tag",
    "has_tags_reverse": "from a tag to the movies described by it",
    "has_genre": "from a movie to its genre",
    "has_genre_reverse": "from a genre to the movies of that genre",
    "has_imdb_votes": "from a movie to its IMDb vote count",
    "has_imdb_votes_reverse": "from a vote count to movies with that count",
    "has_imdb_rating": "from a movie to its IMDb rating",
    "has_imdb_rating_reverse": "from a rating to movies with that rating",
}

# hand-crafted lexical cues (weight, phrase).  They are deliberately generic
# question wording and do not contain any entity names.
REL_CUES: Dict[str, List[tuple]] = {
    "directed_by": [(1.5, "director"), (1.0, "directed by"), (0.8, "directed"), (0.6, "who directed")],
    "directed_by_reverse": [(1.5, "movies directed by"), (1.5, "films directed by"), (1.0, "films by"), (0.8, "director of the films"), (0.6, "movies"), (0.5, "films")],
    "written_by": [(1.5, "writer"), (1.2, "written by"), (1.0, "wrote"), (1.0, "screenwriter")],
    "written_by_reverse": [(1.5, "movies written by"), (1.5, "films written by"), (0.8, "writer"), (0.8, "screenwriter"), (0.5, "movies"), (0.5, "films")],
    "starred_actors": [(1.5, "starred"), (1.2, "actors"), (1.0, "who acted"), (0.8, "cast"), (0.6, "stars")],
    "starred_actors_reverse": [(1.5, "movies starred by"), (1.2, "films starred by"), (1.0, "actor"), (0.8, "acted in"), (0.5, "movies"), (0.5, "films")],
    "release_year": [(1.5, "release year"), (1.2, "release date"), (1.0, "released"), (0.8, "what year"), (0.6, "when")],
    "release_year_reverse": [(1.2, "released in"), (0.6, "year"), (0.4, "movies"), (0.4, "films")],
    "in_language": [(1.8, "language"), (1.0, "in which language")],
    "in_language_reverse": [(1.0, "language"), (0.5, "films"), (0.5, "movies")],
    "has_tags": [(1.0, "about"), (1.0, "describe"), (0.8, "tags"), (0.6, "described")],
    "has_tags_reverse": [(1.0, "described by"), (0.8, "about"), (0.5, "movies"), (0.5, "films")],
    "has_genre": [(1.8, "genre"), (1.0, "type"), (0.8, "kind")],
    "has_genre_reverse": [(1.0, "genre"), (0.6, "types"), (0.5, "movies"), (0.5, "films")],
    "has_imdb_votes": [(1.8, "votes"), (1.0, "vote count")],
    "has_imdb_votes_reverse": [(0.8, "votes"), (0.5, "movies"), (0.5, "films")],
    "has_imdb_rating": [(1.8, "rating"), (1.0, "imdb score")],
    "has_imdb_rating_reverse": [(0.8, "rating"), (0.5, "movies"), (0.5, "films")],
}


def softmax(x: Sequence[float]) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    a = a - a.max()
    e = np.exp(a)
    return e / e.sum()


def log_softmax(x: Sequence[float]) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    m = a.max()
    return a - m - math.log(float(np.exp(a - m).sum()))


class SurfacePrior:
    """TF-IDF + lexical cue prior over the 18 directed relations."""

    def __init__(self, temperature: float = 0.25):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.temperature = temperature
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, sublinear_tf=True)
        glosses = [REL_GLOSS[r] for r in RELATIONS]
        self.rel_matrix = self.vectorizer.fit_transform(glosses)

    def scores(self, text: str) -> np.ndarray:
        q = self.vectorizer.transform([text.lower()])
        cos = (q @ self.rel_matrix.T).toarray()[0]
        low = " " + text.lower() + " "
        cue = np.zeros(len(RELATIONS))
        for i, r in enumerate(RELATIONS):
            v = 0.0
            for w, phrase in REL_CUES[r]:
                if phrase in low:
                    v += w
            cue[i] = min(v, 3.0) / 3.0
        raw = 0.65 * cos + 0.55 * cue
        return raw

    def probs(self, text: str, temperature: Optional[float] = None) -> np.ndarray:
        t = temperature if temperature is not None else self.temperature
        return softmax(self.scores(text) / t)

    def log_probs(self, text: str, temperature: Optional[float] = None) -> np.ndarray:
        t = temperature if temperature is not None else self.temperature
        return log_softmax(self.scores(text) / t)


# ---------------------------------------------------------------------------
# LLM prior
# ---------------------------------------------------------------------------
OPTION_LETTERS = [chr(ord("A") + i) for i in range(len(BASE_RELATIONS))]


class LLMPrior:
    """Qwen2.5-1.5B-Instruct few-shot target-relation scorer.

    The model reads a de-entity-fied question template and returns a
    probability distribution over the nine undirected relation types that
    can produce the final answer.  Loading the model is optional: all
    experiments run from the cached ``llm_priors.json`` file.
    """

    def __init__(self, model_dir: str, max_len: int = 900, threads: int = 16):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        torch.set_num_threads(threads)
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.tokenizer.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir, local_files_only=True, torch_dtype=torch.float32
        )
        self.model.eval()
        self.max_len = max_len
        self.letter_ids = []
        for ch in OPTION_LETTERS:
            ids = self.tokenizer.encode(" " + ch, add_special_tokens=False)
            if len(ids) != 1:
                ids = self.tokenizer.encode(ch, add_special_tokens=False)
            self.letter_ids.append(ids[0])

    def _next_logits(self, prompts: List[str]):
        torch = self.torch
        enc = self.tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True, max_length=self.max_len
        )
        with torch.no_grad():
            out = self.model(**enc)
        return out.logits[:, -1, :].float()

    def _option_probs(self, prompts: List[str]) -> np.ndarray:
        logits = self._next_logits(prompts)
        sub = logits[:, self.letter_ids]
        return self.torch.softmax(sub, dim=-1).cpu().numpy()

    def score_targets(self, templates: Sequence[str], batch_size: int = 4, verbose: bool = True) -> Dict[str, dict]:
        uniq = list(dict.fromkeys(templates))
        out: Dict[str, dict] = {}
        total = len(uniq)
        for i in range(0, total, batch_size):
            chunk = uniq[i:i + batch_size]
            prompts = [build_target_prompt(t) for t in chunk]
            probs = self._option_probs(prompts)
            for t, p in zip(chunk, probs):
                out[t] = {
                    "target_probs": [float(x) for x in p],
                    "target_type": BASE_RELATIONS[int(np.argmax(p))],
                }
            if verbose and (i // batch_size) % 10 == 0:
                print(f"[llm] targets: {min(i + batch_size, total)}/{total}", flush=True)
        return out

    def score_template(self, template: str) -> dict:
        return self.score_targets([template], batch_size=1, verbose=False)[template]


# ---------------------------------------------------------------------------
# cache helper
# ---------------------------------------------------------------------------
class PriorCache:
    """Loads cached LLM priors and falls back to the surface prior."""

    def __init__(self, surface: SurfacePrior, llm_priors: Optional[Mapping[str, dict]] = None,
                 llm_dir: Optional[str] = None, llm: Optional[LLMPrior] = None):
        self.surface = surface
        self.llm_priors = dict(llm_priors or {})
        self.llm_dir = llm_dir
        self.llm = llm

    @classmethod
    def load(cls, path: str | os.PathLike, surface: Optional[SurfacePrior] = None,
             llm_dir: Optional[str] = None, allow_llm: bool = False) -> "PriorCache":
        surface = surface or SurfacePrior()
        priors = {}
        if path and Path(path).exists():
            with open(path, "r", encoding="utf-8") as f:
                priors = json.load(f)
        llm = None
        if allow_llm and llm_dir and Path(llm_dir).exists() and not priors:
            llm = LLMPrior(llm_dir)
        return cls(surface, priors, llm_dir, llm)

    def get(self, template: str) -> dict:
        rec = self.llm_priors.get(template)
        if rec is not None:
            return rec
        if self.llm is not None:
            rec = self.llm.score_template(template)
            self.llm_priors[template] = rec
            return rec
        # fallback: aggregate the 18-way surface prior into 9 undirected types
        sp = self.surface.probs(template)
        bp = np.array([sp[REL_INDEX[b]] + sp[REL_INDEX[b + "_reverse"]] for b in BASE_RELATIONS])
        bp = bp / bp.sum()
        return {"target_probs": [float(x) for x in bp],
                "target_type": BASE_RELATIONS[int(np.argmax(bp))]}

    def save(self, path: str | os.PathLike, extra: Optional[dict] = None):
        if extra is not None:
            self.llm_priors.update(extra)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.llm_priors, f, ensure_ascii=False)
