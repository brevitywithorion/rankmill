"""BM25 with field weights, length normalization and rare-term weighting."""

import math
import re
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Recipe:
    k1: float = 1.2
    b: float = 0.75
    title: float = 1.0
    rarity: float = 1.0
    coverage: float = 0.0

    def __post_init__(self):
        rules = {
            "k1": (lambda v: 0 < v <= 1e6, "must be positive and at most 1e6"),
            "b": (lambda v: 0 <= v <= 1, "must be between 0 and 1"),
            "title": (lambda v: 0 <= v <= 1e6, "must be between 0 and 1e6"),
            "rarity": (lambda v: 0 <= v <= 100, "must be between 0 and 100"),
            "coverage": (lambda v: 0 <= v <= 100, "must be between 0 and 100"),
        }
        for name, (in_range, message) in rules.items():
            value = getattr(self, name)
            if isinstance(value, bool) or isinstance(value, (str, bytes)):
                raise ValueError(f"recipe {name} must be a number, got {value!r}")
            try:
                number = float(value)
            except (TypeError, ValueError, OverflowError):
                raise ValueError(
                    f"recipe {name} must be a number, got {value!r}"
                ) from None
            if not math.isfinite(number):
                raise ValueError(f"recipe {name} must be finite, got {value!r}")
            if not in_range(number):
                raise ValueError(f"recipe {name} {message}, got {value!r}")


def tokens(text):
    return re.findall(r"\w+", text.casefold())


def _check_query(text):
    if not isinstance(text, str):
        raise ValueError(f"query must be a string, got {type(text).__name__}")


class Index:
    def __init__(self, docs):
        if not isinstance(docs, Mapping):
            raise ValueError(
                f"docs must be a mapping of IDs to documents, got {type(docs).__name__}"
            )
        self.ids = list(docs)
        self.postings = defaultdict(list)
        lengths = []
        for i, (doc_id, doc) in enumerate(docs.items()):
            if not isinstance(doc, Mapping):
                raise ValueError(
                    f"document {doc_id!r}: expected a mapping with 'text', "
                    f"got {type(doc).__name__}"
                )
            if "text" not in doc:
                raise ValueError(f"document {doc_id!r}: missing field 'text'")
            text = doc["text"]
            if not isinstance(text, str):
                raise ValueError(
                    f"document {doc_id!r}: 'text' must be a string, "
                    f"got {type(text).__name__}"
                )
            heading = doc.get("title", "")
            if not isinstance(heading, str):
                raise ValueError(
                    f"document {doc_id!r}: 'title' must be a string, "
                    f"got {type(heading).__name__}"
                )
            body = Counter(tokens(text))
            title = Counter(tokens(heading))
            lengths.append(sum(body.values()) + sum(title.values()))
            for term in body.keys() | title.keys():
                self.postings[term].append((i, body[term], title[term]))
        if lengths:
            self.length = np.array(lengths) / max(float(np.mean(lengths)), 1e-9)
        else:
            # An empty index is a valid library object: no postings, so
            # every search returns []. Averaging nothing would warn.
            self.length = np.array([], dtype=float)
        for word, postings in self.postings.items():
            self.postings[word] = np.array(postings, dtype=np.int32).T

    def search(self, text, recipe=Recipe(), k=10):
        """Return matching document IDs in descending score order."""
        _check_query(text)
        return self.top(self.prepare(text), recipe, k)

    def prepare(self, text):
        _check_query(text)
        terms = [
            self.postings[t] for t in dict.fromkeys(tokens(text)) if t in self.postings
        ]
        if not terms:
            return None
        n = len(self.ids)
        idf = [math.log((n + 1) / (len(term[0]) + 0.5)) for term in terms]
        indices, body, title = np.concatenate(terms, axis=1)
        weights = np.repeat(idf, [len(term[0]) for term in terms])
        return indices, body, title, weights, self.length[indices], len(terms)

    def top(self, features, recipe, k=10):
        # bool is an int in Python: a stray flag must not read as k=1.
        if isinstance(k, bool) or not isinstance(k, int):
            raise ValueError(f"k must be a whole number, got {k!r}")
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        if features is None:
            return []
        if callable(recipe):
            scores = recipe(features, len(self.ids))
        else:
            ids, body, title, idf, length, count = features
            tf = body + recipe.title * title
            norm = recipe.k1 * (1 - recipe.b + recipe.b * length)
            contributions = idf**recipe.rarity * (recipe.k1 + 1) * tf / (tf + norm)
            scores = np.bincount(ids, contributions, minlength=len(self.ids))
            if recipe.coverage:
                hits = np.bincount(ids, minlength=len(self.ids))
                scores *= (hits / count) ** recipe.coverage
        # Include all ties at the cutoff, then resolve by corpus order.
        cutoff = np.partition(scores, -k)[-k] if len(scores) > k else 0
        candidates = np.flatnonzero((scores >= cutoff) & (scores > 0))
        best = candidates[np.argsort(-scores[candidates], kind="stable")[:k]]
        return [self.ids[i] for i in best]
